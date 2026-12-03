//! Whisper.cpp lane (H8): STT without leaving the machine.
//!
//! `whisper-server` (ggml-org/whisper.cpp releases) is installed under
//! `data/whisper/bin/<tag>/` and ggml models under `data/whisper/models/`.
//! State is plain files - no DB rows - so the lane stays inspectable and
//! trivially removable. The gateway lazily spawns ONE server child on the
//! first `/v1/audio/transcriptions` request and hot-swaps models via the
//! upstream `/load` endpoint instead of restarting per request.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};

use crate::engine::gh::{GhClient, GhRelease};
use crate::hf::{FilePlan, HfClient};
use blazar_core::BlazarDirs;
use blazar_core::config::UpdateChannel;

/// Verified live 2026-09-07: release ships `whisper-bin-*` assets and no
/// macOS server binary (only an xcframework library zip).
pub const WHISPER_REPO: &str = "ggml-org/whisper.cpp";
/// Hugging Face model repo hosting the legacy `ggml-*.bin` files. This HF
/// repo did NOT move with the 2026 GitHub org migration - the engine source
/// lives at ggml-org/whisper.cpp on GitHub, but on HF the ggml-org/whisper*
/// repos 401 anonymously (verified live 2026-10-03: ggerganov serves the
/// ggml-*.bin files, ggml-org/whisper.cpp does not exist on HF).
pub const WHISPER_MODEL_REPO: &str = "ggerganov/whisper.cpp";

/// Deterministic default-model preference when the request does not name
/// a pulled size: accuracy-per-second sweet spot first.
const SIZE_PREFERENCE: &[&str] = &[
    "base",
    "small",
    "tiny",
    "medium",
    "large-v3-turbo",
    "large-v3",
];

#[must_use]
pub fn bin_root(dirs: &BlazarDirs) -> PathBuf {
    dirs.data_dir.join("whisper").join("bin")
}

#[must_use]
pub fn models_dir(dirs: &BlazarDirs) -> PathBuf {
    dirs.data_dir.join("whisper").join("models")
}

/// Pin marker: names the tag `--tag` installs locked the runtime to.
/// Absent (or a plain `--install`) means "track the newest tag".
fn pin_path(dirs: &BlazarDirs) -> PathBuf {
    bin_root(dirs).join("pin")
}

/// Pin-file location from the bare data dir - engine-removal
/// reconciliation (`engine rm` of a pinned tag) runs from the removal
/// site, which owns the data dir but not a full `BlazarDirs`.
#[must_use]
pub fn pin_path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("whisper").join("bin").join("pin")
}

/// Pinned tag from `bin/pin`, trimmed. `None` when unset, empty, or when
/// the content could escape the bin dir (separators / `..`) - a tag is
/// external input, never join it unvalidated.
#[must_use]
pub fn pinned_tag(dirs: &BlazarDirs) -> Option<String> {
    let raw = std::fs::read_to_string(pin_path(dirs)).ok()?;
    let tag = raw.trim();
    valid_tag(tag).then(|| tag.to_string())
}

/// A tag is safe to join into `bin/` only if it is non-empty and carries
/// no path separators or `..` traversal. Shared by the read side
/// (`pinned_tag`) and the write side (`set_pin`) so a written pin can
/// never be unreadable by its own sanitizer.
fn valid_tag(tag: &str) -> bool {
    !tag.is_empty() && !tag.contains(['/', '\\']) && !tag.contains("..")
}

/// Release asset for the running platform, or `None` where upstream
/// ships no server binary (macOS: build from source).
#[must_use]
pub fn asset_name(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("linux", "x86_64") => Some("whisper-bin-ubuntu-x64.tar.gz"),
        ("linux", "aarch64") => Some("whisper-bin-ubuntu-arm64.tar.gz"),
        ("windows", "x86_64") => Some("whisper-bin-x64.zip"),
        ("windows", "x86") => Some("whisper-bin-Win32.zip"),
        _ => None,
    }
}

/// Newest release that actually ships `asset`. GitHub serves the list
/// newest-first. `stable_only` skips prereleases (the `/releases/latest`
/// contract) - whisper.cpp tags releases (v1.9.4, 2026-09-11) that carry
/// no assets while the prerelease b-tags carry them, so an asset-blind
/// "latest" can point installs at a tag that can never install.
fn newest_with_asset<'a>(
    releases: &'a [GhRelease],
    asset: &str,
    stable_only: bool,
) -> Option<&'a GhRelease> {
    releases
        .iter()
        .filter(|r| !stable_only || !r.prerelease)
        .find(|r| r.assets.iter().any(|a| a.name == asset))
}

/// Asset-aware channel resolution: the newest release this platform can
/// actually install, as a full release (one API list call). `Latest`
/// walks all releases (prerelease firehose, mirroring the engine lane);
/// `Stable` walks non-prereleases only and, when none carries the
/// server binary, names the newest prerelease that does as the escape
/// hatch.
async fn release_for_channel(gh: &GhClient, channel: UpdateChannel) -> Result<GhRelease> {
    let asset_name = asset_name(std::env::consts::OS, std::env::consts::ARCH).ok_or_else(|| {
        anyhow!(
            "whisper.cpp releases ship no {}/{} server binary (macOS: build from source - \
             https://github.com/ggml-org/whisper.cpp/blob/master/docs/build.md)",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let releases = gh.list_releases_repo(WHISPER_REPO).await?;
    let stable_only = matches!(channel, UpdateChannel::Stable);
    if let Some(rel) = newest_with_asset(&releases, asset_name, stable_only) {
        return Ok(rel.clone());
    }
    match newest_with_asset(&releases, asset_name, false) {
        Some(rel) => Err(anyhow!(
            "no stable whisper.cpp release ships the {asset_name} server binary; \
             newest installable is prerelease {} - set update_channel = latest \
             or install it explicitly: blazar whisper --install --tag {}",
            rel.tag_name,
            rel.tag_name
        )),
        None => Err(anyhow!(
            "no recent whisper.cpp release ({} checked) ships the {asset_name} \
             server binary - upstream may have renamed assets",
            releases.len()
        )),
    }
}

/// Asset-aware channel target for the whisper server: the newest
/// release this platform can actually install, by tag. See
/// `release_for_channel` for the channel semantics.
pub async fn channel_target(gh: &GhClient, channel: UpdateChannel) -> Result<String> {
    Ok(release_for_channel(gh, channel).await?.tag_name)
}

/// Active whisper-server binary plus its directory (needed as
/// `LD_LIBRARY_PATH` on Linux: the binary dlopens sibling libggml*.so).
/// Resolution order: the engines-table lane (`blazar engine install
/// --kind whisper`) first, then the legacy `data/whisper/bin` tree -
/// both stay working installs (the engines lane adopts legacy trees
/// at serve preflight, doctor, and `engine prune`).
#[must_use]
pub fn server_bin(dirs: &BlazarDirs) -> Option<(PathBuf, PathBuf)> {
    // A pin is lane-agnostic (the user has ONE --pin flag and cannot be
    // expected to know which install channel holds the tag): honor it
    // against the engines table first, then the legacy tree. `--pin`
    // used to succeed while the engines lane silently ignored it -
    // live incident 2026-09-26.
    if let Some(tag) = pinned_tag(dirs) {
        if let Some(row) = engines_lane_row(dirs)
            && row.tag == tag
            && let Some(bin) = engines_lane_server_bin(dirs, &row)
        {
            let lib = bin.parent()?.to_path_buf();
            return Some((bin, lib));
        }
        let dir = bin_root(dirs).join(&tag);
        if let Some(bin) = server_bin_in(&dir) {
            return Some((bin, dir));
        }
        // Dangling pin (no row, no dir): fall through to the lanes' pick.
        tracing::warn!("whisper pin {tag} has no binary; using newest installed tag");
    }
    if let Some(hit) = engines_lane_bin(dirs) {
        return Some(hit);
    }
    for tag_dir in sorted_tag_dirs(dirs) {
        if let Some(bin) = server_bin_in(&tag_dir) {
            return Some((bin, tag_dir));
        }
    }
    None
}

/// Whether `bin` was served by the legacy `data/whisper/bin` tree (lane
/// provenance for display and tests; the pin itself is lane-agnostic).
#[must_use]
pub fn is_legacy_bin(dirs: &BlazarDirs, bin: &Path) -> bool {
    bin.starts_with(bin_root(dirs))
}

/// The engines-table lane's whisper row: a row matching the pin (see
/// [`server_bin`] - pins are lane-agnostic) first, else the active row
/// when one is flagged, else the newest installed. `None` when no
/// whisper row exists (the legacy tree decides) or the store cannot be
/// read (warn, never mask).
fn engines_lane_row(dirs: &BlazarDirs) -> Option<blazar_core::store::EngineRow> {
    let store = match blazar_core::Store::open(dirs) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("whisper engines-lane lookup could not open the store: {e:#}");
            return None;
        }
    };
    let rows = match store.list_engines() {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("whisper engines-lane listing failed: {e:#}");
            return None;
        }
    };
    if let Some(tag) = pinned_tag(dirs)
        && let Some(row) = rows
            .iter()
            .find(|r| r.kind == blazar_core::engine_kind::EngineKind::Whisper && r.tag == tag)
    {
        return Some(row.clone());
    }
    // `list_engines` orders newest-installed first; the active row (if
    // any) still wins so a flagged lane is honored. `installed_at`
    // breaks ties explicitly - max_by_key on the active flag alone
    // returns the LAST row among equal keys, i.e. the OLDEST.
    rows.into_iter()
        .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::Whisper)
        .max_by_key(|r| (i64::from(r.active), r.installed_at))
}

/// The engines-table lane: resolve the whisper row's binary the same way
/// register did. `None` when no whisper row exists (legacy tree decides)
/// or the store cannot be read (warn, never mask).
fn engines_lane_bin(dirs: &BlazarDirs) -> Option<(PathBuf, PathBuf)> {
    let row = engines_lane_row(dirs)?;
    let bin = engines_lane_server_bin(dirs, &row)?;
    let lib = bin.parent()?.to_path_buf();
    Some((bin, lib))
}

/// Whether the serving whisper lane is engines-table backed - update
/// hints must name the lane that can actually update the serving binary
/// (`blazar whisper --install` writes the legacy tree, which
/// [`server_bin`] never picks while a row exists).
#[must_use]
pub fn engines_lane_installed(dirs: &BlazarDirs) -> bool {
    engines_lane_row(dirs).is_some_and(|row| engines_lane_server_bin(dirs, &row).is_some())
}

/// The tag currency verdicts must compare against upstream: a mirror of
/// [`server_bin`]'s pick (pin first - either lane - then the engines
/// row, then the legacy newest). The binary's LIB DIRECTORY is not a tag
/// source - the extract subdir name leaked into the verdict once and
/// produced an update warning that no update could clear (live:
/// "update available: b5130 (running: whisper-bin-ubuntu-x64)").
#[must_use]
pub fn installed_tag(dirs: &BlazarDirs) -> Option<String> {
    if let Some(tag) = pinned_tag(dirs) {
        let row_hit = engines_lane_row(dirs)
            .filter(|r| r.tag == tag)
            .is_some_and(|r| engines_lane_server_bin(dirs, &r).is_some());
        let legacy_hit = server_bin_in(&bin_root(dirs).join(&tag)).is_some();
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

/// Row's binary: the install-time probed path when it still exists,
/// otherwise re-derived from the tag dir (a relocated data dir must not
/// brick the lane - same recovery register performs).
fn engines_lane_server_bin(
    dirs: &BlazarDirs,
    row: &blazar_core::store::EngineRow,
) -> Option<PathBuf> {
    if let Ok(mut m) = serde_json::from_str::<crate::engine::manifest::Manifest>(&row.manifest) {
        m.anchor_server_path(&dirs.data_dir);
        let probed = PathBuf::from(&m.server_path);
        if probed.is_file() {
            return Some(probed);
        }
    }
    crate::engine::find_engine_binary(
        &dirs.engines_dir().join(&row.tag),
        &["whisper-server", "whisper-server.exe"],
    )
    .ok()
}

/// Sort key for a whisper.cpp tag: `vX.Y.Z` numeric components (missing
/// minor/patch = 0). Single-component tags (the old date shape
/// `v20250101`) and 4+ component tags do not parse - they order after
/// semver tags, alphabetically within their group.
type TagKey = Option<(u64, u64, u64)>;

fn tag_key(tag: &str) -> TagKey {
    let rest = tag.strip_prefix('v')?;
    if !rest.contains('.') {
        return None;
    }
    let mut nums = [0u64; 3];
    let mut it = rest.split('.');
    for slot in &mut nums {
        match it.next() {
            Some(t) => *slot = t.parse().ok()?,
            None => break,
        }
    }
    if it.next().is_some() {
        return None;
    }
    Some((nums[0], nums[1], nums[2]))
}

/// Installed tag dirs, newest first: semver tags by (major, minor, patch)
/// descending, then unparseable tags alphabetically descending (date
/// shapes compare correctly as strings). `pub(crate)`: the engines lane's
/// legacy-tree adoption walks these same dirs, newest first, so the
/// freshest tag registers first and per-kind retention keeps the right
/// two when a legacy tree holds more.
pub(crate) fn sorted_tag_dirs(dirs: &BlazarDirs) -> Vec<PathBuf> {
    let mut tags: Vec<(TagKey, String)> = std::fs::read_dir(bin_root(dirs))
        .into_iter()
        .flatten()
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            Some((
                tag_key(p.file_name()?.to_str()?),
                p.file_name()?.to_str()?.to_string(),
            ))
        })
        .collect();
    tags.sort_by(|a, b| match (a.0, b.0) {
        (Some(x), Some(y)) => y.cmp(&x).then_with(|| b.1.cmp(&a.1)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => b.1.cmp(&a.1),
    });
    tags.into_iter()
        .map(|(_, name)| bin_root(dirs).join(name))
        .collect()
}

/// All installed tags, newest first (for `whisper --list`).
#[must_use]
pub fn installed_tags(dirs: &BlazarDirs) -> Vec<String> {
    sorted_tag_dirs(dirs)
        .into_iter()
        .filter_map(|p| p.file_name()?.to_str().map(str::to_string))
        .collect()
}

/// Pin the active whisper server to an already-installed tag, or unpin
/// (`None`) to track the newest installed tag. The tag must pass the
/// shared sanitizer AND be installed in EITHER lane - the legacy
/// `data/whisper/bin` tree or the engines table (`kind = whisper`) -
/// because [`server_bin`] honors the pin across both; accepting only
/// legacy tags would let the pin succeed while serving ignores it. The
/// prune pass keeps the pinned dir regardless of retention, so re-run
/// it after unpinning to drop a formerly-protected old tag.
pub fn set_pin(dirs: &BlazarDirs, tag: Option<&str>) -> Result<()> {
    match tag {
        Some(t) => {
            let t = t.trim();
            if !valid_tag(t) {
                anyhow::bail!("invalid tag {t:?}: must be a plain tag name (no path separators)");
            }
            let mut known = installed_tags(dirs);
            known.extend(whisper_engine_tags(dirs)?);
            known.sort();
            known.dedup();
            if !known.iter().any(|installed| installed == t) {
                anyhow::bail!(
                    "tag {t} is not installed (installed: {}) - run: blazar whisper --install --tag {t}",
                    known.join(", ")
                );
            }
            // The pin dir exists on legacy-lane installs but not on a
            // fresh engines-lane install - mkdir before the write so
            // `whisper --pin` never fails on a missing parent.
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

/// Whisper-kind engine row tags (the engines-table lane's install set),
/// for `--pin` validation. Unlike the lane lookups this propagates a
/// store failure: refusing a valid pin because the store could not be
/// read would be a silent no-op of the user's explicit intent.
fn whisper_engine_tags(dirs: &BlazarDirs) -> Result<Vec<String>> {
    let store =
        blazar_core::Store::open(dirs).with_context(|| "open store to list whisper engine tags")?;
    let tags = store
        .list_engines()?
        .into_iter()
        .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::Whisper)
        .map(|r| r.tag)
        .collect();
    Ok(tags)
}

/// Keep the newest `keep_tags` server dirs (config knob, default
/// `KEEP_TAGS`); the pinned dir (if any) is never pruned - mirrors the
/// llama engine lane's retention policy.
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
            Err(e) => return Err(anyhow!("prune whisper dir {}: {e}", dir.display())),
        }
        tracing::info!("pruned old whisper server {name}");
    }
    Ok(())
}

fn server_bin_in(dir: &Path) -> Option<PathBuf> {
    let name = if cfg!(windows) {
        "whisper-server.exe"
    } else {
        "whisper-server"
    };
    walk_for_file(dir, name)
}

pub(crate) fn walk_for_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for e in entries.filter_map(std::result::Result::ok) {
        let p = e.path();
        if p.is_dir() {
            if let Some(hit) = walk_for_file(&p, name) {
                return Some(hit);
            }
        } else if p.file_name().is_some_and(|f| f == name) {
            return Some(p);
        }
    }
    None
}

/// Size stem of a `ggml-<size>.bin` filename, or `None` for anything
/// else (the repo also ships `ggml-*-encoder.mlmodelc.zip` `CoreML`
/// sidecars that must not surface as pullable models).
#[must_use]
pub fn ggml_size_from_path(filename: &str) -> Option<String> {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    base.strip_prefix("ggml-")?
        .strip_suffix(".bin")
        .map(str::to_string)
}

/// Whether a `ggml-*.bin` in the models dir is a VAD model rather than a
/// speech model: whisper.cpp names its Silero conversions
/// `ggml-silero-<version>.bin` (ggml-org/whisper-vad), and those load
/// with `--vad-model`, never as the transcript model.
fn is_vad_model_name(filename: &str) -> bool {
    ggml_size_from_path(filename).is_some_and(|stem| stem.starts_with("silero-"))
}

/// Pulled speech-model sizes (stems of `ggml-*.bin`), sorted. VAD
/// models share the directory but are not transcript models.
pub fn list_models(dirs: &BlazarDirs) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(models_dir(dirs))
        .into_iter()
        .flatten()
        .filter_map(std::result::Result::ok)
        .filter(|e| !is_vad_model_name(&e.file_name().to_string_lossy()))
        .filter_map(|e| ggml_size_from_path(&e.file_name().to_string_lossy()))
        .collect();
    out.sort();
    out
}

/// One ggml model in the upstream index (`ggml-org/whisper.cpp`,
/// with its on-disk byte size - the searchable remote catalog behind
/// `whisper --search`.
#[derive(Debug, Clone)]
pub struct RemoteModel {
    pub size: String,
    pub bytes: u64,
}

/// Every ggml model the upstream repo currently ships, sorted by size
/// stem. One non-recursive tree listing (the models live at the repo
/// root); verified live 2026-09-23: 33 models spanning tiny..large-v3
/// including `.en` variants and q5/q8 quantized builds.
pub async fn remote_models(hf: &HfClient) -> Result<Vec<RemoteModel>> {
    let entries = hf.list_tree(WHISPER_MODEL_REPO, "", false).await?;
    let mut out: Vec<RemoteModel> = entries
        .into_iter()
        .filter(crate::hf::HfTreeEntry::is_file)
        .filter_map(|e| {
            Some(RemoteModel {
                size: ggml_size_from_path(&e.path)?,
                bytes: e.size.unwrap_or(0),
            })
        })
        .collect();
    out.sort_by(|a, b| a.size.cmp(&b.size));
    Ok(out)
}

#[must_use]
pub fn model_file(dirs: &BlazarDirs, size: &str) -> Option<PathBuf> {
    let f = models_dir(dirs).join(format!("ggml-{size}.bin"));
    f.is_file().then_some(f)
}

/// One lossless slice of a WAV byte stream for progressive decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavChunk {
    /// Standalone WAV rebuild (original header chunks + this slice's
    /// audio), ready to post at a decoder as-is.
    pub bytes: Vec<u8>,
    /// Where this slice starts in the source audio, milliseconds.
    pub offset_ms: u64,
}

/// Ceiling on rebuilt slices held for one streaming request: a huge
/// input with a small `whisper_stream_chunk_ms` grows the window instead
/// of the slice count, keeping the gateway's per-request memory flat.
const MAX_STREAM_CHUNKS: usize = 512;

/// Rebuild one standalone WAV slice: the original header chunks (up to
/// `data`) copied verbatim, the `RIFF`/`data` size fields repatched to
/// the slice, the slice's audio appended. Shared by both splitters so
/// the container surgery stays byte-identical between them.
fn rebuild_wav_chunk(
    prefix: &[u8],
    data_start: usize,
    audio: &[u8],
    off: usize,
    end: usize,
    byte_rate: u32,
) -> WavChunk {
    let mut bytes = prefix.to_vec();
    let piece = end - off;
    // Patch the two size fields so each rebuild is self-consistent.
    // RIFF size fields are u32; chunk bytes are bounded by the
    // 120 s window cap, so the narrowing is structurally safe.
    #[allow(clippy::cast_possible_truncation)]
    let riff_size = (prefix.len() + piece - 8) as u32;
    bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
    #[allow(clippy::cast_possible_truncation)]
    bytes[data_start - 4..data_start].copy_from_slice(&(piece as u32).to_le_bytes());
    bytes.extend_from_slice(&audio[off..end]);
    WavChunk {
        bytes,
        offset_ms: off as u64 * 1000 / u64::from(byte_rate),
    }
}

/// Split a RIFF/WAVE stream into `chunk_ms`-sized rebuilds for
/// progressive transcription (F6). Lossless for the audio payload:
/// every subchunk before `data` (the `fmt ` block included) is copied
/// verbatim into each rebuild and only the `RIFF`/`data` size fields are
/// repatched, so each slice is a standalone WAV a decoder accepts
/// unchanged. Splits fall on `block_align` multiples - no frame is ever
/// cut. Returns None when the input is not a WAV, lacks a usable
/// `fmt `/`data` pair, or already fits one window (callers stream the
/// original bytes as a single chunk then). Subchunks trailing `data`
/// (rare LIST/INFO tails) are dropped: decoders stop at `data` and the
/// audio bytes are identical.
#[must_use]
pub fn split_wav(data: &[u8], chunk_ms: u64) -> Option<Vec<WavChunk>> {
    // Lenient on purpose: streamed writers leave a stale `data` size, so
    // the bytes actually present are trusted, never the header beyond
    // them. The walk is the shared one in `blazar_core::wav` - the ASR
    // upload guard runs its strict twin.
    let header = blazar_core::wav::parse_lenient(data).ok()?;
    let byte_rate = header.byte_rate;
    let block_align = header.block_align;
    let data_start = header.data.start;
    let data_len = header.data.len();
    if byte_rate == 0 || block_align == 0 || data_len == 0 {
        return None;
    }
    let align = block_align as usize;
    let target = (u64::from(byte_rate) * chunk_ms / 1000)
        .next_multiple_of(align as u64)
        .max(align as u64) as usize;
    let audio = &data[data_start..data_start + data_len];
    if audio.len() <= target {
        return None;
    }
    let mut step = target;
    if audio.len().div_ceil(step) > MAX_STREAM_CHUNKS {
        step = audio
            .len()
            .div_ceil(MAX_STREAM_CHUNKS)
            .next_multiple_of(align);
    }
    let prefix = &data[..data_start];
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < audio.len() {
        let end = (off + step).min(audio.len());
        out.push(rebuild_wav_chunk(
            prefix, data_start, audio, off, end, byte_rate,
        ));
        off = end;
    }
    Some(out)
}

/// RMS gate for the silence-aware splitter: frames below this level are
/// silence candidates. Matches the realtime energy-VAD gate at
/// threshold 0.5 (roughly -30 dBFS) so both cutters agree on what
/// silence is.
const SILENCE_RMS_GATE: f64 = 0.032;
/// Frames of consecutive silence before a cut point is offered
/// (5 x 20 ms = 100 ms): shorter gaps sit inside words, not between
/// them.
const SILENCE_RUN_FRAMES: u32 = 5;

/// Silence-aware twin of [`split_wav`]: same container surgery, but a
/// window may land anywhere in `[chunk_ms/2, chunk_ms]` as long as the
/// boundary falls inside a silence run of at least
/// [`SILENCE_RUN_FRAMES`] frames. Cutting inside silence keeps whole
/// words on one side of a boundary - the fixed splitter can slice a
/// word in half, and the sequential per-window decode then never sees
/// the full word (the accuracy failure mode of time-blind chunking).
/// Continuous audio with no qualifying silence falls back to the
/// fixed `chunk_ms` cuts, and the single-window / unusable-input
/// conditions are the same `None`s as [`split_wav`].
#[must_use]
pub fn split_wav_vad(data: &[u8], chunk_ms: u64) -> Option<Vec<WavChunk>> {
    let header = blazar_core::wav::parse_lenient(data).ok()?;
    let byte_rate = header.byte_rate;
    let block_align = header.block_align;
    let data_start = header.data.start;
    let data_len = header.data.len();
    if byte_rate == 0 || block_align == 0 || data_len == 0 {
        return None;
    }
    let align = block_align as usize;
    let target = (u64::from(byte_rate) * chunk_ms / 1000)
        .next_multiple_of(align as u64)
        .max(align as u64) as usize;
    let audio = &data[data_start..data_start + data_len];
    if audio.len() <= target {
        return None;
    }
    let mut step = target;
    // Windows may shrink to half the target, so the count guard uses
    // the half-window estimate; the growth keeps the same ceiling.
    if audio.len().div_ceil(step / 2) > MAX_STREAM_CHUNKS {
        step = audio
            .len()
            .div_ceil(MAX_STREAM_CHUNKS)
            .next_multiple_of(align);
    }
    // One 20 ms frame of interleaved PCM, aligned up to whole frames.
    let frame = (u64::from(byte_rate) * 20 / 1000)
        .next_multiple_of(align as u64)
        .max(align as u64) as usize;
    // Cut candidates: audio-relative byte offsets where a silence run
    // of the qualifying length just ended.
    let mut cuts: Vec<usize> = Vec::new();
    let mut run = 0u32;
    let mut pos = 0usize;
    while pos + frame <= audio.len() {
        let rms = frame_rms(&audio[pos..pos + frame]);
        pos += frame;
        if rms < SILENCE_RMS_GATE {
            run += 1;
        } else {
            if run >= SILENCE_RUN_FRAMES {
                cuts.push(pos);
            }
            run = 0;
        }
    }
    if run >= SILENCE_RUN_FRAMES {
        // Trailing silence: a cut there would only shave an empty tail
        // off the last window - still a legal boundary.
        cuts.push(audio.len());
    }
    let prefix = &data[..data_start];
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < audio.len() {
        let hard_end = (off + step).min(audio.len());
        if hard_end >= audio.len() {
            out.push(rebuild_wav_chunk(
                prefix,
                data_start,
                audio,
                off,
                audio.len(),
                byte_rate,
            ));
            break;
        }
        // Prefer the LATEST qualifying silence cut inside the allowed
        // window band - the largest legal window whose boundary sits in
        // silence. No candidate: the fixed cut (split_wav behavior).
        let earliest = off + step / 2;
        let end = cuts
            .iter()
            .rev()
            .find(|&&c| c >= earliest && c <= hard_end)
            .copied()
            .unwrap_or(hard_end);
        out.push(rebuild_wav_chunk(
            prefix, data_start, audio, off, end, byte_rate,
        ));
        off = end;
    }
    Some(out)
}

/// RMS of one interleaved PCM16 frame on the [-1, 1] scale (the same
/// scale the realtime VAD uses, so one gate constant serves both).
#[allow(clippy::cast_precision_loss)] // an i16 sum of squares is far below 2^52
fn frame_rms(frame: &[u8]) -> f64 {
    let samples: Vec<i16> = frame
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / samples.len() as f64).sqrt() / 32768.0
}

/// The `-m` argv value for whisper-server. On Windows, upstream aborts
/// (0xC0000409, whisper.cpp #4018) when the model path carries non-ASCII
/// bytes and the MSVC wide-argv handling trips, so the path converts to
/// its ASCII 8.3 short form first. Best-effort by design: volumes with
/// 8dot3 naming disabled (or a conversion failure) keep the original
/// path - the guard never introduces a failure mode of its own.
// Win32 FFI has no safe wrapper, so this one call opts out of the
// crate-wide `unsafe_code = "deny"` lint.
#[cfg_attr(windows, allow(unsafe_code))]
#[must_use]
pub fn argv_model_path(model_path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        use std::os::windows::ffi::OsStringExt as _;
        let wide: Vec<u16> = model_path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `wide` is NUL-terminated and `out` is sized from the
        // probe's own return; both point at plain owned buffers.
        let len = unsafe {
            windows_sys::Win32::Storage::FileSystem::GetShortPathNameW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                0,
            )
        };
        if len > 0 {
            let mut out = vec![0u16; len as usize];
            // SAFETY: `out` was sized from the probe's return value and
            // `wide` is still the NUL-terminated input from above.
            let written = unsafe {
                windows_sys::Win32::Storage::FileSystem::GetShortPathNameW(
                    wide.as_ptr(),
                    out.as_mut_ptr(),
                    len,
                )
            };
            if written > 0 {
                return PathBuf::from(std::ffi::OsString::from_wide(&out[..written as usize]));
            }
        }
        tracing::warn!(
            model = %model_path.display(),
            "no 8.3 short path available; passing the original (non-ASCII paths may abort upstream)"
        );
    }
    #[cfg(not(windows))]
    let _ = model_path;
    PathBuf::from(model_path)
}

/// Map the request's `model` field to a pulled size. `whisper-1` /
/// `whisper-1-latest` / absent -> preference order; `whisper-<size>`,
/// `ggml-<size>` (the HF file naming) or a bare size -> exact match;
/// unknown -> None (caller 400s with the list).
#[must_use]
pub fn resolve_model(requested: Option<&str>, available: &[String]) -> Option<String> {
    if available.is_empty() {
        return None;
    }
    let norm = requested.map(|m| {
        m.trim()
            .trim_start_matches("whisper-")
            .trim_start_matches("ggml-")
            .trim_end_matches("-latest")
            .to_string()
    });
    match norm.as_deref() {
        // Unnamed, or OpenAI's "whisper-1" alias: pick by preference.
        None | Some("" | "1") => {}
        Some(size) if available.iter().any(|a| a == size) => return Some(size.to_string()),
        Some(_) => return None,
    }
    let pref_match = |a: &String, p: &str| {
        a == p || a.starts_with(&format!("{p}.")) || a.starts_with(&format!("{p}-"))
    };
    SIZE_PREFERENCE
        .iter()
        .find_map(|p| available.iter().find(|a| pref_match(a, p)).cloned())
        .or_else(|| available.first().cloned())
}

/// Download a ggml model into `data/whisper/models/`. Fails fast on a
/// non-ggml payload (magic check) instead of installing a corrupt model.
pub async fn pull(
    hf: &HfClient,
    dirs: &BlazarDirs,
    size: &str,
    on_progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf> {
    let valid = size
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '-' || c == '_');
    if size.is_empty() || !valid {
        return Err(anyhow!(
            "invalid model size {size:?}: expected a release size like tiny, base, small, medium, large-v3-turbo"
        ));
    }
    let filename = format!("ggml-{size}.bin");
    let display_name = filename.clone();
    let dir = models_dir(dirs);
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join(&filename);
    let plan = FilePlan {
        filename,
        bytes: 0,
        sha256: None,
    };
    hf.download_file(WHISPER_MODEL_REPO, &plan, &dest, on_progress)
        .await
        .with_context(|| format!("download {WHISPER_MODEL_REPO}/{display_name}"))?;
    if !ggml_magic_ok(&dest) {
        let _ = std::fs::remove_file(&dest);
        return Err(anyhow!(
            "{WHISPER_MODEL_REPO}/{size}: payload is not a ggml whisper model (bad magic) - removed"
        ));
    }
    Ok(dest)
}

/// Whether a file starts with the ggml magic. Reads exactly 4 bytes:
/// `fs::read` buffered the whole multi-GB ggml into RAM just to inspect
/// the magic (2.9 GB spike for large-v3). whisper writes its magic
/// 0x67676d6c little-endian, so on disk the first four bytes read
/// "lmgg", not "ggml".
fn ggml_magic_ok(path: &Path) -> bool {
    let mut head = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head))
        .is_ok()
        && matches!(&head, b"ggml" | b"lmgg")
}

/// Upstream home of the Silero VAD conversion whisper-server loads with
/// `--vad-model`. Silero VAD is MIT-licensed (snakers4/silero-vad) and
/// the ggml conversion is published by the whisper.cpp org, so the
/// gateway may install it the way it installs speech models.
pub const VAD_REPO: &str = "ggml-org/whisper-vad";

/// The conversion every whisper.cpp build with VAD support loads. Newer
/// revisions stay reachable through the `whisper_vad_model` knob.
pub const VAD_MODEL_FILE: &str = "ggml-silero-v5.1.2.bin";

/// Command that installs the managed VAD model - the one teaching the CLI
/// and the gateway both point at when no model is available.
pub const VAD_PULL_COMMAND: &str = "blazar whisper --pull-vad";

/// The managed VAD model once it has been pulled: presence plus the ggml
/// magic, nothing more - the download verified the sha256 the hub lists
/// for the file, and a model placed by hand is trusted the same way.
#[must_use]
pub fn vad_model_file(dirs: &BlazarDirs) -> Option<PathBuf> {
    let path = models_dir(dirs).join(VAD_MODEL_FILE);
    ggml_magic_ok(&path).then_some(path)
}

/// Download the managed Silero VAD model into `data/whisper/models/`.
/// Explicit only - nothing on the boot path may reach the network. The
/// payload is verified against the sha256 the hub publishes for the
/// file (its LFS pointer), not against a constant that would go stale
/// on the next conversion; a file the hub publishes without a hash is
/// refused rather than installed unverified.
pub async fn pull_vad_model(
    hf: &HfClient,
    dirs: &BlazarDirs,
    on_progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf> {
    let dir = models_dir(dirs);
    std::fs::create_dir_all(&dir)?;
    let dest = dir.join(VAD_MODEL_FILE);
    let entries = hf
        .list_tree(VAD_REPO, "", false)
        .await
        .with_context(|| format!("list {VAD_REPO}"))?;
    let entry = entries.iter().find(|e| e.path == VAD_MODEL_FILE).ok_or_else(|| {
        anyhow!("{VAD_REPO} no longer lists {VAD_MODEL_FILE} - point whisper_vad_model at a Silero VAD ggml instead")
    })?;
    let lfs = entry.lfs.as_ref().ok_or_else(|| {
        anyhow!(
            "{VAD_REPO}/{VAD_MODEL_FILE} is published without an LFS sha256 - refusing to install \
             an unverified model; point whisper_vad_model at a Silero VAD ggml instead"
        )
    })?;
    let plan = FilePlan {
        filename: VAD_MODEL_FILE.to_string(),
        bytes: entry.size.or(lfs.size).unwrap_or(0),
        sha256: Some(lfs.oid.clone()),
    };
    hf.download_file(VAD_REPO, &plan, &dest, on_progress)
        .await
        .with_context(|| format!("download {VAD_REPO}/{VAD_MODEL_FILE}"))?;
    if !ggml_magic_ok(&dest) {
        let _ = std::fs::remove_file(&dest);
        return Err(anyhow!(
            "{VAD_REPO}/{VAD_MODEL_FILE}: payload is not a ggml model (bad magic) - removed"
        ));
    }
    Ok(dest)
}

/// One lazy whisper-server child, owned by the gateway `AppState` and
/// killed at serve teardown (H19: acquire has a named release).
///
/// Security posture: upstream whisper-server has NO auth flag (no
/// `--api-key`; verified against ggml-org/whisper.cpp master
/// examples/server/README.md, 2026-09-08) - unlike llama.cpp children,
/// a per-child secret cannot be minted. Mitigation is loopback-only
/// bind + OS-assigned ephemeral port, pinned by unit test below.
/// Revisit if upstream grows an auth option.
pub struct WhisperRuntime {
    /// The single lane slot. Public so integration tests can plant a
    /// fabricated child (the evict-by-size-name e2e pin); production
    /// code drives the lane through ensure/status/shutdown only.
    pub child: tokio::sync::Mutex<Option<WhisperChild>>,
}

/// One lazily-spawned whisper-server child. Fields public for the same
/// test-planting reason as the slot above; teardown is `shutdown()`.
pub struct WhisperChild {
    pub child: tokio::process::Child,
    pub port: u16,
    pub loaded: String,
    /// Whether this child was started with a VAD model. Fixed for the
    /// child's lifetime: a hot model swap reloads the transcript model,
    /// never the VAD context, so the gateway asks here (not the config)
    /// whether a `vad_simple` request can be served.
    pub vad_model: bool,
    /// Last instant the lane served (or swapped) a request - the idle
    /// reaper's clock. Refreshed on every `ensure` hit, never elsewhere.
    pub last_used: tokio::time::Instant,
}

/// What a live whisper-server child serves, as [`WhisperRuntime::ensure`]
/// hands it back: the port to post to, and whether the child holds a
/// VAD model (the gateway refuses `vad_simple` on one that does not -
/// the engine would silently decode without VAD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhisperServe {
    pub port: u16,
    pub vad_model: bool,
}

/// Why the whisper lane could not hand back a serving child. The class
/// is what the gateway maps to an API fault; the text is the engine's
/// own account of it.
#[derive(Debug)]
pub enum WhisperBootFault {
    /// The gateway's own config would be refused before any spawn (a
    /// flag missing from this binary's `--help` surface, a knob pinned
    /// twice): an operator fix - the engine was never started.
    Config(String),
    /// No child could be started (port allocation, spawn failure).
    Spawn(String),
    /// A live child refused a hot model swap and keeps the model it
    /// already holds.
    Load(String),
    /// The child died before it served its first request.
    Exited(String),
    /// The child never came up within the ready timeout.
    Timeout(String),
}

impl WhisperBootFault {
    fn text(&self) -> &str {
        match self {
            Self::Config(text)
            | Self::Spawn(text)
            | Self::Load(text)
            | Self::Exited(text)
            | Self::Timeout(text) => text,
        }
    }
}

impl std::fmt::Display for WhisperBootFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.text())
    }
}

impl std::error::Error for WhisperBootFault {}

impl WhisperRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            child: tokio::sync::Mutex::new(None),
        }
    }

    /// A live server loaded with `size`; spawns on first use and
    /// hot-swaps models via POST /load (no restart) when the request
    /// names a different pulled size. `extra` (config
    /// `whisper_extra_args`) rides the spawn argv after the gateway pins -
    /// unknown flags are gated against this binary's own `--help`
    /// surface so a typo teaches instead of crashing the boot. A VAD
    /// model is handed only to a binary whose `--help` lists the VAD
    /// flags: an older build would exit at boot on the unknown flag and
    /// take the whole lane down, so it starts without one instead and
    /// says so through [`WhisperServe::vad_model`]. The Err class tells
    /// the gateway whether the engine was ever started.
    // Spawning needs the full child context (paths, timeouts, VAD, extra
    // flags) - nothing here is bundleable without hiding a boot decision.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub async fn ensure(
        &self,
        size: &str,
        model_path: &Path,
        bin: &Path,
        lib_dir: &Path,
        ready_timeout: std::time::Duration,
        vad_model: Option<&Path>,
        knobs: &[String],
        extra: &[String],
    ) -> Result<WhisperServe, WhisperBootFault> {
        let mut slot = self.child.lock().await;
        if let Some(live) = slot.as_mut() {
            if tcp_alive(live.port).await {
                live.last_used = tokio::time::Instant::now();
                if live.loaded != size {
                    // Upstream /load: hot model swap without respawn.
                    let url = format!("http://127.0.0.1:{}/load", live.port);
                    let part = reqwest::multipart::Part::text(model_path.display().to_string())
                        .mime_str("text/plain")
                        .map_err(|e| WhisperBootFault::Load(format!("mime: {e:#}")))?;
                    let form = reqwest::multipart::Form::new().part("model", part);
                    // F94: bounded client - this POST runs under the
                    // instance mutex; a hung whisper-server would pin
                    // every later transcription behind it.
                    blazar_core::tls::ensure_tls_provider();
                    let http = reqwest::Client::builder()
                        .timeout(std::time::Duration::from_mins(2))
                        .build()
                        .map_err(|e| WhisperBootFault::Load(format!("client build: {e:#}")))?;
                    let resp = http
                        .post(&url)
                        .multipart(form)
                        .send()
                        .await
                        .map_err(|e| WhisperBootFault::Load(format!("POST {url}: {e:#}")))?;
                    if !resp.status().is_success() {
                        return Err(WhisperBootFault::Load(format!(
                            "whisper /load {size}: HTTP {}",
                            resp.status()
                        )));
                    }
                    tracing::info!(
                        port = live.port,
                        from = %live.loaded,
                        to = size,
                        "whisper-server hot-swapped model"
                    );
                    live.loaded = size.to_string();
                }
                return Ok(WhisperServe {
                    port: live.port,
                    vad_model: live.vad_model,
                });
            }
            // Dead child: reap before respawning.
            let _ = slot.take();
        }
        // Config extra args: unknown flags are checked against this
        // binary's own --help surface (fail-open when the surface cannot
        // be captured) - the engine exits at boot on a bad flag, which
        // would surface as an opaque health timeout instead of a teaching.
        // A flag a first-class config knob already pins may not ALSO ride
        // extra_args - double-flagging makes the winner build-defined.
        // Unpinned knob flags stay legal in extra_args (pre-existing
        // configs ride them; the knobs just add a first-class path).
        let pinned: std::collections::BTreeSet<&str> = knobs
            .iter()
            .filter(|t| t.starts_with('-'))
            .map(|t| t.split('=').next().unwrap_or(t))
            .collect();
        for tok in extra {
            if tok.starts_with('-') {
                let flag = tok.split('=').next().unwrap_or(tok);
                if pinned.contains(flag) {
                    return Err(WhisperBootFault::Config(format!(
                        "whisper_extra_args carries '{flag}', which a first-class whisper \
                         config knob already pins - unset the knob or drop the extra_args entry"
                    )));
                }
            }
        }
        let mut gated: Vec<&str> = Vec::new();
        for tok in extra {
            if tok.starts_with('-') {
                gated.push(tok.split('=').next().unwrap_or(tok));
            }
        }
        for tok in knobs {
            if tok.starts_with('-') {
                gated.push(tok.split('=').next().unwrap_or(tok));
            }
        }
        // The binary's own --help decides what it accepts: config flags
        // are refused when absent, and a VAD model is dropped when the
        // binary lists no VAD flags (see the method doc).
        let surface = if gated.is_empty() && vad_model.is_none() {
            None
        } else {
            help_flag_surface(bin).await
        };
        if let Some(surface) = &surface {
            for flag in gated {
                if !surface.contains(flag) {
                    return Err(WhisperBootFault::Config(format!(
                        "whisper flag '{flag}' is not in this whisper-server's \
                         --help surface - the engine would refuse to boot; fix the spelling \
                         or unset the knob"
                    )));
                }
            }
        }
        let vad_model = vad_model_for_surface(vad_model, surface.as_ref());
        let port = ephemeral_port()
            .map_err(|e| WhisperBootFault::Spawn(format!("ephemeral port: {e:#}")))?;
        let argv = server_args(port, model_path, vad_model, knobs, extra)
            .map_err(|e| WhisperBootFault::Config(format!("whisper_extra_args: {e}")))?;
        let mut std_cmd = std::process::Command::new(bin);
        std_cmd
            .args(argv)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(unix)]
        {
            // Kernel lifetime tie: the whisper-server must not outlive
            // the process that spawned it (crash/SIGKILL/terminal
            // close would otherwise leak a VRAM-holding child).
            crate::probe::parent_death_tie(&mut std_cmd);
        }
        let mut cmd = tokio::process::Command::from(std_cmd);
        cmd.kill_on_drop(true);
        if cfg!(unix) {
            // The binary dlopens sibling libggml*.so; the loader does not
            // search the executable's own directory.
            let libs = lib_dir.display().to_string();
            let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", format!("{libs}:{existing}"));
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| WhisperBootFault::Spawn(format!("spawn {}: {e}", bin.display())))?;
        let deadline = tokio::time::Instant::now() + ready_timeout;
        loop {
            if tcp_alive(port).await {
                break;
            }
            // F95: a server that died mid-boot fails fast instead of
            // burning the whole ready timeout against a dead port.
            if let Ok(Some(status)) = child.try_wait() {
                return Err(WhisperBootFault::Exited(format!(
                    "whisper-server exited before serving on :{port}: {status}"
                )));
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(WhisperBootFault::Timeout(format!(
                    "whisper-server did not come up on :{port} within {} s",
                    ready_timeout.as_secs()
                )));
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        *slot = Some(WhisperChild {
            child,
            port,
            loaded: size.to_string(),
            vad_model: vad_model.is_some(),
            last_used: tokio::time::Instant::now(),
        });
        Ok(WhisperServe {
            port,
            vad_model: vad_model.is_some(),
        })
    }

    /// Teardown: kill + reap. Never panics; a failed kill logs only.
    pub async fn shutdown(&self) {
        let mut slot = self.child.lock().await;
        if let Some(mut live) = slot.take() {
            let _ = live.child.kill().await;
            let _ = live.child.wait().await;
            tracing::info!(port = live.port, model = %live.loaded, "whisper-server stopped");
        }
    }

    /// Idle reaper: kill the child when it has served no request for
    /// `max_idle`. Serialized against `ensure` by the same mutex, so a
    /// request racing the reap simply respawns the child (the lazy-lane
    /// contract; the loser pays one model load). A dead child is
    /// reaped here too - same hygiene `ensure` does on its next hit,
    /// just sooner. No-op when no child exists.
    pub async fn reap_idle(&self, max_idle: std::time::Duration) {
        let mut slot = self.child.lock().await;
        let Some(live) = slot.as_ref() else { return };
        let dead = !tcp_alive(live.port).await;
        let idle = live.last_used.elapsed() >= max_idle;
        if !dead && !idle {
            return;
        }
        let mut live = slot.take().expect("checked Some above");
        let idle_secs = live.last_used.elapsed().as_secs();
        let _ = live.child.kill().await;
        let _ = live.child.wait().await;
        if dead {
            tracing::info!(port = live.port, model = %live.loaded, "whisper-server had died; reaped the slot");
        } else {
            tracing::info!(
                port = live.port,
                model = %live.loaded,
                idle_secs,
                "whisper-server idle-reaped (respawns on next request)"
            );
        }
    }

    /// Currently loaded size + port (for `/api/whisper` status).
    pub async fn status(&self) -> Option<(u16, String)> {
        self.child
            .lock()
            .await
            .as_ref()
            .map(|c| (c.port, c.loaded.clone()))
    }
}

impl Default for WhisperRuntime {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) async fn tcp_alive(port: u16) -> bool {
    tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_ok()
}

fn ephemeral_port() -> Result<u16> {
    let l = std::net::TcpListener::bind(("127.0.0.1", 0)).context("bind ephemeral")?;
    Ok(l.local_addr().context("local addr")?.port())
}

/// Flags the gateway itself pins on every spawn - a config `whisper_extra_args`
/// entry fighting them would break the lane contract (loopback isolation,
/// port bookkeeping, model loading, VAD), so they are refused, not overridden.
const RESERVED_WHISPER_FLAGS: [&str; 5] = ["--host", "--port", "--model", "--vad", "--vad-model"];

/// The spawn flags a VAD model rides on. A binary whose `--help` lists
/// neither cannot load one, whatever the config asks for.
const VAD_FLAGS: [&str; 2] = ["--vad", "--vad-model"];

/// The VAD model a child may start with, given its binary's flag
/// surface: kept when the binary lists both VAD flags, or when the
/// surface could not be read (gating fails open, as it does for config
/// flags); dropped when the binary has no VAD flags.
fn vad_model_for_surface<'a>(
    vad_model: Option<&'a Path>,
    surface: Option<&std::collections::BTreeSet<String>>,
) -> Option<&'a Path> {
    match (vad_model, surface) {
        (Some(model), Some(surface)) if !VAD_FLAGS.iter().all(|flag| surface.contains(*flag)) => {
            tracing::warn!(
                model = %model.display(),
                "whisper-server build lists no VAD flags - starting without the VAD model"
            );
            None
        }
        (model, _) => model,
    }
}

/// First-class whisper decode/VAD knob flags the gateway may pin from
/// config ((`whisper_beam_size` and friends)). Kept as a const so the
/// `extra_args` conflict check and the unit tests share one source.
pub const WHISPER_KNOB_FLAGS: &[&str] = &[
    "--beam-size",
    "--best-of",
    "--entropy-thold",
    "--logprob-thold",
    "--word-thold",
    "--dtw",
    "--diarize",
    "--tinydiarize",
    "--vad-threshold",
    "--vad-min-speech-duration-ms",
    "--vad-min-silence-duration-ms",
];

/// Compose the first-class decode/VAD knobs from config into spawn argv
/// tokens, in a fixed order. Only set knobs emit - an all-default config
/// yields an empty vec (spawn argv byte-identical to before the knobs).
#[must_use]
pub fn knob_args(cfg: &blazar_core::Config) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(n) = cfg.whisper_beam_size {
        out.extend(["--beam-size".into(), n.to_string()]);
    }
    if let Some(n) = cfg.whisper_best_of {
        out.extend(["--best-of".into(), n.to_string()]);
    }
    if let Some(v) = cfg.whisper_entropy_thold {
        out.extend(["--entropy-thold".into(), v.to_string()]);
    }
    if let Some(v) = cfg.whisper_logprob_thold {
        out.extend(["--logprob-thold".into(), v.to_string()]);
    }
    if let Some(v) = cfg.whisper_word_thold {
        out.extend(["--word-thold".into(), v.to_string()]);
    }
    if cfg.whisper_diarize {
        out.push("--diarize".into());
    }
    if cfg.whisper_tinydiarize {
        out.push("--tinydiarize".into());
    }
    if let Some(v) = cfg.whisper_vad_threshold {
        out.extend(["--vad-threshold".into(), v.to_string()]);
    }
    if let Some(ms) = cfg.whisper_vad_min_speech_duration_ms {
        out.extend(["--vad-min-speech-duration-ms".into(), ms.to_string()]);
    }
    if let Some(ms) = cfg.whisper_vad_min_silence_duration_ms {
        out.extend(["--vad-min-silence-duration-ms".into(), ms.to_string()]);
    }
    out
}

/// `--dtw <model-size>` tokens for the loaded model: the DTW head must
/// match the model, and the model file already names its size
/// (`ggml-base.bin` -> `base`). None when the file is custom-named (the
/// size cannot be derived, so the knob is dropped with a warn rather
/// than arming a mismatched head).
#[must_use]
pub fn dtw_tokens(model_path: &Path) -> Option<Vec<String>> {
    let stem = model_path.file_stem().and_then(std::ffi::OsStr::to_str)?;
    let size = stem.strip_prefix("ggml-")?;
    (!size.is_empty()).then(|| vec!["--dtw".into(), size.to_string()])
}

/// The full first-class knob argv for one boot: `knob_args` plus the
/// DTW head when `whisper_dtw` is set. Both tokens ride the same vec,
/// so the `ensure()` machinery gives them the double-pin refusal (an
/// `extra_args` `--dtw` while the knob is set) and the `--help` surface
/// gate (a build without DTW is a teaching error, not a health
/// timeout) without any special case here.
#[must_use]
pub fn lane_knob_args(cfg: &blazar_core::Config, model_path: &Path) -> Vec<String> {
    let mut out = knob_args(cfg);
    if cfg.whisper_dtw {
        if let Some(tokens) = dtw_tokens(model_path) {
            out.extend(tokens);
        } else {
            tracing::warn!(
                bin = %model_path.display(),
                "whisper_dtw is set but the model file name does not follow ggml-<size>.bin - \
                 the DTW head size cannot be derived, the knob is dropped"
            );
        }
    }
    out
}

/// Child argv: loopback bind is a security invariant (upstream has no
/// auth flag - see `WhisperRuntime` doc); pinned by unit test. VAD
/// (PR4083 era) is argv-level: `--vad --vad-model <ggml>` skips
/// silence/noise segments before decode. None = upstream default.
/// `extra` (config `whisper_extra_args`) rides after the VAD block;
/// value tokens (no leading `-`) ride with their preceding flag.
fn server_args(
    port: u16,
    model_path: &Path,
    vad_model: Option<&Path>,
    knobs: &[String],
    extra: &[String],
) -> Result<Vec<String>, String> {
    let model_arg = argv_model_path(model_path);
    let mut args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--model".to_string(),
        model_arg.display().to_string(),
    ];
    if let Some(vad) = vad_model {
        args.push("--vad".into());
        args.push("--vad-model".into());
        args.push(vad.display().to_string());
    }
    args.extend(knobs.iter().cloned());
    for tok in extra {
        if tok.starts_with('-') {
            let flag = tok.split('=').next().unwrap_or(tok);
            if RESERVED_WHISPER_FLAGS.contains(&flag) {
                return Err(format!(
                    "'{flag}' is reserved - the gateway owns the loopback bind, port, model \
                     and VAD argv; remove it from whisper_extra_args"
                ));
            }
        }
        args.push(tok.clone());
    }
    Ok(args)
}

/// Emission-truth flag surface for the whisper lane: the argv the
/// gateway really composes when every decode/VAD knob is set and a VAD
/// model is present (transport pins included). Sorted and deduplicated
/// so the committed registry JSON is stable. Feeds
/// `blazar_runtime::knob_registry::lane_flags`, which is what
/// `scripts/first_class_flags.json` is generated from.
#[must_use]
pub fn knob_surface() -> Vec<String> {
    let cfg = blazar_core::Config {
        whisper_beam_size: Some(5),
        whisper_best_of: Some(3),
        whisper_entropy_thold: Some(2.8),
        whisper_logprob_thold: Some(-1.0),
        whisper_word_thold: Some(0.02),
        whisper_dtw: true,
        whisper_diarize: true,
        whisper_tinydiarize: true,
        whisper_vad_threshold: Some(0.5),
        whisper_vad_min_speech_duration_ms: Some(250),
        whisper_vad_min_silence_duration_ms: Some(100),
        ..blazar_core::Config::default()
    };
    let model = Path::new("/models/whisper/ggml-base.bin");
    let argv = server_args(
        49_199,
        model,
        Some(Path::new("/models/whisper/silero-vad-v5.ggml")),
        &lane_knob_args(&cfg, model),
        &[],
    )
    .expect("all-knob fixture never trips the reserved-flag guard");
    let surface: std::collections::BTreeSet<String> = argv
        .into_iter()
        .filter(|t| t.starts_with('-') && (t.len() < 2 || !t.as_bytes()[1].is_ascii_digit()))
        .collect();
    surface.into_iter().collect()
}

/// Extract the long-flag surface from a `--help` dump. Tokens are shaped
/// `--flag` / `--flag-name` and must be word-delimited on both sides - a
/// `--` inside prose or a value (`path--to--x`, bare `--`) is not a flag.
/// Hand-rolled scanner: one fixed shape, no regex dependency.
fn parse_help_flags(text: &str) -> std::collections::BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut out = std::collections::BTreeSet::new();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'-' && bytes[i + 1] == b'-' {
            let prev_delimited =
                i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let start = i + 2;
            let mut j = start;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
            {
                // An inner `--` starts a new token, never part of this flag.
                if bytes[j] == b'-' && j + 1 < bytes.len() && bytes[j + 1] == b'-' {
                    break;
                }
                j += 1;
            }
            let at_boundary =
                j >= bytes.len() || !(bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_');
            if prev_delimited && j > start && at_boundary {
                let flag = &text[start..j];
                if !flag.ends_with('-') {
                    out.insert(format!("--{flag}"));
                }
            }
            i = j.max(i + 2);
        } else {
            i += 1;
        }
    }
    out
}

/// The live binary's own flag surface, parsed from `--help` (stdout and
/// stderr - builds differ on where usage goes). Used to teach, not crash,
/// on a `whisper_extra_args` flag this build does not know: the engine
/// would exit at boot with a confusing argv error. Fail-open by design -
/// a binary whose help cannot be captured (timeout, thin output, exotic
/// build) skips this gate; structure and reserved-pin validation still
/// apply, and a genuinely wrong flag then surfaces as the child-exit
/// teaching from `ensure`.
async fn help_flag_surface(bin: &Path) -> Option<std::collections::BTreeSet<String>> {
    const HELP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
    const MIN_HELP_FLAGS: usize = 10;
    let out = tokio::time::timeout(
        HELP_TIMEOUT,
        tokio::process::Command::new(bin)
            .arg("--help")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    let mut surface = parse_help_flags(&String::from_utf8_lossy(&out.stdout));
    surface.extend(parse_help_flags(&String::from_utf8_lossy(&out.stderr)));
    if surface.len() < MIN_HELP_FLAGS {
        tracing::warn!(
            bin = %bin.display(),
            flags = surface.len(),
            "whisper-server --help surface too thin to gate whisper_extra_args; skipping the unknown-flag check"
        );
        return None;
    }
    Some(surface)
}

#[cfg(test)]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
#[allow(clippy::cast_possible_truncation)] // WAV fixtures are tiny
mod tests {
    use super::*;
    use crate::engine::gh::GhAsset;

    fn release(tag: &str, prerelease: bool, assets: &[&str]) -> GhRelease {
        GhRelease {
            tag_name: tag.to_string(),
            prerelease,
            assets: assets
                .iter()
                .map(|n| GhAsset {
                    name: (*n).to_string(),
                    digest: None,
                    size: None,
                    browser_download_url: String::new(),
                })
                .collect(),
            published_at: None,
            body: None,
        }
    }

    /// A whisper-server stand-in: answers `--help` with a flag surface
    /// wide enough that config gating runs like it does on a real
    /// binary (a thin surface fails open), then does whatever `body`
    /// says.
    #[cfg(unix)]
    fn stub_server(dir: &Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let bin = dir.join("whisper-server");
        std::fs::write(
            &bin,
            format!(
                concat!(
                    "#!/bin/sh\n",
                    "case \"${{1:-}}\" in --help)\n",
                    "  echo ' --model --port --host --threads --language --translate'\n",
                    "  echo ' --vad --vad-model --vad-threshold --diarize --tinydiarize'\n",
                    "  echo ' --dtw --convert --max-len --split-on-word'\n",
                    "  exit 0;;\n",
                    "esac\n",
                    "{}\n"
                ),
                body
            ),
        )
        .expect("write stub server");
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))
            .expect("make stub server executable");
        bin
    }

    // Unix-gated like its only callers: the boot tests stand in a
    // chmod'd shell-script server.
    #[cfg(unix)]
    fn stub_model(dir: &Path) -> PathBuf {
        let model = dir.join("ggml-base.bin");
        std::fs::write(&model, [0u8; 16]).expect("write stub model");
        model
    }

    /// Every way a boot can fail lands in its own class - the gateway
    /// maps classes to API faults, so a class mix-up is a wrong fault on
    /// the wire. Unix-only: the stand-in is a shell script.
    #[cfg(unix)]
    #[tokio::test]
    async fn unit__ensure__every_boot_failure_lands_in_its_own_class() {
        use std::time::Duration;
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        let model = stub_model(dir);
        let rt = WhisperRuntime::new();
        let no_flags: Vec<String> = Vec::new();

        // Config: a flag this binary's --help does not list is refused
        // before any spawn.
        let err = rt
            .ensure(
                "base",
                &model,
                &stub_server(dir, "exit 0"),
                dir,
                Duration::from_secs(5),
                None,
                &[],
                &["--nope".to_string()],
            )
            .await
            .expect_err("unknown flag must not boot");
        assert!(matches!(err, WhisperBootFault::Config(_)), "{err:?}");
        assert!(
            err.to_string()
                .contains("is not in this whisper-server's --help surface"),
            "text keeps the teaching: {err}"
        );

        // Spawn: no executable at the path.
        let err = rt
            .ensure(
                "base",
                &model,
                &dir.join("absent"),
                dir,
                Duration::from_secs(5),
                None,
                &[],
                &no_flags,
            )
            .await
            .expect_err("missing binary must not boot");
        assert!(matches!(err, WhisperBootFault::Spawn(_)), "{err:?}");

        // Exited: the child dies before it serves.
        let err = rt
            .ensure(
                "base",
                &model,
                &stub_server(dir, "exit 3"),
                dir,
                Duration::from_secs(5),
                None,
                &[],
                &no_flags,
            )
            .await
            .expect_err("a dying child must not boot");
        assert!(matches!(err, WhisperBootFault::Exited(_)), "{err:?}");
        assert!(err.to_string().contains("exited before serving"), "{err}");

        // Timeout: alive but never listening - the ready timeout bounds
        // the wait (the sleeper is killed on drop, so nothing leaks).
        let started = std::time::Instant::now();
        let err = rt
            .ensure(
                "base",
                &model,
                &stub_server(dir, "exec sleep 30"),
                dir,
                Duration::from_millis(200),
                None,
                &[],
                &no_flags,
            )
            .await
            .expect_err("a silent child must not boot");
        assert!(matches!(err, WhisperBootFault::Timeout(_)), "{err:?}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "ready timeout must bound the wait, took {:?}",
            started.elapsed()
        );
    }

    /// The VAD conversion shares the models dir with speech models and
    /// must never be offered as a transcript size.
    #[test]
    fn unit__list_models__vad_models_in_the_models_dir_are_not_speech_models() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().to_path_buf(),
        };
        let models = models_dir(&dirs);
        std::fs::create_dir_all(&models).expect("models dir");
        for name in ["ggml-base.bin", VAD_MODEL_FILE, "ggml-large-v3-turbo.bin"] {
            std::fs::write(models.join(name), b"ggml\0\0\0\0").expect("write model");
        }
        assert_eq!(list_models(&dirs), ["base", "large-v3-turbo"]);
    }

    /// The managed VAD model counts as present only with the ggml magic.
    #[test]
    fn unit__vad_model_file__present_only_with_the_ggml_magic() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().to_path_buf(),
        };
        assert!(vad_model_file(&dirs).is_none(), "nothing pulled yet");
        let models = models_dir(&dirs);
        std::fs::create_dir_all(&models).expect("models dir");
        let path = models.join(VAD_MODEL_FILE);
        std::fs::write(&path, b"not a model").expect("write junk");
        assert!(vad_model_file(&dirs).is_none(), "bad magic is not a model");
        std::fs::write(&path, b"lmgg\0\0\0\0").expect("write magic");
        assert_eq!(vad_model_file(&dirs), Some(path));
    }

    /// A VAD model rides only a binary that lists both VAD flags.
    #[test]
    fn unit__vad_model_for_surface__drops_the_model_on_a_binary_without_the_flags() {
        let model = Path::new("/engines/b5907/ggml-silero-v5.1.2.bin");
        let flags = |names: &[&str]| -> std::collections::BTreeSet<String> {
            names.iter().map(std::string::ToString::to_string).collect()
        };
        // Surface unreadable: gating fails open, the model rides.
        assert_eq!(vad_model_for_surface(Some(model), None), Some(model));
        let with_vad = flags(&["--model", "--vad", "--vad-model"]);
        assert_eq!(
            vad_model_for_surface(Some(model), Some(&with_vad)),
            Some(model)
        );
        let without_vad = flags(&["--model", "--port"]);
        assert_eq!(
            vad_model_for_surface(Some(model), Some(&without_vad)),
            None,
            "a build without VAD flags must not receive the model"
        );
        // Half a pair cannot load a model either.
        let half = flags(&["--vad"]);
        assert_eq!(vad_model_for_surface(Some(model), Some(&half)), None);
        assert_eq!(vad_model_for_surface(None, Some(&with_vad)), None);
    }

    /// The 2026-09-11 upstream shape, pinned: v1.9.4 published as a full
    /// (non-prerelease) release with ZERO assets while the prerelease
    /// b-tags carry the binaries. Asset-blind "latest" pointed installs
    /// at a tag that can never install (R2-25).
    #[test]
    fn unit__newest_with_asset__skips_assetless_latest() {
        let rels = vec![
            release("v1.9.4", false, &[]),
            release("b5130", true, &["whisper-bin-ubuntu-x64.tar.gz"]),
            release("b5127", true, &["whisper-bin-ubuntu-x64.tar.gz"]),
            release("v1.9.3", false, &[]),
            release("b4938", true, &["whisper-bin-ubuntu-x64.tar.gz"]),
        ];
        // Latest channel: newest installable wins, assetless skipped.
        assert_eq!(
            newest_with_asset(&rels, "whisper-bin-ubuntu-x64.tar.gz", false)
                .map(|r| r.tag_name.as_str()),
            Some("b5130")
        );
        // Stable channel: non-prerelease only - v1.9.4 is assetless, so
        // no stable release qualifies.
        assert!(newest_with_asset(&rels, "whisper-bin-ubuntu-x64.tar.gz", true).is_none());
        // A future stable release carrying assets wins over older b-tags.
        let with_stable = vec![
            release("v1.9.5", false, &["whisper-bin-ubuntu-x64.tar.gz"]),
            release("b5130", true, &["whisper-bin-ubuntu-x64.tar.gz"]),
        ];
        assert_eq!(
            newest_with_asset(&with_stable, "whisper-bin-ubuntu-x64.tar.gz", true)
                .map(|r| r.tag_name.as_str()),
            Some("v1.9.5")
        );
        // No release carries the wanted asset (renamed upstream).
        assert!(newest_with_asset(&rels, "whisper-bin-ubuntu-musl-x64.tar.gz", false).is_none());
    }

    #[test]
    fn unit__asset_name__platform_matrix() {
        assert_eq!(
            asset_name("linux", "x86_64"),
            Some("whisper-bin-ubuntu-x64.tar.gz")
        );
        assert_eq!(
            asset_name("linux", "aarch64"),
            Some("whisper-bin-ubuntu-arm64.tar.gz")
        );
        assert_eq!(asset_name("windows", "x86_64"), Some("whisper-bin-x64.zip"));
        assert_eq!(asset_name("windows", "x86"), Some("whisper-bin-Win32.zip"));
        assert_eq!(asset_name("macos", "x86_64"), None);
        assert_eq!(asset_name("linux", "riscv64"), None);
    }

    #[test]
    fn unit__server_args__loopback_bind_is_pinned() {
        let args = server_args(
            49199,
            Path::new("/data/whisper/models/ggml-base.bin"),
            None,
            &[],
            &[],
        )
        .expect("no extra args always builds");
        assert_eq!(
            args,
            vec![
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                "49199".to_string(),
                "--model".to_string(),
                "/data/whisper/models/ggml-base.bin".to_string(),
            ],
            "whisper-server has no auth flag upstream; loopback bind is the isolation boundary - never widen to 0.0.0.0"
        );
    }

    #[test]
    fn unit__server_args__vad_appends_after_model() {
        let args = server_args(
            49199,
            Path::new("/data/whisper/models/ggml-base.bin"),
            Some(Path::new("/engines/b5130/silero-vad-v5.ggml")),
            &[],
            &[],
        )
        .expect("no extra args always builds");
        let tail: Vec<&str> = args[6..].iter().map(String::as_str).collect();
        assert_eq!(
            tail,
            vec!["--vad", "--vad-model", "/engines/b5130/silero-vad-v5.ggml"],
            "VAD rides argv as --vad --vad-model after the base args; absent model = no VAD flags"
        );
    }

    #[test]
    fn unit__server_args__extra_rides_after_vad_and_pins_refused() {
        let extra = vec![
            "--diarize".to_string(),
            "--beam-size".to_string(),
            "5".to_string(),
        ];
        let args = server_args(
            49199,
            Path::new("/data/whisper/models/ggml-base.bin"),
            Some(Path::new("/engines/b5130/silero-vad-v5.ggml")),
            &[],
            &extra,
        )
        .expect("non-pin extra rides");
        assert!(
            args.ends_with(&extra[..]),
            "extra args ride the argv tail in order: {args:?}"
        );
        // Value tokens (no leading '-') pass through untouched.
        let lone_value = server_args(
            49199,
            Path::new("/m/ggml-base.bin"),
            None,
            &[],
            &["4".to_string()],
        )
        .expect("value token rides");
        assert_eq!(lone_value.last().map(String::as_str), Some("4"));
        // Every gateway pin is refused - in both `--flag` and `--flag=v` form.
        for pin in [
            "--port",
            "--host",
            "--model=/x.ggml",
            "--vad",
            "--vad-model",
        ] {
            let err = server_args(
                49199,
                Path::new("/m/ggml-base.bin"),
                None,
                &[],
                &[pin.to_string()],
            )
            .expect_err("pins must be refused, not overridden");
            assert!(err.contains("reserved"), "pin {pin}: {err}");
        }
    }

    #[test]
    fn unit__knob_args__emission_order_and_bool_gating() {
        // All-decoder-knobs config emits in the fixed composer order;
        // booleans emit bare; an all-default config emits nothing
        // (spawn argv stays byte-identical to the pre-knob surface).
        let cfg = blazar_core::Config {
            whisper_beam_size: Some(5),
            whisper_best_of: Some(3),
            whisper_entropy_thold: Some(2.8),
            whisper_logprob_thold: Some(-1.0),
            whisper_word_thold: Some(0.02),
            whisper_diarize: true,
            whisper_tinydiarize: false,
            whisper_vad_threshold: Some(0.6),
            whisper_vad_min_speech_duration_ms: Some(150),
            whisper_vad_min_silence_duration_ms: Some(80),
            ..blazar_core::Config::default()
        };
        let knobs = knob_args(&cfg);
        assert_eq!(
            knobs,
            vec![
                "--beam-size".to_string(),
                "5".to_string(),
                "--best-of".to_string(),
                "3".to_string(),
                "--entropy-thold".to_string(),
                "2.8".to_string(),
                "--logprob-thold".to_string(),
                "-1".to_string(),
                "--word-thold".to_string(),
                "0.02".to_string(),
                "--diarize".to_string(),
                "--vad-threshold".to_string(),
                "0.6".to_string(),
                "--vad-min-speech-duration-ms".to_string(),
                "150".to_string(),
                "--vad-min-silence-duration-ms".to_string(),
                "80".to_string(),
            ],
            "composer emits set knobs in fixed order; false bools emit nothing"
        );
        assert!(
            knob_args(&blazar_core::Config::default()).is_empty(),
            "default config must not move the spawn argv"
        );
    }

    #[test]
    fn unit__server_args__knobs_ride_after_vad_before_extra() {
        let knobs = vec!["--beam-size".to_string(), "5".to_string()];
        let extra = vec!["--detect-language".to_string()];
        let args = server_args(
            49199,
            Path::new("/data/whisper/models/ggml-base.bin"),
            Some(Path::new("/engines/b5130/silero-vad-v5.ggml")),
            &knobs,
            &extra,
        )
        .expect("knobs + extra ride");
        assert_eq!(
            args[6..],
            vec![
                "--vad".to_string(),
                "--vad-model".to_string(),
                "/engines/b5130/silero-vad-v5.ggml".to_string(),
                "--beam-size".to_string(),
                "5".to_string(),
                "--detect-language".to_string(),
            ],
            "argv order: base, VAD, first-class knobs, user extra (last-wins override)"
        );
    }

    #[test]
    fn unit__parse_help_flags__extracts_long_flags_and_ignores_prose() {
        let help = "usage: whisper-server [options]\n\noptions:\n  -h, --help      show help\n  \
                    --host HOST     bind address (default 127.0.0.1)\n  --port N\n  \
                    --beam-size N   beam size\n  --dtw MODEL     token timestamps\n  \
                    --vad-model FNAME\n  --no-fallback\n  --suppress-nst\n  --translate\n  \
                    --split-on-word\nvalues like path--to--x and a bare -- are not flags";
        let flags = parse_help_flags(help);
        for expect in [
            "--help",
            "--host",
            "--port",
            "--beam-size",
            "--dtw",
            "--vad-model",
            "--no-fallback",
            "--suppress-nst",
            "--translate",
            "--split-on-word",
        ] {
            assert!(flags.contains(expect), "missing {expect} in {flags:?}");
        }
        assert!(
            !flags.contains("--to"),
            "a -- inside a word is prose, not a flag: {flags:?}"
        );
        assert!(!flags.contains("--"), "bare -- is not a flag");
        // End-of-text without a trailing newline is still a boundary.
        assert_eq!(parse_help_flags("--help"), ["--help".to_string()].into());
        assert!(parse_help_flags("").is_empty());
        assert!(parse_help_flags("no flags here").is_empty());
    }

    /// Canonical 44-byte PCM WAV: mono, `byte_rate` bytes per second,
    /// `block_align` bytes per frame - the minimum a decoder needs.
    fn wav(bytes_of_audio: usize, byte_rate: u32, block_align: u16) -> Vec<u8> {
        let mut w = b"RIFF----WAVE".to_vec();
        let mut f = Vec::new();
        f.extend_from_slice(&1u16.to_le_bytes()); // PCM
        f.extend_from_slice(&(block_align / 2).to_le_bytes()); // channels (2 bytes/sample)
        f.extend_from_slice(&16_000u32.to_le_bytes()); // sample rate
        f.extend_from_slice(&byte_rate.to_le_bytes());
        f.extend_from_slice(&block_align.to_le_bytes());
        f.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        w.extend_from_slice(b"fmt ");
        w.extend_from_slice(&(f.len() as u32).to_le_bytes());
        w.extend_from_slice(&f);
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(bytes_of_audio as u32).to_le_bytes());
        w.extend(std::iter::repeat_n(0xABu8, bytes_of_audio));
        let riff = (w.len() as u32 - 8).to_le_bytes();
        w[4..8].copy_from_slice(&riff);
        w
    }

    #[test]
    fn unit__split_wav__even_split_rebuilds_valid_headers_and_offsets() {
        // 3 seconds at 32_000 B/s split into 1 s windows: 3 chunks,
        // each a self-consistent WAV, offsets 0/1000/2000 ms.
        let src = wav(96_000, 32_000, 2);
        let chunks = split_wav(&src, 1_000).expect("splits");
        assert_eq!(chunks.len(), 3);
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.offset_ms, (i as u64) * 1000, "chunk {i} offset");
            assert_eq!(&c.bytes[0..4], b"RIFF");
            assert_eq!(&c.bytes[8..12], b"WAVE");
            let riff = u32::from_le_bytes(c.bytes[4..8].try_into().unwrap());
            assert_eq!(riff as usize, c.bytes.len() - 8, "chunk {i} RIFF size");
            let dsize = u32::from_le_bytes(c.bytes[40..44].try_into().unwrap());
            assert_eq!(dsize as usize, c.bytes.len() - 44, "chunk {i} data size");
            assert_eq!(&c.bytes[c.bytes.len() - 2..], &[0xAB, 0xAB]);
        }
        // Audio payload survives byte-for-byte across the concatenation.
        let joined: Vec<u8> = chunks
            .iter()
            .flat_map(|c| c.bytes[44..].iter().copied())
            .collect();
        assert_eq!(joined, src[44..]);
    }

    #[test]
    fn unit__split_wav__frames_never_cut() {
        // 4-byte frames, window math that does not divide evenly: every
        // interior boundary must sit on a frame multiple.
        let src = wav(100_004, 40_000, 4);
        let chunks = split_wav(&src, 999).expect("splits");
        assert!(chunks.len() >= 2);
        for w in chunks.windows(2) {
            let consumed = (u128::from(w[1].offset_ms) * 40_000 / 1000) as usize;
            assert_eq!(
                consumed % 4,
                0,
                "interior boundary must be frame-aligned: {}",
                w[1].offset_ms
            );
        }
    }

    #[test]
    fn unit__split_wav__non_wav_short_or_single_window_none() {
        assert!(split_wav(b"ID3\x04\x00taggery", 1_000).is_none());
        assert!(split_wav(b"RIFF small", 1_000).is_none());
        // Fits one window: streaming keeps the original bytes instead.
        let src = wav(4_000, 32_000, 2);
        assert!(split_wav(&src, 1_000).is_none());
        // Zero-byte data chunk is not a stream.
        assert!(split_wav(&wav(0, 32_000, 2), 1_000).is_none());
    }

    #[test]
    fn unit__dtw_tokens__derives_the_model_size_from_the_file_name() {
        assert_eq!(
            dtw_tokens(Path::new("/models/whisper/ggml-base.bin")),
            Some(vec!["--dtw".to_string(), "base".to_string()])
        );
        assert_eq!(
            dtw_tokens(Path::new("ggml-large-v3.bin")),
            Some(vec!["--dtw".to_string(), "large-v3".to_string()])
        );
        // Custom-named models carry no derivable size: arming a guessed
        // head would mismatch the model, so the knob drops instead.
        assert_eq!(dtw_tokens(Path::new("/models/whisper/my-voice.bin")), None);
        assert_eq!(dtw_tokens(Path::new("ggml-.bin")), None);
    }

    #[test]
    fn unit__lane_knob_args__dtw_rides_only_when_the_knob_is_armed() {
        let model = Path::new("/models/whisper/ggml-base.bin");
        let mut cfg = blazar_core::Config::default();
        let plain = lane_knob_args(&cfg, model);
        assert!(!plain.contains(&"--dtw".to_string()));
        cfg.whisper_dtw = true;
        let armed = lane_knob_args(&cfg, model);
        let dtw = armed.windows(2).find(|w| w[0] == "--dtw");
        assert_eq!(dtw, Some(&["--dtw".to_string(), "base".to_string()][..]));
        // Custom-named model: knob set, size underivable, knob dropped.
        let dropped = lane_knob_args(&cfg, Path::new("/models/whisper/custom.bin"));
        assert!(!dropped.contains(&"--dtw".to_string()));
    }

    /// The silence-aware fixture: 5 s mono with two interior silences
    /// whose ends do NOT sit on the fixed 1 s grid. Every endpoint is
    /// aligned to the splitter's 20 ms VAD frame (640 bytes at 32 kB/s).
    fn vad_wav() -> Vec<u8> {
        let mut src = wav(160_000, 32_000, 2);
        // Loud 0..40_960, silence 40_960..60_160, loud 60_160..100_480,
        // silence 100_480..120_320, loud 120_320..160_000 (audio-relative
        // byte offsets; the 44-byte header precedes them).
        src[44 + 40_960..44 + 60_160].fill(0);
        src[44 + 100_480..44 + 120_320].fill(0);
        src
    }

    #[test]
    fn unit__split_wav_vad__boundaries_land_on_silence_ends() {
        let src = vad_wav();
        let vad = split_wav_vad(&src, 1_000).expect("splits");
        let fixed = split_wav(&src, 1_000).expect("splits");
        let offsets: Vec<u64> = vad.iter().map(|c| c.offset_ms).collect();
        // The two silence runs (audio bytes 40_960..60_160 and
        // 100_480..120_320 at 32 B/ms) are frame-aligned, so the cut
        // lands at the end of the first loud frame after each run:
        // 60_800 / 120_960 B -> 1900 / 3780 ms. Only the silence-aware
        // splitter hits those; the fixed grid cannot.
        assert!(offsets.contains(&1_900), "offsets {offsets:?}");
        assert!(offsets.contains(&3_780), "offsets {offsets:?}");
        let fixed_offsets: Vec<u64> = fixed.iter().map(|c| c.offset_ms).collect();
        assert!(!fixed_offsets.contains(&1_900));
        assert!(!fixed_offsets.contains(&3_780));
        // Window bounds hold: every window except the final tail fits
        // [chunk_ms/2, chunk_ms] = [500, 1000] ms.
        let mut lens: Vec<u64> = Vec::new();
        for pair in vad.windows(2) {
            lens.push(pair[1].offset_ms - pair[0].offset_ms);
        }
        for l in &lens {
            assert!(*l >= 500 && *l <= 1_000, "interior window {l} ms");
        }
        // Boundaries stay frame-aligned (2-byte frames).
        for pair in vad.windows(2) {
            let consumed = u128::from(pair[1].offset_ms) * 32_000 / 1000;
            assert_eq!(consumed % 2, 0);
        }
        // Lossless payload across the concatenation.
        let joined: Vec<u8> = vad
            .iter()
            .flat_map(|c| c.bytes[44..].iter().copied())
            .collect();
        assert_eq!(joined, src[44..]);
    }

    #[test]
    fn unit__split_wav_vad__continuous_audio_falls_back_to_the_fixed_grid() {
        // No silence anywhere: the two splitters must agree exactly.
        let src = wav(96_000, 32_000, 2);
        let vad = split_wav_vad(&src, 1_000).expect("splits");
        let fixed = split_wav(&src, 1_000).expect("splits");
        assert_eq!(
            vad.iter().map(|c| c.offset_ms).collect::<Vec<_>>(),
            fixed.iter().map(|c| c.offset_ms).collect::<Vec<_>>()
        );
    }

    #[test]
    fn unit__split_wav_vad__non_wav_short_or_single_window_none() {
        assert!(split_wav_vad(b"ID3\x04\x00taggery", 1_000).is_none());
        assert!(split_wav_vad(b"RIFF small", 1_000).is_none());
        // Fits one window: streaming keeps the original bytes instead.
        let src = wav(4_000, 32_000, 2);
        assert!(split_wav_vad(&src, 1_000).is_none());
        assert!(split_wav_vad(&wav(0, 32_000, 2), 1_000).is_none());
    }

    #[test]
    fn unit__split_wav__chunk_count_capped_by_growing_the_window() {
        // ~5 MB at 32 B/ms would need thousands of 1 s windows; the cap
        // grows the step so the count stays bounded.
        let src = wav(5_000_000, 32_000, 2);
        let chunks = split_wav(&src, 1_000).expect("splits");
        assert!(
            chunks.len() <= super::MAX_STREAM_CHUNKS,
            "cap honored: {}",
            chunks.len()
        );
        // Payload still lossless at the grown window.
        let joined: Vec<u8> = chunks
            .iter()
            .flat_map(|c| c.bytes[44..].iter().copied())
            .collect();
        assert_eq!(joined, src[44..]);
    }

    #[test]
    fn unit__split_wav__extra_subchunks_before_data_ride_every_rebuild() {
        // A LIST chunk (odd-sized, so the word-alignment walk is
        // exercised) BETWEEN fmt and the data header must reach every
        // slice - byte 36 is right after the 24-byte fmt chunk.
        let mut src = wav(96_000, 32_000, 2);
        let list_payload = b"INFOx".to_vec(); // odd length
        let mut list = b"LIST".to_vec();
        list.extend_from_slice(&(list_payload.len() as u32).to_le_bytes());
        list.extend_from_slice(&list_payload);
        list.push(0); // pad byte
        let mut out = src[..36].to_vec();
        out.extend_from_slice(&list);
        out.extend_from_slice(&src[36..]);
        let riff = (out.len() as u32 - 8).to_le_bytes();
        out[4..8].copy_from_slice(&riff);
        src = out;

        let chunks = split_wav(&src, 1_000).expect("splits");
        assert_eq!(chunks.len(), 3);
        for (i, c) in chunks.iter().enumerate() {
            assert!(
                c.bytes.windows(4).any(|w| w == b"LIST"),
                "chunk {i} carries the LIST subchunk"
            );
        }
        // The data-size patch lands on the moved field, not a stale 40.
        let dsize_at = 44 + list.len() - 4;
        let dsize = u32::from_le_bytes(chunks[0].bytes[dsize_at..dsize_at + 4].try_into().unwrap());
        assert_eq!(dsize as usize, chunks[0].bytes.len() - dsize_at - 4);
    }

    #[test]
    fn unit__argv_model_path__identity_off_windows() {
        // On non-Windows the guard must be a pure identity - the
        // W1 conversion only exists on the MSVC argv surface.
        let p = Path::new("/data/models/ggml-base.bin");
        assert_eq!(argv_model_path(p), PathBuf::from(p));
    }

    #[test]
    fn unit__resolve_model__exact_preference_unknown() {
        let avail: Vec<String> = ["base.en", "small", "tiny", "large-v3-turbo"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        // exact match wins
        assert_eq!(resolve_model(Some("small"), &avail), Some("small".into()));
        // normalized: whisper- prefix and -latest suffix stripped
        assert_eq!(
            resolve_model(Some("whisper-small-latest"), &avail),
            Some("small".into())
        );
        // normalized: ggml- prefix (HF file naming) resolves to the bare size
        assert_eq!(resolve_model(Some("ggml-base"), &avail), None);
        let with_base: Vec<String> = ["base", "small"].iter().map(|s| (*s).to_string()).collect();
        assert_eq!(
            resolve_model(Some("ggml-base"), &with_base),
            Some("base".into())
        );
        // unnamed: preference order picks base* first (variant suffix ok)
        assert_eq!(resolve_model(None, &avail), Some("base.en".into()));
        // OpenAI alias whisper-1 = unnamed
        assert_eq!(
            resolve_model(Some("whisper-1"), &avail),
            Some("base.en".into())
        );
        // preference beats availability order (small preferred over tiny)
        let both: Vec<String> = ["tiny", "small"].iter().map(|s| (*s).to_string()).collect();
        assert_eq!(resolve_model(None, &both), Some("small".into()));
        // nothing in preference: first available
        let odd: Vec<String> = ["custom", "other"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert_eq!(resolve_model(None, &odd), Some("custom".into()));
        // unknown name: None (caller 400s)
        assert_eq!(resolve_model(Some("mega"), &avail), None);
        // empty catalog: None
        assert_eq!(resolve_model(None, &[]), None);
    }

    #[test]
    fn unit__list_models_and_model_file__ggml_bins_only() {
        let tmp = tempfile::tempdir().expect("tmp");
        let models = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let dir = models_dir(&models);
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("ggml-base.bin"), b"ggml").expect("w1");
        std::fs::write(dir.join("ggml-tiny.en.bin"), b"ggml").expect("w2");
        std::fs::write(dir.join("notes.txt"), b"x").expect("w3");
        let listed = list_models(&models);
        assert_eq!(listed, vec!["base".to_string(), "tiny.en".to_string()]);
        assert_eq!(model_file(&models, "base"), Some(dir.join("ggml-base.bin")));
        assert_eq!(model_file(&models, "medium"), None);
    }

    #[test]
    fn unit__ggml_size_from_path__ggml_bins_only() {
        // Full tree paths reduce to the size stem (basename, ggml-/.bin).
        assert_eq!(
            ggml_size_from_path("ggml-large-v3-turbo-q5_0.bin").as_deref(),
            Some("large-v3-turbo-q5_0")
        );
        assert_eq!(
            ggml_size_from_path("ggml-base.bin").as_deref(),
            Some("base")
        );
        // CoreML sidecars and foreign files are not pullable models.
        assert!(ggml_size_from_path("ggml-small-encoder.mlmodelc.zip").is_none());
        assert!(ggml_size_from_path("README.md").is_none());
        assert!(ggml_size_from_path("ggml-naked").is_none());
    }

    #[tokio::test]
    async fn lifecycle__whisper_runtime__shutdown_kills_child() {
        if !cfg!(unix) {
            return;
        }
        let rt = WhisperRuntime::new();
        let child = tokio::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = child.id().expect("pid");
        *rt.child.lock().await = Some(WhisperChild {
            child,
            port: 1,
            loaded: "base".into(),
            vad_model: false,
            last_used: tokio::time::Instant::now(),
        });
        rt.shutdown().await;
        assert!(rt.status().await.is_none());
        // Reaped = wait resolved; process truly gone.
        let alive = std::path::Path::new(&format!("/proc/{pid}")).exists();
        assert!(!alive, "whisper child {pid} leaked past shutdown");
    }

    /// The idle reaper kills a child whose last serve is older than the
    /// budget, keeps a fresh one, and cleans a dead child's slot. Uses
    /// the same injected-fake-child pattern as the shutdown lifecycle
    /// test above (`sleep` stands in for whisper-server; port 1 never
    /// answers, which the reaper must treat as dead).
    #[tokio::test]
    async fn lifecycle__whisper_runtime__reap_idle_budget_and_dead_child() {
        if !cfg!(unix) {
            return;
        }
        let rt = WhisperRuntime::new();
        // Fresh child on an unreachable port: "dead" wins even though
        // last_used is now - a corpse must not squat the lane until the
        // idle budget also expires.
        let child = tokio::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = child.id().expect("pid");
        *rt.child.lock().await = Some(WhisperChild {
            child,
            port: 1,
            loaded: "base".into(),
            vad_model: false,
            last_used: tokio::time::Instant::now(),
        });
        rt.reap_idle(std::time::Duration::from_hours(1)).await;
        assert!(rt.status().await.is_none(), "dead child reaped");
        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "dead child {pid} leaked past reap"
        );

        // Idle budget path: reachable port + stale last_used -> reaped.
        // A port that answers TCP: bind our own listener.
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let child = tokio::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn sleep 2");
        let pid2 = child.id().expect("pid2");
        *rt.child.lock().await = Some(WhisperChild {
            child,
            port,
            loaded: "base".into(),
            vad_model: false,
            last_used: tokio::time::Instant::now() - std::time::Duration::from_mins(10),
        });
        rt.reap_idle(std::time::Duration::from_mins(5)).await;
        assert!(rt.status().await.is_none(), "idle child reaped");
        assert!(
            !std::path::Path::new(&format!("/proc/{pid2}")).exists(),
            "idle child {pid2} leaked past reap"
        );

        // Fresh child on a reachable port survives the same budget.
        let child = tokio::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn sleep 3");
        let pid3 = child.id().expect("pid3");
        *rt.child.lock().await = Some(WhisperChild {
            child,
            port,
            loaded: "base".into(),
            vad_model: false,
            last_used: tokio::time::Instant::now(),
        });
        rt.reap_idle(std::time::Duration::from_mins(5)).await;
        assert!(rt.status().await.is_some(), "fresh child untouched");
        rt.shutdown().await;
        assert!(
            !std::path::Path::new(&format!("/proc/{pid3}")).exists(),
            "child {pid3} leaked past shutdown"
        );
    }

    /// Stage a fake installed tag dir containing a whisper-server file.
    fn stage_server(dirs: &BlazarDirs, tag: &str) -> std::path::PathBuf {
        let dir = bin_root(dirs).join(tag);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let bin = if cfg!(windows) {
            "whisper-server.exe"
        } else {
            "whisper-server"
        };
        std::fs::write(dir.join(bin), b"stub").expect("bin");
        dir
    }

    #[test]
    fn unit__tag_key__shapes() {
        assert_eq!(tag_key("v1.8.3"), Some((1, 8, 3)));
        assert_eq!(tag_key("v1.8"), Some((1, 8, 0)));
        assert_eq!(tag_key("v1.10.0"), Some((1, 10, 0)));
        // Date-era single-component and 4+ component tags do not parse.
        assert_eq!(tag_key("v20250101"), None);
        assert_eq!(tag_key("v1.2.3.4"), None);
        assert_eq!(tag_key("b4242"), None);
    }

    #[test]
    fn unit__server_bin__pinned_tag_beats_newest() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        stage_server(&dirs, "v2.0.0");
        let old = stage_server(&dirs, "v1.0.0");
        std::fs::create_dir_all(bin_root(&dirs)).expect("root");
        std::fs::write(pin_path(&dirs), "v1.0.0\n").expect("pin");
        let (bin, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, old);
        assert!(bin.starts_with(old));
    }

    #[test]
    fn unit__server_bin__dangling_or_hostile_pin_ignored() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let newest = stage_server(&dirs, "v2.0.0");
        stage_server(&dirs, "v1.0.0");
        std::fs::create_dir_all(bin_root(&dirs)).expect("root");
        // Dangling: pin names a tag that has no dir.
        std::fs::write(pin_path(&dirs), "v9.9.9\n").expect("pin");
        let (_, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, newest);
        // Hostile: path-escaping content must never be joined.
        std::fs::write(pin_path(&dirs), "../../etc\n").expect("pin");
        let (_, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, newest);
        // Empty pin = no pin.
        std::fs::write(pin_path(&dirs), "  \n").expect("pin");
        let (_, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, newest);
    }

    #[test]
    fn unit__server_bin__relative_row_anchors_to_data_dir() {
        // Storage-invariant rows carry `engines/<tag>/...` server paths -
        // the lane resolver must anchor them against the live data dir
        // instead of missing the file and falling through to a directory
        // search (or worse, the legacy tree).
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let lane_dir = dirs.engines_dir().join("b5130/whisper-bin-ubuntu-x64");
        std::fs::create_dir_all(&lane_dir).expect("lane");
        std::fs::write(lane_dir.join("whisper-server"), b"stub").expect("bin");
        let manifest = serde_json::json!({
            "tag": "b5130",
            "build_number": 5130,
            "version_raw": "v",
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": "engines/b5130/whisper-bin-ubuntu-x64/whisper-server",
        })
        .to_string();
        let store = blazar_core::Store::open(&dirs).expect("store");
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b5130".to_string(),
                asset: "whisper-bin-ubuntu-x64.tar.gz".to_string(),
                sha256: "unverified".to_string(),
                installed_at: 1,
                active: true,
                manifest,
                kind: blazar_core::engine_kind::EngineKind::Whisper,
            })
            .expect("row");
        let row = store
            .list_engines()
            .expect("rows")
            .into_iter()
            .find(|r| r.tag == "b5130")
            .expect("row");
        let bin = engines_lane_server_bin(&dirs, &row).expect("anchored bin");
        assert_eq!(bin, lane_dir.join("whisper-server"));
    }

    #[test]
    fn unit__server_bin__pin_wins_on_both_lanes_and_dangling_pin_falls_through() {
        // Pins are lane-agnostic (ONE --pin flag, two install channels):
        // a pin naming an engines row's tag serves that row even when a
        // newer row exists; a pin naming a legacy dir serves the legacy
        // tree even when engines rows exist; a pin naming nothing falls
        // through to the engines lane's newest. The superseded contract
        // - the engines lane silently beating a live pin - is the
        // 2026-09-26 incident this test pins closed.
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let (newer, older, legacy) = stage_two_lane_store(&dirs);
        // (1) Pin names the OLDER engines row: it beats the newer row.
        std::fs::write(pin_path(&dirs), "b5130\n").expect("pin");
        let (bin, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, older);
        assert!(bin.starts_with(&older));
        // (2) Pin names the legacy dir: it beats BOTH engines rows.
        std::fs::write(pin_path(&dirs), "v1.0.0\n").expect("pin");
        let (bin, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, legacy);
        assert!(is_legacy_bin(&dirs, &bin));
        // (3) Dangling pin: the engines lane's newest row wins.
        std::fs::write(pin_path(&dirs), "b4999\n").expect("pin");
        let (_bin, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, newer);
    }

    #[test]
    fn unit__installed_tag__mirrors_server_bin_pick() {
        // Verdicts must compare upstream against whatever server_bin is
        // actually about to serve - pin first, then engines lane, then
        // legacy newest. Also pins the tie-break: with no pin and no
        // active row, the NEWEST whisper row wins (a max_by_key on the
        // active flag alone used to return the oldest).
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let (_newer, _older, _legacy) = stage_two_lane_store(&dirs);
        std::fs::write(pin_path(&dirs), "b5130\n").expect("pin");
        assert_eq!(installed_tag(&dirs).as_deref(), Some("b5130"));
        std::fs::write(pin_path(&dirs), "v1.0.0\n").expect("pin");
        assert_eq!(installed_tag(&dirs).as_deref(), Some("v1.0.0"));
        std::fs::write(pin_path(&dirs), "b4999\n").expect("pin");
        assert_eq!(installed_tag(&dirs).as_deref(), Some("b5131"));
        let _ = std::fs::remove_file(pin_path(&dirs));
        assert_eq!(installed_tag(&dirs).as_deref(), Some("b5131"));
    }

    #[test]
    fn unit__set_pin__accepts_engines_lane_tag_and_serves_it() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let (_newer, older, _legacy) = stage_two_lane_store(&dirs);
        // No legacy dir carries b5130: only the engines row does. The
        // pin must be accepted AND change the serving pick.
        set_pin(&dirs, Some("b5130")).expect("pin engines-lane tag");
        assert_eq!(pinned_tag(&dirs), Some("b5130".to_string()));
        let (_bin, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, older);
        set_pin(&dirs, None).expect("unpin");
        assert_eq!(pinned_tag(&dirs), None);
    }

    /// Two whisper lanes fully staged: legacy `v1.0.0` dir plus engines
    /// rows `b5131` (newer) and `b5130` (older), none active. Returns
    /// (newer lane dir, older lane dir, legacy tag dir).
    fn stage_two_lane_store(
        dirs: &BlazarDirs,
    ) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        let legacy = stage_server(dirs, "v1.0.0");
        std::fs::create_dir_all(bin_root(dirs)).expect("root");
        let newer = dirs.engines_dir().join("b5131/whisper-bin-ubuntu-x64");
        let older = dirs.engines_dir().join("b5130/whisper-bin-ubuntu-x64");
        std::fs::create_dir_all(&newer).expect("lane newer");
        std::fs::create_dir_all(&older).expect("lane older");
        std::fs::write(newer.join("whisper-server"), b"stub").expect("bin");
        std::fs::write(older.join("whisper-server"), b"stub").expect("bin");
        let store = blazar_core::Store::open(dirs).expect("store");
        for (tag, installed_at) in [("b5131", 2), ("b5130", 1)] {
            store
                .upsert_engine(&blazar_core::store::EngineRow {
                    tag: tag.to_string(),
                    asset: "whisper-bin-ubuntu-x64.tar.gz".to_string(),
                    sha256: "unverified".to_string(),
                    installed_at,
                    active: false,
                    manifest: "not-json".to_string(),
                    kind: blazar_core::engine_kind::EngineKind::Whisper,
                })
                .expect("row");
        }
        (newer, older, legacy)
    }

    #[test]
    fn unit__server_bin__degenerate_engines_row_falls_back_to_legacy() {
        // A row whose binary vanished must never brick the audio lane:
        // resolution falls through to the legacy tree.
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let newest = stage_server(&dirs, "v2.0.0");
        std::fs::create_dir_all(bin_root(&dirs)).expect("root");
        let store = blazar_core::Store::open(&dirs).expect("store");
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b0001".to_string(),
                asset: "whisper-bin-ubuntu-x64.tar.gz".to_string(),
                sha256: "unverified".to_string(),
                installed_at: 1,
                active: true,
                manifest: "not-json".to_string(),
                kind: blazar_core::engine_kind::EngineKind::Whisper,
            })
            .expect("row");
        // No engines-tree dir staged: the row resolves to nothing.
        let (bin, dir) = server_bin(&dirs).expect("server");
        assert_eq!(dir, newest);
        assert!(is_legacy_bin(&dirs, &bin));
    }

    #[test]
    fn unit__set_pin__round_trip_selects_and_unpins() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        stage_server(&dirs, "v1.8.0");
        stage_server(&dirs, "v1.9.0");
        set_pin(&dirs, Some("v1.8.0")).expect("pin");
        assert_eq!(pinned_tag(&dirs), Some("v1.8.0".to_string()));
        let (bin, dir) = server_bin(&dirs).expect("server");
        assert!(bin.starts_with(&dir));
        assert!(dir.ends_with("v1.8.0"));
        set_pin(&dirs, None).expect("unpin");
        assert_eq!(pinned_tag(&dirs), None);
        let (_, dir) = server_bin(&dirs).expect("server");
        assert!(dir.ends_with("v1.9.0"));
    }

    #[test]
    fn unit__set_pin__unknown_or_hostile_tag_rejected() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        stage_server(&dirs, "v1.9.0");
        let err = set_pin(&dirs, Some("v1.8.0")).expect_err("not installed");
        assert!(err.to_string().contains("not installed"));
        assert!(err.to_string().contains("v1.9.0"));
        let err = set_pin(&dirs, Some("../escape")).expect_err("hostile");
        assert!(err.to_string().contains("invalid tag"));
        assert_eq!(pinned_tag(&dirs), None);
    }

    #[test]
    fn unit__set_pin__unpin_prunes_formerly_protected_old_tag() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        for t in ["v1.1.0", "v1.2.0", "v1.3.0", "v1.4.0"] {
            stage_server(&dirs, t);
        }
        set_pin(&dirs, Some("v1.1.0")).expect("pin oldest");
        assert!(installed_tags(&dirs).contains(&"v1.1.0".to_string()));
        set_pin(&dirs, None).expect("unpin -> prune");
        assert!(!installed_tags(&dirs).contains(&"v1.1.0".to_string()));
        assert_eq!(installed_tags(&dirs).len(), crate::engine::KEEP_TAGS);
    }

    #[test]
    fn unit__prune__keeps_newest_keep_tags_and_pinned() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        for t in ["v1.1.0", "v1.2.0", "v1.3.0", "v1.4.0", "v1.5.0"] {
            stage_server(&dirs, t);
        }
        std::fs::create_dir_all(bin_root(&dirs)).expect("root");
        std::fs::write(pin_path(&dirs), "v1.1.0\n").expect("pin");
        prune(&dirs).expect("prune");
        // Newest KEEP_TAGS (newest-first list) plus the pinned old tag.
        let expected: Vec<String> = ["v1.5.0", "v1.4.0", "v1.3.0", "v1.2.0"]
            .into_iter()
            .take(crate::engine::KEEP_TAGS)
            .chain(["v1.1.0"])
            .map(String::from)
            .collect();
        assert_eq!(installed_tags(&dirs), expected);
    }

    #[test]
    fn unit__prune__semver_order_not_alphabetical() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        // Alphabetical order would call v1.9.0 "newest" and prune v1.10.0.
        for t in ["v1.7.0", "v1.8.0", "v1.9.0", "v1.10.0"] {
            stage_server(&dirs, t);
        }
        prune(&dirs).expect("prune");
        let expected: Vec<String> = ["v1.10.0", "v1.9.0", "v1.8.0", "v1.7.0"]
            .into_iter()
            .take(crate::engine::KEEP_TAGS)
            .map(String::from)
            .collect();
        assert_eq!(installed_tags(&dirs), expected);
    }

    #[test]
    fn unit__prune__config_keep_tags_one_keeps_single_dir() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        for t in ["v1.1.0", "v1.2.0", "v1.3.0"] {
            stage_server(&dirs, t);
        }
        std::fs::create_dir_all(&dirs.config_dir).expect("cfg");
        std::fs::write(dirs.config_file(), "keep_tags = 1\n").expect("knob");
        prune(&dirs).expect("prune");
        // One slot: newest only, no rollback anchor.
        assert_eq!(installed_tags(&dirs), vec!["v1.3.0".to_string()]);
    }

    #[test]
    fn unit__prune__broken_config_fails_loudly() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        for t in ["v1.1.0", "v1.2.0", "v1.3.0"] {
            stage_server(&dirs, t);
        }
        std::fs::create_dir_all(&dirs.config_dir).expect("cfg");
        std::fs::write(dirs.config_file(), "keep_tags = \"one\"\n").expect("bad cfg");
        let err = prune(&dirs).expect_err("must refuse to prune on broken config");
        assert!(err.to_string().contains("keep_tags"));
    }

    #[test]
    fn unit__installed_tag__engines_row_tag_never_leaks_lib_dir_name() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        // Engines-lane row with a nested extract subdir - the subdir name
        // (whisper-bin-ubuntu-x64) is exactly what must never reach a
        // currency verdict (live: an unclearable "update available").
        let nested = dirs.engines_dir().join("b5130/whisper-bin-ubuntu-x64");
        std::fs::create_dir_all(&nested).expect("nested");
        std::fs::write(nested.join("whisper-server"), "#!/bin/sh\n").expect("bin");
        let store = blazar_core::Store::open(&dirs).expect("store");
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b5130".into(),
                asset: "cpu".into(),
                sha256: "unverified".into(),
                installed_at: 1,
                active: true,
                manifest: "{}".into(),
                kind: blazar_core::engine_kind::EngineKind::Whisper,
            })
            .expect("row");

        assert_eq!(installed_tag(&dirs).as_deref(), Some("b5130"));
        assert!(engines_lane_installed(&dirs));
        // The serving binary's dir really is the nested one - the tag
        // derivation must not simply mirror server_bin's second element.
        let (bin, lib) = server_bin(&dirs).expect("serving");
        assert!(bin.ends_with("whisper-server"));
        assert!(lib.ends_with("whisper-bin-ubuntu-x64"));
    }

    #[test]
    fn unit__installed_tag__legacy_tree_without_rows_falls_back_to_tag_dirs() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let legacy = bin_root(&dirs).join("v1.2.0");
        std::fs::create_dir_all(&legacy).expect("legacy dir");
        std::fs::write(legacy.join("whisper-server"), "#!/bin/sh\n").expect("bin");

        assert_eq!(installed_tag(&dirs).as_deref(), Some("v1.2.0"));
        assert!(!engines_lane_installed(&dirs));
    }
}
