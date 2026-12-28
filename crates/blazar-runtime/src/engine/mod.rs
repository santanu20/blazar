//! Engine lifecycle: install upstream llama-server builds (sha-verified),
//! probe capabilities, activate/rollback, prune old tags. A local build
//! registers as pseudo-tag `local` and is never pruned.

pub mod arch_miner;
pub mod build;
pub mod capability_registry;
pub mod gh;
pub mod health;
pub mod kokoro_install;
pub mod litert_install;
pub mod loader;
pub mod manifest;
pub mod mlx_install;
pub(crate) mod net_probe;
pub(crate) mod pip_verify;

/// Outcome of `blazar engine verify <TAG>` - the engine lane's mirror of
/// the model lane's `VerifyReport`. Every variant names the tag; the
/// failure variants carry the exact detail so the CLI can tell the user
/// what to reinstall instead of a bare "failed".
#[derive(Debug, Clone, PartialEq)]
pub enum EngineVerifyReport {
    /// The live venv (pip lanes) or the cached archive (GitHub lanes)
    /// still hashes to the recorded digest.
    Verified {
        tag: String,
        digest: String,
        detail: String,
    },
    /// Something on disk contradicts the recorded digest.
    Mismatch { tag: String, detail: String },
    /// The row predates digest recording and has nothing to check.
    Unverified { tag: String, reason: String },
    /// A digest exists and passed install-time verification, but no
    /// cached artifact remains to re-hash - an honest skip, not a
    /// failure.
    CacheMiss { tag: String, digest: String },
    /// No engine row carries this tag.
    NotFound { tag: String },
    /// The row exists but its install directory is gone.
    DirMissing { tag: String, path: PathBuf },
}

/// Find a download-cache blob whose sha256 equals `want_hex`.
///
/// Blobs are flat files in the cache root; lock files, partial
/// downloads and dotfiles are skipped. Candidates hash smallest-first
/// so a hit lands before the GiB-class archives when possible.
fn find_cached_blob_by_digest(root: &Path, want_hex: &str) -> Result<Option<(PathBuf, u64)>> {
    if !root.is_dir() {
        return Ok(None);
    }
    let mut candidates: Vec<(PathBuf, u64)> = std::fs::read_dir(root)
        .with_context(|| format!("open engine download cache {}", root.display()))?
        .flatten()
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            Some((e.path(), meta))
        })
        .filter(|(_, meta)| meta.is_file())
        .filter(|(path, _)| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            !name.starts_with('.') && ext != "lock" && ext != "part"
        })
        .map(|(path, meta)| (path, meta.len()))
        .collect();
    candidates.sort_by_key(|(_, len)| *len);
    for (path, len) in candidates {
        let (_, hex) = crate::verify::sha256_file(&path)
            .with_context(|| format!("hash cached blob {}", path.display()))?;
        if hex == want_hex {
            return Ok(Some((path, len)));
        }
    }
    Ok(None)
}

/// The digest a row recorded for the archive its lane was installed from.
/// Rows keep it bare; rows written with the prefix still name their
/// archive. A row that records nothing (`unverified`, empty) or a pip
/// venv fingerprint names no archive.
pub(crate) fn archive_digest(sha: &str) -> Option<&str> {
    let sha = sha.trim();
    (!sha.is_empty() && sha != "unverified" && !sha.starts_with(pip_verify::PIP_DIGEST_PREFIX))
        .then(|| sha.strip_prefix("sha256:").unwrap_or(sha))
}
pub mod sglang_install;
pub mod vllm_install;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};

use blazar_core::BlazarDirs;
use blazar_core::config::UpdateChannel;
use blazar_core::engine_kind::EngineKind;
use blazar_core::fs_safety::{GuardedRemoval, path_is_within, remove_dir_within};
use blazar_core::store::{EngineRow, Store};

use crate::events::{BlazarEvent, EventBus};
use gh::{GhClient, GhRelease, same_build};
use manifest::Manifest;

/// Retention for engine dirs: the newest 2 survive auto-prune - the
/// fresh build plus one rollback anchor (~215 MiB each). `local` and the
/// active tag are always kept on top of this. The `keep_tags` config knob
/// overrides this default per box (1 = no rollback anchor).
pub use blazar_core::config::DEFAULT_KEEP_TAGS as KEEP_TAGS;

/// Retention in force on this box: the `keep_tags` config knob when a
/// config file exists (validated parse - a broken config fails the prune
/// loudly instead of silently keeping stale builds), the built-in default
/// otherwise. Read at prune time, not install time, so a knob edit
/// applies to the very next install/prune with no daemon restart.
pub fn effective_keep_tags(dirs: &BlazarDirs) -> Result<usize> {
    let path = dirs.config_file();
    if !path.exists() {
        return Ok(KEEP_TAGS);
    }
    let raw = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    Ok(blazar_core::Config::from_toml(&raw)?.keep_tags)
}

/// How long an engine dir must stay quiet before the automatic debris
/// sweep may reclaim it. Installs write continuously (each download
/// refreshes the archive file's mtime, venv builds create files), so a
/// live install never looks stale; anything untouched this long is
/// debris from a killed process. Manual `blazar engine prune` bypasses
/// the gate entirely - an explicit user order needs no grace.
pub const STALLED_INSTALL_GRACE: std::time::Duration = std::time::Duration::from_hours(6);

/// Recursive byte size of an engine dir (for the update-prune summary).
fn engine_dir_bytes(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else {
        return 0;
    };
    let mut n = 0u64;
    for e in rd.flatten() {
        match e.file_type() {
            Ok(ft) if ft.is_dir() => n += engine_dir_bytes(&e.path()),
            Ok(_) => n += e.metadata().map_or(0, |m| m.len()),
            Err(_) => {}
        }
    }
    n
}
fn mtime_secs(p: &Path) -> Option<u64> {
    std::fs::metadata(p)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

/// Does anything in `dir` (the dir itself included) carry an mtime newer
/// than `grace`? A single long download leaves the parent dir mtime
/// alone but keeps the archive file fresh, so activity detection has to
/// walk the tree. Anything unreadable reads as RECENT: the debris sweep
/// treats what it cannot verify as protected, never as garbage. A
/// missing dir also reads as recent (callers gate on existence when the
/// distinction matters).
fn dir_recent(dir: &Path, grace: std::time::Duration) -> bool {
    let now = now_secs();
    let grace = grace.as_secs().cast_signed();
    // Absurd future mtimes clamp to "recent": unverifiable stays protected.
    let recent = |p: &Path| match mtime_secs(p) {
        Some(t) => now.saturating_sub(i64::try_from(t).unwrap_or(i64::MAX)) < grace,
        None => true,
    };
    if recent(dir) || !dir.is_dir() {
        return true;
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            return true;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if recent(&p) {
                return true;
            }
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                stack.push(p);
            }
        }
    }
    false
}

pub const LOCAL_TAG: &str = "local";

/// Error-context marker for the PROBE phase of engine registration
/// (binary discovery + version probe). The asset-install lanes match it
/// to decide an extracted dir is unusable garbage - a SIGILL-class
/// instruction mismatch or a missing server binary - and remove it
/// instead of orphaning hundreds of MB (`engines/b11005-cuda` lesson).
/// Store-phase failures never carry it: a store row may already
/// reference the dir, so deleting it would desync dir and row.
pub const ENGINE_PROBE_FAILED: &str = "engine probe failed";
/// Does this error chain carry the probe marker? (SIGILL-class binary
/// mismatch, missing server binary - the asset is fine for other boxes,
/// just unusable on THIS one.) Lanes convert it to a decline so the next
/// lane (overlay, then Vulkan) gets a chance; infra errors propagate.
fn is_probe_failure(e: &anyhow::Error) -> bool {
    e.chain()
        .any(|c| c.to_string().contains(ENGINE_PROBE_FAILED))
}
/// Pure lane-1 scan-back selection (test seam, no network): the newest
/// release STRICTLY behind the lane's channel number whose assets
/// resolve for this driver/arch, within [`UPSTREAM_SCANBACK_DEPTH`].
/// The channel release itself is excluded - the caller already tried
/// its own assets before scanning.
fn scanback_release<'a>(releases: &'a [GhRelease], lane: &CudaLane) -> Option<&'a GhRelease> {
    let mut behind: Vec<(u64, &GhRelease)> = releases
        .iter()
        .filter_map(|r| gh::btag_number(&r.tag_name).map(|n| (n, r)))
        .filter(|(n, _)| *n < lane.number)
        .collect();
    behind.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    behind
        .into_iter()
        .take(UPSTREAM_SCANBACK_DEPTH)
        .find_map(|(_, cand)| {
            gh::resolve_cuda_asset(cand, lane.driver_cuda, lane.sm, lane.arch).map(|_| cand)
        })
}
/// How many releases behind the channel target lane 1 may scan for an
/// upstream ubuntu-cuda asset. Most upstream releases ship none; the
/// scan stays shallow so we never wander into stale runtimes.
const UPSTREAM_SCANBACK_DEPTH: usize = 5;
/// How old an sd.cpp release may be before the channel walk stops
/// considering it for auto-install. Upstream builder-distro moves are
/// permanent and the gated run above a host-compatible release grows
/// with EVERY release (the Ubuntu-26.04 run opened at master-1044 and
/// was 16 deep within six days), so the anti-stale bound has to be an
/// AGE, not a release count: at sd.cpp's cadence any count cap is
/// exhausted by the gated run alone. 180 days keeps the walk generous
/// (a temporary builder break upstream heals well inside it) while
/// never silently installing a runtime half a year old.
pub const SDCPP_WALKBACK_MAX_AGE_SECS: i64 = 180 * 86_400;
/// Defensive ceiling on how many releases one walk may examine, so a
/// pathologically fast upstream cannot make the walk unbounded. Only
/// bites when the window holds more releases than this; the GitHub
/// listing fetch (`per_page=100`) bounds it in practice.
pub const SDCPP_WALKBACK_RELEASE_CEILING: usize = 100;

/// Pure sd.cpp channel walk (test seam, no network): orders releases
/// by tag counter (newest first), applies the host-distro gate via
/// [`gh::resolve_sdcpp_asset`], and reports the newest tag, the
/// installable candidates newest-first, and one teaching line per
/// skipped release - except that a consecutive run of releases gated
/// by the same builder distro set rolls up into a single line, so a
/// builder-distro move upstream costs one teaching line, not one per
/// release. The channel installer walks `installable`;
/// `sdcpp_channel_target` surfaces the same facts to the CLI so the
/// currency verdict and the install lane can never disagree.
#[derive(Debug, Default)]
pub struct SdcppChannelWalk<'a> {
    /// Newest upstream master tag, gated or not.
    pub newest_tag: Option<&'a str>,
    /// Releases whose prebuilts resolve for this host, newest first.
    pub installable: Vec<&'a GhRelease>,
    /// One teaching line per skipped release, with consecutive
    /// same-distro gated releases rolled up into one line (gate reason
    /// or no-match).
    pub skipped: Vec<String>,
}

/// Flush a consecutive gated run into one teaching entry. A single
/// release keeps the per-release shape (tag + its asset count); a run
/// of 2+ rolls up to "{newest} + N more releases" so the teaching
/// block stays one line per builder-distro episode, not per release.
/// `(distro set, newest tag of the run, release count, the newest
/// release's asset count)`.
fn sdcpp_flush_gated_run(
    walk: &mut SdcppChannelWalk<'_>,
    run: Option<(String, String, usize, usize)>,
) {
    let Some((distros, newest, count, head_assets)) = run else {
        return;
    };
    if count == 1 {
        walk.skipped.push(format!(
            "{newest}: {head_assets} prebuilt{} target {distros} (newer than this host)",
            if head_assets == 1 { "" } else { "s" },
        ));
    } else {
        walk.skipped.push(format!(
            "{newest} + {} more releases: prebuilts target {distros} (newer than this host)",
            count - 1
        ));
    }
}

/// Walk-window eligibility: a release with no publish timestamp is
/// eligible (age unknown is not age old - the atom fallback and
/// web-pinned single releases carry none); a timestamped one must be
/// younger than [`SDCPP_WALKBACK_MAX_AGE_SECS`].
fn sdcpp_release_walk_eligible(release: &GhRelease, now: i64) -> bool {
    release
        .published_epoch()
        .is_none_or(|t| now.saturating_sub(t) <= SDCPP_WALKBACK_MAX_AGE_SECS)
}

/// [`sdcpp_channel_walk`] over a pinned clock - the age window is only
/// meaningful to tests when `now` is fixed.
fn sdcpp_channel_walk_at<'a>(
    releases: &'a [GhRelease],
    patterns: &[gh::SdAssetPattern],
    host_distro: Option<(u32, u32)>,
    now: i64,
) -> SdcppChannelWalk<'a> {
    let mut order: Vec<(u32, &GhRelease)> = releases
        .iter()
        .filter_map(|r| gh::sdtag_counter(&r.tag_name).map(|n| (n, r)))
        .collect();
    order.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    let mut walk = SdcppChannelWalk {
        newest_tag: order.first().map(|(_, r)| r.tag_name.as_str()),
        ..SdcppChannelWalk::default()
    };
    // Consecutive gated releases aimed at the same builder distro set
    // accumulate into `run`; any other pick (matched, other distro,
    // no-match) flushes it first.
    let mut run: Option<(String, String, usize, usize)> = None;
    // Filter (age) BEFORE take (ceiling): a timestamp-less release
    // mid-list must not cut the window short, and the ceiling counts
    // examined releases, not raw ones.
    for (_, release) in order
        .into_iter()
        .filter(|(_, r)| sdcpp_release_walk_eligible(r, now))
        .take(SDCPP_WALKBACK_RELEASE_CEILING)
    {
        match gh::resolve_sdcpp_asset(release, patterns, host_distro) {
            gh::SdAssetPick::Matched(..) => {
                sdcpp_flush_gated_run(&mut walk, run.take());
                walk.installable.push(release);
            }
            gh::SdAssetPick::Gated(skipped) => {
                // Assets of one release come from the same builder
                // distro in practice; name it once, count the assets.
                let mut distros: Vec<String> = skipped
                    .iter()
                    .map(|g| format!("Ubuntu {}.{:02}", g.distro.0, g.distro.1))
                    .collect();
                distros.sort();
                distros.dedup();
                let key = distros.join(", ");
                let n = skipped.len();
                let continues = matches!(&run, Some((k, _, _, _)) if *k == key);
                if !continues {
                    sdcpp_flush_gated_run(&mut walk, run.take());
                    run = Some((key, release.tag_name.clone(), 1, n));
                } else if let Some((_, _, count, _)) = &mut run {
                    *count += 1;
                }
            }
            gh::SdAssetPick::NoneUsable => {
                sdcpp_flush_gated_run(&mut walk, run.take());
                walk.skipped.push(format!(
                    "{}: no prebuilt for this platform",
                    release.tag_name
                ));
            }
        }
    }
    sdcpp_flush_gated_run(&mut walk, run.take());
    walk
}

/// Pure sd.cpp channel walk (test seam, no network) over the host
/// clock: at most [`SDCPP_WALKBACK_RELEASE_CEILING`] releases younger
/// than [`SDCPP_WALKBACK_MAX_AGE_SECS`] are examined, newest first.
fn sdcpp_channel_walk<'a>(
    releases: &'a [GhRelease],
    patterns: &[gh::SdAssetPattern],
    host_distro: Option<(u32, u32)>,
) -> SdcppChannelWalk<'a> {
    sdcpp_channel_walk_at(releases, patterns, host_distro, now_secs())
}

/// Channel truth for the sd.cpp lane, owned for the async boundary to
/// the CLI (`sdcpp_channel_target`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SdcppChannelTarget {
    /// Newest upstream master tag, gate or no gate.
    pub newest_tag: String,
    /// Newest tag whose prebuilt resolves for THIS host (None when
    /// nothing within the walk window does).
    pub installable_tag: Option<String>,
    /// One teaching line per skipped release, with consecutive
    /// same-distro gated releases rolled up into one line.
    pub skipped: Vec<String>,
}

/// Wait between asset-list re-fetches while a fresh release finishes
/// uploading (observed: full asset matrix lands ~75-120 s after publish).
pub const ASSET_UPLOAD_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(20);
pub const ASSET_UPLOAD_RETRY_ATTEMPTS: usize = 6;
/// A release younger than this is considered "still uploading".
pub const FRESH_RELEASE_SECS: i64 = 600;

fn release_is_fresh(release: &GhRelease) -> bool {
    release
        .published_epoch()
        .is_some_and(|t| now_secs().saturating_sub(t) < FRESH_RELEASE_SECS)
}

/// Aside-dir prefix for an engine preserved across a replacement
/// install. Dot-prefixed: invisible to dir scans, and DB rows (the only
/// thing that names engine dirs) never point at it.
const RETIRED_ENGINE_PREFIX: &str = ".retired-";

/// Rename the installed `engines/<tag>` aside so a replacement build can
/// run at the FINAL path - venvs and extracted archives embed absolute
/// paths, so building under a scratch name and renaming in is not an
/// option. The aside copy is the rollback: `restore_retired_engine`
/// puts it back when the replacement fails, `discard_retired_engine`
/// deletes it once the new engine registers. Asides from CRASHED runs
/// of the same tag are swept here: nothing else references them and
/// they would leak GiB. Returns `None` when no installed dir existed
/// (fresh install - nothing to preserve).
fn retire_engine_dir(data_dir: &Path, dir: &Path) -> Result<Option<PathBuf>> {
    if !dir.exists() {
        return Ok(None);
    }
    // BLZ-7: the same containment preflight the explicit remove path
    // uses. Renaming an engine dir that resolves outside the data root
    // (symlinked engines dir) would move foreign ground into an aside
    // name, and the guarded cleanup after a successful install would
    // then refuse to delete it - both copies stranded, neither ours.
    if !path_is_within(data_dir, dir) {
        return Err(anyhow!(
            "engine dir {} resolves outside the data root (symlinked engines \
             dir?) - unhook the link or remove the dir manually, then retry",
            dir.display()
        ));
    }
    let engines = dir.parent().context("engine dir has no parent")?;
    let tag = dir
        .file_name()
        .and_then(|n| n.to_str())
        .context("engine tag is not UTF-8")?;
    let aside_prefix = format!("{RETIRED_ENGINE_PREFIX}{tag}-");
    for entry in std::fs::read_dir(engines)
        .with_context(|| format!("scan {}", engines.display()))?
        .flatten()
    {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|n| n.starts_with(&aside_prefix))
        {
            // A crashed run's rollback copy: the replacement about to
            // run supersedes anything it held. (Concurrent installs of
            // the same tag are already undefined - both write this same
            // final dir.) Containment: an aside resolving outside the
            // data root is skipped, not deleted through the link.
            match remove_dir_within(data_dir, &entry.path()) {
                Ok(GuardedRemoval::Removed | GuardedRemoval::Absent) => {}
                Ok(GuardedRemoval::Escaped) => {
                    tracing::warn!(
                        "left stale aside {} in place - it resolves outside the data root",
                        entry.path().display()
                    );
                }
                Err(e) => {
                    tracing::warn!("cannot sweep stale aside {} ({e})", entry.path().display());
                }
            }
        }
    }
    let aside = engines.join(format!("{aside_prefix}{}", std::process::id()));
    std::fs::rename(dir, &aside).with_context(|| format!("retire {} aside", dir.display()))?;
    Ok(Some(aside))
}

/// Put a retired engine back after a failed replacement. The failed
/// replacement's remains go first (`register_or_clean` already removed
/// probe-class dirs; store-class keeps them - neither may block the
/// rename). A restore failure means both copies are stranded: logged at
/// error level with the aside left on disk for the next same-tag
/// install (or a human) to recover - never silently dropped.
fn restore_retired_engine(data_dir: &Path, aside: Option<&Path>, dir: &Path) {
    if dir.exists() {
        let _ = remove_dir_within(data_dir, dir);
    }
    let Some(aside) = aside else { return };
    if let Err(e) = std::fs::rename(aside, dir) {
        if !aside.exists() {
            // A concurrent install of the same tag swept the aside
            // (the retire sweep reaps crashed-run asides by prefix and
            // cannot tell a live one apart). Saying "preserved at"
            // here would point at a dir that no longer exists.
            tracing::warn!(
                "retired aside {} vanished before restore ({e}) - a concurrent \
                 install of this tag likely swept it; {} was not restored, \
                 rerun the install to rebuild it",
                aside.display(),
                dir.display()
            );
            return;
        }
        tracing::error!(
            "cannot restore retired engine {} -> {}: {e} - the previous engine \
             is preserved at {} until the next install of this tag",
            aside.display(),
            dir.display(),
            aside.display()
        );
    }
}

/// Delete the superseded engine copy after its replacement registered.
/// A leak here wastes disk but breaks nothing - warn, never fail the
/// install that already succeeded.
fn discard_retired_engine(data_dir: &Path, aside: Option<&Path>) {
    let Some(aside) = aside else { return };
    match remove_dir_within(data_dir, aside) {
        Ok(GuardedRemoval::Removed | GuardedRemoval::Absent) => {}
        Ok(GuardedRemoval::Escaped) => {
            tracing::warn!(
                "leaked retired engine dir {} (resolves outside the data root): \
                 remove it to reclaim disk",
                aside.display()
            );
        }
        Err(e) => {
            tracing::warn!(
                "leaked retired engine dir {} ({e}): remove it to reclaim disk",
                aside.display()
            );
        }
    }
}

/// Cancellation-safe rollback for in-flight installs. The Err arm of
/// [`EngineManager::install_with_rollback`] restores state, but a
/// dropped future (task abort, runtime shutdown, panic unwind) never
/// reaches any match arm - the guard runs the same recovery from Drop.
/// Hard kills (SIGKILL, power loss) still run no code; the boot debris
/// sweep converges those. Disarmed the moment the build future resolves:
/// registration may then write the store row, and deleting a
/// row-referenced dir on a late cancel would desync dir and row (a
/// stranded dir is reclaimed by the sweep instead - never a ghost row).
struct CancelledInstallGuard {
    data_dir: PathBuf,
    dir: PathBuf,
    aside: Option<PathBuf>,
    armed: bool,
}

impl CancelledInstallGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelledInstallGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        restore_retired_engine(self.data_dir.as_path(), self.aside.as_deref(), &self.dir);
        tracing::warn!(
            "install into {} was cancelled - rolled back (half-built dir removed, \
             previous engine restored when one was retired)",
            self.dir.display()
        );
    }
}

/// Delete an engine's directory AND its store row as one unit: retire the
/// dir aside first, delete the row second, discard the aside last. Any
/// failure restores the previous state - a row never survives over a
/// deleted dir (ghost row), and a dir never disappears while its row
/// lives. Returns the bytes reclaimed. Both retirement paths (the boot
/// sweep and manual `engine rm`) go through here so the ordering
/// invariant has a single owner.
pub fn remove_engine_row_and_tree(
    store: &Store,
    tag: &str,
    dir: &Path,
    data_dir: &Path,
) -> Result<u64> {
    // An explicit `engine rm` must not delete through a symlinked
    // engines root either - refuse loudly instead of leaving a ghost
    // row over a dir that still exists wherever the link points.
    if dir.exists() && !path_is_within(data_dir, dir) {
        return Err(anyhow!(
            "engine dir {} resolves outside the data root (symlinked engines \
             dir?) - unhook the link or remove the dir manually, then retry",
            dir.display()
        ));
    }
    let bytes = engine_dir_bytes(dir);
    let aside = retire_engine_dir(data_dir, dir)?;
    if let Err(e) = store.delete_engine(tag) {
        restore_retired_engine(data_dir, aside.as_deref(), dir);
        return Err(anyhow!(e).context(format!(
            "cannot delete engine row {tag} - the engine dir was restored"
        )));
    }
    discard_retired_engine(data_dir, aside.as_deref());
    // Lazy-lane pin reconciliation: whisper and piper select their
    // serving binary by pin file (lane-agnostic - the pin may name the
    // engines row just removed), not by the active flag. A pin naming a
    // removed tag dangles on every resolution (warn + newest
    // fallback); clearing it here makes removal own the whole story.
    // Retention cleanup of a formerly-protected legacy tag rides the
    // lanes' existing prune pass.
    for pin_file in [
        crate::whisper::pin_path_in(data_dir),
        crate::piper::pin_path_in(data_dir),
    ] {
        if let Ok(raw) = std::fs::read_to_string(&pin_file)
            && raw.trim() == tag
        {
            let _ = std::fs::remove_file(&pin_file);
            tracing::info!("lazy-lane pin cleared (pinned tag {tag} was removed)");
        }
    }
    Ok(bytes)
}

/// Backfill `manifest.quant_methods` on sglang lanes whose manifests
/// predate the registry probe (installed by an older binary). One venv
/// read per stale lane; the row keeps every other field as listed and
/// the stored manifest keeps its data-dir-relative `server_path` (the
/// anchor is resolution state, not storage state). Fail-soft: a lane
/// whose probe fails keeps the built-in const snapshot and is retried
/// on the next boot, because `quant_methods` stays None. Returns the
/// tags updated, for the spawn wrapper's log line.
pub fn backfill_sglang_quant_facts(dirs: &BlazarDirs) -> Vec<String> {
    let Ok(store) = Store::open(dirs) else {
        tracing::warn!("sglang quant backfill could not open the store");
        return Vec::new();
    };
    let Ok(engines) = store.list_engines() else {
        tracing::warn!("sglang quant backfill could not list engines");
        return Vec::new();
    };
    let mut updated = Vec::new();
    for mut row in engines {
        if row.kind != EngineKind::Sglang {
            continue;
        }
        let Ok(mut manifest) = Manifest::from_row(&row) else {
            tracing::warn!(
                tag = %row.tag,
                "sglang quant backfill skipped an undecodable manifest"
            );
            continue;
        };
        if manifest.quant_methods.is_some() {
            continue;
        }
        let Some(venv_python) = Path::new(&manifest.anchored_clone(&dirs.data_dir).server_path)
            .parent()
            .map(|lane_dir| lane_dir.join("venv").join("bin").join("python"))
        else {
            continue;
        };
        manifest.quant_methods = match manifest::probe_quant_registry(&venv_python) {
            Ok(methods) => Some(methods),
            Err(e) => {
                tracing::warn!(
                    tag = %row.tag,
                    "sglang quant backfill probe failed ({e:#}) - admission gate stays on the built-in snapshot"
                );
                None
            }
        };
        if manifest.quant_methods.is_some() {
            match serde_json::to_string(&manifest) {
                Ok(json) => {
                    row.manifest = json;
                    if let Err(e) = store.upsert_engine(&row) {
                        tracing::warn!(tag = %row.tag, "sglang quant backfill write failed: {e}");
                        continue;
                    }
                    tracing::info!(tag = %row.tag, "backfilled sglang quant registry from the lane venv");
                    updated.push(row.tag);
                }
                Err(e) => tracing::warn!(
                    tag = %row.tag,
                    "sglang quant backfill could not encode the manifest: {e}"
                ),
            }
        }
    }
    updated
}

/// Detached boot wrapper: the venv probe pays the torch import chain
/// (up to a minute cold), so `serve` fires this and never waits on it.
pub fn spawn_sglang_quant_backfill(dirs: BlazarDirs) {
    tokio::spawn(async move {
        let updated = tokio::task::spawn_blocking(move || backfill_sglang_quant_facts(&dirs))
            .await
            .unwrap_or_default();
        if !updated.is_empty() {
            tracing::info!(
                tags = updated.join(", "),
                "sglang lanes now carry probed quant registries"
            );
        }
    });
}

/// Tags whose stored manifests were captured by an older vocabulary
/// probe (`probe_version` below the current one; legacy unstamped
/// rows decode as 0). Pure decode-and-compare - no spawns - shared by
/// the boot backfill (what to heal) and `blazar doctor` (what to
/// report). Undecodable manifests are NOT stale here: re-probing
/// cannot rebuild what never decoded, that row needs re-registration.
#[must_use]
pub fn stale_probe_vocab_tags(rows: &[blazar_core::store::EngineRow]) -> Vec<String> {
    rows.iter()
        .filter(|row| {
            Manifest::from_row(row)
                .is_ok_and(|m| m.probe_version < manifest::MANIFEST_PROBE_VERSION)
        })
        .map(|row| row.tag.clone())
        .collect()
}

/// Re-probe one engine row's vocabulary in place (flags, spec types,
/// devices, probe stamp) and persist the merged manifest. The single
/// refresh path shared by `blazar engine reprobe` and the daemon-boot
/// backfill, so the two can never drift apart. `None` = row skipped
/// (undecodable manifest, missing binary, failed probe) - each case
/// warns with its reason and leaves the stored manifest untouched.
fn refresh_row_vocab(
    store: &Store,
    row: &blazar_core::store::EngineRow,
    data_dir: &Path,
) -> Option<usize> {
    let Ok(mut manifest) = Manifest::from_row(row) else {
        tracing::warn!(
            "reprobe {}: stored manifest undecodable - re-register the lane to rebuild it",
            row.tag
        );
        return None;
    };
    // The probe runs the live path; the row is written back in its
    // storage form below.
    let server = PathBuf::from(manifest.anchored_clone(data_dir).server_path);
    if !server.is_file() {
        tracing::warn!(
            "reprobe {}: binary missing at {} - manifest unchanged",
            row.tag,
            server.display()
        );
        return None;
    }
    match manifest::probe_kind(&server, &row.tag, &row.kind) {
        Ok(fresh) => {
            manifest.merge_vocab_from(&fresh);
            let count = manifest.flags.len();
            match serde_json::to_string(&manifest)
                .context("encode reprobed manifest")
                .and_then(|encoded| {
                    store
                        .update_engine_manifest(&row.tag, &encoded)
                        .context("store reprobed manifest")
                }) {
                Ok(()) => {
                    tracing::info!("reprobed {}: {count} flags captured", row.tag);
                    Some(count)
                }
                Err(e) => {
                    tracing::warn!(
                        "reprobe {}: persist failed ({e:#}) - manifest unchanged",
                        row.tag
                    );
                    None
                }
            }
        }
        Err(e) => {
            tracing::warn!(
                "reprobe {}: probe failed ({e:#}) - manifest unchanged",
                row.tag
            );
            None
        }
    }
}

/// Sync core of the daemon-boot vocabulary backfill: re-probe every
/// row stamped below the current [`manifest::MANIFEST_PROBE_VERSION`]
/// (a probe-parser upgrade changed what the stored vocabulary means -
/// e.g. v2 learned dotted flag names). Same contract as
/// `backfill_sglang_quant_facts`: best-effort, never fatal, every
/// failure warns and leaves that row for `blazar engine reprobe`.
/// Returns the tags actually refreshed.
pub fn backfill_stale_probe_vocab(dirs: &BlazarDirs) -> Vec<String> {
    let Ok(store) = Store::open(dirs) else {
        tracing::warn!("probe-vocab backfill could not open the store");
        return Vec::new();
    };
    let Ok(rows) = store.list_engines() else {
        tracing::warn!("probe-vocab backfill could not list engines");
        return Vec::new();
    };
    let stale = stale_probe_vocab_tags(&rows);
    let mut healed = Vec::new();
    for row in rows {
        if !stale.contains(&row.tag) {
            continue;
        }
        // A lane the loader cannot start cannot be probed either: the
        // health sweep recorded it, `blazar engine repair` repairs it,
        // and its vocabulary refreshes once it runs again.
        if row.is_broken() {
            tracing::debug!(
                "reprobe {}: skipped - the lane cannot start on this host",
                row.tag
            );
            continue;
        }
        if refresh_row_vocab(&store, &row, &dirs.data_dir).is_some() {
            healed.push(row.tag.clone());
        }
    }
    healed
}

/// Detached boot wrapper: each re-probe spawns the engine binary's
/// `--help` (seconds on a cold cache), so `serve` fires this and never
/// waits on it. The lane health sweep runs first: a lane the loader
/// cannot start is recorded before the probe meets it, so the probe
/// skips it instead of failing on every boot.
pub fn spawn_stale_probe_vocab_backfill(dirs: BlazarDirs) {
    tokio::spawn(async move {
        let healed = tokio::task::spawn_blocking(move || {
            health::sweep_lane_health(&dirs);
            backfill_stale_probe_vocab(&dirs)
        })
        .await
        .unwrap_or_default();
        if !healed.is_empty() {
            tracing::info!(
                tags = healed.join(", "),
                "stale engine manifests re-probed to the current vocabulary version"
            );
        }
    });
}

#[cfg(test)]
#[allow(non_snake_case)]
mod fork_rebuild_hint_tests {
    use super::EngineManager;
    use crate::engine::manifest::{Manifest, TrustTier};

    /// A retired lane's log line must say how to get it back: registry
    /// lanes through the registry, hand-built ones through the build
    /// command that made them (backend from the tag suffix).
    #[test]
    fn unit__fork_rebuild_hint__registry_for_curated_build_command_for_hand_built() {
        let mut lane = Manifest {
            trust: TrustTier::Curated,
            repo: Some("acme/llama.cpp".into()),
            ref_pin: Some("abc123".into()),
            ..Default::default()
        };
        assert_eq!(
            EngineManager::fork_rebuild_hint("fork-acme_llama.cpp-abc123-cuda", &lane),
            "the registry"
        );
        lane.trust = TrustTier::User;
        assert_eq!(
            EngineManager::fork_rebuild_hint("fork-acme_llama.cpp-abc123-cuda", &lane),
            "`blazar engine build cuda --fork acme/llama.cpp@abc123`"
        );
        lane.ref_pin = None;
        assert_eq!(
            EngineManager::fork_rebuild_hint("fork-acme", &lane),
            "its source checkout"
        );
    }
}

#[cfg(test)]
mod vocab_tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected
    use super::*;
    use crate::engine::manifest::MANIFEST_PROBE_VERSION;

    fn row(tag: &str, manifest_json: &str) -> EngineRow {
        EngineRow {
            tag: tag.to_string(),
            asset: String::new(),
            sha256: String::new(),
            installed_at: 0,
            active: false,
            manifest: manifest_json.to_string(),
            kind: EngineKind::LlamaCpp,
        }
    }

    #[test]
    fn unit__stale_probe_vocab_tags__legacy_rows_stale_current_rows_fresh() {
        // v1-era row: probe_version absent -> decodes as 0 -> stale.
        let legacy = r#"{"tag":"b1","build_number":1,"version_raw":"b1","devices":[],"flags":["--ctx-size"],"spec_types":[],"server_path":"x"}"#;
        // Row stamped by the current probe -> fresh.
        let fresh = format!(
            r#"{{"tag":"b2","build_number":1,"version_raw":"b2","devices":[],"flags":["--ctx-size"],"spec_types":[],"server_path":"x","probe_version":{MANIFEST_PROBE_VERSION}}}"#
        );
        // Undecodable manifest: NOT stale (a re-probe cannot rebuild
        // what never decoded - that row needs re-registration).
        let tags = stale_probe_vocab_tags(&[
            row("b1", legacy),
            row("b2", &fresh),
            row("broken", "{not json"),
        ]);
        assert_eq!(tags, vec!["b1".to_string()]);
    }

    /// A lane recorded as unable to start is left out of the boot
    /// re-probe: its binary cannot run, so the probe would only fail on
    /// every boot. A healthy stale lane beside it is still healed.
    #[cfg(target_os = "linux")]
    #[test]
    fn unit__backfill_stale_probe_vocab__skips_a_lane_that_cannot_start() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let dirs = blazar_core::BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let lane = dirs.data_dir.join("engines/lane-ok");
        std::fs::create_dir_all(&lane).unwrap();
        let server = lane.join("llama-server");
        std::fs::write(
            &server,
            b"#!/bin/sh\ncase \"$1\" in --version) echo 'version: 4242 (stub)';; --help) echo '  --ctx-size N';; esac; exit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&server, std::fs::Permissions::from_mode(0o755)).unwrap();
        let store = Store::open(&dirs).unwrap();
        for (tag, extra) in [
            ("lane-ok", ""),
            (
                "lane-dead",
                r#","broken":{"missing_libs":["libcudart.so.12"],"since_epoch":1}"#,
            ),
        ] {
            let manifest = format!(
                r#"{{"tag":"{tag}","build_number":1,"version_raw":"stub","devices":[],"flags":["--ctx-size"],"spec_types":[],"server_path":"engines/lane-ok/llama-server"{extra}}}"#
            );
            store.upsert_engine(&row(tag, &manifest)).unwrap();
        }

        let healed = backfill_stale_probe_vocab(&dirs);

        assert_eq!(healed, ["lane-ok"]);
        let rows = store.list_engines().unwrap();
        let dead = rows.iter().find(|r| r.tag == "lane-dead").unwrap();
        let dead: Manifest = serde_json::from_str(&dead.manifest).unwrap();
        assert_eq!(
            dead.probe_version, 0,
            "the lane that cannot start keeps its stored vocabulary until it runs again"
        );
        assert!(dead.broken.is_some(), "the record stands");
    }

    /// A refresh keeps the row in its storage form: the server path
    /// stays relative to the data dir (the probe runs a resolved copy),
    /// so a row never depends on where the data dir sat when it was
    /// last probed.
    #[cfg(target_os = "linux")]
    #[test]
    fn unit__backfill_stale_probe_vocab__keeps_the_row_relative_to_the_data_dir() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let dirs = blazar_core::BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let lane = dirs.data_dir.join("engines/lane-ok");
        std::fs::create_dir_all(&lane).unwrap();
        let server = lane.join("llama-server");
        std::fs::write(
            &server,
            b"#!/bin/sh\ncase \"$1\" in --version) echo 'version: 4242 (stub)';; --help) echo '  --ctx-size N';; esac; exit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&server, std::fs::Permissions::from_mode(0o755)).unwrap();
        let store = Store::open(&dirs).unwrap();
        let manifest = r#"{"tag":"lane-ok","build_number":1,"version_raw":"stub","devices":[],"flags":["--ctx-size"],"spec_types":[],"server_path":"engines/lane-ok/llama-server"}"#;
        store.upsert_engine(&row("lane-ok", manifest)).unwrap();

        let healed = backfill_stale_probe_vocab(&dirs);

        assert_eq!(healed, ["lane-ok"]);
        let refreshed = store.list_engines().unwrap().remove(0);
        let stored = Manifest::from_row(&refreshed).unwrap();
        assert_eq!(stored.probe_version, MANIFEST_PROBE_VERSION);
        assert_eq!(
            stored.server_path, "engines/lane-ok/llama-server",
            "a refreshed row is written back in its storage form"
        );
    }

    #[test]
    fn unit__manifest_probe_version__unstamped_decodes_zero_const_is_current_generation() {
        let legacy: crate::engine::manifest::Manifest = serde_json::from_str(
            r#"{"tag":"b1","build_number":1,"version_raw":"b1","devices":[],"flags":["--ctx-size"],"spec_types":[],"server_path":"x"}"#,
        )
        .unwrap();
        assert_eq!(legacy.probe_version, 0, "unstamped rows decode as v0");
        // The constant is the generation every fresh probe stamps;
        // bumping it is what turns stored rows stale for the boot
        // backfill. Keep this pin aligned with the changelog when it
        // moves. v4 = llama lanes started mining the --cache-type-k
        // allowed-values vocabulary (f8_e4m3 capability gate); v5 =
        // sglang lanes record the tool-call parser names the build
        // admits (the argv builder picks the family detector from it);
        // v6 = wrapped --help value lists are read whole (cache_types,
        // spec_types).
        assert_eq!(MANIFEST_PROBE_VERSION, 6);
    }

    #[test]
    fn unit__merge_vocab_from__adopts_vocab_and_generation_preserves_provenance() {
        use crate::engine::manifest::{Manifest, TrustTier};
        let mut stored: Manifest = serde_json::from_str(
            r#"{"tag":"b1","build_number":1,"version_raw":"b1","devices":[],"flags":["--ctx-size"],"spec_types":[""],"server_path":"x"}"#,
        )
        .unwrap();
        stored.trust = TrustTier::User;
        stored.repo = Some("owner/fork".into());
        let fresh = Manifest {
            flags: ["--ctx-size", "--fim-qwen-1.5b-default"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            tool_call_parsers: Some(vec!["qwen".into()]),
            probe_version: MANIFEST_PROBE_VERSION,
            ..Default::default()
        };
        stored.merge_vocab_from(&fresh);
        // Vocabulary and generation come from the fresh probe...
        assert!(stored.flags.contains("--fim-qwen-1.5b-default"));
        assert_eq!(stored.probe_version, MANIFEST_PROBE_VERSION);
        assert_eq!(
            stored.tool_call_parsers,
            Some(vec!["qwen".to_string()]),
            "the parser names a fresh probe recorded ride along"
        );
        // ...while provenance stays the stored row's own.
        assert_eq!(stored.trust, TrustTier::User);
        assert_eq!(stored.repo.as_deref(), Some("owner/fork"));
        // A probe that recorded no parser names never blanks the list
        // the row already carries.
        let mut without_parsers = fresh.clone();
        without_parsers.tool_call_parsers = None;
        stored.merge_vocab_from(&without_parsers);
        assert_eq!(stored.tool_call_parsers, Some(vec!["qwen".to_string()]));
    }
}

pub struct EngineManager {
    pub dirs: BlazarDirs,
    pub gh: GhClient,
    pub bus: EventBus,
    pub asset_override: String,
    /// Root of the package index the CUDA repair looks wheels up in:
    /// `PyPI` in production; tests point it at a server of their own.
    pub package_index: String,
}

/// Dry-run report for `blazar engine update --check` (see
/// [`EngineManager::check_lane`]): what an update would target for this
/// box, with nothing fetched beyond release metadata.
#[derive(Debug, Clone)]
pub struct LaneCheck {
    /// Channel target tag (e.g. `b10985`).
    pub target_tag: String,
    /// Upstream official ubuntu-cuda asset this box would install from
    /// the target release itself (lane 1); `None` when the release
    /// ships no driver-runnable upstream CUDA asset.
    pub upstream_cuda: Option<gh::AssetPick>,
    /// Release tag `upstream_cuda` was picked from. Differs from
    /// `target_tag` exactly when the install lane's scan-back walked to
    /// an older release that ships a driver-runnable asset - the
    /// dry-run verdict must name the build the update would really
    /// install, not the channel label.
    pub upstream_cuda_tag: Option<String>,
    /// Derived overlay tag an NVIDIA/linux box would install
    /// (`b10985-cuda`); `None` when the CUDA lane does not apply
    /// (asset pin, non-NVIDIA, or pre-CUDA-12 driver).
    pub overlay_tag: Option<String>,
    /// Prebuilt asset this box would install from that overlay.
    pub cuda_asset: Option<gh::AssetPick>,
    /// Newest CUDA toolkit the overlay was built with, when the overlay
    /// exists but nothing fits this driver.
    pub newest_cuda: Option<(u32, u32)>,
    /// This box's driver CUDA version (`None` = no NVIDIA driver).
    pub driver_cuda: Option<(u32, u32)>,
}

/// System-level GPU vendor hint used to pick the first engine asset
/// (before any engine exists to probe). Filesystem checks - no GPU libs
/// loaded, works on every distro.
#[must_use]
pub fn system_vendor_hint() -> manifest::Vendor {
    let nvidia = Path::new("/proc/driver/nvidia").exists() || which_first(&["nvidia-smi"]);
    if nvidia {
        return manifest::Vendor::Nvidia;
    }
    if Path::new("/opt/rocm").exists() || Path::new("/dev/kfd").exists() {
        return manifest::Vendor::Amd;
    }
    // Intel oneAPI runtime marker
    if Path::new("/opt/intel/oneapi").exists() {
        return manifest::Vendor::Intel;
    }
    manifest::Vendor::Other
}

/// The vendor of the GPU an engine asset has to serve. A vendor whose
/// runtime is installed wins ([`system_vendor_hint`]). Otherwise the
/// system census names the card: an AMD or Intel GPU without `ROCm` or
/// oneAPI reads `Other` from the runtime hint although it is present.
#[must_use]
pub fn system_gpu_vendor() -> manifest::Vendor {
    gpu_vendor_from(
        system_vendor_hint(),
        &crate::gpu_census::system_gpus().vendors,
    )
}

/// A named runtime hint needs no census. Without one, the first row of
/// the census whose vendor Blazar builds for names the GPU.
fn gpu_vendor_from(runtime_hint: manifest::Vendor, census_vendors: &[u32]) -> manifest::Vendor {
    if runtime_hint != manifest::Vendor::Other {
        return runtime_hint;
    }
    census_vendors
        .iter()
        .find_map(|id| manifest::Vendor::from_pci_vendor(*id))
        .unwrap_or(manifest::Vendor::Other)
}

#[cfg(test)]
mod vendor_tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected
    use super::{gpu_vendor_from, kept_cuda_reason};
    use crate::engine::manifest::Vendor;

    #[test]
    fn unit__gpu_vendor_from__runtime_hint_wins_without_a_census() {
        assert_eq!(gpu_vendor_from(Vendor::Amd, &[]), Vendor::Amd);
        assert_eq!(gpu_vendor_from(Vendor::Nvidia, &[0x1002]), Vendor::Nvidia);
    }

    #[test]
    fn unit__gpu_vendor_from__first_census_vendor_names_an_unruntimed_gpu() {
        // The census drops integrated rows once a discrete card exists,
        // so the first vendor left is the card to serve.
        assert_eq!(
            gpu_vendor_from(Vendor::Other, &[0x1002, 0x8086]),
            Vendor::Amd
        );
        assert_eq!(gpu_vendor_from(Vendor::Other, &[0x8086]), Vendor::Intel);
    }

    #[test]
    fn unit__gpu_vendor_from__nothing_buildable_stays_other() {
        assert_eq!(gpu_vendor_from(Vendor::Other, &[]), Vendor::Other);
        assert_eq!(
            gpu_vendor_from(Vendor::Other, &[0x106b, 0x1a03]),
            Vendor::Other
        );
    }

    #[test]
    fn unit__kept_cuda_reason__states_the_reason_of_that_asset() {
        // Captured live: a ROCm build registered on an NVIDIA host was
        // kept inactive with the Vulkan-only reason.
        assert_eq!(
            kept_cuda_reason("ubuntu-vulkan-x64"),
            "Vulkan first-token is measurably slower"
        );
        let rocm = kept_cuda_reason("ubuntu-rocm-10.0-x64");
        assert!(
            rocm.contains("ROCm build has no device to use here"),
            "{rocm}"
        );
        let sycl = kept_cuda_reason("ubuntu-sycl-fp16-x64");
        assert!(
            sycl.contains("SYCL build has no device to use here"),
            "{sycl}"
        );
        assert!(
            kept_cuda_reason("ubuntu-x64").contains("NVIDIA GPU"),
            "a CPU build names the GPU it was kept behind"
        );
    }
}

fn which_first(names: &[&str]) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|dir| names.iter().any(|n| build::bin_on_path(&dir, n)))
    })
}

/// Is this engine row a CUDA build? Tag convention (`bNNNN-cuda` overlay
/// and source-build tags) or the asset label (`ubuntu-cuda-12.8-x64`).
#[must_use]
pub fn is_cuda_engine(tag: &str, asset_label: &str) -> bool {
    tag.ends_with("-cuda") || asset_label.contains("cuda")
}

/// Is this engine row a fork capability lane? Recognized by the
/// `fork-*` tag convention or by the recorded manifest naming a fork
/// source (the tag check is the fast path; the manifest check keeps the
/// classification honest for lanes registered by older/other tooling).
/// Fork lanes are user-installed escape hatches for capabilities
/// upstream has not merged: they never count against mainstream
/// retention budgets and are never pruned by them - removal is the
/// supersede lifecycle (one mainline lane covers everything the fork
/// adds, then `fork_retire_days`; hand-built lanes only when
/// `fork_retire_hand_built` opts them in) or explicit (`blazar engine rm
/// <tag>`).
#[must_use]
pub fn is_fork_lane(row: &EngineRow) -> bool {
    row.tag.starts_with("fork-")
        || Manifest::from_row(row).is_ok_and(|m| m.source == manifest::EngineSource::Fork)
}

/// Pre-download mirror of the keep-CUDA activation guard: on a
/// Linux-x86_64-NVIDIA box whose active engine is a llama.cpp CUDA
/// build, a standard-lane (Vulkan) asset can only ever register
/// dormant - the guard in `register_engine_with_vendor` refuses to
/// activate it after the fact. Deciding the same thing BEFORE the
/// download skips the ~28 MiB fetch + probe of an engine that will
/// Preconditions every CUDA lane probe in `maybe_cuda_overlay` shares:
/// the driver's CUDA ceiling, the GPU's compute capability (as sm), the
/// asset arch lane (`x64`/`arm64`), and the upstream build number the
/// update targets.
struct CudaLane {
    driver_cuda: (u32, u32),
    sm: Option<u32>,
    arch: &'static str,
    number: u64,
}

/// Result of the overlay-lag fallback probe (see
/// `overlay_lag_fallback`): which of the three lanes the run
/// actually took, so narration matches the decision.
enum LagOutcome {
    /// A published build older than the channel target was installed.
    Installed(EngineRow),
    /// The newest published runnable build IS the active engine -
    /// nothing to do until the overlay drops the next build.
    AlreadyActive(EngineRow),
    /// Nothing runnable published (or the probe failed): the
    /// standard Vulkan lane is the next resort.
    NothingRunnable,
}

/// never serve. The `engine_asset` config pin bypasses, mirroring
/// `maybe_cuda_overlay`.
#[must_use]
pub fn keep_cuda_skip_pred(
    active: Option<&EngineRow>,
    vendor: manifest::Vendor,
    os: &str,
    arch: &str,
    asset_override: &str,
) -> bool {
    let Some(active) = active else { return false };
    active.active
        && active.kind == EngineKind::LlamaCpp
        && is_cuda_engine(&active.tag, &active.asset)
        && vendor == manifest::Vendor::Nvidia
        // CUDA is served by locally built engines (`engine build cuda`)
        // on both x64 desktop OSes; macOS has no CUDA (Metal lane) and
        // aarch64 has no proven standard-lane conflict to guard yet.
        && matches!((os, arch), ("linux" | "windows", "x86_64"))
        && (asset_override == "auto" || asset_override.is_empty())
}

/// Why a registration on an NVIDIA host did not become active. The
/// reason is the asset's: only the Vulkan build is kept for its
/// first-token latency; a `ROCm` or SYCL build has no device to use on
/// an NVIDIA GPU at all.
fn kept_cuda_reason(asset_label: &str) -> &'static str {
    let label = asset_label.to_ascii_lowercase();
    if label.contains("rocm") {
        "this host's GPU is NVIDIA; the ROCm build has no device to use here"
    } else if label.contains("sycl") {
        "this host's GPU is NVIDIA; the SYCL build has no device to use here"
    } else if label.contains("vulkan") {
        "Vulkan first-token is measurably slower"
    } else {
        "this host's NVIDIA GPU is served by the CUDA build"
    }
}

/// Resolve an unspecified engine version to the registry's latest, with
/// the lane's last-verified release as fallback. Installs default to
/// `PyPI` latest - engines stay current unless the user pins a tag - and
/// keep working offline: an unreachable registry, or a latest that is
/// not a dotted-digits tag the lane can install (pre-releases like
/// `0.5.24rc1` fail the tag charset check), falls back with a warning.
/// The lane's boot smoke verifies whatever arrived; a broken newer
/// release fails the install visibly (F88 rollback) instead of serving.
async fn latest_or_fallback(
    lane: &str,
    probe: impl std::future::Future<Output = anyhow::Result<String>>,
    fallback: &str,
) -> String {
    let resolved = match probe.await {
        Ok(v) if !v.is_empty() && v.chars().all(|c| c.is_ascii_digit() || c == '.') => v,
        Ok(v) => {
            tracing::warn!(
                "pypi {lane} latest is {v:?} - not a dotted-digits tag this lane can \
                 install; using {fallback} (last verified release)"
            );
            fallback.to_string()
        }
        Err(e) => {
            tracing::warn!(
                "pypi {lane} latest unavailable ({e:#}); using {fallback} \
                 (last verified release)"
            );
            fallback.to_string()
        }
    };
    tracing::info!("engine lane {lane} resolved version {resolved}");
    resolved
}

/// Which fork lanes the retirement sweep may delete.
///
/// Coverage is judged from a lane's `--help` vocabulary (architectures
/// and KV cache grades), a weak signal next to the work behind a lane
/// the user built. So only registry lanes retire on their own; a
/// hand-built lane keeps its stamp until `fork_retire_hand_built` opts
/// it in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetirePolicy {
    /// Days past the supersede stamp before a lane is retired; 0
    /// never retires.
    pub grace_days: u64,
    /// Also retire hand-built lanes.
    pub retire_hand_built: bool,
}

impl RetirePolicy {
    /// Retire nothing.
    pub const NEVER: Self = Self {
        grace_days: 0,
        retire_hand_built: false,
    };

    /// Retire registry lanes `grace_days` after their stamp.
    #[must_use]
    pub const fn curated_after(grace_days: u64) -> Self {
        Self {
            grace_days,
            retire_hand_built: false,
        }
    }

    /// Retire every fork lane `grace_days` after its stamp.
    #[must_use]
    pub const fn all_after(grace_days: u64) -> Self {
        Self {
            grace_days,
            retire_hand_built: true,
        }
    }
}

impl From<&blazar_core::Config> for RetirePolicy {
    fn from(cfg: &blazar_core::Config) -> Self {
        Self {
            grace_days: cfg.fork_retire_days,
            retire_hand_built: cfg.fork_retire_hand_built,
        }
    }
}

impl EngineManager {
    /// Install the active curated registry lane that advertises an architecture.
    ///
    /// This entry point re-fetches the configured registry, requires an exact
    /// active lane-id + architecture match, builds from the immutable SHA,
    /// and stamps the result as Curated. The source-mined architecture set
    /// is checked before `CMake` runs.
    ///
    /// Background callers should bound concurrency and keep the build off the
    /// request path. The generated fork is additive and never replaces the
    /// serving-active engine.
    pub async fn install_curated_lane_for_arch<F: FnMut(&str) + Send + ?Sized>(
        &self,
        architecture: &str,
        lane_id: &str,
        registry_url: Option<&str>,
        pubkey_config: Option<&str>,
        require_verified: bool,
        on_line: &mut F,
    ) -> Result<EngineRow> {
        anyhow::ensure!(
            !architecture.trim().is_empty(),
            "architecture must not be empty"
        );
        anyhow::ensure!(!lane_id.trim().is_empty(), "lane id must not be empty");
        let url = capability_registry::resolve_registry_url(registry_url)
            .ok_or_else(|| anyhow!("capability registry is disabled"))?;
        let (lanes, sig_state) =
            capability_registry::fetch_verified(capability_registry::http(), &url, pubkey_config)
                .await?;
        if sig_state != capability_registry::SignatureState::Verified {
            if require_verified {
                // The automated path re-validates here on purpose: the
                // signature could have changed between the offer-side
                // gate and this build. Automation never builds from
                // unproven content.
                anyhow::bail!(
                    "capability registry signature is {} - refusing the automatic install \
                     (manual install with `blazar engine install --lane {lane_id}` still works)",
                    sig_state.as_str()
                );
            }
            // Manual install stays allowed (the user typed the command);
            // the state is surfaced so the choice is informed.
            on_line(&format!(
                "warning: registry signature is {} - lane pins were NOT proven against the \
                 blazar signing key; proceeding because the install was requested manually",
                sig_state.as_str()
            ));
        }
        let lane = capability_registry::offers_for_arch(&lanes, architecture)
            .into_iter()
            .find(|candidate| candidate.id == lane_id)
            .cloned()
            .ok_or_else(|| {
                anyhow!(
                    "capability registry no longer has an active lane {lane_id:?} \
                     advertising architecture {architecture:?}"
                )
            })?;

        let toolchain = build::detect_toolchain(&build::path_dirs());
        let cuda_ready = lane.backends.contains("cuda")
            && toolchain.nvcc.is_some()
            && toolchain.nvidia_smi.is_some()
            && build::nvidia_gpu_facts().await.1.is_some();
        let backend = if cuda_ready {
            build::BuildBackend::Cuda
        } else if lane.backends.contains("cpu") {
            build::BuildBackend::Cpu
        } else {
            anyhow::bail!(
                "curated lane {lane_id:?} advertises backends [{}], but this host has \
                 no supported automatic source-build backend (Blazar can auto-build \
                 CPU or NVIDIA CUDA lanes); install prerequisites or build manually",
                lane.backends.iter().cloned().collect::<Vec<_>>().join(", ")
            );
        };

        let mut opts = build::BuildOpts::new(backend, format!("capability-{lane_id}"));
        opts.source = build::BuildSource::Fork {
            repo: lane.repo.clone(),
            ref_sha: lane.ref_sha.clone(),
            base_ref: None,
        };
        opts.trust = manifest::TrustTier::Curated;
        // An automatic compile is an opt-in convenience task, not a
        // benchmark run. Avoid saturating the host's entire CPU pool.
        opts.jobs = opts.jobs.clamp(1, 4);
        (on_line)(&format!(
            "auto-installing curated lane {} ({}@{}, backend {}, architecture {})",
            lane.id,
            lane.repo,
            lane.ref_sha,
            backend.as_str(),
            architecture
        ));
        self.build_and_install_for_arch(&opts, architecture, on_line)
            .await
    }

    /// Install the requested tag (or the channel's target) and activate it.
    pub async fn update(&self, tag: Option<&str>, channel: UpdateChannel) -> Result<EngineRow> {
        self.update_with_retry_delay(tag, channel, ASSET_UPLOAD_RETRY_DELAY)
            .await
    }

    /// `update` with an injectable inter-attempt delay (tests pin the
    /// fresh-release wait without sleeping 20 s).
    pub async fn update_with_retry_delay(
        &self,
        tag: Option<&str>,
        channel: UpdateChannel,
        retry_delay: std::time::Duration,
    ) -> Result<EngineRow> {
        // Explicit `-cuda` pins address the overlay repo directly (our
        // CI publishes `bNNNN-cuda` releases there); every other tag
        // resolves upstream first and probes the overlay afterwards.
        if let Some(t) = tag
            && t.ends_with("-cuda")
        {
            return self.install_cuda_overlay_tag(t).await;
        }
        let release = match tag {
            Some(t) => self.gh.resolve_tag(t).await?,
            None => self.gh.channel_b_release(channel).await?,
        };
        // Channel updates are idempotent: a channel target that is
        // already the active engine has nothing to fetch or retire.
        // Explicit tag pins keep their install semantics (repair lane).
        if tag.is_none()
            && let Some(row) = self.active_row_if_tag(&release.tag_name)?
        {
            tracing::info!(
                "channel target {} is already the active engine - skipping the download",
                release.tag_name
            );
            return Ok(row);
        }
        if let Some(row) = self.maybe_cuda_overlay(&release, tag.is_some()).await? {
            return Ok(row);
        }
        // Channel automation never benefits from the standard (Vulkan)
        // lane while the keep-CUDA guard holds - explicit tag pins
        // still download so `blazar engine use <tag>` can reach them.
        if tag.is_none()
            && let Some(row) = self.try_keep_cuda_skip(&release.tag_name, system_vendor_hint())?
        {
            return Ok(row);
        }
        self.install_with_retries(release, retry_delay).await
    }

    /// Install an already-resolved release (single-fetch entry for callers
    /// that needed the `GhRelease` up front, e.g. downgrade gating).
    pub async fn update_resolved(&self, release: GhRelease, exact_pin: bool) -> Result<EngineRow> {
        self.update_resolved_with_vendor(release, system_vendor_hint(), exact_pin)
            .await
    }

    /// Read-only dry-run of the update lane for `engine update --check`:
    /// resolves exactly what an update WOULD target - the derived CUDA
    /// overlay tag and the prebuilt asset this box would install -
    /// without downloading, installing, or writing anything. The guards
    /// mirror `maybe_cuda_overlay` so the dry-run and the real lane can
    /// never disagree about applicability.
    pub async fn check_lane(&self, release: &GhRelease, exact_pin: bool) -> Result<LaneCheck> {
        let mut out = LaneCheck {
            target_tag: release.tag_name.clone(),
            upstream_cuda: None,
            upstream_cuda_tag: None,
            overlay_tag: None,
            cuda_asset: None,
            newest_cuda: None,
            driver_cuda: None,
        };
        // Same arch universe as the install-time lane (x64/arm64 linux).
        let arch = match std::env::consts::ARCH {
            "x86_64" => "x64",
            "aarch64" => "arm64",
            _ => "",
        };
        if (self.asset_override != "auto" && !self.asset_override.is_empty())
            || std::env::consts::OS != "linux"
            || arch.is_empty()
            || system_vendor_hint() != manifest::Vendor::Nvidia
        {
            return Ok(out); // standard asset lane; no CUDA story to report
        }
        let Some(number) = gh::btag_number(&release.tag_name) else {
            return Ok(out); // non-b upstream tags never have overlays
        };
        let (driver_cuda, cc) = build::nvidia_gpu_facts().await;
        // Compute capability (8,9) -> sm 89, same as install_cuda_overlay_tag.
        let sm = cc.map(|(maj, min)| maj * 10 + min);
        out.driver_cuda = driver_cuda;
        let Some(dc) = driver_cuda else {
            return Ok(out);
        };
        if dc.0 < 12 {
            return Ok(out);
        }
        // Lane 1 report: the SAME helper the install lane uses (own
        // asset, else scan-back for the newest release that ships one -
        // never behind an exact pin).
        let lane = CudaLane {
            driver_cuda: dc,
            sm,
            arch,
            number,
        };
        if let Some((asset_release, pick)) =
            self.upstream_cuda_pick(release, &lane, exact_pin).await
        {
            out.upstream_cuda = Some(pick);
            out.upstream_cuda_tag = Some(asset_release.tag_name.clone());
        }
        // Overlay lanes are self-hosted-only (BLAZAR_ENGINE_REPO); with
        // no overlay configured the report stops at the upstream pick.
        if let Some(repo) = gh::engine_overlay_repo() {
            let overlay_tag = format!("b{number}-cuda");
            out.overlay_tag = Some(overlay_tag.clone());
            if let Ok(overlay) = self.gh.release_by_tag_repo(&repo, &overlay_tag).await {
                out.cuda_asset = gh::resolve_cuda_asset(&overlay, dc, sm, arch);
                out.newest_cuda = gh::newest_asset_cuda(&overlay);
            }
            // A missing overlay release stays overlay_tag=Some + asset=None:
            // the CLI reports the publish lag instead of pretending the
            // lane was evaluated.
        }
        Ok(out)
    }

    /// `update_resolved` with an injectable vendor hint so the keep-CUDA
    /// skip is deterministically testable on any box (same injection
    /// pattern as `register_engine_with_vendor`). `exact_pin`: the
    /// release came from a user-pinned tag - the overlay-lag fallback
    /// must not swap an exact pin for an older build.
    pub async fn update_resolved_with_vendor(
        &self,
        release: GhRelease,
        vendor_hint: manifest::Vendor,
        exact_pin: bool,
    ) -> Result<EngineRow> {
        // Same-tag idempotency: an update that resolved to the
        // already-active engine must not retire + re-download it. Exact
        // pins stay on the install path - re-install is the point.
        if !exact_pin && let Some(row) = self.active_row_if_tag(&release.tag_name)? {
            tracing::info!(
                "target {} is already the active engine - skipping the download",
                release.tag_name
            );
            return Ok(row);
        }
        if let Some(row) = self.maybe_cuda_overlay(&release, exact_pin).await? {
            return Ok(row);
        }
        if let Some(row) = self.try_keep_cuda_skip(&release.tag_name, vendor_hint)? {
            return Ok(row);
        }
        self.install_with_retries(release, ASSET_UPLOAD_RETRY_DELAY)
            .await
    }

    /// When `keep_cuda_skip_pred` holds, skip the standard asset lane and
    /// return the kept-active CUDA row instead of downloading an engine
    /// that would register dormant.
    fn try_keep_cuda_skip(
        &self,
        release_tag: &str,
        vendor: manifest::Vendor,
    ) -> Result<Option<EngineRow>> {
        let Some(active) = Store::open(&self.dirs)?.active_engine()? else {
            return Ok(None);
        };
        if !keep_cuda_skip_pred(
            Some(&active),
            vendor,
            std::env::consts::OS,
            std::env::consts::ARCH,
            &self.asset_override,
        ) {
            return Ok(None);
        }
        tracing::warn!(
            "NVIDIA box with active CUDA engine {} - skipped the standard (Vulkan) asset \
             download for {release_tag}: the keep-CUDA guard would leave it dormant. Refresh \
             the CUDA lane with `blazar engine build cuda`, or pin engine_asset \
             = \"ubuntu-vulkan-x64\" in config.toml to force the Vulkan lane",
            active.tag
        );
        Ok(Some(active))
    }

    /// Same-tag idempotency for the update lanes: when the release an
    /// update resolved to is ALREADY the active engine, return it
    /// instead of retiring and re-downloading the identical build.
    /// Exact tag pins are exempt - they are the repair lane
    /// (`blazar engine install <tag>` re-installs on purpose).
    fn active_row_if_tag(&self, tag: &str) -> Result<Option<EngineRow>> {
        let Some(active) = Store::open(&self.dirs)?.active_engine()? else {
            return Ok(None);
        };
        // Asset lanes stamp suffixes onto installed tags (b11339-cuda
        // from the b11339 channel release): compare by build number so
        // an already-current engine is skipped instead of re-downloaded.
        Ok(same_build(&active.tag, tag).then_some(active))
    }

    /// Direct install of an overlay `bNNNN-cuda` tag the user pinned
    /// explicitly (`blazar engine install b10896-cuda`).
    async fn install_cuda_overlay_tag(&self, tag: &str) -> Result<EngineRow> {
        let Some(repo) = gh::engine_overlay_repo() else {
            bail!(
                "{tag} looks like a self-hosted overlay tag, but no overlay \
                 repo is configured - set {} to the repo publishing \
                 bNNNN-cuda releases. The default channel serves upstream's \
                 official CUDA assets via: blazar engine update",
                gh::ENGINE_OVERLAY_REPO_ENV
            );
        };
        let release = self
            .gh
            .release_by_tag_repo(&repo, tag)
            .await
            .with_context(|| {
                format!(
                    "overlay release {tag} not found in {repo}; the repo's engine-cuda \
                     workflow publishes bNNNN-cuda releases (set {} to point at a fork)",
                    gh::ENGINE_OVERLAY_REPO_ENV
                )
            })?;
        let (driver_cuda, cc) = build::nvidia_gpu_facts().await;
        // Compute capability (8,9) -> sm 89 for the per-arch asset rank.
        let sm = cc.map(|(maj, min)| maj * 10 + min);
        let Some(driver_cuda) = driver_cuda else {
            return Err(anyhow!(
                "cannot select a CUDA overlay asset: no NVIDIA driver CUDA \
                 capability probed (nvidia-smi absent or failed)"
            ));
        };
        let arch = match std::env::consts::ARCH {
            "x86_64" => "x64",
            "aarch64" => "arm64",
            other => {
                return Err(anyhow!(
                    "no CUDA overlay asset for CPU arch {other} (prebuilt lane \
                     publishes x64 and arm64 only) - `blazar engine build cuda` \
                     compiles locally"
                ));
            }
        };
        let pick = gh::resolve_cuda_asset(&release, driver_cuda, sm, arch)
            .ok_or_else(|| anyhow!("no driver-runnable CUDA asset in overlay release {tag}"))?;
        self.install_picked(&release, &pick, None)
            .await
            .with_context(|| format!("install overlay {tag} asset {}", pick.label))
    }

    /// Prebuilt CUDA lane: when this machine is Linux-NVIDIA (x64 or
    /// arm64) with a CUDA-capable driver, prefer a prebuilt CUDA engine
    /// over the Vulkan asset (~4% decode uplift). Chain, first wins:
    /// (1) upstream official ubuntu-cuda asset from the SAME release
    /// (generic SASS + CPU dispatch - runs on nearly every box, needs
    /// a system CUDA runtime or the cudart companion; falls back to a
    /// scan-back for the newest release that ships one), (2) a
    /// self-hosted `bNNNN-cuda` overlay for the same tag when
    /// `BLAZAR_ENGINE_REPO` points at one (sm-slim SASS, bundled
    /// cudart), (3) the newest published overlay build (overlay-lag
    /// fallback), else the Vulkan universal fallback. Any miss - asset
    /// absent, not runnable, overlay unset - is a quiet return to the
    /// next lane; the project publishes no overlay of its own.
    async fn maybe_cuda_overlay(
        &self,
        release: &GhRelease,
        exact_pin: bool,
    ) -> Result<Option<EngineRow>> {
        if self.asset_override != "auto" && !self.asset_override.is_empty() {
            return Ok(None); // explicit asset pin wins over every heuristic
        }
        if std::env::consts::OS != "linux" {
            return Ok(None); // upstream/overlay CUDA assets are linux-only tarballs
        }
        // Upstream names its assets ...-cuda-{X.Y}-{arch}.tar.gz with
        // arch in {x64, arm64}; keep the box's own lane.
        let arch = if std::env::consts::ARCH == "aarch64" {
            "arm64"
        } else if std::env::consts::ARCH == "x86_64" {
            "x64"
        } else {
            return Ok(None); // no upstream CUDA asset for this CPU arch
        };
        if system_vendor_hint() != manifest::Vendor::Nvidia {
            return Ok(None);
        }
        let repo = gh::engine_overlay_repo();
        let Some(number) = gh::btag_number(&release.tag_name) else {
            return Ok(None); // non-b upstream tags never have overlays
        };
        let (driver_cuda, cc) = build::nvidia_gpu_facts().await;
        // Compute capability (8,9) -> sm 89 for the per-arch asset rank.
        let sm = cc.map(|(maj, min)| maj * 10 + min);
        let Some(driver_cuda) = driver_cuda else {
            tracing::warn!(
                "NVIDIA GPU present but nvidia-smi printed no CUDA driver level \
                 (neither `CUDA UMD Version:` nor `CUDA Version:` - most often a \
                 driver install awaiting a reboot); staying on the Vulkan lane - \
                 after a driver install, reboot then run: blazar engine update"
            );
            return Ok(None);
        };
        if driver_cuda.0 < 12 {
            tracing::warn!(
                "driver CUDA {}.{} predates CUDA 12 - the prebuilt CUDA lane \
                 is never eligible for it; staying on the Vulkan lane",
                driver_cuda.0,
                driver_cuda.1
            );
            return Ok(None);
        }
        let lane = CudaLane {
            driver_cuda,
            sm,
            arch,
            number,
        };
        // Lane 1 - upstream official CUDA (same tag, driver-capped,
        // generic SASS + CPU dispatch). Falls through to the overlay on
        // a decline or a probe-class failure; infra errors propagate.
        if let Some(row) = self
            .upstream_lane_or_none(release, &lane, exact_pin)
            .await?
        {
            return Ok(Some(row));
        }
        // Overlay lanes are self-hosted-only: with BLAZAR_ENGINE_REPO
        // unset there is nothing to probe - the Vulkan lane follows
        // (the caller narrates that drop).
        let Some(repo) = repo else {
            return Ok(None);
        };
        let overlay_tag = format!("b{}-cuda", lane.number);
        let overlay = match self.gh.release_by_tag_repo(&repo, &overlay_tag).await {
            Ok(r) => r,
            Err(e) => {
                // Overlay-lag fallback: a channel update must never shunt
                // an NVIDIA user into the hour-class source lane just
                // because the overlay has not published the brand-new tag
                // yet - install the newest PUBLISHED build instead.
                tracing::warn!(
                    "no CUDA overlay release {overlay_tag} in {repo} yet \
                     ({e:#}) - probing published overlay builds as a fallback"
                );
                if let Some(row) = self
                    .overlay_lag_or_none(&overlay_tag, exact_pin, &lane, &release.tag_name)
                    .await?
                {
                    return Ok(Some(row));
                }
                tracing::warn!(
                    "overlay fallback found nothing runnable; using the \
                     Vulkan lane this update. Local CUDA for THIS driver: \
                     blazar engine build cuda"
                );
                return Ok(None);
            }
        };
        if let Some(pick) = gh::resolve_cuda_asset(&overlay, lane.driver_cuda, lane.sm, lane.arch) {
            self.install_same_tag_overlay(&overlay, &overlay_tag, &pick, &repo)
                .await
        } else {
            let need = gh::newest_asset_cuda(&overlay)
                .map_or_else(|| "unknown".into(), |(a, b)| format!("{a}.{b}"));
            tracing::warn!(
                "CUDA overlay {overlay_tag} needs CUDA {need}; this driver \
                 runs {}.{} - staying on the Vulkan lane. Options: blazar \
                 engine build cuda (builds locally for THIS driver), or pin \
                 an older overlay tag: blazar engine install b<N>-cuda",
                lane.driver_cuda.0,
                lane.driver_cuda.1
            );
            Ok(None)
        }
    }

    /// Lane 2 - the same-tag overlay asset. A probe-class failure
    /// (SIGILL-class baseline mismatch) means this box cannot run the
    /// overlay build: fall to the Vulkan lane instead of failing the
    /// whole update. Infra errors still propagate.
    async fn install_same_tag_overlay(
        &self,
        overlay: &GhRelease,
        overlay_tag: &str,
        pick: &gh::AssetPick,
        repo: &str,
    ) -> Result<Option<EngineRow>> {
        tracing::info!(
            "installing prebuilt CUDA engine from {repo} {overlay_tag} ({})",
            pick.label
        );
        match self.install_picked(overlay, pick, None).await {
            Ok(row) => Ok(Some(row)),
            Err(e) if is_probe_failure(&e) => {
                tracing::warn!(
                    "overlay CUDA asset {overlay_tag}/{} unusable on \
                     this machine ({e:#}) - using the Vulkan lane this \
                     update; `blazar engine build cuda` compiles a \
                     local build for this exact CPU",
                    pick.label
                );
                Ok(None)
            }
            Err(e) => Err(e).with_context(|| format!("install overlay {overlay_tag}")),
        }
    }

    /// Lane 1 of the prebuilt chain: try the upstream release's own
    /// official ubuntu-cuda asset before any overlay probe. `None`
    /// means the lane declined or the binary proved unusable here -
    /// the overlay lanes are the next resort; hard errors propagate.
    async fn upstream_lane_or_none(
        &self,
        release: &GhRelease,
        lane: &CudaLane,
        exact_pin: bool,
    ) -> Result<Option<EngineRow>> {
        let Some((asset_release, pick)) = self.upstream_cuda_pick(release, lane, exact_pin).await
        else {
            return Ok(None);
        };
        match self.install_upstream_cuda(&asset_release, &pick).await {
            Ok(Some(row)) => Ok(Some(row)),
            // lane politely declined (no companion) - try overlay
            Ok(None) => Ok(None),
            Err(e) if is_probe_failure(&e) => {
                tracing::warn!(
                    "upstream CUDA asset {} unusable on this machine \
                     ({e:#}) - trying the overlay lane",
                    pick.label
                );
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// The lane-1 asset choice, shared by the install lane and the
    /// `--check` dry-run so they can never disagree: the release's own
    /// ubuntu-cuda asset, else (auto updates only - never an exact pin)
    /// the newest release at or behind the channel target that ships
    /// one. Roughly two thirds of upstream releases carry no ubuntu-cuda
    /// assets; without the scan an asset-less channel target would punt
    /// CUDA users to the sm-slim overlay or Vulkan for no reason.
    async fn upstream_cuda_pick(
        &self,
        release: &GhRelease,
        lane: &CudaLane,
        exact_pin: bool,
    ) -> Option<(GhRelease, gh::AssetPick)> {
        if let Some(pick) = gh::resolve_cuda_asset(release, lane.driver_cuda, lane.sm, lane.arch) {
            return Some((release.clone(), pick));
        }
        if exact_pin {
            return None; // a pinned tag must not silently become an older build
        }
        let releases = match self.gh.list_releases_repo(gh::LLAMA_CPP_REPO).await {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(
                    "cannot list {} for the upstream-asset scan-back \
                     ({e:#}) - continuing on the overlay lanes",
                    gh::LLAMA_CPP_REPO
                );
                return None;
            }
        };
        if let Some(cand) = scanback_release(&releases, lane) {
            let pick = gh::resolve_cuda_asset(cand, lane.driver_cuda, lane.sm, lane.arch)
                .expect("scanback only returns releases that resolve");
            tracing::info!(
                "channel release {} ships no ubuntu-cuda asset for this \
                 driver/arch - using upstream {} ({}) instead",
                release.tag_name,
                cand.tag_name,
                pick.label
            );
            return Some((cand.clone(), pick));
        }
        None
    }

    /// The overlay-lag arm of [`EngineManager::maybe_cuda_overlay`]:
    /// when the same-tag overlay release is missing, run the lag
    /// fallback (never for an exact pin - a user-pinned tag must not be
    /// silently swapped for an older build) and narrate each outcome.
    /// `Some(row)` = a lag lane resolved the update; `None` = fall
    /// through to the Vulkan warn.
    async fn overlay_lag_or_none(
        &self,
        overlay_tag: &str,
        exact_pin: bool,
        lane: &CudaLane,
        target_tag: &str,
    ) -> Result<Option<EngineRow>> {
        if exact_pin {
            return Ok(None);
        }
        let lag = match self.overlay_lag_fallback(lane).await {
            Ok(outcome) => outcome,
            // Same contract as the same-tag overlay arm: a probe-class
            // failure (the lagged overlay's sm-slim baseline does not
            // run on this CPU) falls through to Vulkan, not a dead end.
            Err(e) if is_probe_failure(&e) => {
                tracing::warn!(
                    "lagged overlay CUDA asset unusable on this machine \
                     ({e:#}) - using the Vulkan lane this update; \
                     `blazar engine build cuda` compiles a local build \
                     for this exact CPU"
                );
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        match lag {
            LagOutcome::Installed(row) => Ok(Some(row)),
            LagOutcome::AlreadyActive(row) => {
                tracing::warn!(
                    "overlay hasn't published {overlay_tag} yet; \
                     newest published CUDA build {} is already active - rerun \
                     `blazar engine update` after the overlay publishes, or run \
                     `blazar engine build cuda` to compile {target_tag} locally now",
                    row.tag
                );
                Ok(Some(row))
            }
            LagOutcome::NothingRunnable => Ok(None), // Vulkan warn is truthful
        }
    }

    /// Lane 1 of the prebuilt chain: install the upstream release's
    /// official ubuntu-cuda asset under a local `bNNNN-cuda` tag
    /// (same lane separation, keep-CUDA guard, and prune semantics).
    /// Skips (returns `Ok(None)`) when the system lacks the CUDA runtime
    /// for the pick's major AND the release ships no cudart companion -
    /// better a quiet lane decline than a guaranteed-dead 168 MB
    /// download. The cudart companion extracts beside the binaries;
    /// RUNPATH=$ORIGIN resolves it with zero env wiring.
    async fn install_upstream_cuda(
        &self,
        release: &GhRelease,
        pick: &gh::AssetPick,
    ) -> Result<Option<EngineRow>> {
        // AssetPick::label is `ubuntu-cuda-{major.minor}-{arch}` - the
        // major decides which runtime libs must be present.
        let cuda_major = pick
            .label
            .split_once("ubuntu-cuda-")
            .and_then(|(_, rest)| rest.split('.').next().map(str::to_owned))
            .and_then(|m| m.parse::<u32>().ok());
        let Some(cuda_major) = cuda_major else {
            tracing::warn!(
                "cannot parse CUDA major from asset label {} - skipping the \
                 upstream CUDA lane this update",
                pick.label
            );
            return Ok(None);
        };
        let runtime_present = build::system_cuda_runtime_complete(cuda_major).await;
        let companion = gh::resolve_cudart_companion(release, pick);
        if companion.is_none() && !runtime_present {
            tracing::warn!(
                "system lacks the CUDA {} runtime and release {} ships no \
                 cudart companion for {} - skipping the upstream CUDA lane \
                 (overlay bundles its own runtime)",
                cuda_major,
                release.tag_name,
                pick.label
            );
            return Ok(None);
        }
        // Register under the overlay tag so the row lands in the CUDA
        // lane (is_cuda_build, keep-CUDA guard, one-per-lane prune) -
        // install_picked finds the asset by pick.name, so the cloned
        // release with a rewritten tag resolves identically.
        let mut cuda_release = release.clone();
        if !cuda_release.tag_name.ends_with("-cuda") {
            cuda_release.tag_name = format!("{}-cuda", cuda_release.tag_name);
        }
        // Same-tag idempotency: the derived overlay tag is already the
        // active engine - this update resolved to what is running.
        if let Some(row) = self.active_row_if_tag(&cuda_release.tag_name)? {
            tracing::info!(
                "upstream CUDA target {} is already the active engine - skipping the download",
                cuda_release.tag_name
            );
            return Ok(Some(row));
        }
        tracing::info!(
            "installing upstream CUDA engine {} ({}){}",
            cuda_release.tag_name,
            pick.label,
            if companion.is_some() {
                " + cudart companion"
            } else {
                " (system runtime)"
            }
        );
        let row = self
            .install_picked(&cuda_release, pick, companion.as_ref())
            .await
            .with_context(|| format!("install upstream {}", cuda_release.tag_name))?;
        Ok(Some(row))
    }

    /// Overlay-lag fallback for channel updates: the channel target is
    /// not published in the overlay yet, so install the newest PUBLISHED
    /// overlay build the driver can run - never newer than the target,
    /// never the already-active tag (no reinstall churn). A
    /// minutes-class download beats the hour-class source lane while
    /// the overlay catches up.
    ///
    /// The outcome is tri-state so the caller narrates each arm
    /// distinctly: "newest published build is already active" used to
    /// collapse into `None` and read as "found nothing runnable",
    /// printing a Vulkan-lane switch the keep-CUDA guard then
    /// cancelled - three contradictory decisions in one run.
    async fn overlay_lag_fallback(&self, lane: &CudaLane) -> Result<LagOutcome> {
        let Some(repo) = gh::engine_overlay_repo() else {
            return Ok(LagOutcome::NothingRunnable);
        };
        let releases = match self.gh.list_releases_repo(&repo).await {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!("overlay fallback probe of {repo} failed: {e:#}");
                return Ok(LagOutcome::NothingRunnable);
            }
        };
        let Some(pick_rel) = gh::newest_runnable_overlay(
            &releases,
            lane.driver_cuda,
            lane.sm,
            lane.number,
            lane.arch,
        ) else {
            return Ok(LagOutcome::NothingRunnable);
        };
        if let Some(row) = Store::open(&self.dirs)?.active_engine()?
            && row.tag == pick_rel.tag_name
        {
            tracing::info!(
                "newest runnable overlay build {} is already active",
                pick_rel.tag_name
            );
            return Ok(LagOutcome::AlreadyActive(row));
        }
        let Some(pick) = gh::resolve_cuda_asset(pick_rel, lane.driver_cuda, lane.sm, lane.arch)
        else {
            return Ok(LagOutcome::NothingRunnable); // consistency guard; selection pre-filtered
        };
        let behind = lane
            .number
            .saturating_sub(gh::btag_number(&pick_rel.tag_name).unwrap_or(0));
        tracing::warn!(
            "overlay lags the channel target by {behind} build(s): installing \
             published {} instead ({} asset)",
            pick_rel.tag_name,
            pick.label
        );
        let row = self
            .install_picked(pick_rel, &pick, None)
            .await
            .with_context(|| format!("install overlay fallback {}", pick_rel.tag_name))?;
        Ok(LagOutcome::Installed(row))
    }

    /// Fresh-asset retry loop shared by every update entry point.
    async fn install_with_retries(
        &self,
        mut release: GhRelease,
        retry_delay: std::time::Duration,
    ) -> Result<EngineRow> {
        let tag_name = release.tag_name.clone();
        // Attempt-0 mirror-lag hardening (the fresh-release retry loop
        // below re-fetches per attempt anyway): the first pick must
        // not trust the paginated listing's asset list wholesale - that
        // surface has served asset lists contradicting the per-tag API
        // (observed live 2026-11-08 during the sd.cpp builder-distro
        // diagnosis). The authoritative per-tag row wins; on fetch
        // failure the listing row stands and download + probe still
        // validate the pick.
        release = self.gh.authoritative_release(release).await;
        for attempt in 0..=ASSET_UPLOAD_RETRY_ATTEMPTS {
            match self.pick(&release).await? {
                Some(pick) => {
                    // A Windows CUDA build dlopens cudart/cublas DLLs that
                    // Windows never ships system-wide - no companion means
                    // a guaranteed probe failure, so name it up front
                    // instead of shipping a 150+ MiB corpse.
                    let companion = if std::env::consts::OS == "windows"
                        && pick.label.starts_with("win-cuda")
                    {
                        let comp = gh::resolve_cudart_companion(&release, &pick);
                        if comp.is_none() {
                            return Err(anyhow!(
                                "release {tag_name} ships {} but no cudart \
                                 companion - the DLLs are not system-provided on \
                                 Windows and the engine cannot boot; pin an older \
                                 release or use the Vulkan lane (blazar engine \
                                 install <tag> after `blazar config set \
                                 engine_asset win-vulkan-x64`)",
                                pick.label
                            ));
                        }
                        tracing::info!(
                            "queuing cudart companion for {} - Windows never \
                             ships the CUDA DLLs system-wide",
                            pick.label
                        );
                        comp
                    } else {
                        None
                    };
                    let last = attempt == ASSET_UPLOAD_RETRY_ATTEMPTS;
                    if pick.cpu_fallback && release_is_fresh(&release) && !last {
                        // Fresh release: the GPU asset is probably still
                        // uploading. Wait for it instead of degrading now.
                        tracing::warn!(
                            "release {} is fresh and its GPU asset is not up yet; \
                             waiting {:?} for the upload (attempt {}/{})",
                            tag_name,
                            retry_delay,
                            attempt + 1,
                            ASSET_UPLOAD_RETRY_ATTEMPTS + 1
                        );
                        tokio::time::sleep(retry_delay).await;
                        release = self.gh.release_by_tag(&tag_name).await?;
                        continue;
                    }
                    if pick.cpu_fallback {
                        tracing::warn!(
                            "no GPU asset for this machine in release {}; installed the \
                             CPU build ({}) instead - re-run `blazar engine update` \
                             later to pick up the GPU build",
                            tag_name,
                            pick.label
                        );
                    }
                    return self
                        .install_picked(&release, &pick, companion.as_ref())
                        .await
                        .with_context(|| format!("install {tag_name} asset {}", pick.label));
                }
                None if release_is_fresh(&release) && attempt < ASSET_UPLOAD_RETRY_ATTEMPTS => {
                    tracing::warn!(
                        "release {} published moments ago and its assets are still \
                         uploading; waiting {:?} (attempt {}/{})",
                        tag_name,
                        retry_delay,
                        attempt + 1,
                        ASSET_UPLOAD_RETRY_ATTEMPTS + 1
                    );
                    tokio::time::sleep(retry_delay).await;
                    release = self.gh.release_by_tag(&tag_name).await?;
                }
                None => {
                    return Err(anyhow!(
                        "no usable asset for {}/{} in release {} (assets may still be \
                         uploading; retry in a minute). available: {}",
                        std::env::consts::OS,
                        std::env::consts::ARCH,
                        tag_name,
                        release
                            .assets
                            .iter()
                            .map(|a| a.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            }
        }
        unreachable!("retry loop always returns or errors")
    }

    /// Resolve the asset for this machine: explicit `engine_asset`
    /// override first (exact name, teaching error on miss), then the
    /// auto matrix against the release's actual assets. On the Windows
    /// NVIDIA lane the driver's CUDA ceiling caps the win-cuda version
    /// choice (a newer prebuilt cannot start); Linux-NVIDIA never lands
    /// here with a CUDA asset - the upstream/overlay chain in
    /// `maybe_cuda_overlay` owns that decision.
    async fn pick(&self, release: &GhRelease) -> Result<Option<gh::AssetPick>> {
        if self.asset_override != "auto" && !self.asset_override.is_empty() {
            let name = gh::asset_filename(&release.tag_name, &self.asset_override);
            if release.assets.iter().any(|a| a.name == name) {
                return Ok(Some(gh::AssetPick {
                    name,
                    label: self.asset_override.clone(),
                    cpu_fallback: false,
                }));
            }
            return Err(anyhow!(
                "asset {} not present in release {}; available: {}",
                name,
                release.tag_name,
                release
                    .assets
                    .iter()
                    .map(|a| a.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let vendor = system_vendor_hint();
        // No runtime names the vendor. That is also what an AMD or Intel
        // card without ROCm or oneAPI looks like, and the Vulkan build
        // serves such a card: ask the loader before falling back to CPU.
        // Only a discrete card counts; an integrated-only host keeps the
        // CPU build.
        let vulkan_device =
            vendor == manifest::Vendor::Other && crate::gpu_census::vulkan_discrete_gpu_present();
        if vulkan_device {
            tracing::info!(
                "no vendor GPU runtime is installed but Vulkan enumerates a discrete GPU: picking the Vulkan build"
            );
        }
        let driver_cuda = if os == "windows" && vendor == manifest::Vendor::Nvidia {
            let (driver_cuda, _) = build::nvidia_gpu_facts().await;
            if driver_cuda.is_none() {
                tracing::warn!(
                    "NVIDIA GPU present but the driver's CUDA ceiling could not \
                     be probed (nvidia-smi missing or unparsable); picking the \
                     newest win-cuda asset uncapped - install the driver's \
                     nvidia-smi or pin an older release if the probe fails"
                );
            }
            driver_cuda
        } else {
            None
        };
        Ok(gh::resolve_asset(
            release,
            os,
            arch,
            Some(vendor),
            driver_cuda,
            vulkan_device,
        ))
    }

    /// Download, verify, extract, then register (probe + store +
    /// activate + prune). `companion` is the optional cudart runtime
    /// archive (upstream splits the CUDA runtime out of the main
    /// tarball): downloaded after the main extract and flattened into
    /// the server binary's dir - the binaries carry RUNPATH=$ORIGIN
    /// (verified b11011), so libs beside the binary resolve with no env
    /// wiring, and Windows resolves DLLs from the exe dir natively.
    pub async fn install_picked(
        &self,
        release: &GhRelease,
        pick: &gh::AssetPick,
        companion: Option<&gh::GhAsset>,
    ) -> Result<EngineRow> {
        let asset = release
            .assets
            .iter()
            .find(|a| a.name == pick.name)
            .ok_or_else(|| {
                anyhow!(
                    "asset {} missing from release {}",
                    pick.name,
                    release.tag_name
                )
            })?;
        let digest = asset
            .digest
            .clone()
            .and_then(|d| d.strip_prefix("sha256:").map(str::to_string))
            .unwrap_or_else(|| "unverified".into());
        // F87: stream to disk - llama.cpp release assets reach ~400 MB
        // and must not be buffered whole in RAM (the mistralrs lane has
        // streamed since day one). F88 + rollback: a failed download or
        // extract restores the previously installed engine instead of
        // orphaning a half-populated dir.
        let tag = release.tag_name.clone();
        let pick_name = pick.name.clone();
        let pick_label = pick.label.clone();
        let row = self
            .install_with_rollback(
                &tag,
                &pick_label,
                &digest,
                EngineKind::LlamaCpp,
                |dir| async move {
                    std::fs::create_dir_all(&dir)?;
                    let archive = dir.join(&pick_name);
                    self.gh.download_asset_file(asset, &archive).await?;
                    let extracted = extract_archive_file(&archive, &dir, &pick_name);
                    std::fs::remove_file(&archive).context("remove downloaded archive")?;
                    extracted?;
                    if let Some(comp) = companion {
                        let comp_size = comp
                            .size
                            .map_or_else(String::new, |b| format!(" ({} MiB)", b / 1_048_576));
                        tracing::info!(
                            "downloading CUDA runtime companion {}{} - the system lacks \
                         the runtime for this build and the binary dlopens it at boot",
                            comp.name,
                            comp_size
                        );
                        let comp_archive = dir.join(&comp.name);
                        self.gh.download_asset_file(comp, &comp_archive).await?;
                        let scratch = dir.join("cudart-incoming");
                        std::fs::create_dir_all(&scratch).context("stage companion extract")?;
                        let comp_extracted =
                            extract_archive_file(&comp_archive, &scratch, &comp.name);
                        let _ = std::fs::remove_file(&comp_archive);
                        let merged = comp_extracted.and_then(|()| {
                            let server = find_server(&dir).map_err(|e| {
                                e.context(ENGINE_PROBE_FAILED)
                                    .context("companion merge needs the server binary location")
                            })?;
                            let bin_dir = server
                                .parent()
                                .ok_or_else(|| {
                                    anyhow!("server path {} has no parent", server.display())
                                })?
                                .to_path_buf();
                            flatten_payload_into(&scratch, &bin_dir)
                        });
                        let _ = std::fs::remove_dir_all(&scratch);
                        merged?;
                    }
                    Ok(())
                },
            )
            .await?;
        // The lane is installed: note where its archive came from, so a
        // repair can fetch it again. A note that fails costs that later
        // repair its archive, never this install.
        let archives: Vec<&gh::GhAsset> = std::iter::once(asset).chain(companion).collect();
        if let Err(e) = Store::open(&self.dirs)
            .map_err(anyhow::Error::from)
            .and_then(|store| record_archive_assets(&store, &tag, &archives))
        {
            tracing::warn!(
                "record the archives {tag} was installed from: {e:#} - a later repair \
                 cannot fetch the lane's archive again"
            );
        }
        Ok(row)
    }

    /// Install one mistralrs release asset. Same shape as
    /// `install_picked` but file-streamed (CUDA assets are GiB-class)
    /// and registered as the mistralrs engine kind.
    /// Install a release asset already resolved by name (mistral.rs
    /// picks carry exact names; sd.cpp resolves by sha-embedding
    /// patterns and calls [`Self::install_picked_asset`] directly).
    pub async fn install_picked_mistralrs(
        &self,
        release: &GhRelease,
        pick: &gh::AssetPick,
    ) -> Result<EngineRow> {
        let asset = release
            .assets
            .iter()
            .find(|a| a.name == pick.name)
            .ok_or_else(|| {
                anyhow!(
                    "asset {} missing from release {}",
                    pick.name,
                    release.tag_name
                )
            })?;
        self.install_picked_asset(
            release,
            asset,
            &pick.label,
            pick.cpu_fallback,
            EngineKind::MistralRs,
        )
        .await
    }

    /// Shared download-extract-register tail for prebuilt release
    /// assets (mistral.rs tarballs, sd.cpp zips). Digest comes from the
    /// release metadata when GitHub publishes one; rollback and the
    /// register/probe tail are [`Self::install_with_rollback`]'s.
    pub async fn install_picked_asset(
        &self,
        release: &GhRelease,
        asset: &gh::GhAsset,
        label: &str,
        cpu_fallback: bool,
        kind: EngineKind,
    ) -> Result<EngineRow> {
        let digest = asset
            .digest
            .clone()
            .and_then(|d| d.strip_prefix("sha256:").map(str::to_string))
            .unwrap_or_else(|| "unverified".into());
        let tag = release.tag_name.clone();
        let asset_name = asset.name.clone();
        let row = self
            .install_with_rollback(&tag, label, &digest, kind, |dir| async move {
                std::fs::create_dir_all(&dir)?;
                let archive = dir.join(&asset_name);
                self.gh.download_asset_file(asset, &archive).await?;
                let extracted = extract_archive_file(&archive, &dir, &asset_name);
                std::fs::remove_file(&archive).context("remove downloaded archive")?;
                extracted?;
                if cpu_fallback {
                    tracing::warn!(
                        "installed the CPU fallback asset {asset_name} - no GPU-qualified \
                     prebuilt matched this machine; expect CPU-only speed",
                    );
                }
                Ok(())
            })
            .await?;
        if let Err(e) = Store::open(&self.dirs)
            .map_err(anyhow::Error::from)
            .and_then(|store| record_archive_assets(&store, &tag, &[asset]))
        {
            tracing::warn!(
                "record the archive {tag} was installed from: {e:#} - a later repair \
                 cannot fetch the lane's archive again"
            );
        }
        Ok(row)
    }

    /// Install a sglang engine: venv + pip + shim under
    /// `engines/sglang-<version>`, then the shared register/probe tail.
    /// `version = None` resolves to `PyPI`'s latest (engines stay current
    /// unless explicitly pinned), falling back to
    /// [`sglang_install::SGLANG_FALLBACK_VERSION`] - the last verified
    /// release - when the registry is unreachable or answers with a tag
    /// this lane cannot install.
    /// `extras` are verbatim pip specs layered onto the venv after the
    /// base install (sglang plugins, e.g. the `DSpine` drafter) - the
    /// temporary-bridge lane: when upstream merges the capability the
    /// same install without `extras` serves it natively.
    /// F88: every failure path after dir creation removes the dir.
    pub async fn install_sglang(
        &self,
        version: Option<&str>,
        extras: &[String],
    ) -> Result<EngineRow> {
        if !cfg!(target_os = "linux") {
            anyhow::bail!(
                "sglang upstream supports Linux (CUDA/ROCm) only; {} is not \
                 installable here - llamacpp (default) and mistralrs serve \
                 Windows/macOS",
                std::env::consts::OS
            );
        }
        let version = match version {
            Some(v) => v.to_string(),
            None => {
                latest_or_fallback(
                    "sglang",
                    sglang_install::pypi_latest_sglang(),
                    sglang_install::SGLANG_FALLBACK_VERSION,
                )
                .await
            }
        };
        // Reject malformed pins early: the tag IS the version string that
        // probe_sglang's semver parse and pip both consume.
        if version.is_empty() || !version.chars().all(|c| c.is_ascii_digit() || c == '.') {
            anyhow::bail!("sglang version must be dotted digits (e.g. 0.5.19), got {version:?}");
        }
        if extras.iter().any(|s| s.trim().is_empty()) {
            anyhow::bail!("sglang install extras must be non-empty pip specs, got {extras:?}");
        }
        let tag = format!("sglang-{version}");
        // Rollback-safe: a rebuild that dies mid-venv (a 100%-full disk
        // ate one live, 2026-09-18) restores the previously installed
        // engine instead of destroying it.
        let mut asset_label = format!("pip:sglang=={version}");
        if !extras.is_empty() {
            asset_label = format!("{asset_label} + {} extra pkg(s)", extras.len());
        }
        self.install_pip_with_rollback(&tag, &asset_label, EngineKind::Sglang, |dir| async move {
            std::fs::create_dir_all(&dir)?;
            sglang_install::install_into(&dir, &version, extras)
                .await
                .map(|_| ())
        })
        .await
    }

    /// Install the vLLM lane: python 3.12 venv + `vllm==<version>` wheels
    /// under `engines/vllm-<version>/` (Linux/CUDA only - upstream's own
    /// support matrix; llamacpp/mistralrs cover the other OSes). Same
    /// venv-per-tag + rollback discipline as the sglang lane. `extras`
    /// are verbatim pip specs layered onto the venv after the base
    /// install. F88: every failure path after dir creation removes the
    /// dir (via `install_with_rollback`).
    pub async fn install_vllm(
        &self,
        version: Option<&str>,
        extras: &[String],
    ) -> Result<EngineRow> {
        if !cfg!(target_os = "linux") {
            anyhow::bail!(
                "vllm upstream supports Linux (CUDA) only; {} is not \
                 installable here - llamacpp (default) and mistralrs serve \
                 Windows/macOS",
                std::env::consts::OS
            );
        }
        let version = match version {
            Some(v) => v.to_string(),
            None => {
                latest_or_fallback(
                    "vllm",
                    vllm_install::pypi_latest_vllm(),
                    vllm_install::VLLM_FALLBACK_VERSION,
                )
                .await
            }
        };
        // Reject malformed pins early: the tag IS the version string that
        // probe_vllm's semver parse and pip both consume.
        if version.is_empty() || !version.chars().all(|c| c.is_ascii_digit() || c == '.') {
            anyhow::bail!("vllm version must be dotted digits (e.g. 0.34.0), got {version:?}");
        }
        if extras.iter().any(|s| s.trim().is_empty()) {
            anyhow::bail!("vllm install extras must be non-empty pip specs, got {extras:?}");
        }
        let tag = format!("vllm-{version}");
        // Rollback-safe like the sglang lane: a rebuild that dies mid-venv
        // restores the previously installed engine instead of destroying
        // it.
        let mut asset_label = format!("pip:vllm=={version}");
        if !extras.is_empty() {
            asset_label = format!("{asset_label} + {} extra pkg(s)", extras.len());
        }
        self.install_pip_with_rollback(&tag, &asset_label, EngineKind::Vllm, |dir| async move {
            std::fs::create_dir_all(&dir)?;
            vllm_install::install_into(&dir, &version, extras)
                .await
                .map(|_| ())
        })
        .await
    }

    /// Install the kokoro TTS lane (kokoro-onnx venv + GH model assets).
    /// `model_version` names the MODEL line (v1 files under
    /// `model-files-v*` releases), not the pip package - the package is
    /// pinned by the lane itself. Same venv-per-tag + rollback
    /// discipline as the sglang lane.
    pub async fn install_kokoro(&self, model_version: Option<&str>) -> Result<EngineRow> {
        let model_version = model_version.unwrap_or(kokoro_install::KOKORO_DEFAULT_MODEL);
        // Reject malformed pins early: the tag IS the model line the
        // release resolver and probe_kokoro's serial parse consume.
        if model_version.is_empty()
            || !model_version
                .chars()
                .all(|c| c.is_ascii_digit() || c == '.')
        {
            anyhow::bail!(
                "kokoro model version must be dotted digits (e.g. 1.0), got {model_version:?}"
            );
        }
        let tag = format!("kokoro-{model_version}");
        let release = self.gh.kokoro_model_release(model_version).await?;
        let (model_name, voices_name) = kokoro_install::model_asset_names(model_version);
        let model_asset = release
            .assets
            .iter()
            .find(|a| a.name == model_name)
            .ok_or_else(|| anyhow!("release {} lost its {model_name} asset", release.tag_name))?;
        let voices_asset = release
            .assets
            .iter()
            .find(|a| a.name == voices_name)
            .ok_or_else(|| anyhow!("release {} lost its {voices_name} asset", release.tag_name))?;
        // Digest of the MODEL asset (the big one) when GH published one;
        // voices ride the same verification inside download_asset_file.
        // The venv is RECORD-verified regardless, and rows without a GH
        // digest carry the venv digest instead of "unverified".
        let model_digest = model_asset.digest.clone();
        // Resolve the pip package like the other pip lanes: PyPI latest
        // at install time, last-verified fallback when the registry
        // cannot answer (warned, never silent).
        let kokoro_pkg = latest_or_fallback(
            "kokoro-onnx",
            kokoro_install::pypi_latest_kokoro_onnx(),
            kokoro_install::KOKORO_ONNX_FALLBACK_VERSION,
        )
        .await;
        let asset_label = format!("pip:kokoro-onnx=={} + gh:{}", kokoro_pkg, release.tag_name);
        let gh = &self.gh;
        let model_dest_name = kokoro_install::MODEL_FILE;
        let voices_dest_name = kokoro_install::VOICES_FILE;
        self.install_verified_with_rollback(
            &tag,
            &asset_label,
            EngineKind::Kokoro,
            |dir| async move {
                std::fs::create_dir_all(&dir)?;
                // Raw files, not archives: download straight to the
                // lane-local contract names the probe and server expect.
                gh.download_asset_file(model_asset, &dir.join(model_dest_name))
                    .await?;
                gh.download_asset_file(voices_asset, &dir.join(voices_dest_name))
                    .await?;
                kokoro_install::install_into(&dir, &kokoro_pkg)
                    .await
                    .map(|_| ())?;
                // Venv verified through its RECORD set; the row prefers
                // the publisher digest for the model assets and falls
                // back to the venv digest - never "unverified" again.
                let venv_digest = pip_verify::verify_venv_record(&dir)?;
                Ok(model_digest.unwrap_or(venv_digest))
            },
        )
        .await
    }

    /// Install the mlx lane (mlx-lm venv). Platform/backend gating lives
    /// in `mlx_install::install_into` (macOS Metal / Linux CUDA), this
    /// wrapper only owns the tag, the dual-pin asset label and the
    /// rollback envelope - same discipline as the sglang lane.
    pub async fn install_mlx(&self, version: Option<&str>) -> Result<EngineRow> {
        let version = match version {
            Some(v) => v.to_string(),
            None => {
                latest_or_fallback(
                    "mlx-lm",
                    mlx_install::pypi_latest_mlx_lm(),
                    mlx_install::MLX_LM_FALLBACK_VERSION,
                )
                .await
            }
        };
        // Reject malformed pins early: the tag IS the version string that
        // probe_mlx's semver parse and pip both consume.
        if version.is_empty() || !version.chars().all(|c| c.is_ascii_digit() || c == '.') {
            anyhow::bail!("mlx version must be dotted digits (e.g. 0.32.0), got {version:?}");
        }
        let tag = format!("mlx-{version}");
        // The label names BOTH pins (mlx-lm + the CUDA backend extra on
        // Linux): a backend float under a verified mlx-lm pin must be
        // visible in the store row, not implied.
        #[cfg(target_os = "linux")]
        let asset_label = format!("pip:mlx-lm=={version}+{}", mlx_install::MLX_CUDA_PIN);
        #[cfg(not(target_os = "linux"))]
        let asset_label = format!("pip:mlx-lm=={version}");
        self.install_pip_with_rollback(&tag, &asset_label, EngineKind::Mlx, |dir| async move {
            std::fs::create_dir_all(&dir)?;
            mlx_install::install_into(&dir, &version).await.map(|_| ())
        })
        .await
    }

    /// Install the openaihost lane (LiteRT-LM pip venv): explicit
    /// version or `PyPI` latest (fallback: the last verified release).
    /// Same venv-per-tag lifecycle as the mlx/sglang lanes; no backend
    /// pins (the wheel is pure-python and the runtime picks CPU/GPU/NPU
    /// delegates internally).
    pub async fn install_litert(&self, version: Option<&str>) -> Result<EngineRow> {
        let version = match version {
            Some(v) => v.to_string(),
            None => {
                latest_or_fallback(
                    "litert-lm",
                    litert_install::pypi_latest_litert_lm(),
                    litert_install::LITERT_LM_FALLBACK_VERSION,
                )
                .await
            }
        };
        // Reject malformed pins early: the tag IS the version string that
        // probe_openaihost's semver parse and pip both consume.
        if version.is_empty() || !version.chars().all(|c| c.is_ascii_digit() || c == '.') {
            anyhow::bail!("litert-lm version must be dotted digits (e.g. 0.19.1), got {version:?}");
        }
        let tag = format!("litert-{version}");
        let asset_label = format!("pip:litert-lm=={version}");
        self.install_pip_with_rollback(
            &tag,
            &asset_label,
            EngineKind::OpenAiHost,
            |dir| async move {
                std::fs::create_dir_all(&dir)?;
                litert_install::install_into(&dir, &version)
                    .await
                    .map(|_| ())
            },
        )
        .await
    }

    /// Resolve and install a mistralrs release: explicit `vX.Y.Z` tag or
    /// latest. Asset choice derives from the live driver CUDA version +
    /// compute cap (never a hardcoded compatibility matrix); a fresh
    /// release whose assets have not fully landed yet is retried on the
    /// same cadence as the llama.cpp lane.
    pub async fn update_mistralrs(&self, tag: Option<&str>) -> Result<EngineRow> {
        let release = if let Some(t) = tag {
            // Exact mistral.rs tag (vX.Y.Z); partial tags are rejected by
            // the repo API with a teaching error naming the release.
            self.gh.release_by_tag_repo(gh::MISTRALRS_REPO, t).await?
        } else {
            // The list endpoint trims `assets` - resolve the newest v-tag
            // there, then single-fetch the full release (same resolved-
            // release shape as the llamacpp update lane).
            let latest = self.gh.latest_mistralrs_release().await?;
            self.gh
                .release_by_tag_repo(gh::MISTRALRS_REPO, &latest.tag_name)
                .await?
        };
        let (driver_cuda, compute_cap) = build::nvidia_gpu_facts().await;
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let vendor = system_vendor_hint();

        let mut last_missing = None;
        for attempt in 0..=ASSET_UPLOAD_RETRY_ATTEMPTS {
            let picks =
                gh::mistralrs_asset_picks(os, arch, Some(vendor), driver_cuda, compute_cap)?;
            if let Some(pick) = gh::resolve_mistralrs_asset(&release, &picks) {
                return self.install_picked_mistralrs(&release, &pick).await;
            }
            last_missing = Some(picks);
            if !release_is_fresh(&release) || attempt == ASSET_UPLOAD_RETRY_ATTEMPTS {
                break;
            }
            tracing::info!(
                "mistral.rs {} assets still uploading; retry {}/{} in {:?}",
                release.tag_name,
                attempt + 1,
                ASSET_UPLOAD_RETRY_ATTEMPTS,
                ASSET_UPLOAD_RETRY_DELAY
            );
            tokio::time::sleep(ASSET_UPLOAD_RETRY_DELAY).await;
        }
        Err(anyhow!(
            "no usable mistralrs asset in release {} (wanted one of: {}; available: {})",
            release.tag_name,
            last_missing.map_or_else(
                || "n/a".into(),
                |p| {
                    p.iter()
                        .map(|x| x.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            ),
            release
                .assets
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }

    /// Resolve and install an sd.cpp release: explicit `master-NNN-<sha>`
    /// tag or latest by build counter. Assets are matched by pattern
    /// (names embed the commit sha) with vulkan preferred - one backend
    /// covers NVIDIA/AMD/Intel and no linux-cuda prebuilt exists
    /// upstream. Same fresh-release retry cadence as the other lanes.
    /// A CUDA-from-source build is deliberately not wired here: the
    /// vulkan prebuilt serves every GPU this daemon runs on.
    pub async fn update_sdcpp(&self, tag: Option<&str>) -> Result<EngineRow> {
        // Vendor-native first: an NVIDIA box prefers a CUDA prebuilt the
        // day upstream ships one; every other GPU rides Vulkan.
        let nvidia = build::nvidia_gpu_facts().await.0.is_some();
        let patterns =
            gh::sdcpp_asset_patterns(std::env::consts::OS, std::env::consts::ARCH, nvidia)?;

        if let Some(pin) = tag {
            // Explicit pin = the repair lane: resolve UNGATED and
            // attempt the full loud install - a presumed-incompatible
            // prebuilt still gets its chance, and a failure reports
            // the real loader error (see `probe_sdcpp`). The CLI
            // pre-warns via `sdcpp_pin_gate_warnings`.
            let release = self.gh.release_by_tag_repo(gh::SDCPP_REPO, pin).await?;
            return self.sdcpp_install_release(&release, &patterns, None).await;
        }

        // Channel path: newest upstream tag is NOT automatically the
        // newest installable one. Upstream's Linux prebuilts move
        // between builder distros (master-1044+ zips are built on
        // Ubuntu 26.04 and need GLIBC_2.43), so walk newest-behind
        // for the first release whose prebuilts actually resolve for
        // THIS host, self-healing past probe failures the name-based
        // gate cannot foresee (a release can link a too-new libc
        // without naming it).
        let releases = self.gh.list_releases_repo(gh::SDCPP_REPO).await?;
        let host = gh::host_ubuntu_distro();
        let walk = sdcpp_channel_walk(&releases, &patterns, host);
        for skipped in &walk.skipped {
            tracing::info!("sd.cpp channel walk skipped {skipped}");
        }
        for candidate in walk.installable {
            if let Some(row) = self.sdcpp_installed_row_if_tag(&candidate.tag_name)? {
                return Ok(row);
            }
            // Mirror-lag hardening: install from the authoritative
            // per-tag row, not the listing row that picked this
            // candidate (the two surfaces have disagreed live). If the
            // authoritative assets no longer clear the host gate the
            // listing claimed they did, demote the candidate with a
            // teaching line and keep walking - the channel owes the
            // newest release that resolves AND runs; a hard error here
            // would let one stale listing row kill the whole lane.
            let candidate = self
                .gh
                .authoritative_release_repo(gh::SDCPP_REPO, candidate.clone())
                .await;
            if !matches!(
                gh::resolve_sdcpp_asset(&candidate, &patterns, host),
                gh::SdAssetPick::Matched(..)
            ) {
                tracing::warn!(
                    "sd.cpp {} no longer clears the host gate on its \
                     authoritative per-tag assets - walking to the older release",
                    candidate.tag_name
                );
                continue;
            }
            match self
                .sdcpp_install_release(&candidate, &patterns, host)
                .await
            {
                Ok(row) => return Ok(row),
                Err(e) if is_probe_failure(&e) => {
                    // The binary is unusable on THIS host in a way the
                    // distro gate missed - keep walking, the channel
                    // owes the newest release that actually runs.
                    tracing::warn!(
                        "sd.cpp {} probe failed ({e:#}) - walking to the older release",
                        candidate.tag_name
                    );
                }
                Err(e) => return Err(e),
            }
        }
        let skipped = if walk.skipped.is_empty() {
            "none skipped".to_string()
        } else {
            walk.skipped.join(" | ")
        };
        Err(anyhow!(
            "no sd.cpp release installable on this host within the last {} days \
             of releases (skipped: {skipped})",
            SDCPP_WALKBACK_MAX_AGE_SECS / 86_400,
        ))
    }

    /// Resolve `release`'s asset and install it under the shared
    /// download/extract/probe/rollback envelope, waiting out a fresh
    /// release's asset upload on no-match (the bounded retry every
    /// lane shares). `host_distro = None` disables the distro gate
    /// (explicit-pin semantics); a gated-out release errors with the
    /// gate reasons instead of retrying - waiting for an upload does
    /// not change which distro the zips were built on.
    async fn sdcpp_install_release(
        &self,
        release: &GhRelease,
        patterns: &[gh::SdAssetPattern],
        host_distro: Option<(u32, u32)>,
    ) -> Result<EngineRow> {
        let mut last_missing: Option<Vec<gh::SdAssetPattern>> = None;
        for attempt in 0..=ASSET_UPLOAD_RETRY_ATTEMPTS {
            match gh::resolve_sdcpp_asset(release, patterns, host_distro) {
                gh::SdAssetPick::Matched(asset, pattern) => {
                    tracing::debug!(tag = %release.tag_name, asset = %asset.name, "sdcpp asset resolved");
                    return self
                        .install_picked_asset(
                            release,
                            asset,
                            pattern.label,
                            pattern.cpu_fallback,
                            EngineKind::SdCpp,
                        )
                        .await;
                }
                gh::SdAssetPick::Gated(skipped) => {
                    return Err(anyhow!(
                        "release {} prebuilts skipped for this host: {}",
                        release.tag_name,
                        skipped
                            .iter()
                            .map(|g| gh::gated_asset_reason(g, host_distro))
                            .collect::<Vec<_>>()
                            .join("; ")
                    ));
                }
                gh::SdAssetPick::NoneUsable => {}
            }
            last_missing = Some(patterns.to_vec());
            if !release_is_fresh(release) || attempt == ASSET_UPLOAD_RETRY_ATTEMPTS {
                break;
            }
            tracing::info!(
                "sd.cpp {} assets still uploading; retry {}/{} in {:?}",
                release.tag_name,
                attempt + 1,
                ASSET_UPLOAD_RETRY_ATTEMPTS,
                ASSET_UPLOAD_RETRY_DELAY
            );
            tokio::time::sleep(ASSET_UPLOAD_RETRY_DELAY).await;
        }
        Err(anyhow!(
            "no usable sd.cpp asset in release {} (wanted one of: {}; available: {})",
            release.tag_name,
            last_missing.map_or_else(
                || "n/a".into(),
                |p| {
                    p.iter()
                        .map(|x| x.includes.join("+"))
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            ),
            release
                .assets
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }

    /// The backend label (`cuda` / `vulkan` / `cpu` / `metal`) the
    /// asset picker WOULD choose for `tag` on this machine - the same
    /// release fetch + pattern order as [`Self::update_sdcpp`], minus
    /// the install. Powers the same-tag backend-switch check in
    /// `blazar engine update --kind sdcpp`: sd.cpp re-uploads assets
    /// to a live master release, so a NVIDIA box must notice a
    /// newly-appeared CUDA prebuilt even when the tag counter did not
    /// move.
    pub async fn sdcpp_backend_label(&self, tag: &str) -> Result<&'static str> {
        let release = self.gh.release_by_tag_repo(gh::SDCPP_REPO, tag).await?;
        let nvidia = build::nvidia_gpu_facts().await.0.is_some();
        let patterns =
            gh::sdcpp_asset_patterns(std::env::consts::OS, std::env::consts::ARCH, nvidia)?;
        // Gate-aware, mirroring what the channel install would pick on
        // this host today.
        gh::resolve_sdcpp_asset(&release, &patterns, gh::host_ubuntu_distro())
            .matched()
            .map(|(_, pattern)| pattern.label)
            .ok_or_else(|| anyhow!("no usable sd.cpp asset in release {tag}"))
    }

    /// Channel truth for `blazar engine update --kind sdcpp`: upstream's
    /// newest tag, the newest tag THIS host can actually install after
    /// distro gating, and a teaching line per skipped release. The CLI
    /// verdict and the install lane both derive from this walk, so they
    /// can never disagree about what "current" means.
    pub async fn sdcpp_channel_target(&self) -> Result<SdcppChannelTarget> {
        let nvidia = build::nvidia_gpu_facts().await.0.is_some();
        let patterns =
            gh::sdcpp_asset_patterns(std::env::consts::OS, std::env::consts::ARCH, nvidia)?;
        let releases = self.gh.list_releases_repo(gh::SDCPP_REPO).await?;
        let walk = sdcpp_channel_walk(&releases, &patterns, gh::host_ubuntu_distro());
        Ok(SdcppChannelTarget {
            newest_tag: walk.newest_tag.unwrap_or_default().to_string(),
            installable_tag: walk.installable.first().map(|r| r.tag_name.clone()),
            skipped: walk.skipped,
        })
    }

    /// Pre-install teaching for an explicit sd.cpp tag pin: the
    /// host-distro gate reasons for the release's pattern-matching
    /// assets. Pins are NEVER auto-skipped (truth over presumption) -
    /// this only warns before the loud attempt, because the likely
    /// failure mode is a libc loader error at probe time.
    pub async fn sdcpp_pin_gate_warnings(&self, tag: &str) -> Result<Vec<String>> {
        let release = self.gh.release_by_tag_repo(gh::SDCPP_REPO, tag).await?;
        let nvidia = build::nvidia_gpu_facts().await.0.is_some();
        let patterns =
            gh::sdcpp_asset_patterns(std::env::consts::OS, std::env::consts::ARCH, nvidia)?;
        let host = gh::host_ubuntu_distro();
        let mut warnings = Vec::new();
        for pattern in &patterns {
            for asset in &release.assets {
                if pattern.matches(&asset.name)
                    && let Some(reason) = gh::asset_distro_gate_reason(&asset.name, host)
                {
                    warnings.push(reason);
                }
            }
        }
        Ok(warnings)
    }

    /// Kind-scoped same-tag idempotence for the sd.cpp walk: the newest
    /// INSTALLED sd.cpp row when its tag is the same upstream build as
    /// `tag`. Unlike [`Self::active_row_if_tag`] (the GLOBAL active
    /// engine, usually llama), this never confuses the lane with an
    /// active engine of another kind.
    fn sdcpp_installed_row_if_tag(&self, tag: &str) -> Result<Option<EngineRow>> {
        let newest = Store::open(&self.dirs)?
            .list_engines()?
            .into_iter()
            .filter(|e| e.kind == EngineKind::SdCpp)
            .max_by_key(|e| gh::sdtag_counter(&e.tag).unwrap_or(0));
        Ok(newest.filter(|row| gh::same_build(&row.tag, tag)))
    }

    /// Install/refresh the whisper lane (prebuilt `whisper-server`).
    /// Mirrors [`Self::update_sdcpp`]: tag pins, latest resolves the
    /// newest b-tag, the platform pick is CPU-shaped (whisper serving
    /// is a CPU contract), and the same asset-upload retry applies.
    pub async fn update_whisper(&self, tag: Option<&str>) -> Result<EngineRow> {
        let release = if let Some(t) = tag {
            self.gh.release_by_tag_repo(gh::WHISPER_REPO, t).await?
        } else {
            let latest = self.gh.latest_whisper_release().await?;
            self.gh
                .release_by_tag_repo(gh::WHISPER_REPO, &latest.tag_name)
                .await?
        };
        let patterns = gh::whisper_asset_patterns(std::env::consts::OS, std::env::consts::ARCH)?;

        let mut last_missing: Option<Vec<gh::SdAssetPattern>> = None;
        for attempt in 0..=ASSET_UPLOAD_RETRY_ATTEMPTS {
            if let Some((asset, pattern)) =
                gh::resolve_sdcpp_asset(&release, &patterns, gh::host_ubuntu_distro()).matched()
            {
                tracing::debug!(tag = %release.tag_name, asset = %asset.name, "whisper asset resolved");
                return self
                    .install_picked_asset(
                        &release,
                        asset,
                        pattern.label,
                        pattern.cpu_fallback,
                        EngineKind::Whisper,
                    )
                    .await;
            }
            last_missing = Some(patterns.clone());
            if !release_is_fresh(&release) || attempt == ASSET_UPLOAD_RETRY_ATTEMPTS {
                break;
            }
            tracing::info!(
                "whisper.cpp {} assets still uploading; retry {}/{} in {:?}",
                release.tag_name,
                attempt + 1,
                ASSET_UPLOAD_RETRY_ATTEMPTS,
                ASSET_UPLOAD_RETRY_DELAY
            );
            tokio::time::sleep(ASSET_UPLOAD_RETRY_DELAY).await;
        }
        Err(anyhow!(
            "no usable whisper.cpp asset in release {} (wanted one of: {}; available: {})",
            release.tag_name,
            last_missing.map_or_else(
                || "n/a".into(),
                |p| {
                    p.iter()
                        .map(|x| x.includes.join("+"))
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            ),
            release
                .assets
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
    /// Install/refresh the speech.cpp lane (prebuilt `speech serve`
    /// binary). Mirrors [`Self::update_whisper`]: tag pins, latest
    /// resolves the newest asset-bearing release, the platform pick is
    /// CPU-shaped on Linux (the lane's ASR models run on CPU), and the
    /// same asset-upload retry applies.
    pub async fn update_speech(&self, tag: Option<&str>) -> Result<EngineRow> {
        let release = if let Some(t) = tag {
            self.gh.release_by_tag_repo(gh::SPEECH_REPO, t).await?
        } else {
            let latest = self.gh.latest_speech_release().await?;
            self.gh
                .release_by_tag_repo(gh::SPEECH_REPO, &latest.tag_name)
                .await?
        };
        let patterns = gh::speech_asset_patterns(std::env::consts::OS, std::env::consts::ARCH)?;

        let mut last_missing: Option<Vec<gh::SdAssetPattern>> = None;
        for attempt in 0..=ASSET_UPLOAD_RETRY_ATTEMPTS {
            if let Some((asset, pattern)) =
                gh::resolve_sdcpp_asset(&release, &patterns, gh::host_ubuntu_distro()).matched()
            {
                tracing::debug!(tag = %release.tag_name, asset = %asset.name, "speech asset resolved");
                return self
                    .install_picked_asset(
                        &release,
                        asset,
                        pattern.label,
                        pattern.cpu_fallback,
                        EngineKind::SpeechCpp,
                    )
                    .await;
            }
            last_missing = Some(patterns.clone());
            if !release_is_fresh(&release) || attempt == ASSET_UPLOAD_RETRY_ATTEMPTS {
                break;
            }
            tokio::time::sleep(ASSET_UPLOAD_RETRY_DELAY).await;
        }
        Err(anyhow!(
            "no usable speech.cpp asset in release {} (wanted one of: {}; available: {})",
            release.tag_name,
            last_missing.map_or_else(
                || "n/a".into(),
                |p| {
                    p.iter()
                        .map(|x| x.includes.join("+"))
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            ),
            release
                .assets
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
    /// Install/refresh the piper lane (prebuilt `piper` TTS CLI).
    /// Mirrors [`Self::update_whisper`]: tag pins, latest resolves the
    /// newest asset-bearing release, the platform pick is CPU-shaped
    /// (piper synthesizes on CPU), and the same asset-upload retry
    /// applies.
    pub async fn update_piper(&self, tag: Option<&str>) -> Result<EngineRow> {
        let release = if let Some(t) = tag {
            self.gh.release_by_tag_repo(gh::PIPER_REPO, t).await?
        } else {
            let latest = self.gh.latest_piper_release().await?;
            self.gh
                .release_by_tag_repo(gh::PIPER_REPO, &latest.tag_name)
                .await?
        };
        let patterns = gh::piper_asset_patterns(std::env::consts::OS, std::env::consts::ARCH)?;

        let mut last_missing: Option<Vec<gh::SdAssetPattern>> = None;
        for attempt in 0..=ASSET_UPLOAD_RETRY_ATTEMPTS {
            if let Some((asset, pattern)) =
                gh::resolve_sdcpp_asset(&release, &patterns, gh::host_ubuntu_distro()).matched()
            {
                tracing::debug!(tag = %release.tag_name, asset = %asset.name, "piper asset resolved");
                return self
                    .install_picked_asset(
                        &release,
                        asset,
                        pattern.label,
                        pattern.cpu_fallback,
                        EngineKind::Piper,
                    )
                    .await;
            }
            last_missing = Some(patterns.clone());
            if !release_is_fresh(&release) || attempt == ASSET_UPLOAD_RETRY_ATTEMPTS {
                break;
            }
            tracing::info!(
                "piper {} assets still uploading; retry {}/{} in {:?}",
                release.tag_name,
                attempt + 1,
                ASSET_UPLOAD_RETRY_ATTEMPTS,
                ASSET_UPLOAD_RETRY_DELAY
            );
            tokio::time::sleep(ASSET_UPLOAD_RETRY_DELAY).await;
        }
        Err(anyhow!(
            "no usable piper asset in release {} (wanted one of: {}; available: {})",
            release.tag_name,
            last_missing.map_or_else(
                || "n/a".into(),
                |p| {
                    p.iter()
                        .map(|x| x.includes.join("+"))
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            ),
            release
                .assets
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
    /// Shared install tail for every engine source (release asset,
    /// source build): probe the binary, warn on GPU-asset-sees-no-GPU,
    /// store the row, activate it, publish, prune old tags.
    /// Register a probed engine dir and activate it (see the
    /// CUDA-dethrone guard inside for the NVIDIA exception).
    pub fn register_engine(
        &self,
        dir: &Path,
        tag: &str,
        asset_label: &str,
        sha256: &str,
        kind: EngineKind,
    ) -> Result<EngineRow> {
        self.register_engine_inner(
            dir,
            tag,
            asset_label,
            sha256,
            kind,
            system_vendor_hint(),
            None,
            manifest::TrustTier::default(),
        )
    }

    /// `register_engine` plus lane provenance: build lanes (upstream
    /// b-tags and fork pins) bake their source repo, commit SHA, and
    /// mined architecture set into the row's manifest - the capability
    /// currency the supervisor's unknown-architecture re-route consumes.
    /// `trust` marks registry-installed curated lanes, so a retired
    /// lane can point back at the registry; user builds pass the
    /// default.
    // Mirrors register_engine_inner's surface 1:1.
    #[allow(clippy::too_many_arguments)]
    pub fn register_engine_provenanced(
        &self,
        dir: &Path,
        tag: &str,
        asset_label: &str,
        sha256: &str,
        kind: EngineKind,
        prov: &manifest::LaneProvenance,
        trust: manifest::TrustTier,
    ) -> Result<EngineRow> {
        self.register_engine_inner(
            dir,
            tag,
            asset_label,
            sha256,
            kind,
            system_vendor_hint(),
            Some(prov),
            trust,
        )
    }

    /// `register_engine` with an injectable vendor hint so the CUDA
    /// dethrone guard is deterministically testable on any box.
    pub fn register_engine_with_vendor(
        &self,
        dir: &Path,
        tag: &str,
        asset_label: &str,
        sha256: &str,
        kind: EngineKind,
        vendor_hint: manifest::Vendor,
    ) -> Result<EngineRow> {
        self.register_engine_inner(
            dir,
            tag,
            asset_label,
            sha256,
            kind,
            vendor_hint,
            None,
            manifest::TrustTier::default(),
        )
    }

    /// Post-registration advisories: why an engine did (or did not) become
    /// the serving-active row. Kept beside `register_engine_inner` so the
    /// activation triad (`keep_cuda` / `fork_additive` / `lazy_lane`) reads
    /// as one decision with its consequences.
    fn registration_notes(
        store: &Store,
        tag: &str,
        asset_label: &str,
        new_kind: &str,
        keep_cuda: bool,
        fork_additive: bool,
        lazy_lane: bool,
    ) {
        if keep_cuda {
            tracing::warn!(
                "NVIDIA GPU present - registered engine {tag} ({asset_label}) but KEPT the \
                 installed CUDA engine active ({}); run `blazar engine use {tag}` to switch \
                 anyway",
                kept_cuda_reason(asset_label)
            );
        }
        if fork_additive {
            tracing::info!(
                "fork lane {tag} registered without activating - the active {} engine stays; \
             `blazar engine use {tag}` switches explicitly",
                new_kind
            );
        }
        if lazy_lane {
            tracing::info!(
                "lazy lane {tag} registered without activating - it serves from the gateway \
             on demand; the active {} engine stays",
                store
                    .active_engine()
                    .ok()
                    .flatten()
                    .map_or("serving", |e| e.kind.as_str())
            );
        }
    }

    // Argument list maps 1:1 onto the public register_* API; bundling
    // into a seed struct would hide that correspondence.
    #[allow(clippy::too_many_arguments)]
    // One registration pipeline per engine kind by design; the lane
    // dispatch grew past the line budget with the openaihost arm.
    #[allow(clippy::too_many_lines)]
    fn register_engine_inner(
        &self,
        dir: &Path,
        tag: &str,
        asset_label: &str,
        sha256: &str,
        kind: EngineKind,
        vendor_hint: manifest::Vendor,
        prov: Option<&manifest::LaneProvenance>,
        trust: manifest::TrustTier,
    ) -> Result<EngineRow> {
        let server = match kind {
            EngineKind::LlamaCpp => find_server(dir),
            EngineKind::MistralRs => find_engine_binary(dir, &["mistralrs", "mistralrs.exe"]),
            // The install lane writes the shim; anything else is a
            // hand-copied dir, and the shim name is the contract.
            EngineKind::Sglang => find_engine_binary(dir, &["sglang-server"]),
            // Same venv-shim contract as sglang; the shim execs the venv's
            // own `vllm` console script on `serve`.
            EngineKind::Vllm => find_engine_binary(dir, &["vllm-server"]),
            // Same venv-shim contract as sglang (the lane it mirrors).
            EngineKind::Mlx => find_engine_binary(dir, &["mlx-server"]),
            // Same venv-shim contract as sglang/mlx; the shim execs the
            // venv's litert-lm entry point (openaihost lane). Name is a
            // shared const: the install lane writes it, this finder and
            // `find_litert_bin` match it - platform extension included.
            EngineKind::OpenAiHost => find_engine_binary(dir, &[litert_install::SHIM_NAME]),
            EngineKind::SdCpp => find_engine_binary(dir, &["sd-server", "sd-server.exe"]),
            EngineKind::Whisper => {
                find_engine_binary(dir, &["whisper-server", "whisper-server.exe"])
            }
            EngineKind::Piper => find_engine_binary(dir, &["piper", "piper.exe"]),
            // venv-shim contract as sglang/mlx: the kokoro install lane
            // writes the shim that execs the venv python on the lane's
            // resident TTS server.
            EngineKind::Kokoro => find_engine_binary(dir, &[kokoro_install::SHIM_NAME]),
            // speech.cpp's prebuilt `speech` binary (no shim): the
            // install lane extracts the release zip verbatim.
            EngineKind::SpeechCpp => find_engine_binary(dir, &["speech", "speech.exe"]),
        }
        .map_err(|e| e.context(ENGINE_PROBE_FAILED))?;
        make_executable(&server);

        let mut m = manifest::probe_kind(&server, tag, &kind)
            .map_err(|e| e.context(ENGINE_PROBE_FAILED))?;
        if let Some(p) = prov {
            m.merge_provenance(p);
        }
        // Trust tier distinguishes registry-installed curated lanes
        // (rebuilt through the registry) from hand-built forks (rebuilt
        // through their build command).
        if trust == manifest::TrustTier::Curated {
            m.trust = trust;
        }
        match kind {
            EngineKind::LlamaCpp => {
                if m.devices.is_empty()
                    && (asset_label.contains("vulkan") || asset_label.contains("cuda"))
                {
                    tracing::warn!(
                        "engine {} ({}) reports 0 GPUs; a CPU asset may serve you better",
                        tag,
                        asset_label
                    );
                }
            }
            // mistralrs builds cannot enumerate devices; GPU use follows
            // from the asset label (cuda*/metal), so there is nothing to
            // cross-check here - an unusable GPU build fails at spawn.
            EngineKind::MistralRs => {
                tracing::debug!(target: "blazar::engine", "registered mistralrs {tag} ({asset_label}); device use follows the asset label");
            }
            EngineKind::Sglang => {
                tracing::debug!(target: "blazar::engine", "registered sglang {tag} ({asset_label})");
            }
            // venv lane like sglang: devices follow the pip backend
            // (torch cuda wheels) - an unusable install fails the probe
            // or spawn, loudly.
            EngineKind::Vllm => {
                tracing::debug!(target: "blazar::engine", "registered vllm {tag} ({asset_label})");
            }
            // venv lane like sglang: devices follow the pip backend
            // (mlx-cuda on Linux/NVIDIA, mlx on Apple Silicon) - an
            // unusable backend fails at spawn, loudly.
            EngineKind::Mlx => {
                tracing::debug!(target: "blazar::engine", "registered mlx {tag} ({asset_label})");
            }
            // venv lane like sglang/mlx: the runtime picks its delegates
            // (CPU/GPU/NPU) internally and the manifest carries no
            // devices - an unusable install fails the probe or spawn,
            // loudly.
            EngineKind::OpenAiHost => {
                tracing::debug!(target: "blazar::engine", "registered openaihost {tag} ({asset_label})");
            }
            // sd.cpp CAN enumerate devices (Vulkan0/CUDA0/CPU rows, no
            // MiB numbers), so the llama GPU-count crosscheck does not
            // apply - an unusable build fails at spawn, loudly.
            EngineKind::SdCpp => {
                tracing::debug!(target: "blazar::engine", "registered sdcpp {tag} ({asset_label})");
            }
            // whisper serving is CPU-contract (no --list-devices flag);
            // the lane boots lazily from the gateway audio handler, so
            // there is no supervised spawn to cross-check either.
            EngineKind::Whisper => {
                tracing::debug!(target: "blazar::engine", "registered whisper {tag} ({asset_label})");
            }
            // piper synthesizes one-shot per request from the gateway
            // TTS handler (no supervised spawn, no device enumeration -
            // the CLI phonemizes through its bundled espeak-ng data).
            EngineKind::Piper => {
                tracing::debug!(target: "blazar::engine", "registered piper {tag} ({asset_label})");
            }
            // kokoro keeps a resident HTTP child for synthesis (the 325
            // MB model pays its load once); the gateway TTS handler owns
            // the lifecycle - no supervised spawn, no devices.            // speech.cpp serves lazily from the gateway audio handler
            // (no supervised spawn; the lane's ASR models are CPU-shaped).
            EngineKind::SpeechCpp => {
                tracing::debug!(target: "blazar::engine", "registered speech {tag} ({asset_label})");
            }

            EngineKind::Kokoro => {
                tracing::debug!(target: "blazar::engine", "registered kokoro {tag} ({asset_label})");
            }
        }
        // Storage invariant: rows carry data-dir-relative server paths
        // (out-of-tree paths pass through untouched).
        m.relativize_server_path(&self.dirs.data_dir);
        let row = EngineRow {
            tag: tag.to_string(),
            asset: asset_label.to_string(),
            sha256: sha256.to_string(),
            installed_at: now_secs(),
            active: false,
            manifest: serde_json::to_string(&m)?,
            kind,
        };
        let store = Store::open(&self.dirs)?;
        // The engine this registration may dethrone is the previous
        // holder of the row's SLOT (the serving kinds share one slot,
        // every other kind owns its own), captured before the row lands:
        // the CLI's regression gate compares against it after the
        // install returns, so retention must not delete it on the way
        // out (see `prune`).
        let dethroned = store
            .list_engines()?
            .into_iter()
            .find(|e| {
                e.active
                    && (e.kind == row.kind
                        || (e.kind.is_serving_lane() && row.kind.is_serving_lane()))
                    && e.tag != tag
            })
            .map(|e| e.tag);
        store.upsert_engine(&row)?;
        // Live-measured on a 4070 (BENCHMARK.md 2026-09-11): the Vulkan
        // asset costs ~34 ms first-token vs CUDA. Activation used to be
        // hardware-blind, so one `engine update` (which falls back to the
        // Vulkan asset while the CUDA overlay repo is not yet publishing)
        // silently DEMOTED an installed CUDA engine to inactive. On NVIDIA
        // boxes a Vulkan install never dethrones CUDA; `blazar engine
        // use <tag>` stays the explicit override.
        let keep_cuda = row.kind == EngineKind::LlamaCpp
            && !is_cuda_engine(tag, asset_label)
            && vendor_hint == manifest::Vendor::Nvidia
            && store
                .list_engines()?
                .iter()
                .any(|e| e.kind == EngineKind::LlamaCpp && is_cuda_engine(&e.tag, &e.asset));
        // Fork lanes are additive when a same-kind active engine exists.
        // Curated registry lanes are ALWAYS additive, including on a host
        // with no same-kind active row: auto-install is a compatibility
        // repair, never an implicit global-engine switch. A user-built fork
        // can still become active when it is the first lane of its kind;
        // `blazar engine use <tag>` remains the explicit switch.
        let fork_additive = m.source == manifest::EngineSource::Fork
            && (trust == manifest::TrustTier::Curated
                || store
                    .list_engines()?
                    .iter()
                    .any(|e| e.kind == row.kind && e.active));
        // Lazy lanes never claim the serving-active flag either: the
        // supervisor adapter backs model serving, while the audio lanes
        // (whisper transcription, piper synthesis) boot on demand from
        // the gateway. `serve` picks its adapter off the ACTIVE row, so
        // a lazy-lane install dethroning the serving engine left the
        // daemon unable to boot at all.
        let lazy_lane = row.kind.is_lazy_lane();
        let activated = !keep_cuda && !fork_additive && !lazy_lane;
        if activated {
            store.set_active_engine(tag)?;
        }
        self.bus.publish(BlazarEvent::EngineUpdated {
            tag: tag.to_string(),
        });
        self.prune(
            &store,
            Some(row.kind.as_str()),
            if activated {
                dethroned.as_deref()
            } else {
                None
            },
        )?;
        Self::registration_notes(
            &store,
            tag,
            asset_label,
            row.kind.as_str(),
            keep_cuda,
            fork_additive,
            lazy_lane,
        );
        // The flip above happened after `row` was built; the caller's
        // contract expects the returned row to reflect the post-install
        // store state.
        let row = EngineRow {
            active: activated,
            ..row
        };
        Ok(row)
    }

    /// Rollback-safe engine install for the release/asset lanes: the
    /// installed `engines/<tag>` dir is renamed aside (instant) before
    /// `build` runs at the FINAL path - venvs and extracted archives
    /// embed absolute paths, so a scratch-name build cannot be renamed
    /// in - and restored untouched when anything fails: build error
    /// (disk-full mid-venv), probe rejection, store failure. The aside
    /// copy is deleted only after the replacement registers, so a
    /// replacement needs headroom for BOTH copies at peak - that disk
    /// cost is the price of never destroying a working engine (live
    /// incident 2026-09-18: a 100%-full disk ate the sglang venv
    /// mid-rebuild under the old rm-first flow).
    async fn install_with_rollback<B, F>(
        &self,
        tag: &str,
        asset_label: &str,
        sha256: &str,
        kind: EngineKind,
        build: B,
    ) -> Result<EngineRow>
    where
        B: FnOnce(PathBuf) -> F,
        F: std::future::Future<Output = Result<()>>,
    {
        // Adapter over the digest-returning core: lanes that already
        // know their asset digest keep their `()`-shaped closures.
        let digest = sha256.to_string();
        self.install_verified_with_rollback(tag, asset_label, kind, |dir| async move {
            build(dir).await.map(|()| digest)
        })
        .await
    }

    /// Pip-venv lane envelope: after the venv build lands, every
    /// RECORD-listed file is re-hashed (PEP 376) and the row carries
    /// `pip:<hex>` over the normalized RECORD set instead of
    /// "unverified". A mismatch is a hard failure inside the rollback
    /// envelope - a corrupted install never replaces a working engine
    /// and never registers. One mismatch is repaired rather than
    /// failed: a wheel whose own RECORD mis-states a file it ships
    /// (see `verify_pip_venv`).
    async fn install_pip_with_rollback<B, F>(
        &self,
        tag: &str,
        asset_label: &str,
        kind: EngineKind,
        install: B,
    ) -> Result<EngineRow>
    where
        B: FnOnce(PathBuf) -> F,
        F: std::future::Future<Output = Result<()>>,
    {
        self.install_verified_with_rollback(tag, asset_label, kind, |dir| async move {
            install(dir.clone()).await?;
            verify_pip_venv(&dir).await
        })
        .await
    }

    /// Re-verify an installed engine row against what is on disk -
    /// the engine lane's mirror of `blazar pull --verify`.
    ///
    /// Lane-honest by digest form:
    /// * `pip:<hex>` rows: re-walk the venv's RECORD manifests and
    ///   re-fingerprint every installed file - a real tree check.
    /// * GitHub-lane digests: re-hash the cached download archive the
    ///   row was installed from, when it still exists. The extracted
    ///   tree cannot be compared against an archive digest, so a
    ///   missing cache blob is an honest skip, never a failure.
    /// * legacy `unverified` rows: say so and point at a reinstall.
    pub async fn verify_installed(&self, store: &Store, tag: &str) -> Result<EngineVerifyReport> {
        let Some((row_tag, row_sha)) = store
            .list_engines()?
            .into_iter()
            .find(|e| e.tag == tag)
            .map(|e| (e.tag, e.sha256))
        else {
            return Ok(EngineVerifyReport::NotFound {
                tag: tag.to_string(),
            });
        };
        let dir = self.dirs.engines_dir().join(&row_tag);
        if !dir.is_dir() {
            return Ok(EngineVerifyReport::DirMissing {
                tag: row_tag,
                path: dir,
            });
        }
        let sha = row_sha.trim().to_string();
        if sha.starts_with(pip_verify::PIP_DIGEST_PREFIX) {
            let venv_sha = sha.clone();
            let tag_for_err = row_tag.clone();
            let actual = tokio::task::spawn_blocking(move || pip_verify::verify_venv_record(&dir))
                .await
                .map_err(|e| anyhow!("venv verify worker panicked for {tag_for_err}: {e}"))?;
            return Ok(match actual {
                Ok(digest) if digest == venv_sha => EngineVerifyReport::Verified {
                    tag: row_tag,
                    digest,
                    detail: "venv re-verified against its RECORD manifests".into(),
                },
                Ok(digest) => EngineVerifyReport::Mismatch {
                    tag: row_tag,
                    detail: format!(
                        "row records {venv_sha} but the live venv now fingerprints \
                         {digest} - the venv changed after install; reinstall the lane"
                    ),
                },
                Err(e) => EngineVerifyReport::Mismatch {
                    tag: row_tag,
                    detail: format!("{e:#} - reinstall the lane to restore it"),
                },
            });
        }
        // GitHub/archive lane: the digest covers the downloaded archive,
        // not the extracted tree, so verification re-hashes the cached
        // blob when it survives and reports an honest skip otherwise.
        let Some(want) = archive_digest(&sha) else {
            return Ok(EngineVerifyReport::Unverified {
                tag: row_tag,
                reason: "row predates digest recording".into(),
            });
        };
        let want = want.to_string();
        let Some(root) = self.gh.downloads_cache_root() else {
            return Ok(EngineVerifyReport::CacheMiss {
                tag: row_tag,
                digest: want,
            });
        };
        let want_for_worker = want.clone();
        let found = tokio::task::spawn_blocking(move || {
            find_cached_blob_by_digest(&root, &want_for_worker)
        })
        .await
        .map_err(|e| anyhow!("archive hash worker panicked: {e}"))?;
        Ok(match found? {
            Some((path, bytes)) => EngineVerifyReport::Verified {
                tag: row_tag,
                digest: want,
                detail: format!(
                    "cached archive re-hashed ({} bytes at {})",
                    bytes,
                    path.display()
                ),
            },
            None => EngineVerifyReport::CacheMiss {
                tag: row_tag,
                digest: want,
            },
        })
    }

    /// Doctor-sweep form of [`EngineManager::verify_installed`]: one
    /// report per installed row, in `blazar engine list` order. The
    /// tag-less `blazar engine verify` renders every lane so drift on
    /// a quiet lane surfaces alongside the loud ones.
    pub async fn verify_installed_all(
        &self,
        store: &Store,
    ) -> Result<Vec<(String, EngineVerifyReport)>> {
        let rows = store.list_engines()?;
        let mut reports = Vec::with_capacity(rows.len());
        for row in rows {
            let tag = row.tag.clone();
            let report = self.verify_installed(store, &tag).await?;
            reports.push((tag, report));
        }
        Ok(reports)
    }

    /// Core rollback envelope shared by every lane: `build` lands the
    /// engine at the final path AND returns the digest the row should
    /// carry (a known asset digest, or one freshly computed on disk).
    /// Rollback semantics are the documented `install_with_rollback`
    /// contract verbatim.
    async fn install_verified_with_rollback<B, F>(
        &self,
        tag: &str,
        asset_label: &str,
        kind: EngineKind,
        build: B,
    ) -> Result<EngineRow>
    where
        B: FnOnce(PathBuf) -> F,
        F: std::future::Future<Output = Result<String>>,
    {
        let dir = self.dirs.engines_dir().join(tag);
        // Cross-process same-tag serialization: the retire sweep and
        // the final-dir handoff below are single-writer designs - two
        // terminals installing the same tag sweep each other's rollback
        // asides (observed 2026-10-29: concurrent `engine update all`
        // left a restore-ENOENT). Queue here; the second process then
        // replaces the first's registered dir cleanly. Best-effort:
        // downloads cache off -> the documented pre-lock race applies.
        let _install_lock = self.gh.cache_lock(&format!("install-{tag}")).await;
        let aside = retire_engine_dir(&self.dirs.data_dir, &dir)?;
        // Armed across the await: a dropped build future (abort, runtime
        // shutdown, unwind) rolls back exactly like a returned Err.
        let mut guard = CancelledInstallGuard {
            data_dir: self.dirs.data_dir.clone(),
            dir: dir.clone(),
            aside: aside.clone(),
            armed: true,
        };
        let build_outcome = build(dir.clone()).await;
        // Past this point the closure's dir may be handed to registration
        // (which can write the store row) - a late cancel must not rip a
        // row-referenced dir out; stranded state converges via the boot
        // debris sweep instead.
        guard.disarm();
        let outcome = build_outcome
            .and_then(|digest| self.register_or_clean(&dir, tag, asset_label, &digest, kind));
        match outcome {
            Ok(row) => {
                discard_retired_engine(&self.dirs.data_dir, aside.as_deref());
                Ok(row)
            }
            Err(e) => {
                restore_retired_engine(&self.dirs.data_dir, aside.as_deref(), &dir);
                Err(e)
            }
        }
    }

    /// Register a dir the caller JUST extracted for this install, removing
    /// the dir when the probe phase rejects the binary (unusable asset:
    /// SIGILL-class instruction mismatch, missing server binary) - F88's
    /// no-orphan contract extended through the register tail. Store-phase
    /// failures keep the dir: a store row may already reference it.
    fn register_or_clean(
        &self,
        dir: &Path,
        tag: &str,
        asset_label: &str,
        sha256: &str,
        kind: EngineKind,
    ) -> Result<EngineRow> {
        match self.register_engine(dir, tag, asset_label, sha256, kind) {
            Ok(row) => Ok(row),
            Err(e) => {
                let probe_class = e
                    .chain()
                    .any(|c| c.to_string().contains(ENGINE_PROBE_FAILED));
                if probe_class {
                    // Containment-guarded: a probe-rejected dir behind a
                    // symlinked root is warned about, not deleted through
                    // the link (the store never learned about it anyway).
                    match remove_dir_within(&self.dirs.data_dir, dir) {
                        Ok(GuardedRemoval::Removed | GuardedRemoval::Absent) => {}
                        Ok(GuardedRemoval::Escaped) => {
                            tracing::warn!(
                                "probe-rejected engine dir {} resolves outside the \
                                 data root - left in place",
                                dir.display()
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                "cannot remove rejected engine dir {}: {e}",
                                dir.display()
                            );
                        }
                    }
                }
                Err(e)
            }
        }
    }

    /// Activate an installed tag by name.
    ///
    /// A miss returns a teaching error naming the installed set and the
    /// nearest tags by edit distance instead of the raw store "no rows"
    /// failure - dead tags are routine after `engine update --all`
    /// prunes a superseded build, and the raw error gives no way back.
    pub fn use_tag(&self, tag: &str) -> Result<EngineRow> {
        let store = Store::open(&self.dirs)?;
        let engines = store.list_engines()?;
        let Some(row) = engines.iter().find(|e| e.tag == tag) else {
            return Err(dead_tag_error(tag, &engines));
        };
        // Lazy audio lanes never take the serving-active flag: `serve`
        // boots its adapter off the ACTIVE row, and a transcription or
        // synthesis lane there cannot back model traffic (a whisper
        // `use` used to wedge the daemon into exactly that state, then
        // every update dance resolved against the llamacpp channel and
        // failed with "release not found"). Selection on those lanes
        // rides the lane pin instead - teach the per-kind command.
        if row.kind.is_lazy_lane() {
            anyhow::bail!(
                "{tag} is a {} lane - audio lanes serve lazily through /v1/audio and never \
                 take the serving-active flag; pin the lane instead: {}",
                row.kind,
                match row.kind {
                    EngineKind::Whisper => format!("blazar whisper --pin {tag}"),
                    EngineKind::Piper => format!("blazar tts --install --tag {tag}"),
                    EngineKind::Kokoro => {
                        format!("blazar engine install {tag} --kind kokoro")
                    }
                    EngineKind::SpeechCpp => format!("blazar speech --pin {tag}"),
                    // Serving lanes never reach past the is_lazy_lane()
                    // guard above; enumerated so a future lazy lane is a
                    // compile error here until it grows its pin command.
                    EngineKind::LlamaCpp
                    | EngineKind::MistralRs
                    | EngineKind::Sglang
                    | EngineKind::SdCpp
                    | EngineKind::Mlx
                    | EngineKind::Vllm
                    | EngineKind::OpenAiHost => {
                        unreachable!("serving lane inside the lazy-lane guard")
                    }
                }
            );
        }
        store.set_active_engine(tag)?;
        self.bus.publish(BlazarEvent::EngineUpdated {
            tag: tag.to_string(),
        });
        store
            .list_engines()?
            .into_iter()
            .find(|e| e.tag == tag)
            .ok_or_else(|| anyhow!("tag {tag} vanished"))
    }

    /// Re-probe stored manifests in place (`blazar engine reprobe`):
    /// re-run each lane's probe against its installed binary and
    /// refresh the parser-derived fields (flags / `spec_types` /
    /// devices), preserving everything a probe cannot derive
    /// (provenance, trust, architectures, supersede state). Heals rows
    /// probed by an older `parse_help` - e.g. manifests stored before
    /// dotted flag names were kept - without reinstalling or switching
    /// engines. `None` tag = every row. Returns (tag, flag count) per
    /// reprobed row; failures warn and leave that row's manifest
    /// untouched.
    pub fn reprobe_manifests(&self, tag: Option<&str>) -> Result<Vec<(String, usize)>> {
        let store = Store::open(&self.dirs)?;
        let rows = store.list_engines()?;
        let mut out = Vec::new();
        for row in rows {
            if let Some(want) = tag
                && want != row.tag
            {
                continue;
            }
            // The shared refresh path (same one the daemon-boot
            // backfill rides): warns and skips on its own.
            if let Some(count) = refresh_row_vocab(&store, &row, &self.dirs.data_dir) {
                out.push((row.tag.clone(), count));
            }
        }
        Ok(out)
    }

    /// Step back to the previous tag by install time, staying on the
    /// active engine's kind - see [`rollback_candidate`] for why other
    /// kinds are never targets.
    pub fn rollback(&self) -> Result<EngineRow> {
        let store = Store::open(&self.dirs)?;
        let engines = store.list_engines()?;
        let active = engines
            .iter()
            .find(|e| e.active && e.kind.is_serving_lane())
            .ok_or_else(|| anyhow!("no active engine to roll back from"))?;
        let target = rollback_candidate(&engines)
            .map(|e| e.tag.clone())
            .ok_or_else(|| {
                anyhow!(
                    "no older {} engine to roll back to (active: {})",
                    active.kind,
                    active.tag
                )
            })?;
        drop(store);
        self.use_tag(&target)
    }

    /// Keep the newest `keep_tags` engines (config knob, default
    /// `KEEP_TAGS`); `local` and the active tag are
    /// never pruned. Fork capability lanes are exempt entirely - see
    /// [`is_fork_lane`]. Returns the freed (tag, bytes) pairs for the
    /// summary, mirroring [`Self::prune_siblings`].
    ///
    /// `changed_kind` scopes the sweep: `Some(kind)` (registration-time
    /// auto path) only retires rows of the lane that just changed, while
    /// `None` (manual `engine prune`) sweeps every lane as before. The
    /// active flag is a GLOBAL single slot, so the moment lane B
    /// registers and claims it, lane A's newest rows lose their only
    /// cross-kind protection - a mistralrs install could then retire the
    /// CUDA llama.cpp anchor purely because it happened to be lane A's
    /// third-newest row (live incident 2026-09-26: `engine install
    /// v0.9.3 --kind mistralrs` pruned the active b11193-cuda). Other
    /// lanes keep their own retention moment: their next own-lane
    /// registration or a manual prune.
    ///
    /// `keep_tag` names one row this pass spares past its retention
    /// slot: registration passes the engine it just dethroned, because
    /// the CLI's regression gate compares against that engine once the
    /// install returns, and with `keep_tags = 1` retention had already
    /// deleted it (the gate then had nothing to compare against). The
    /// retention pass that follows the gate applies the limit as before.
    pub fn prune(
        &self,
        store: &Store,
        changed_kind: Option<&str>,
        keep_tag: Option<&str>,
    ) -> Result<Vec<(String, u64)>> {
        let engines = store.list_engines()?; // newest first
        let keep = effective_keep_tags(&self.dirs)?;
        // Retention is scoped per engine KIND: a mistral.rs build is never
        // a rollback anchor for an active llama.cpp engine (and vice
        // versa), so each lane keeps its own newest KEEP_TAGS. Kind-blind
        // retention deleted cross-lane engines on back-to-back installs
        // (mistralrs install pruned the active CUDA engine; the CUDA
        // reinstall then pruned sglang).
        let mut kept_per_kind: std::collections::BTreeMap<&str, usize> =
            std::collections::BTreeMap::new();
        let mut freed = Vec::new();
        for e in &engines {
            // Registration-time retention only touches the lane that just
            // changed; rows of other lanes are skipped before slot
            // counting so an away-lane active flag cannot strand them.
            if let Some(kind) = changed_kind
                && e.kind.as_str() != kind
            {
                continue;
            }
            // A user-installed fork lane never consumes a mainstream
            // retention slot: skipping BEFORE the count keeps KEEP_TAGS
            // reserved for upstream currency.
            if is_fork_lane(e) {
                continue;
            }
            let seen = kept_per_kind.entry(e.kind.as_str()).or_insert(0);
            *seen += 1;
            if *seen <= keep
                || e.tag == LOCAL_TAG
                || Some(e.tag.as_str()) == keep_tag
                // Whatever slot this row holds, an active row is never
                // retention fodder.
                || e.active
            {
                continue;
            }
            let dir = self.dirs.engines_dir().join(&e.tag);
            let mut bytes = 0u64;
            if dir.exists() {
                bytes = engine_dir_bytes(&dir);
                match remove_dir_within(&self.dirs.data_dir, &dir) {
                    Ok(GuardedRemoval::Removed | GuardedRemoval::Absent) => {}
                    Ok(GuardedRemoval::Escaped) => {
                        // Keep the row: the dir lives wherever the user's
                        // symlinked root points, and `engine list` must
                        // stay truthful about what still exists.
                        tracing::warn!(
                            "kept engine {} - its dir resolves outside the data root",
                            e.tag
                        );
                        continue;
                    }
                    Err(err) => {
                        return Err(anyhow!("prune engine dir {}: {err}", dir.display()));
                    }
                }
            }
            store.delete_engine(&e.tag)?;
            tracing::info!("pruned old engine {} ({} bytes)", e.tag, bytes);
            self.bus
                .publish(BlazarEvent::EngineRemoved { tag: e.tag.clone() });
            freed.push((e.tag.clone(), bytes));
        }
        Ok(freed)
    }

    /// Phase-3 supersede lifecycle, run at daemon start and after any
    /// roster change:
    ///
    /// (a) persist re-rooted engine paths - rows installed under a
    ///     different data dir carry a stale absolute server path that
    ///     load-time adoption fixes in memory on every access; writing
    ///     the adopted path back once heals the row instead of warning
    ///     on every boot;
    /// (b) one-time architecture mining for binary-installed upstream
    ///     lanes (release assets ship no manifest architectures; the
    ///     raw `src/llama-arch.cpp` at the lane's tag is fetched once
    ///     and the mined set persisted - never refetched);
    /// (c) supersede marking - a fork lane whose advertised
    ///     architectures AND KV cache grades are fully covered by
    ///     mainstream lanes gets `superseded_by`/`superseded_at`
    ///     stamped, so `engine list` can show the graduation and the
    ///     supervisor can drop learned pins. The stamp is a live fact:
    ///     it clears again when no mainline lane covers the fork, and
    ///     its clock keeps the FIRST time mainline covered it;
    /// (d) retirement sweep - registry fork lanes past the policy's
    ///     grace (`fork_retire_days`; 0 = never) are deleted, and
    ///     hand-built ones only when the policy opts them in
    ///     (`fork_retire_hand_built`), EXCEPT rows that are active or
    ///     referenced by `pinned_tags`
    ///     (user pins and in-flight rescue pins override the
    ///     lifecycle). The log line names how to rebuild the lane.
    ///
    /// Every step fails open: supersede bookkeeping must never break
    /// engine registration or serving.
    pub async fn refresh_supersede_state(
        &self,
        policy: RetirePolicy,
        pinned_tags: &[String],
    ) -> Result<()> {
        let store = Store::open(&self.dirs)?;
        self.re_root_engine_rows(&store);
        self.mine_missing_architectures(&store).await;
        Self::mark_superseded_lanes(&store)?;
        self.sweep_retired_lanes(&store, policy, pinned_tags)?;
        // (e) Interrupted-install debris: rollback asides stranded by a
        // kill and row-less half-built dirs, grace-gated. Fail-open like
        // every step above - hygiene never fails the triggering boot.
        self.sweep_install_debris(STALLED_INSTALL_GRACE);
        Ok(())
    }
    /// The way out for a lane a repair could not fix. A lane whose missing
    /// libraries all come from a runtime no lane install carries (the
    /// Visual C++ runtime, the Vulkan loader, a GPU driver) is told what to
    /// install; a fork is rebuilt, anything else re-installed.
    fn still_broken_hint(row: &EngineRow, manifest: &Manifest, missing: &[String]) -> String {
        if let Some(runtimes) = health::system_runtimes(missing) {
            let installs = runtimes
                .iter()
                .map(|runtime| runtime.how_to_install())
                .collect::<Vec<_>>()
                .join(" and ");
            return format!("{installs}, then run `blazar engine repair` again");
        }
        if is_fork_lane(row) {
            return format!(
                "rebuild it with {}",
                Self::fork_rebuild_hint(&row.tag, manifest)
            );
        }
        "reinstall it with `blazar engine install`".to_string()
    }

    /// Say what a repair put back into a lane, record the CUDA wheels it
    /// used, so the next repair reuses them, and report it as repaired.
    fn report_restored(
        store: &Store,
        tag: &str,
        restored: &health::RestoredRuntime,
        on_line: &mut dyn FnMut(&str),
    ) {
        let outcome = match (restored.libs.is_empty(), restored.archived.is_empty()) {
            (true, _) => format!(
                "restored {} from its install archive",
                restored.archived.join(", ")
            ),
            (false, true) => {
                format!("restored its CUDA runtime ({})", restored.libs.join(", "))
            }
            (false, false) => format!(
                "restored its CUDA runtime ({}) and {} from its install archive",
                restored.libs.join(", "),
                restored.archived.join(", ")
            ),
        };
        on_line(&format!("lane {tag}: {outcome} - it can start again"));
        if !restored.wheels.is_empty() {
            let recorded = record_runtime_wheels(store, tag, &restored.wheels);
            if let Err(e) = recorded {
                tracing::warn!("record the CUDA wheels of {tag} after its repair: {e:#}");
            }
        }
    }

    /// Repair lanes that cannot start, then report the ones that still
    /// cannot. The health sweep first stamps every lane whose server the
    /// loader cannot resolve; each stamped lane then gets its missing
    /// CUDA runtime restored from NVIDIA's official redistributable
    /// wheels (sha256-verified, the same trust class as the pip lanes) -
    /// a lane built on this box links the toolkit that was installed
    /// then and carries none of it. A repaired lane is re-probed so its
    /// vocabulary is current again. `on_line` receives one
    /// human-readable line per lane; nothing is deleted here.
    ///
    /// `only` narrows the repair to one lane: its siblings are neither
    /// attempted nor reported, broken or not. A named lane that is not
    /// installed is an error; one that can start has nothing to repair
    /// and says so.
    pub async fn repair_broken_lanes(
        &self,
        only: Option<&str>,
        on_line: &mut dyn FnMut(&str),
    ) -> Result<Vec<(String, blazar_core::store::BrokenLane)>> {
        let store = Store::open(&self.dirs)?;
        if let Some(tag) = only
            && !store.list_engines()?.iter().any(|row| row.tag == tag)
        {
            bail!("no lane named {tag} is installed - `blazar engine list` names the lanes");
        }
        health::sweep_lane_health(&self.dirs);
        let store = Store::open(&self.dirs)?;
        let cache_root = self.gh.downloads_cache_root();
        let mut repaired = Vec::new();
        for row in store.list_engines()? {
            if only.is_some_and(|tag| tag != row.tag) {
                continue;
            }
            let Some(broken) = row.broken() else {
                if let Some(tag) = only {
                    on_line(&format!("lane {tag}: can start - nothing to repair"));
                }
                continue;
            };
            let libs = broken.missing_libs.join(", ");
            let Ok(manifest) = Manifest::anchored_from_row(&row, &self.dirs.data_dir) else {
                on_line(&format!(
                    "lane {}: its manifest cannot be read - remove it with `blazar engine rm {}`",
                    row.tag, row.tag
                ));
                continue;
            };
            let server = std::path::PathBuf::from(&manifest.server_path);
            let preferred = manifest
                .cuda_runtime
                .as_ref()
                .map_or(&[][..], |runtime| runtime.wheels.as_slice());
            let lane_root = self.dirs.engines_dir().join(&row.tag);
            let outcome = health::restore_runtime(
                &health::RuntimeRestore {
                    server: &server,
                    missing: &broken.missing_libs,
                    cache_root: cache_root.as_deref(),
                    shared_root: &self.dirs.cuda_runtime_dir(),
                    index_root: &self.package_index,
                    preferred,
                    archive: archive_digest(&row.sha256).map(|_| health::LaneArchive {
                        digest: &row.sha256,
                        root: &lane_root,
                        assets: &manifest.archive_assets,
                    }),
                    client: Some(&self.gh),
                },
                &mut |line| on_line(&format!("lane {}: {line}", row.tag)),
            )
            .await;
            match outcome {
                Ok(restored) if !restored.libs.is_empty() || !restored.archived.is_empty() => {
                    Self::report_restored(&store, &row.tag, &restored, on_line);
                    repaired.push(row.tag.clone());
                }
                // The sweep found it healthy again on its own.
                Ok(_) => {}
                Err(e) => {
                    let hint = Self::still_broken_hint(&row, &manifest, &broken.missing_libs);
                    on_line(&format!(
                        "lane {}: still cannot start (needs {libs}) - {e:#}; {hint} or remove it with `blazar engine rm {}`",
                        row.tag, row.tag
                    ));
                }
            }
        }
        let store = self.reprobe_repaired(&repaired)?;
        // Lanes repaired before shared copies existed hold their own copies
        // of the CUDA runtime libraries: link them to the shared copy now.
        #[cfg(unix)]
        self.relink_runtime_copies(&store, only, on_line).await?;
        Ok(store
            .list_engines()?
            .iter()
            .filter(|row| only.is_none_or(|tag| tag == row.tag))
            .filter_map(|row| row.broken().map(|broken| (row.tag.clone(), broken)))
            .collect())
    }

    /// A repaired lane may carry an older probe than the current one: sweep
    /// the health state again, then bring each repaired lane's vocabulary
    /// up to date. Returns the store as it stands after the sweep.
    fn reprobe_repaired(&self, repaired: &[String]) -> Result<Store> {
        health::sweep_lane_health(&self.dirs);
        let store = Store::open(&self.dirs)?;
        for row in store.list_engines()? {
            if !repaired.contains(&row.tag) || row.is_broken() {
                continue;
            }
            if refresh_row_vocab(&store, &row, &self.dirs.data_dir).is_none() {
                tracing::warn!(
                    "reprobe {} after its repair failed - manifest unchanged",
                    row.tag
                );
            }
        }
        Ok(store)
    }

    /// Replace the lanes' own copies of the CUDA runtime libraries with
    /// links to the shared copy, so an installation repaired before
    /// shared copies existed gives its duplicate copies up.
    #[cfg(unix)]
    async fn relink_runtime_copies(
        &self,
        store: &Store,
        only: Option<&str>,
        on_line: &mut dyn FnMut(&str),
    ) -> Result<()> {
        let Some(cache_root) = self.gh.downloads_cache_root() else {
            return Ok(());
        };
        let lanes: Vec<(String, PathBuf)> = store
            .list_engines()?
            .iter()
            .filter(|row| only.is_none_or(|tag| tag == row.tag))
            .filter_map(|row| {
                let live = Manifest::anchored_from_row(row, &self.dirs.data_dir).ok()?;
                Some((
                    row.tag.clone(),
                    Path::new(&live.server_path).parent()?.to_path_buf(),
                ))
            })
            .collect();
        let shared_root = self.dirs.cuda_runtime_dir();
        let relinked = tokio::task::spawn_blocking(move || {
            health::relink_shared_runtime(&lanes, &cache_root, &shared_root)
        })
        .await
        .unwrap_or_else(|error| Err(error.into()));
        match relinked {
            Ok(report) => {
                for line in report.lines {
                    on_line(&line);
                }
            }
            Err(e) => tracing::warn!("relink the CUDA runtime copies: {e:#}"),
        }
        Ok(())
    }

    /// Supersede step (a): heal relocated engine rows in place. The
    /// manifest's re-anchor logic only mutates the decoded copy, so a row
    /// whose recorded data dir is gone would re-warn on every boot;
    /// persisting the adopted path makes the relocation stick. Rows from
    /// before the relative-storage invariant are folded to
    /// `engines/<tag>/...` in the same pass. No network, no spawn - just
    /// an `exists` walk and, for stale rows only, one manifest rewrite.
    fn re_root_engine_rows(&self, store: &Store) {
        let rows = store.list_engines().unwrap_or_default();
        for row in &rows {
            let Ok(mut manifest) = Manifest::from_row(row) else {
                continue;
            };
            let mut dirty = manifest.re_root_server_path(&self.dirs.engines_dir());
            dirty |= manifest.relativize_server_path(&self.dirs.data_dir);
            if !dirty {
                continue;
            }
            match serde_json::to_string(&manifest)
                .context("encode re-anchored manifest")
                .and_then(|encoded| {
                    store
                        .update_engine_manifest(&row.tag, &encoded)
                        .context("persist re-anchored engine path")
                }) {
                Ok(()) => tracing::info!(
                    "engine {} server path normalized and persisted (one-time)",
                    row.tag
                ),
                Err(e) => tracing::warn!(
                    "engine {} re-anchored in memory but not persisted ({e:#})",
                    row.tag
                ),
            }
        }
    }

    /// Supersede step (b): one-time architecture mining for
    /// binary-installed upstream lanes (release assets ship no manifest
    /// architectures; source builds mine at build time). Fetch failures
    /// warn and move on - supersede coverage catches up on the next
    /// restart once the raw host is reachable again.
    async fn mine_missing_architectures(&self, store: &Store) {
        let rows = store.list_engines().unwrap_or_default(); // newest first
        for row in &rows {
            if row.kind != EngineKind::LlamaCpp {
                continue;
            }
            let Ok(mut manifest) = Manifest::from_row(row) else {
                continue;
            };
            if manifest.source != manifest::EngineSource::Upstream
                || !manifest.architectures.is_empty()
            {
                continue;
            }
            // Engine tags carry an asset suffix (b11026-cuda); the raw
            // source lives at the bare upstream tag.
            let source_tag = match gh::btag_number(&row.tag) {
                Some(n) => format!("b{n}"),
                None => row.tag.clone(),
            };
            match self.gh.fetch_llama_arch_source(&source_tag).await {
                Ok(text) => {
                    let archs = arch_miner::parse_arch_table(&text);
                    if archs.is_empty() {
                        tracing::warn!(
                            "lane {}: mined 0 architectures from upstream {} - leaving manifest untouched",
                            row.tag,
                            source_tag
                        );
                        continue;
                    }
                    manifest.architectures = archs;
                    match serde_json::to_string(&manifest)
                        .context("encode mined manifest")
                        .and_then(|encoded| {
                            store
                                .update_engine_manifest(&row.tag, &encoded)
                                .context("persist mined architectures")
                        }) {
                        Ok(()) => tracing::info!(
                            "lane {}: mined {} architectures from upstream {} (one-time)",
                            row.tag,
                            manifest.architectures.len(),
                            source_tag
                        ),
                        Err(e) => tracing::warn!(
                            "lane {}: could not persist mined architectures ({e:#})",
                            row.tag
                        ),
                    }
                }
                Err(e) => {
                    // Fail open: an unreachable raw host must not block
                    // registration or the rest of the supersede pass.
                    tracing::warn!(
                        "lane {}: one-time arch mining skipped ({e:#}) - supersede coverage may be incomplete until next restart",
                        row.tag
                    );
                }
            }
        }
    }

    /// Supersede step (c): stamp fork lanes whose advertised
    /// architecture set is fully covered by mainstream lanes. Partial
    /// coverage keeps the fork active - partial mainstream support is
    /// exactly the self-correcting case (unknown-arch rescue re-pins
    /// the fork for the archs mainline still rejects).
    /// Supersede recency rule: a mainstream lane may graduate (supersede)
    /// a fork only when its build number EXCEEDS the fork's stamped
    /// floor - the newest upstream release that existed when the fork
    /// was built. `None` floor (offline build, legacy row) keeps the
    /// plain arch-coverage behavior.
    fn supersede_recency_allows(graduator_build: u64, floor: Option<u64>) -> bool {
        floor.is_none_or(|f| graduator_build > f)
    }

    fn mark_superseded_lanes(store: &Store) -> Result<()> {
        let rows = store.list_engines()?; // newest first
        let mut decoded: Vec<(EngineRow, Manifest)> = rows
            .iter()
            .filter_map(|row| {
                Manifest::from_row(row)
                    .ok()
                    .map(|manifest| (row.clone(), manifest))
            })
            .collect();
        // Mainstream coverage set, newest-first (list_engines is
        // installed_at DESC): upstream + local llamacpp lanes that
        // advertise architectures. Owned (tag, arch set, build, cache
        // grades) tuples so the fork rows below can be mutated while
        // mainstream stays alive.
        let mainstream: Vec<(
            String,
            std::collections::BTreeSet<String>,
            u64,
            std::collections::BTreeSet<String>,
        )> = decoded
            .iter()
            .filter(|(row, manifest)| {
                row.kind == EngineKind::LlamaCpp
                    && manifest.source != manifest::EngineSource::Fork
                    && !manifest.architectures.is_empty()
            })
            .map(|(row, manifest)| {
                (
                    row.tag.clone(),
                    manifest.architectures.clone(),
                    manifest.build_number,
                    manifest.cache_types.iter().cloned().collect(),
                )
            })
            .collect();
        // Supersede floor: a mainstream lane graduates a fork only when
        // it is NEWER than the newest upstream release that existed at
        // fork-build time. Endpoint-only forks register no new
        // architectures (identical 153-entry sets), so arch coverage
        // alone would let an OLDER mainstream instantly retire a lane
        // built from a strictly newer commit - the a4cb4c6-vs-b11349
        // false supersede. Unstamped floors (offline builds, legacy
        // rows) keep the plain arch-coverage rule.
        let recency_allows = Self::supersede_recency_allows;
        // A model loads on ONE lane: it needs its architecture and its
        // KV cache grade there. So a fork is covered only by a SINGLE
        // mainstream lane that covers every architecture AND lists
        // every cache grade the fork advertises - a lane that merely
        // ships the architectures leaves a turbo-cache fork needed, and
        // a lane that lists no grade at all (vocabulary not probed)
        // proves nothing. Mainstream is newest-first, so the first
        // coverer found is the newest one.
        let coverer = |manifest: &Manifest| {
            let floor = manifest.floor_release;
            mainstream.iter().find(|(_, archs, build, cache)| {
                recency_allows(*build, floor)
                    && manifest
                        .architectures
                        .iter()
                        .all(|arch| archs.contains(arch))
                    && (manifest.cache_types.is_empty()
                        || (!cache.is_empty()
                            && manifest
                                .cache_types
                                .iter()
                                .all(|grade| cache.contains(grade))))
            })
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs().cast_signed());
        for (row, manifest) in &mut decoded {
            if !is_fork_lane(row) || manifest.architectures.is_empty() {
                continue;
            }
            // The newest mainstream lane covering the fork, if any.
            let newest_coverer = coverer(manifest).map(|(tag, _, _, _)| tag.clone());
            let Some(newest_coverer) = newest_coverer else {
                // Nothing covers the fork any more (rollback,
                // `engine rm`): the stamp described a state that is
                // gone, and the retirement sweep must not act on it.
                if manifest.superseded_by.take().is_some() {
                    manifest.superseded_at_epoch = None;
                    let encoded =
                        serde_json::to_string(manifest).context("encode superseded manifest")?;
                    store.update_engine_manifest(&row.tag, &encoded)?;
                    tracing::info!(
                        "fork lane {} is no longer covered by a mainline lane - supersede stamp cleared",
                        row.tag
                    );
                }
                continue;
            };
            if manifest.superseded_by.as_deref() == Some(newest_coverer.as_str()) {
                continue; // already stamped for this coverer
            }
            let first_stamp = manifest.superseded_at_epoch.is_none();
            // The grace clock starts when mainline FIRST covered the
            // fork. A newer release taking over the coverage keeps that
            // start: restarting it would let a weekly update cadence
            // hold the fork forever.
            manifest.superseded_by = Some(newest_coverer.clone());
            manifest.superseded_at_epoch = Some(manifest.superseded_at_epoch.unwrap_or(now));
            let encoded = serde_json::to_string(manifest).context("encode superseded manifest")?;
            store.update_engine_manifest(&row.tag, &encoded)?;
            if first_stamp {
                tracing::warn!(
                    "fork lane {} superseded by {} - mainline now covers its architectures and cache types; model pins clear on next resolve",
                    row.tag,
                    newest_coverer
                );
            } else {
                tracing::info!(
                    "superseded fork lane {} is now covered by {} - its grace clock keeps its first start",
                    row.tag,
                    newest_coverer
                );
            }
        }
        Ok(())
    }

    /// How a retired fork lane comes back: registry lanes through the
    /// registry, a hand-built lane through the build command that made
    /// it (backend = the tag's suffix, source = the commit it pinned).
    #[must_use]
    pub fn fork_rebuild_hint(tag: &str, manifest: &Manifest) -> String {
        if manifest.trust == manifest::TrustTier::Curated {
            return "the registry".to_string();
        }
        match (&manifest.repo, &manifest.ref_pin) {
            (Some(repo), Some(pin)) => {
                let backend = tag.rsplit('-').next().unwrap_or(tag);
                let backend = if backend == tag { "cuda" } else { backend };
                format!("`blazar engine build {backend} --fork {repo}@{pin}`")
            }
            _ => "its source checkout".to_string(),
        }
    }

    /// Supersede step (d): retirement sweep - fork lanes past the
    /// policy's grace period are deleted, EXCEPT rows that are active or
    /// referenced by `pinned_tags` (user pins and in-flight rescue pins
    /// override the lifecycle) and, unless the policy opts them in,
    /// hand-built lanes (they are named with the knob and their rebuild
    /// command instead). The marking step runs first and clears stamps
    /// no mainline lane backs any more, so only a lane mainline really
    /// covers is retired. The log line names how to rebuild the lane.
    fn sweep_retired_lanes(
        &self,
        store: &Store,
        policy: RetirePolicy,
        pinned_tags: &[String],
    ) -> Result<()> {
        if policy.grace_days == 0 {
            return Ok(()); // disabled: never auto-delete
        }
        let cutoff = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs().cast_signed())
            .saturating_sub(
                i64::try_from(policy.grace_days.saturating_mul(86_400)).unwrap_or(i64::MAX),
            );
        for row in store.list_engines()? {
            let Ok(manifest) = Manifest::from_row(&row) else {
                continue;
            };
            if manifest.superseded_at_epoch.is_none_or(|at| at >= cutoff) {
                continue;
            }
            if row.active || pinned_tags.contains(&row.tag) {
                continue;
            }
            // Coverage comes from a lane's `--help` vocabulary, a weak
            // signal next to the work behind a lane the user built: only
            // the explicit opt-in retires it. The stamp stays, so opting
            // in later needs no new marking pass.
            if manifest.trust != manifest::TrustTier::Curated && !policy.retire_hand_built {
                tracing::info!(
                    "hand-built fork lane {} is superseded by {} and past its grace - kept, \
                     only fork_retire_hand_built = true retires a lane the user built; it \
                     rebuilds via {}",
                    row.tag,
                    manifest
                        .superseded_by
                        .as_deref()
                        .unwrap_or("a mainline lane"),
                    Self::fork_rebuild_hint(&row.tag, &manifest)
                );
                continue;
            }
            let dir = self.dirs.engines_dir().join(&row.tag);
            // Retire-to-aside, then row-delete, then discard - the row
            // only disappears once the directory is safely out of the
            // way, and any failure restores the previous state (no
            // ghost row over a deleted dir). A lane that cannot be
            // removed (locked dir, busy store) warns and frees the rest
            // of the pass: one poisoned lane must not block retirement
            // of its siblings on every sweep.
            match remove_engine_row_and_tree(store, &row.tag, &dir, &self.dirs.data_dir) {
                Ok(bytes) => {
                    tracing::warn!(
                        "retired fork lane {} ({} bytes) - rebuild any time via {}",
                        row.tag,
                        bytes,
                        Self::fork_rebuild_hint(&row.tag, &manifest)
                    );
                    self.bus.publish(BlazarEvent::EngineRemoved {
                        tag: row.tag.clone(),
                    });
                }
                Err(e) => {
                    tracing::warn!(
                        "cannot retire fork lane {} dir {} ({e:#}) - skipped this pass",
                        row.tag,
                        dir.display()
                    );
                }
            }
        }
        Ok(())
    }

    /// Delete every OTHER engine of the same kind: a verified, activated
    /// update leaves exactly one build per lane (the user-facing "why do
    /// I see two llama.cpp engines after updating" contract). The `local`
    /// pseudo-tag, `keep_tag` itself, and fork capability lanes survive;
    /// cross-kind rows are untouched. Returns the freed (tag, bytes)
    /// pairs for the summary.
    pub fn prune_siblings(&self, kind: &str, keep_tag: &str) -> Result<Vec<(String, u64)>> {
        let store = Store::open(&self.dirs)?;
        let engines = store.list_engines()?;
        let mut freed = Vec::new();
        for e in engines {
            if e.kind.as_str() != kind
                || e.tag == keep_tag
                || e.tag == LOCAL_TAG
                // Fork lanes are additive siblings, not superseded
                // currency: an upstream update must not delete a lane
                // some model still depends on.
                || is_fork_lane(&e)
            {
                continue;
            }
            let dir = self.dirs.engines_dir().join(&e.tag);
            let mut bytes = 0u64;
            if dir.exists() {
                bytes = engine_dir_bytes(&dir);
                match remove_dir_within(&self.dirs.data_dir, &dir) {
                    Ok(GuardedRemoval::Removed | GuardedRemoval::Absent) => {}
                    Ok(GuardedRemoval::Escaped) => {
                        // Same pairing rule as `prune`: a dir outside the
                        // data root keeps its row - no ghost either way.
                        tracing::warn!(
                            "kept superseded engine {} - its dir resolves outside \
                             the data root",
                            e.tag
                        );
                        continue;
                    }
                    Err(err) => {
                        return Err(anyhow!("prune engine dir {}: {err}", dir.display()));
                    }
                }
            }
            store.delete_engine(&e.tag)?;
            tracing::info!(
                "pruned superseded engine {} ({} bytes) after update to {}",
                e.tag,
                bytes,
                keep_tag
            );
            self.bus
                .publish(BlazarEvent::EngineRemoved { tag: e.tag.clone() });
            freed.push((e.tag, bytes));
        }
        Ok(freed)
    }

    /// Remove engine directories the store has no row for. Rows are the
    /// source of truth: a dir without one is debris from an interrupted
    /// install or a pre-rollback-era upgrade, invisible to `engine list`
    /// yet still eating disk (a 1 GiB `b11064-cuda` survived this way).
    /// A dir is NEVER an orphan while some row's manifest points into it.
    /// The manual pass is ungated - the user asked. The automatic pass
    /// (see [`Self::sweep_install_debris`]) applies the same rules plus
    /// a quiet-period grace so a concurrently running install is never
    /// reaped mid-build.
    pub fn prune_orphan_dirs(&self) -> Result<Vec<(String, u64)>> {
        self.prune_orphan_dirs_inner(None)
    }

    fn prune_orphan_dirs_inner(
        &self,
        grace: Option<std::time::Duration>,
    ) -> Result<Vec<(String, u64)>> {
        let store = Store::open(&self.dirs)?;
        let engines = store.list_engines()?;
        let mut referenced: std::collections::HashSet<PathBuf> = engines
            .iter()
            .filter_map(|e| Manifest::anchored_from_row(e, &self.dirs.data_dir).ok())
            .map(|m| PathBuf::from(m.server_path))
            // A default/empty server_path would match every dir (all paths
            // start_with the empty component list) and disable the sweep.
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        for e in &engines {
            referenced.insert(self.dirs.engines_dir().join(&e.tag));
        }
        let mut freed = Vec::new();
        let mut entries = std::fs::read_dir(self.dirs.engines_dir())
            .with_context(|| format!("list {}", self.dirs.engines_dir().display()))?;
        while let Some(entry) = entries.next().transpose()? {
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let dir = entry.path();
            if referenced
                .iter()
                .any(|r| r == &dir || dir.starts_with(r) || r.starts_with(&dir))
            {
                continue;
            }
            // Automatic pass: rollback asides belong to the stale-aside
            // sweep, which gates on the replacement's final-dir freshness
            // (an aside's own mtime is preserved from its previous life
            // and always looks old). The manual pass keeps removing them
            // directly, as it always has.
            if grace.is_some()
                && dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(RETIRED_ENGINE_PREFIX))
            {
                continue;
            }
            // Automatic pass only: no row AND recently written to - this
            // is very likely an install building right now in another
            // process; the next sweep converges once it goes quiet.
            if grace.is_some_and(|g| dir_recent(&dir, g)) {
                continue;
            }
            let bytes = engine_dir_bytes(&dir);
            // Best-effort: a busy dir (child running from it) is skipped,
            // not fatal - the next sweep catches it. A dir resolving
            // outside the data root (symlinked engines dir) is skipped
            // entirely: it is not this store's to reclaim.
            match remove_dir_within(&self.dirs.data_dir, &dir) {
                Ok(GuardedRemoval::Removed) => {}
                Ok(GuardedRemoval::Absent | GuardedRemoval::Escaped) => continue,
                Err(e) => {
                    tracing::warn!(
                        "orphan engine dir {} could not be removed: {e}",
                        dir.display()
                    );
                    continue;
                }
            }
            let tag = entry.file_name().to_string_lossy().into_owned();
            tracing::info!(
                "pruned orphan engine dir {} ({} bytes, no store row)",
                tag,
                bytes
            );
            freed.push((tag, bytes));
        }
        Ok(freed)
    }

    /// Remove `.retired-` rollback asides left by installs that died
    /// before any outcome arm ran (SIGKILL, power loss, OOM). An aside is
    /// stale unless its tag's final dir looks like a replacement still
    /// building (fresh mtimes anywhere in the tree): every build runs at
    /// the final path, so a quiet or absent final dir means nobody is
    /// coming back for the aside. The retire-to-create_dir_all gap is
    /// microseconds wide and same-tag concurrent installs are already
    /// undefined (see [`retire_engine_dir`]).
    fn sweep_stale_retired_asides(&self, grace: std::time::Duration) -> Vec<(String, u64)> {
        let engines = self.dirs.engines_dir();
        let Ok(entries) = std::fs::read_dir(&engines) else {
            return Vec::new();
        };
        let mut freed = Vec::new();
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            // `.retired-<tag>-<pid>` - tags themselves contain hyphens
            // (b11139-cuda), so split the trailing pid once from the right
            // and refuse anything that does not decode cleanly.
            let Some(rest) = name.strip_prefix(RETIRED_ENGINE_PREFIX) else {
                continue;
            };
            let Some((tag, pid)) = rest.rsplit_once('-') else {
                tracing::warn!("skipping unrecognized retired engine dir {name}");
                continue;
            };
            if tag.is_empty() || pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) {
                tracing::warn!("skipping unrecognized retired engine dir {name}");
                continue;
            }
            // Only the aside entry itself is ever removed; the final-dir
            // path reconstructed here feeds a read-only freshness gate.
            let final_dir = engines.join(tag);
            if final_dir.exists() && dir_recent(&final_dir, grace) {
                continue;
            }
            let bytes = engine_dir_bytes(&entry.path());
            match remove_dir_within(&self.dirs.data_dir, &entry.path()) {
                Ok(GuardedRemoval::Removed) => {}
                Ok(GuardedRemoval::Absent | GuardedRemoval::Escaped) => {
                    tracing::warn!(
                        "skipped stale retired engine {name} - absent or outside \
                         the data root"
                    );
                    continue;
                }
                Err(e) => {
                    tracing::warn!("cannot remove stale retired engine {name}: {e}");
                    continue;
                }
            }
            tracing::info!("swept stale retired engine {name} ({} bytes)", bytes);
            freed.push((name, bytes));
        }
        freed
    }

    /// Interrupted-install debris convergence, run at daemon start and
    /// after installs: stale rollback asides plus row-less dirs, both
    /// grace-gated so a concurrently running install is never reaped.
    /// Fail-open by construction - every step logs and skips on error;
    /// hygiene must never fail the boot that triggered it. Returns what
    /// was reclaimed (tag, bytes) for callers that surface it.
    pub fn sweep_install_debris(&self, grace: std::time::Duration) -> Vec<(String, u64)> {
        let mut freed = self.sweep_stale_retired_asides(grace);
        match self.prune_orphan_dirs_inner(Some(grace)) {
            Ok(mut orphans) => freed.append(&mut orphans),
            Err(e) => tracing::warn!("orphan engine dir sweep skipped: {e:#}"),
        }
        freed
    }

    /// Register a locally built llama-server (`BLAZAR_ENGINE_PATH`) under the
    /// pseudo-tag `local`. Never pruned; activation follows `use_tag`.
    pub fn register_local(
        &self,
        server: &Path,
        extra_env: &std::collections::BTreeMap<String, String>,
    ) -> Result<EngineRow> {
        if !server.exists() {
            return Err(anyhow!(
                "BLAZAR_ENGINE_PATH {} does not exist",
                server.display()
            ));
        }
        // Probe under the configured engine env (e.g. GGML_BACKEND_PATH so
        // a CUDA build actually discovers its GPU) - applied to the probe
        // children directly, never to this process's environment. Keys
        // already present in the parent env keep the parent's value,
        // matching what a serving child would inherit.
        let probe_env: Vec<(String, String)> = extra_env
            .iter()
            .filter(|(k, _)| std::env::var_os(k).is_none())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut m = manifest::probe_with_env(server, LOCAL_TAG, &probe_env)?;
        // Local lane: BLAZAR_ENGINE_PATH is user-owned and usually
        // out-of-tree - relativize is a no-op there by design.
        m.relativize_server_path(&self.dirs.data_dir);
        let row = EngineRow {
            tag: LOCAL_TAG.to_string(),
            asset: "local".into(),
            sha256: "local".into(),
            installed_at: now_secs(),
            active: false,
            manifest: serde_json::to_string(&m)?,
            kind: EngineKind::LlamaCpp,
        };
        let store = Store::open(&self.dirs)?;
        store.upsert_engine(&row)?;
        Ok(row)
    }

    /// Active engine's manifest (probed capabilities). The recorded
    /// server path is re-anchored to this data dir's engines root so rows
    /// installed elsewhere (moved data dir, copied DB) still resolve.
    pub fn active_manifest(&self) -> Result<Option<Manifest>> {
        let store = Store::open(&self.dirs)?;
        let Some(row) = store.active_engine()? else {
            return Ok(None);
        };
        let m = Manifest::anchored_from_row(&row, &self.dirs.data_dir)
            .with_context(|| format!("decode manifest for {}", row.tag))?;
        Ok(Some(m))
    }

    /// Rows whose engine binary is gone while the row survives (dir
    /// deleted underneath the db - manual removal, disk cleanup).
    /// Returns `(tag, kind, anchored path)`; the doctor surface renders
    /// these with the heal command so a ghost row is named instead of
    /// failing spawn/verify silently.
    #[must_use]
    pub fn ghost_engine_rows(&self) -> Vec<(String, EngineKind, String)> {
        let Ok(store) = Store::open(&self.dirs) else {
            return Vec::new();
        };
        let Ok(rows) = store.list_engines() else {
            return Vec::new();
        };
        rows.into_iter()
            .filter_map(|row| {
                let m = Manifest::anchored_from_row(&row, &self.dirs.data_dir).ok()?;
                let anchored = PathBuf::from(&m.server_path);
                if anchored.is_file() {
                    None
                } else {
                    Some((row.tag, row.kind, m.server_path))
                }
            })
            .collect()
    }

    /// Adopt legacy `whisper/bin/<tag>` trees into the engines lane:
    /// move the dir under `engines/` and register it like any engine
    /// install. The legacy lane predates the engines table, so its
    /// installs carry no rows - resolution masked ghost rows and the
    /// lane sat outside `engine prune`'s reach. Called at serve
    /// preflight and before `engine prune` (the one place an
    /// unregistered `engines/<tag>` dir - crash-window debris - is
    /// exposed to deletion). Each tag adopts independently; on failure
    /// the tree is restored to its legacy path and the rest still
    /// adopt. After one clean pass this is a no-op. Returns the
    /// adopted tags, newest first.
    pub fn adopt_whisper_legacy_trees(&self) -> Vec<String> {
        let engines_root = self.dirs.engines_dir();
        let rows = Store::open(&self.dirs)
            .and_then(|store| store.list_engines())
            .unwrap_or_default();
        let mut adopted = Vec::new();
        for legacy_dir in crate::whisper::sorted_tag_dirs(&self.dirs) {
            let Some(tag) = legacy_dir
                .file_name()
                .and_then(|t| t.to_str())
                .map(str::to_string)
            else {
                continue;
            };
            // Already adopted: a whisper row for this tag whose anchored
            // binary resolves (second boot after a first-pass adoption,
            // or a tag the engines lane itself installed).
            let already = rows.iter().any(|row| {
                row.kind == EngineKind::Whisper
                    && row.tag == tag
                    && Manifest::anchored_from_row(row, &self.dirs.data_dir)
                        .is_ok_and(|m| PathBuf::from(&m.server_path).is_file())
            });
            if already {
                continue;
            }
            match self.adopt_whisper_tree(&legacy_dir, &tag, &engines_root) {
                Ok(()) => adopted.push(tag),
                Err(e) => {
                    tracing::warn!(
                        "whisper legacy tree {} not adopted (left serving from the legacy lane): {e}",
                        legacy_dir.display()
                    );
                }
            }
        }
        adopted
    }

    /// Move one legacy whisper tree into the engines lane and register
    /// it. Ordering is zero-loss: probe before anything moves, retire
    /// any stale target aside, rename, register, and on failure rescue
    /// the tree back to its legacy path before restoring the aside.
    fn adopt_whisper_tree(&self, legacy_dir: &Path, tag: &str, engines_root: &Path) -> Result<()> {
        // Adoption can be the first engines-lane writer in a fresh
        // store (live-validated: `engine prune` on a planted legacy
        // tree, no engines dir yet) - the rename target must exist.
        std::fs::create_dir_all(engines_root)
            .with_context(|| format!("mkdir {}", engines_root.display()))?;
        let target = engines_root.join(tag);
        // Probe at the legacy path FIRST: a tree without a runnable
        // whisper-server (corrupt extract, foreign content) must fail
        // before anything moves.
        let bin = find_engine_binary(legacy_dir, &["whisper-server", "whisper-server.exe"])?;
        let label = bin
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|n| n.starts_with("whisper-bin"))
            .unwrap_or("legacy");
        let digest = legacy_tree_digest(&bin)?;
        // A stale target dir (crash between rename and register, or a
        // hand-dropped dir) retires aside so the rename lands on the
        // final path; the aside stays recoverable until registration
        // succeeds.
        let aside = retire_engine_dir(&self.dirs.data_dir, &target)?;
        if let Err(e) = std::fs::rename(legacy_dir, &target) {
            restore_retired_engine(&self.dirs.data_dir, aside.as_deref(), &target);
            return Err(anyhow!(
                "move {} -> {}: {e}",
                legacy_dir.display(),
                target.display()
            ));
        }
        match self.register_engine(target.as_path(), tag, label, &digest, EngineKind::Whisper) {
            Ok(row) => {
                discard_retired_engine(&self.dirs.data_dir, aside.as_deref());
                tracing::info!(
                    "adopted legacy whisper tree {tag} into the engines lane ({})",
                    row.asset
                );
                Ok(())
            }
            Err(e) => {
                // Registration failed after the move: drop any row the
                // failed attempt left behind (upsert is transactional,
                // but never bet data placement on that), rescue the
                // tree back to the legacy lane, then put the aside back.
                if let Ok(store) = Store::open(&self.dirs)
                    && let Err(del) = store.delete_engine(tag)
                {
                    tracing::warn!("cannot drop failed adoption row for {tag}: {del}");
                }
                if let Err(back) = std::fs::rename(&target, legacy_dir) {
                    // The tree cannot go home: it already sits at the
                    // final path, so registration is the only way
                    // forward - retry once before giving up.
                    tracing::error!(
                        "cannot restore {} -> {} ({back}) - retrying registration",
                        target.display(),
                        legacy_dir.display()
                    );
                    let row = self.register_engine(
                        target.as_path(),
                        tag,
                        label,
                        &digest,
                        EngineKind::Whisper,
                    )?;
                    discard_retired_engine(&self.dirs.data_dir, aside.as_deref());
                    tracing::info!(
                        "adopted legacy whisper tree {tag} into the engines lane ({})",
                        row.asset
                    );
                    return Ok(());
                }
                restore_retired_engine(&self.dirs.data_dir, aside.as_deref(), &target);
                Err(e)
            }
        }
    }

    /// Adopt legacy `data/piper` tag dirs into the engines lane (the
    /// TTS lane's pre-engines install tree). Same contract as the
    /// whisper adoption: newest-first, probe-first, crash-safe; a tree
    /// that cannot adopt stays serving from the legacy lane. After one
    /// clean pass this is a no-op. Returns the adopted tags, newest
    /// first.
    pub fn adopt_piper_legacy_trees(&self) -> Vec<String> {
        let engines_root = self.dirs.engines_dir();
        let rows = Store::open(&self.dirs)
            .and_then(|store| store.list_engines())
            .unwrap_or_default();
        let mut adopted = Vec::new();
        for legacy_dir in crate::piper::sorted_tag_dirs(&self.dirs) {
            let Some(tag) = legacy_dir
                .file_name()
                .and_then(|t| t.to_str())
                .map(str::to_string)
            else {
                continue;
            };
            // Already adopted: a piper row for this tag whose anchored
            // binary resolves (second boot after a first-pass adoption,
            // or a tag the engines lane itself installed).
            let already = rows.iter().any(|row| {
                row.kind == EngineKind::Piper
                    && row.tag == tag
                    && Manifest::anchored_from_row(row, &self.dirs.data_dir)
                        .is_ok_and(|m| PathBuf::from(&m.server_path).is_file())
            });
            if already {
                continue;
            }
            match self.adopt_piper_tree(&legacy_dir, &tag, &engines_root) {
                Ok(()) => adopted.push(tag),
                Err(e) => {
                    tracing::warn!(
                        "piper legacy tree {} not adopted (left serving from the legacy lane): {e}",
                        legacy_dir.display()
                    );
                }
            }
        }
        adopted
    }

    /// Move one legacy piper tree into the engines lane and register
    /// it. Ordering is zero-loss: probe before anything moves, retire
    /// any stale target aside, rename, register, and on failure rescue
    /// the tree back to its legacy path before restoring the aside.
    fn adopt_piper_tree(&self, legacy_dir: &Path, tag: &str, engines_root: &Path) -> Result<()> {
        // Adoption can be the first engines-lane writer in a fresh
        // store - the rename target must exist.
        std::fs::create_dir_all(engines_root)
            .with_context(|| format!("mkdir {}", engines_root.display()))?;
        let target = engines_root.join(tag);
        // Probe at the legacy path FIRST: a tree without a runnable
        // piper binary (corrupt extract, foreign content) must fail
        // before anything moves.
        let bin = find_engine_binary(legacy_dir, &["piper", "piper.exe"])?;
        let label = bin
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|n| n.starts_with("piper"))
            .unwrap_or("legacy");
        let digest = legacy_tree_digest(&bin)?;
        // A stale target dir (crash between rename and register, or a
        // hand-dropped dir) retires aside so the rename lands on the
        // final path; the aside stays recoverable until registration
        // succeeds.
        let aside = retire_engine_dir(&self.dirs.data_dir, &target)?;
        if let Err(e) = std::fs::rename(legacy_dir, &target) {
            restore_retired_engine(&self.dirs.data_dir, aside.as_deref(), &target);
            return Err(anyhow!(
                "move {} -> {}: {e}",
                legacy_dir.display(),
                target.display()
            ));
        }
        match self.register_engine(target.as_path(), tag, label, &digest, EngineKind::Piper) {
            Ok(row) => {
                discard_retired_engine(&self.dirs.data_dir, aside.as_deref());
                tracing::info!(
                    "adopted legacy piper tree {tag} into the engines lane ({})",
                    row.asset
                );
                Ok(())
            }
            Err(e) => {
                // Registration failed after the move: drop any row the
                // failed attempt left behind, rescue the tree back to
                // the legacy lane, then put the aside back.
                if let Ok(store) = Store::open(&self.dirs)
                    && let Err(del) = store.delete_engine(tag)
                {
                    tracing::warn!("cannot drop failed adoption row for {tag}: {del}");
                }
                if let Err(back) = std::fs::rename(&target, legacy_dir) {
                    // The tree cannot go home: it already sits at the
                    // final path, so registration is the only way
                    // forward - retry once before giving up.
                    tracing::error!(
                        "cannot restore {} -> {} ({back}) - retrying registration",
                        target.display(),
                        legacy_dir.display()
                    );
                    let row = self.register_engine(
                        target.as_path(),
                        tag,
                        label,
                        &digest,
                        EngineKind::Piper,
                    )?;
                    discard_retired_engine(&self.dirs.data_dir, aside.as_deref());
                    tracing::info!(
                        "adopted legacy piper tree {tag} into the engines lane ({})",
                        row.asset
                    );
                    return Ok(());
                }
                restore_retired_engine(&self.dirs.data_dir, aside.as_deref(), &target);
                Err(e)
            }
        }
    }
}

/// Content digest of a legacy tree's server binary - the honest value
/// an asset download would have carried (upstream ships none for
/// already-extracted trees).
fn legacy_tree_digest(bin: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read as _;
    let mut hasher = Sha256::new();
    let mut file = std::fs::File::open(bin).with_context(|| format!("open {}", bin.display()))?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("hash {}", bin.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

/// Note in the lane's manifest which CUDA wheels its repair just
/// installed, so a later repair reuses the same builds. Reads the stored
/// row fresh and writes it back in stored form (the server path stays
/// data-dir relative).
fn record_runtime_wheels(
    store: &Store,
    tag: &str,
    installed: &[manifest::CudaWheel],
) -> Result<()> {
    let row = store
        .list_engines()?
        .into_iter()
        .find(|row| row.tag == tag)
        .with_context(|| format!("lane {tag} vanished while its repair was recorded"))?;
    let mut manifest =
        Manifest::from_row(&row).with_context(|| format!("read the manifest of {tag}"))?;
    let mut runtime = manifest.cuda_runtime.clone().unwrap_or_default();
    for wheel in installed {
        runtime.wheels.retain(|kept| kept.project != wheel.project);
        runtime.wheels.push(wheel.clone());
    }
    runtime.wheels.sort();
    runtime.installed_at_epoch = now_secs();
    manifest.cuda_runtime = Some(runtime);
    store.update_engine_manifest(tag, &serde_json::to_string(&manifest)?)?;
    Ok(())
}

/// Note in the lane's manifest which release archives it was unpacked
/// from, so a repair can fetch the lane's archive again when the download
/// cache no longer holds it. Reads the stored row fresh and writes it
/// back in stored form.
fn record_archive_assets(store: &Store, tag: &str, assets: &[&gh::GhAsset]) -> Result<()> {
    let row = store
        .list_engines()?
        .into_iter()
        .find(|row| row.tag == tag)
        .with_context(|| format!("lane {tag} vanished while its archives were recorded"))?;
    let mut manifest =
        Manifest::from_row(&row).with_context(|| format!("read the manifest of {tag}"))?;
    manifest.archive_assets = assets.iter().map(|asset| (*asset).clone()).collect();
    store.update_engine_manifest(tag, &serde_json::to_string(&manifest)?)?;
    Ok(())
}

fn now_secs() -> i64 {
    i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    )
    .unwrap_or(i64::MAX)
}

/// Extract a downloaded tar.gz / zip asset into `dir` (strip nothing;
/// roots are discovered). File-backed so GiB-class archives (mistralrs
/// CUDA) stream off disk instead of buffering.
#[allow(clippy::case_sensitive_file_extension_comparisons)] // exact upstream asset names
pub(crate) fn extract_archive_file(path: &Path, dir: &Path, asset_name: &str) -> Result<()> {
    let f = std::fs::File::open(path)
        .with_context(|| format!("open downloaded archive {}", path.display()))?;
    extract_reader(f, dir, asset_name)
}

fn extract_reader<R: std::io::Read + std::io::Seek>(
    r: R,
    dir: &Path,
    asset_name: &str,
) -> Result<()> {
    if std::path::Path::new(asset_name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        let mut zip = zip::ZipArchive::new(r).context("open zip")?;
        zip.extract(dir).context("extract zip")?;
        return Ok(());
    }
    let gz = flate2::read::GzDecoder::new(r);
    let mut archive = tar::Archive::new(gz);
    archive.set_preserve_permissions(true);
    archive.unpack(dir).context("extract tar.gz")?;
    Ok(())
}

/// Find the llama-server binary anywhere under the extracted dir
/// (release archives use `llama-<tag>/llama-server` roots).
pub(crate) fn find_server(dir: &Path) -> Result<PathBuf> {
    find_engine_binary(dir, &["llama-server", "llama-server.exe"])
}

/// Move every file of an extracted runtime payload (cudart companion)
/// into `dst`, flattening whatever root layout the archive used -
/// upstream wraps it in its own top-level dir, and the layout differs
/// per platform, so the merge must not depend on it. Same-filesystem
/// renames; an existing file of the same name wins (the main tarball
/// is authoritative) and the incoming copy is dropped.
fn flatten_payload_into(src: &Path, dst: &Path) -> Result<()> {
    let Ok(entries) = std::fs::read_dir(src) else {
        return Ok(()); // nothing staged: nothing to merge
    };
    for entry in entries.flatten() {
        let from = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            flatten_payload_into(&from, dst)?;
            let _ = std::fs::remove_dir(&from);
        } else {
            let to = dst.join(entry.file_name());
            if to.exists() {
                tracing::debug!(
                    "runtime payload file {} already present - keeping the main tarball's copy",
                    to.display()
                );
                let _ = std::fs::remove_file(&from);
            } else {
                std::fs::rename(&from, &to)
                    .with_context(|| format!("merge {} into {}", from.display(), to.display()))?;
            }
        }
    }
    Ok(())
}

/// Find an engine binary by exact file name anywhere under `dir`,
/// shallowest match first.
pub(crate) fn find_engine_binary(dir: &Path, names: &[&str]) -> Result<PathBuf> {
    fn walk(dir: &Path, names: &[&str], out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            // F86: `DirEntry::file_type` does NOT follow symlinks - a
            // symlinked dir cycles forever under `p.is_dir()` (which
            // does). Only REAL dirs recurse; symlinks are treated as
            // leaf files (matchable, never descended).
            match e.file_type() {
                Ok(ft) if ft.is_dir() => walk(&p, names, out),
                _ => {
                    if p.file_name()
                        .is_some_and(|n| names.iter().any(|want| n == *want))
                    {
                        out.push(p);
                    }
                }
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, names, &mut found);
    found
        .into_iter()
        .min_by_key(|p| p.components().count())
        .ok_or_else(|| {
            anyhow!(
                "no {} binary inside extracted archive",
                names.first().copied().unwrap_or("engine")
            )
        })
}

fn make_executable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            if let Err(e) = std::fs::set_permissions(path, perms) {
                tracing::warn!(target: "blazar::engine", path = %path.display(), error = %e, "chmod +x failed");
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Run a read-only version probe under a time budget. Returns false on
/// spawn failure, non-zero exit, or budget exhaustion.
///
/// No kill on timeout, by design: these probes are self-exiting version
/// checks (never GPU/HTTP work), the worker thread reaps the child
/// whenever it does finish, and sharing the `Child` handle across the
/// waiter and a killer thread reintroduces the classic wait-vs-kill lock
/// race. Bounding the DECISION (not the child's life) is the contract -
/// the previous probe blocked the spawn path indefinitely instead.
fn exec_version_probe(bin: &Path, args: &[&str], budget: std::time::Duration) -> bool {
    let mut cmd = std::process::Command::new(bin);
    cmd.args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // Bounded transient retry (EAGAIN-class under parallel load) - a
    // permanent failure (missing/garbage binary) still fails attempt one.
    let Ok(child) = crate::probe::with_spawn_retry(|| cmd.spawn()) else {
        return false;
    };
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut child = child;
        let _ = tx.send(child.wait().ok());
    });
    matches!(rx.recv_timeout(budget), Ok(Some(st)) if st.success())
}

/// Post-crash liveness check of the ACTIVE engine's own binary, per
/// kind. This gates the supervisor's engine rollback: a false verdict
/// silently de-thrones a healthy engine, so the probe must exec what the
/// lane actually ships - historically this walked for `llama-server` by
/// name only, which structurally failed for sglang (shim is
/// `sglang-server`) and mistral.rs, making EVERY spawn failure on those
/// lanes a guaranteed false rollback.
///
/// Per-kind probes (cheap, no GPU, no torch import):
/// - llamacpp: `llama-server --version` (native exec, 5 s)
/// - sglang: the venv's `importlib.metadata` version read - NOT the
///   shim, which boots python+torch and parses `launch_server` args
///   (slow, and `--version` is not a `launch_server` flag) (15 s)
/// - mistral.rs: `mistralrs --version` (clap, native exec, 15 s)
///
/// `manifest_json` is the engine row's manifest; its `server_path`
/// names the lane binary (relative rows resolve against `data_dir`).
/// llamacpp falls back to a name walk for manifest-less rows; the venv
/// lanes cannot (their layout is the install contract).
#[must_use]
/// One engine lane's liveness probe: the binary, argv, and budget that
/// together prove an install executes. Shared by the supervisor's
/// post-update verify gate and doctor's engine-binary smoke row so the
/// two can never disagree on what "healthy" means for a lane - native
/// lanes answer `--version`, venv lanes read package metadata through
/// their venv python (the shims' own `--version` is an argparse error),
/// and whisper answers `--help` (it has no `--version` flag).
pub struct SmokeProbe {
    pub bin: PathBuf,
    pub args: Vec<String>,
    pub timeout: std::time::Duration,
}

/// Derive a lane's probe from its row manifest. `None` = nothing
/// probeable behind the row (manifest-less legacy rows on lanes whose
/// layout is the install contract, or a dangling anchor).
#[must_use]
pub fn smoke_probe(
    kind: &EngineKind,
    data_dir: &Path,
    manifest_json: Option<&str>,
) -> Option<SmokeProbe> {
    let mut manifest: Option<crate::engine::manifest::Manifest> = manifest_json
        .and_then(|raw| serde_json::from_str::<crate::engine::manifest::Manifest>(raw).ok());
    // Relative rows resolve against the live data dir; legacy absolute
    // rows heal via the anchor when their recorded root is gone.
    if let Some(m) = manifest.as_mut() {
        m.anchor_server_path(data_dir);
    }
    match kind {
        EngineKind::LlamaCpp => {
            let bin = manifest
                .map(|m| PathBuf::from(m.server_path))
                .or_else(|| find_server(&data_dir.join("engines")).ok());
            bin.map(|bin| SmokeProbe {
                bin,
                args: vec!["--version".into()],
                timeout: std::time::Duration::from_secs(5),
            })
        }
        EngineKind::Sglang => venv_metadata_probe(manifest, "sglang"),
        EngineKind::Vllm => venv_metadata_probe(manifest, "vllm"),
        EngineKind::Mlx => venv_metadata_probe(manifest, "mlx_lm"),
        EngineKind::OpenAiHost => venv_metadata_probe(manifest, "litert_lm"),
        // mistral.rs and sd-server both answer --version with a
        // banner and exit 0 (verified v0.9.4 / master-890).
        EngineKind::MistralRs | EngineKind::SdCpp => native_version_probe(manifest),
        // whisper-server has no --version flag (unknown argument,
        // verified b5130) and piper answers --help with its option
        // table the same way - the shared lazy-lane liveness shape:
        // usage on stdout/stderr, exit 0.
        EngineKind::Whisper | EngineKind::Piper | EngineKind::SpeechCpp => {
            native_help_probe(manifest)
        }
        // kokoro's shim speaks HTTP, not CLI flags: the venv python
        // reading the installed package version is the liveness probe
        // (the sglang/mlx venv-lane shape).
        EngineKind::Kokoro => venv_metadata_probe(manifest, "kokoro_onnx"),
    }
}

/// `server_path` = `<engines>/<tag>/<name>-server` -> the venv sits next
/// to the shim (`sglang_install` layout contract);
/// the venv python is the real liveness check - no torch import, just
/// a metadata read.
fn venv_metadata_probe(
    manifest: Option<crate::engine::manifest::Manifest>,
    package: &str,
) -> Option<SmokeProbe> {
    let py = manifest
        .map(|m| PathBuf::from(m.server_path))
        .and_then(|shim| shim.parent().map(|d| d.join("venv/bin/python")));
    py.map(|bin| SmokeProbe {
        bin,
        args: vec![
            "-c".into(),
            format!("import importlib.metadata as m; print(m.version(\"{package}\"))"),
        ],
        timeout: std::time::Duration::from_secs(15),
    })
}

fn native_version_probe(manifest: Option<crate::engine::manifest::Manifest>) -> Option<SmokeProbe> {
    manifest
        .map(|m| PathBuf::from(m.server_path))
        .map(|bin| SmokeProbe {
            bin,
            args: vec!["--version".into()],
            timeout: std::time::Duration::from_secs(15),
        })
}

fn native_help_probe(manifest: Option<crate::engine::manifest::Manifest>) -> Option<SmokeProbe> {
    manifest
        .map(|m| PathBuf::from(m.server_path))
        .map(|bin| SmokeProbe {
            bin,
            args: vec!["--help".into()],
            timeout: std::time::Duration::from_secs(15),
        })
}

#[must_use]
pub fn verify_engine_binary(
    kind: &EngineKind,
    data_dir: &Path,
    manifest_json: Option<&str>,
) -> bool {
    smoke_probe(kind, data_dir, manifest_json).is_some_and(|probe| {
        let argv: Vec<&str> = probe.args.iter().map(String::as_str).collect();
        exec_version_probe(&probe.bin, &argv, probe.timeout)
    })
}

/// The rollback target for a newest-first engine list (the order
/// [`Store::list_engines`] returns): the next-older row of the ACTIVE
/// row's kind. Kinds are separate universes - a text-lane rollback once
/// stepped onto the whisper voice-lane row and silently deactivated
/// serving (live incident 2026-09-26: `engine rollback` crossed into
/// `b5130/whisper` while the user expected a llama.cpp step).
#[must_use]
/// Classic Levenshtein edit distance (two-row DP). Local copy because the
/// runtime crate cannot depend on the gateway's resolver copy.
fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != *cb);
            cur.push((prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b_chars.len()]
}

/// Nearest installed tags by edit distance, same kind as nothing in
/// particular - closest wins, ties broken by list order (newest first).
fn nearest_tags(tag: &str, engines: &[EngineRow], limit: usize) -> Vec<String> {
    let mut ranked: Vec<(usize, &str)> = engines
        .iter()
        .map(|e| (edit_distance(tag, &e.tag), e.tag.as_str()))
        .collect();
    ranked.sort_by_key(|(d, _)| *d);
    ranked
        .into_iter()
        .take(limit)
        .map(|(_, t)| t.to_string())
        .collect()
}

/// Teaching error for `engine use <tag>` on a tag that is not installed.
fn dead_tag_error(tag: &str, engines: &[EngineRow]) -> anyhow::Error {
    if engines.is_empty() {
        return anyhow::anyhow!(
            "engine tag {tag:?} is not installed and no engines are installed yet \
             (start with `blazar engine install`)"
        );
    }
    let nearest = nearest_tags(tag, engines, 3);
    anyhow::anyhow!(
        "engine tag {tag:?} is not installed (pruned by an update, or never pulled). \
         Nearest installed tags: {}. Installed: {}. \
         Hint: `blazar engine list` shows every lane.",
        nearest.join(", "),
        engines
            .iter()
            .map(|e| e.tag.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The rollback anchor: the row AFTER the first active serving row in
/// newest-first order - the previous holder of the serving slot, the one
/// `use_tag` demoted when the current holder took the slot. Cross-kind
/// rows inside the serving slot qualify (one slot); rows of other slots
/// - audio lanes, sd.cpp - are never rollback targets.
#[must_use]
pub fn rollback_candidate(engines: &[EngineRow]) -> Option<&EngineRow> {
    engines
        .iter()
        .filter(|e| e.kind.is_serving_lane())
        .skip_while(|e| !e.active)
        .nth(1)
}

/// The install-time check of a freshly built pip venv.
///
/// A RECORD mismatch that the installer's cache can explain is repaired
/// first: when the wheel's own unpacked copy carries exactly the bytes
/// that landed in the venv, the publisher's RECORD is what is wrong and
/// its line is corrected (then logged). Every other mismatch - and any
/// left over after a repair - fails the install with the verifier's
/// drift error. `engine verify` stays strict; it never needs the cache,
/// because the row digest is taken after the repair.
async fn verify_pip_venv(engine_dir: &Path) -> Result<String> {
    let drift = match pip_verify::verify_venv_record(engine_dir) {
        Ok(digest) => return Ok(digest),
        Err(drift) => drift,
    };
    let Some(cache_dir) = installer_cache_dir().await else {
        return Err(drift);
    };
    // The strict verdict stands; a repair attempt cannot add fault.
    let Ok(corrected) = pip_verify::correct_stale_publisher_digests(engine_dir, &cache_dir) else {
        return Err(drift);
    };
    if corrected.is_empty() {
        return Err(drift);
    }
    pip_verify::verify_venv_record(engine_dir)
}

/// Where the installer unpacks wheels: `UV_CACHE_DIR` when set, else
/// what `uv` reports for its cache directory.
async fn installer_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = cache_dir_from(std::env::var_os("UV_CACHE_DIR").as_deref(), None) {
        return Some(dir);
    }
    let reported = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tokio::process::Command::new("uv")
            .arg("cache")
            .arg("dir")
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    cache_dir_from(None, Some(&String::from_utf8_lossy(&reported.stdout)))
}

/// `env`: the `UV_CACHE_DIR` value; `uv_output`: what `uv cache dir`
/// printed. A blank value counts as unset.
fn cache_dir_from(env: Option<&std::ffi::OsStr>, uv_output: Option<&str>) -> Option<PathBuf> {
    if let Some(dir) = env.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    uv_output
        .and_then(|out| out.lines().map(str::trim).find(|line| !line.is_empty()))
        .map(PathBuf::from)
}

#[cfg(test)]
mod rollback_tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected
    use super::*;

    fn row(tag: &str, installed_at: i64, active: bool, kind: EngineKind) -> EngineRow {
        EngineRow {
            tag: tag.to_string(),
            asset: String::new(),
            sha256: String::new(),
            installed_at,
            active,
            manifest: String::new(),
            kind,
        }
    }

    #[test]
    fn unit__edit_distance__sanity_matrix() {
        assert_eq!(edit_distance("", ""), 0);
        assert_eq!(edit_distance("kit", "kat"), 1);
        assert_eq!(edit_distance("", "abc"), 3);
        assert_eq!(edit_distance("b11339-cuda", "b11344-cuda"), 2);
    }

    #[test]
    fn unit__nearest_tags__ranks_by_distance_and_keeps_list_order_on_ties() {
        // Newest-first, exactly the order list_engines returns.
        let engines = vec![
            row("b11344-cuda", 400, true, EngineKind::LlamaCpp),
            row("sglang-0.5.21", 350, false, EngineKind::Sglang),
            row("b5130", 300, false, EngineKind::Whisper),
        ];
        let nearest = nearest_tags("b11339-cuda", &engines, 3);
        assert_eq!(nearest.first().map(String::as_str), Some("b11344-cuda"));
        assert_eq!(nearest.len(), 3, "limit must bound the hint list");
        // Ties resolve in list order (newest first), never scrambled.
        let tie = nearest_tags("b5131", &engines, 2);
        assert_eq!(tie.first().map(String::as_str), Some("b5130"));
    }

    #[test]
    fn unit__dead_tag_error__teaches_with_nearest_and_full_list() {
        let engines = vec![
            row("b11344-cuda", 400, true, EngineKind::LlamaCpp),
            row("sglang-0.5.21", 350, false, EngineKind::Sglang),
        ];
        let msg = dead_tag_error("b11339-cuda", &engines).to_string();
        assert!(msg.contains("b11339-cuda"), "must name the requested tag");
        assert!(
            msg.contains("Nearest installed tags:"),
            "must offer the hint"
        );
        assert!(msg.contains("b11344-cuda"), "nearest hint must be present");
        assert!(
            msg.contains("sglang-0.5.21"),
            "installed list must be complete"
        );
        assert!(
            msg.contains("engine list"),
            "must point at the listing command"
        );

        // Empty store: a different teaching arm, not a nearest-tags
        // list over zero rows.
        let empty = dead_tag_error("anything", &[]).to_string();
        assert!(empty.contains("no engines are installed"), "got {empty}");
    }

    /// The rollback anchor only ever targets the serving slot: rows of
    /// other slots - audio lanes, sd.cpp - are skipped, never targeted.
    #[test]
    fn unit__rollback_candidate__other_slot_rows_are_never_targets() {
        // Newest-first, exactly the order list_engines returns.
        let engines = vec![
            row("b11193-cuda", 400, true, EngineKind::LlamaCpp),
            row("b5130", 350, false, EngineKind::Whisper),
            row("master-919", 300, false, EngineKind::SdCpp),
            row("local", 200, false, EngineKind::LlamaCpp),
        ];
        assert_eq!(
            rollback_candidate(&engines).map(|e| e.tag.as_str()),
            Some("local")
        );

        // Only non-serving rows below the active one: no serving target
        // exists - the caller must refuse, not leave the slot.
        let voice_only_below = vec![
            row("b11193-cuda", 400, true, EngineKind::LlamaCpp),
            row("b5130", 350, false, EngineKind::Whisper),
        ];
        assert!(rollback_candidate(&voice_only_below).is_none());

        // No active row: nothing to roll back from.
        let no_active = vec![row("b11193-cuda", 400, false, EngineKind::LlamaCpp)];
        assert!(rollback_candidate(&no_active).is_none());
    }

    /// The previous holder of the serving slot can be a DIFFERENT kind:
    /// one slot means the demoted llama.cpp is the rollback target after
    /// a vLLM took its place.
    #[test]
    fn unit__rollback_candidate__previous_holder_of_the_serving_slot_is_the_target() {
        let engines = vec![
            row("s9-venv", 400, true, EngineKind::Sglang),
            row("b11193-cuda", 300, false, EngineKind::LlamaCpp),
            row("master-919", 200, false, EngineKind::SdCpp),
        ];
        assert_eq!(
            rollback_candidate(&engines).map(|e| e.tag.as_str()),
            Some("b11193-cuda")
        );

        // An active sd.cpp row is not the serving slot: no rollback
        // anchor even though a serving row sits below it.
        let sdcpp_active = vec![
            row("master-919", 400, true, EngineKind::SdCpp),
            row("b11193-cuda", 300, false, EngineKind::LlamaCpp),
        ];
        assert!(rollback_candidate(&sdcpp_active).is_none());
    }
}

#[cfg(test)]
mod verify_tests {
    // Established unit__scenario__expected naming convention for the suite.
    #![allow(non_snake_case)]
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn unit__archive_digest__bare_and_prefixed_rows_name_their_archive_and_others_do_not() {
        let hex = "511b671f876c6c63d48c0bc786d9b5cccf2b87c937c950600b253c964ad9f174";
        assert_eq!(archive_digest(hex), Some(hex));
        assert_eq!(archive_digest(&format!("sha256:{hex}")), Some(hex));
        assert_eq!(archive_digest(&format!("  {hex}\t")), Some(hex));
        assert_eq!(archive_digest("unverified"), None);
        assert_eq!(archive_digest(""), None);
        assert_eq!(archive_digest("   "), None);
        assert_eq!(archive_digest(&format!("pip:{hex}")), None);
    }

    fn fake_bin(dir: &std::path::Path, rel: &str, body: &str) -> PathBuf {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        make_executable(&p);
        p
    }

    // Only the unix-gated probe tests read the manifest; Windows has no
    // success-path tests in this module (fake bins are shell scripts).
    #[cfg(unix)]
    fn manifest_for(server_path: &std::path::Path) -> String {
        serde_json::json!({
            "tag": "t-test",
            "build_number": 1,
            "version_raw": "t",
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": server_path.display().to_string(),
        })
        .to_string()
    }

    #[test]
    // The fake bins are unix shell scripts; Windows cannot spawn an
    // extensionless script, so the success-path probes run on unix only.
    #[cfg(unix)]
    fn unit__verify_engine_binary__llamacpp_version_probe() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = fake_bin(tmp.path(), "llama-b/llama-server", "exit 0");
        assert!(verify_engine_binary(
            &EngineKind::LlamaCpp,
            tmp.path(),
            Some(&manifest_for(&bin))
        ));
        let bad = fake_bin(tmp.path(), "llama-bad/llama-server", "exit 3");
        assert!(!verify_engine_binary(
            &EngineKind::LlamaCpp,
            tmp.path(),
            Some(&manifest_for(&bad))
        ));
    }

    #[test]
    // Storage-invariant rows carry a data-dir-relative server_path - the
    // probe must anchor them before spawning the binary.
    #[cfg(unix)]
    fn unit__verify_engine_binary__relative_row_anchors_to_data_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        fake_bin(&data, "engines/b1-cuda/llama-server", "exit 0");
        let manifest = serde_json::json!({
            "tag": "b1-cuda",
            "build_number": 1,
            "version_raw": "t",
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": "engines/b1-cuda/llama-server",
        })
        .to_string();
        assert!(verify_engine_binary(
            &EngineKind::LlamaCpp,
            &data,
            Some(&manifest)
        ));
    }

    #[test]
    // The fake bins are unix shell scripts; Windows cannot spawn an
    // extensionless script, so the success-path probes run on unix only.
    #[cfg(unix)]
    fn unit__verify_engine_binary__sglang_venv_metadata_probe() {
        let tmp = tempfile::tempdir().unwrap();
        // The flashinfer-class regression pin: a sglang dir with NO
        // llama-server anywhere and a WORKING venv must verify TRUE -
        // the old name-walk probe returned false unconditionally for
        // this lane and rolled healthy engines back.
        let shim = fake_bin(tmp.path(), "sglang-server", "exec venv/bin/python \"$@\"");
        fake_bin(
            tmp.path(),
            "venv/bin/python",
            "echo 0.5.19 # fake metadata read",
        );
        assert!(verify_engine_binary(
            &EngineKind::Sglang,
            tmp.path(),
            Some(&manifest_for(&shim))
        ));
        // Broken venv python (non-zero exit) must fail the probe.
        let tmp2 = tempfile::tempdir().unwrap();
        let shim2 = fake_bin(tmp2.path(), "sglang-server", "exec venv/bin/python \"$@\"");
        fake_bin(tmp2.path(), "venv/bin/python", "exit 1");
        assert!(!verify_engine_binary(
            &EngineKind::Sglang,
            tmp2.path(),
            Some(&manifest_for(&shim2))
        ));
    }

    #[test]
    // The fake bins are unix shell scripts; Windows cannot spawn an
    // extensionless script, so the success-path probes run on unix only.
    #[cfg(unix)]
    fn unit__verify_engine_binary__mistralrs_version_probe() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = fake_bin(tmp.path(), "mistralrs", "echo mistralrs 0.9.3; exit 0");
        assert!(verify_engine_binary(
            &EngineKind::MistralRs,
            tmp.path(),
            Some(&manifest_for(&bin))
        ));
        // No manifest (legacy row): the venv lanes cannot fall back to a
        // name walk - their layout is the install contract.
        assert!(!verify_engine_binary(
            &EngineKind::MistralRs,
            tmp.path(),
            None
        ));
    }

    #[test]
    // whisper-server has no --version flag - its probe is --help
    // (verified b5130). Anchored rows verify like every other lane;
    // manifest-less rows and ghost anchors stay unverifiable, which is
    // what the adoption heals.
    #[cfg(unix)]
    fn unit__verify_engine_binary__whisper_help_probe() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = fake_bin(tmp.path(), "whisper-server", "exit 0");
        assert!(verify_engine_binary(
            &EngineKind::Whisper,
            tmp.path(),
            Some(&manifest_for(&bin))
        ));
        assert!(!verify_engine_binary(
            &EngineKind::Whisper,
            tmp.path(),
            None
        ));
        let ghost = serde_json::json!({
            "tag": "b5130",
            "build_number": 5130,
            "version_raw": "t",
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": "engines/b5130/whisper-bin-ubuntu-x64/whisper-server",
        })
        .to_string();
        assert!(!verify_engine_binary(
            &EngineKind::Whisper,
            tmp.path(),
            Some(&ghost)
        ));
    }

    #[test]
    fn unit__exec_version_probe__budget_bounds_the_decision_not_the_child() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = fake_bin(tmp.path(), "slow-probe", "sleep 30; exit 0");
        let t0 = std::time::Instant::now();
        let ok = exec_version_probe(&bin, &["--version"], std::time::Duration::from_secs(1));
        assert!(!ok, "budget exhaustion must read as a failed probe");
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(5),
            "probe must return at roughly the budget, not the child lifetime"
        );
    }

    /// `register_or_clean` pins: an unusable binary (exec-format /
    /// SIGILL-class probe failure) must take its whole engine dir with
    /// it - the engines/b11005-cuda 927 MiB orphan lesson - while a
    /// healthy dir registers normally. Linux-only: the fixtures are
    /// /bin/sh scripts.
    #[cfg(target_os = "linux")]
    mod register_or_clean_tests {
        use super::super::*;
        use super::fake_bin;
        use blazar_core::engine_kind::EngineKind;

        fn manager_in(tmp: &tempfile::TempDir) -> EngineManager {
            EngineManager {
                dirs: blazar_core::BlazarDirs {
                    config_dir: tmp.path().join("cfg"),
                    data_dir: tmp.path().join("data"),
                },
                gh: GhClient::with_base("http://127.0.0.1", None).expect("gh client"),
                bus: crate::events::EventBus::default(),
                asset_override: "auto".into(),
                package_index: health::PYPI_PROJECT_JSON.to_string(),
            }
        }

        /// A llama-server that satisfies the probe contract: `--version`
        /// prints a `version:` line with a build number, `--help` exits 0.
        fn healthy_server(dir: &std::path::Path) {
            fake_bin(
                dir,
                "llama-server",
                "case \"$1\" in --version) echo 'version: 4242 (stub)';; --help) echo 'usage: stub';; esac; exit 0",
            );
        }

        #[test]
        fn unit__register_or_clean__probe_failure_removes_the_dir() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/b1-cuda");
            // Garbage bytes with the +x bit: spawn fails at exec - the
            // same register-tail failure class as a SIGILL'd asset.
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("llama-server"), b"not an elf").unwrap();
            make_executable(&dir.join("llama-server"));
            let err = mgr
                .register_or_clean(
                    &dir,
                    "b1-cuda",
                    "ubuntu-cuda-12.8-x64",
                    "x",
                    EngineKind::LlamaCpp,
                )
                .expect_err("garbage binary must fail the probe");
            assert!(
                format!("{err:#}").contains(ENGINE_PROBE_FAILED),
                "probe-class failures carry the marker: {err:#}"
            );
            assert!(!dir.exists(), "probe-failed engine dir must be removed");
        }

        #[test]
        fn unit__register_or_clean__healthy_stub_registers_and_keeps_dir() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/b2-cuda");
            std::fs::create_dir_all(&dir).unwrap();
            healthy_server(&dir);
            let row = mgr
                .register_or_clean(
                    &dir,
                    "b2-cuda",
                    "ubuntu-cuda-12.8-x64",
                    "x",
                    EngineKind::LlamaCpp,
                )
                .expect("healthy stub registers");
            assert_eq!(row.tag, "b2-cuda");
            assert!(dir.exists(), "healthy engine dir survives");
            assert!(dir.join("llama-server").exists(), "binary survives");
        }
    }

    /// `install_with_rollback` contract: a failed replacement must never
    /// cost the previously installed engine (dir + row), and a successful
    /// one must not leak the retired copy. Linux-only: the fixtures are
    /// /bin/sh scripts.
    #[cfg(target_os = "linux")]
    mod engine_verify_tests {
        use super::super::*;
        use super::fake_bin;
        use blazar_core::engine_kind::EngineKind;
        use blazar_core::store::{EngineRow, Store};

        /// Like `manager_in` but the download cache is controllable: the
        /// GH-lane verify arms need a real (or absent) cache root to
        /// prove blob re-hashing and honest cache-miss skips.
        fn manager_with_cache(
            tmp: &tempfile::TempDir,
            cache: Option<std::path::PathBuf>,
        ) -> EngineManager {
            EngineManager {
                dirs: blazar_core::BlazarDirs {
                    config_dir: tmp.path().join("cfg"),
                    data_dir: tmp.path().join("data"),
                },
                gh: GhClient::with_base("http://127.0.0.1", None)
                    .expect("gh client")
                    .with_downloads_cache(cache),
                bus: crate::events::EventBus::default(),
                asset_override: "auto".into(),
                package_index: health::PYPI_PROJECT_JSON.to_string(),
            }
        }

        /// A llama-server that satisfies the probe contract: `--version`
        /// prints a `version:` line with a build number, `--help` exits 0.
        fn healthy_server(dir: &std::path::Path) {
            fake_bin(
                dir,
                "llama-server",
                "case \"$1\" in --version) echo 'version: 4242 (stub)';; --help) echo 'usage: stub';; esac; exit 0",
            );
        }

        /// Seed an installed engine row (plus a probe-healthy dir) so
        /// `verify_installed` has something to chew on. Returns the dir.
        fn seed_engine(mgr: &EngineManager, tag: &str, sha256: &str) -> std::path::PathBuf {
            let dir = mgr.dirs.engines_dir().join(tag);
            std::fs::create_dir_all(&dir).unwrap();
            healthy_server(&dir);
            Store::open(&mgr.dirs)
                .unwrap()
                .upsert_engine(&EngineRow {
                    tag: tag.to_string(),
                    asset: "fixture".into(),
                    sha256: sha256.into(),
                    installed_at: 1,
                    active: true,
                    manifest: "{}".into(),
                    kind: EngineKind::LlamaCpp,
                })
                .unwrap();
            dir
        }

        /// A minimal venv with one RECORD manifest (mirrors the
        /// `install_with_rollback_tests` fixture).
        fn fake_venv(dir: &std::path::Path) {
            use base64::Engine as _;
            use sha2::Digest as _;
            let b64 = |bytes: &[u8]| {
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sha2::Sha256::digest(bytes))
            };
            let site = dir.join("venv/lib/python3.12/site-packages");
            let dist = site.join("stubpkg-1.0.dist-info");
            std::fs::create_dir_all(site.join("stubpkg")).unwrap();
            std::fs::create_dir_all(&dist).unwrap();
            let init_bytes = b"# lane stub\n";
            let weird_bytes = b"# comma, quoted path\n";
            let meta_bytes = b"Metadata-Version: 2.1\n";
            std::fs::write(site.join("stubpkg/__init__.py"), init_bytes).unwrap();
            std::fs::write(site.join("stubpkg/weird, name.py"), weird_bytes).unwrap();
            std::fs::write(dist.join("METADATA"), meta_bytes).unwrap();
            let record = format!(
                "stubpkg/__init__.py,sha256={},{}\n\"stubpkg/weird, name.py\",sha256={},{}\n\
                 stubpkg-1.0.dist-info/METADATA,sha256={},{}\n\
                 stubpkg-1.0.dist-info/RECORD,,\n",
                b64(init_bytes),
                init_bytes.len(),
                b64(weird_bytes),
                weird_bytes.len(),
                b64(meta_bytes),
                meta_bytes.len(),
            );
            std::fs::write(dist.join("RECORD"), record).unwrap();
        }

        fn hex_sha256(bytes: &[u8]) -> String {
            use sha2::Digest as _;
            let digest = sha2::Sha256::digest(bytes);
            digest.iter().fold(String::new(), |mut acc, b| {
                use std::fmt::Write as _;
                let _ = write!(acc, "{b:02x}");
                acc
            })
        }

        #[tokio::test]
        async fn unit__engine_verify__pip_row_reverifies_venv_record() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_with_cache(&tmp, None);
            let dir = tmp.path().join("data/engines/sglang-9.9.9");
            std::fs::create_dir_all(&dir).unwrap();
            fake_venv(&dir);
            let digest = crate::engine::pip_verify::verify_venv_record(&dir).unwrap();
            seed_engine(&mgr, "sglang-9.9.9", &digest);
            let store = Store::open(&mgr.dirs).unwrap();
            let report = mgr.verify_installed(&store, "sglang-9.9.9").await.unwrap();
            assert_eq!(
                report,
                EngineVerifyReport::Verified {
                    tag: "sglang-9.9.9".into(),
                    digest,
                    detail: "venv re-verified against its RECORD manifests".into(),
                }
            );
        }

        #[tokio::test]
        async fn unit__engine_verify__pip_row_detects_venv_drift() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_with_cache(&tmp, None);
            let dir = tmp.path().join("data/engines/sglang-9.9.9");
            std::fs::create_dir_all(&dir).unwrap();
            fake_venv(&dir);
            let digest = crate::engine::pip_verify::verify_venv_record(&dir).unwrap();
            seed_engine(&mgr, "sglang-9.9.9", &digest);
            std::fs::write(
                dir.join("venv/lib/python3.12/site-packages/stubpkg/__init__.py"),
                b"tampered after install\n",
            )
            .unwrap();
            let store = Store::open(&mgr.dirs).unwrap();
            let report = mgr.verify_installed(&store, "sglang-9.9.9").await.unwrap();
            match report {
                EngineVerifyReport::Mismatch { tag, detail } => {
                    assert_eq!(tag, "sglang-9.9.9");
                    assert!(
                        detail.contains("drifted from its RECORD"),
                        "detail names the drift: {detail}"
                    );
                    assert!(
                        detail.contains("stubpkg/__init__.py"),
                        "detail names the file: {detail}"
                    );
                }
                other => panic!("expected Mismatch, got {other:?}"),
            }
        }

        #[tokio::test]
        async fn unit__engine_verify__unverified_row_points_at_reinstall() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_with_cache(&tmp, None);
            seed_engine(&mgr, "llamacpp-b0000", "unverified");
            let store = Store::open(&mgr.dirs).unwrap();
            let report = mgr
                .verify_installed(&store, "llamacpp-b0000")
                .await
                .unwrap();
            assert_eq!(
                report,
                EngineVerifyReport::Unverified {
                    tag: "llamacpp-b0000".into(),
                    reason: "row predates digest recording".into(),
                }
            );
        }

        #[tokio::test]
        async fn unit__engine_verify__gh_row_rehashes_cached_archive() {
            let tmp = tempfile::tempdir().unwrap();
            let cache = tmp.path().join("cache");
            std::fs::create_dir_all(&cache).unwrap();
            let archive = b"fixture llama.cpp archive bytes";
            std::fs::write(cache.join("llama-b12728-bin-ubuntu.zip"), archive).unwrap();
            let mgr = manager_with_cache(&tmp, Some(cache));
            let digest = hex_sha256(archive);
            seed_engine(&mgr, "b12728-cuda", &digest);
            let store = Store::open(&mgr.dirs).unwrap();
            let report = mgr.verify_installed(&store, "b12728-cuda").await.unwrap();
            match report {
                EngineVerifyReport::Verified {
                    tag,
                    digest: live,
                    detail,
                } => {
                    assert_eq!(tag, "b12728-cuda");
                    assert_eq!(live, digest);
                    assert!(
                        detail.contains("cached archive"),
                        "detail says what was hashed: {detail}"
                    );
                }
                other => panic!("expected Verified, got {other:?}"),
            }
        }

        #[tokio::test]
        async fn unit__engine_verify__gh_digest_prefix_stripped_and_missing_cache_skips() {
            let tmp = tempfile::tempdir().unwrap();
            let cache = tmp.path().join("cache");
            std::fs::create_dir_all(&cache).unwrap();
            let mgr = manager_with_cache(&tmp, Some(cache));
            let digest = hex_sha256(b"never cached anywhere");
            seed_engine(&mgr, "kokoro-1.0", &format!("sha256:{digest}"));
            let store = Store::open(&mgr.dirs).unwrap();
            let report = mgr.verify_installed(&store, "kokoro-1.0").await.unwrap();
            assert_eq!(
                report,
                EngineVerifyReport::CacheMiss {
                    tag: "kokoro-1.0".into(),
                    digest,
                }
            );
        }

        #[tokio::test]
        async fn unit__engine_verify__missing_row_and_missing_dir_are_loud() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_with_cache(&tmp, None);
            let store = Store::open(&mgr.dirs).unwrap();
            let report = mgr.verify_installed(&store, "ghost").await.unwrap();
            assert_eq!(
                report,
                EngineVerifyReport::NotFound {
                    tag: "ghost".into()
                }
            );

            let dir = seed_engine(&mgr, "vanishing", "unverified");
            std::fs::remove_dir_all(&dir).unwrap();
            let report = mgr.verify_installed(&store, "vanishing").await.unwrap();
            assert_eq!(
                report,
                EngineVerifyReport::DirMissing {
                    tag: "vanishing".into(),
                    path: dir,
                }
            );
        }

        #[tokio::test]
        async fn unit__engine_verify_all__sweeps_every_row_in_list_order() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_with_cache(&tmp, None);
            // Rows land newest-first in `blazar engine list` order: the
            // digest-carrying pip lane seeded last must head the sweep,
            // and the digest-less legacy row must still be reported
            // rather than skipped silently.
            seed_engine(&mgr, "legacy-lane", "unverified");
            let pip = seed_engine(&mgr, "pip-lane", "unverified");
            fake_venv(&pip);
            let digest = super::super::pip_verify::verify_venv_record(&pip).unwrap();
            seed_engine(&mgr, "pip-lane", &digest);
            let store = Store::open(&mgr.dirs).unwrap();
            let reports = mgr.verify_installed_all(&store).await.unwrap();
            assert_eq!(reports.len(), 2);
            assert_eq!(reports[0].0, "pip-lane");
            assert_eq!(reports[1].0, "legacy-lane");
            assert_eq!(
                reports[0].1,
                EngineVerifyReport::Verified {
                    tag: "pip-lane".into(),
                    digest,
                    detail: "venv re-verified against its RECORD manifests".into(),
                }
            );
            assert!(matches!(
                reports[1].1,
                EngineVerifyReport::Unverified { .. }
            ));
        }
    }

    #[cfg(target_os = "linux")]
    mod install_with_rollback_tests {
        use super::super::*;
        use super::fake_bin;
        use blazar_core::engine_kind::EngineKind;
        use blazar_core::store::{EngineRow, Store};

        fn manager_in(tmp: &tempfile::TempDir) -> EngineManager {
            EngineManager {
                dirs: blazar_core::BlazarDirs {
                    config_dir: tmp.path().join("cfg"),
                    data_dir: tmp.path().join("data"),
                },
                gh: GhClient::with_base("http://127.0.0.1", None).expect("gh client"),
                bus: crate::events::EventBus::default(),
                asset_override: "auto".into(),
                package_index: health::PYPI_PROJECT_JSON.to_string(),
            }
        }

        /// A llama-server that satisfies the probe contract: `--version`
        /// prints a `version:` line with a build number, `--help` exits 0.
        fn healthy_server(dir: &std::path::Path) {
            fake_bin(
                dir,
                "llama-server",
                "case \"$1\" in --version) echo 'version: 4242 (stub)';; --help) echo 'usage: stub';; esac; exit 0",
            );
        }

        /// Installed engine to protect: healthy binary, a marker file,
        /// and the store row that serves it.
        fn seed_installed_engine(mgr: &EngineManager, dir: &std::path::Path, tag: &str) {
            std::fs::create_dir_all(dir).unwrap();
            healthy_server(dir);
            std::fs::write(dir.join("marker"), b"previous build").unwrap();
            let store = Store::open(&mgr.dirs).unwrap();
            store
                .upsert_engine(&EngineRow {
                    tag: tag.to_string(),
                    asset: "old".into(),
                    sha256: "old".into(),
                    installed_at: 1,
                    active: true,
                    manifest: "{}".into(),
                    kind: EngineKind::LlamaCpp,
                })
                .unwrap();
        }

        fn aside_leftovers(mgr: &EngineManager) -> Vec<String> {
            let engines_dir = mgr.dirs.engines_dir();
            if !engines_dir.exists() {
                return Vec::new();
            }
            std::fs::read_dir(engines_dir)
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with(".retired-"))
                .collect()
        }

        #[tokio::test]
        async fn unit__latest_or_fallback__registry_latest_wins() {
            let resolved = latest_or_fallback(
                "sglang",
                std::future::ready(Ok("0.5.23".to_string())),
                "0.5.19",
            )
            .await;
            assert_eq!(resolved, "0.5.23");
        }

        #[tokio::test]
        async fn unit__latest_or_fallback__pre_release_tag_falls_back() {
            // Registry "latest" can be a pre-release (`0.5.24rc1`) whose
            // tag the lane cannot install; the last verified release wins.
            let resolved = latest_or_fallback(
                "sglang",
                std::future::ready(Ok("0.5.24rc1".to_string())),
                "0.5.19",
            )
            .await;
            assert_eq!(resolved, "0.5.19");
        }

        #[tokio::test]
        async fn unit__latest_or_fallback__registry_unreachable_falls_back() {
            let resolved = latest_or_fallback(
                "kokoro-onnx",
                std::future::ready(Err(anyhow!("dns: probe exhausted"))),
                "0.6.1",
            )
            .await;
            assert_eq!(resolved, "0.6.1");
        }

        #[tokio::test]
        async fn unit__install_with_rollback__build_failure_restores_existing_engine() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/b1-cuda");
            seed_installed_engine(&mgr, &dir, "b1-cuda");
            let err = mgr
                .install_with_rollback("b1-cuda", "lbl", "x", EngineKind::LlamaCpp, |_dir| async {
                    Err(anyhow!("simulated disk-full mid-build"))
                })
                .await
                .expect_err("failed build must surface");
            assert!(
                format!("{err:#}").contains("disk-full"),
                "original error must survive the rollback: {err:#}"
            );
            assert!(dir.join("llama-server").exists(), "old binary survives");
            assert!(dir.join("marker").exists(), "old dir content survives");
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(store.list_engines().unwrap().len(), 1, "row survives");
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        #[tokio::test]
        async fn unit__install_with_rollback__probe_failure_restores_existing_engine() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/b2-cuda");
            seed_installed_engine(&mgr, &dir, "b2-cuda");
            let err = mgr
                .install_with_rollback(
                    "b2-cuda",
                    "lbl",
                    "x",
                    EngineKind::LlamaCpp,
                    |dir| async move {
                        // Garbage bytes with the +x bit: spawn fails at
                        // exec - the register-tail failure class a
                        // SIGILL'd asset hits.
                        std::fs::create_dir_all(&dir).unwrap();
                        std::fs::write(dir.join("llama-server"), b"not an elf").unwrap();
                        make_executable(&dir.join("llama-server"));
                        Ok(())
                    },
                )
                .await
                .expect_err("garbage binary must fail the probe");
            assert!(
                format!("{err:#}").contains(ENGINE_PROBE_FAILED),
                "probe-class failures carry the marker: {err:#}"
            );
            assert!(
                dir.join("marker").exists(),
                "old dir content restored after probe failure"
            );
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(store.list_engines().unwrap().len(), 1, "row survives");
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        #[tokio::test]
        async fn unit__install_with_rollback__success_replaces_and_discards_retired() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/b3-cuda");
            seed_installed_engine(&mgr, &dir, "b3-cuda");
            let row = mgr
                .install_with_rollback(
                    "b3-cuda",
                    "lbl",
                    "x",
                    EngineKind::LlamaCpp,
                    |dir| async move {
                        std::fs::create_dir_all(&dir).unwrap();
                        healthy_server(&dir);
                        Ok(())
                    },
                )
                .await
                .expect("healthy replacement registers");
            assert_eq!(row.tag, "b3-cuda");
            assert!(!dir.join("marker").exists(), "old content replaced");
            assert!(dir.join("llama-server").exists(), "new binary in place");
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(
                store.list_engines().unwrap().len(),
                1,
                "one row for the tag"
            );
            assert!(aside_leftovers(&mgr).is_empty(), "retired copy discarded");
        }

        #[tokio::test]
        async fn unit__install_with_rollback__fresh_install_failure_leaves_no_dir() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let err = mgr
                .install_with_rollback(
                    "fresh-cuda",
                    "lbl",
                    "x",
                    EngineKind::LlamaCpp,
                    |_dir| async { Err(anyhow!("boom")) },
                )
                .await
                .expect_err("failure surfaces");
            assert!(
                format!("{err:#}").contains("boom"),
                "original error must survive: {err:#}"
            );
            assert!(
                !mgr.dirs.engines_dir().join("fresh-cuda").exists(),
                "F88: no orphan dir from a failed fresh install"
            );
            assert_eq!(aside_leftovers(&mgr).len(), 0);
        }

        /// Minimal PEP 376 venv: one dist-info, two hashed files (one
        /// behind a quoted path carrying a comma - the `RFC 4180` corner
        /// a RECORD parser must survive) and the hashless RECORD
        /// self-entry. The engine kind stays `LlamaCpp`: the script stub
        /// satisfies that probe without a python interpreter, and the
        /// pip envelope under test is engine-kind agnostic.
        fn fake_venv(dir: &std::path::Path) {
            use base64::Engine as _;
            use sha2::Digest as _;
            let b64 = |bytes: &[u8]| {
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sha2::Sha256::digest(bytes))
            };
            let site = dir.join("venv/lib/python3.12/site-packages");
            let dist = site.join("stubpkg-1.0.dist-info");
            std::fs::create_dir_all(site.join("stubpkg")).unwrap();
            std::fs::create_dir_all(&dist).unwrap();
            let init_bytes = b"# lane stub\n";
            let weird_bytes = b"# comma, quoted path\n";
            let meta_bytes = b"Metadata-Version: 2.1\n";
            std::fs::write(site.join("stubpkg/__init__.py"), init_bytes).unwrap();
            std::fs::write(site.join("stubpkg/weird, name.py"), weird_bytes).unwrap();
            std::fs::write(dist.join("METADATA"), meta_bytes).unwrap();
            let record = format!(
                "stubpkg/__init__.py,sha256={},{}\n\"stubpkg/weird, name.py\",sha256={},{}\n\
                 stubpkg-1.0.dist-info/METADATA,sha256={},{}\n\
                 stubpkg-1.0.dist-info/RECORD,,\n",
                b64(init_bytes),
                init_bytes.len(),
                b64(weird_bytes),
                weird_bytes.len(),
                b64(meta_bytes),
                meta_bytes.len(),
            );
            std::fs::write(dist.join("RECORD"), record).unwrap();
        }

        #[tokio::test]
        async fn unit__install_pip_with_rollback__verifies_record_and_stamps_pip_digest() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/sglang-9.9.9");
            let row = mgr
                .install_pip_with_rollback(
                    "sglang-9.9.9",
                    "lbl",
                    EngineKind::LlamaCpp,
                    |dir| async move {
                        std::fs::create_dir_all(&dir).unwrap();
                        healthy_server(&dir);
                        fake_venv(&dir);
                        Ok(())
                    },
                )
                .await
                .expect("verified venv registers");
            assert!(
                row.sha256.starts_with("pip:"),
                "row carries the venv digest, got {:?}",
                row.sha256
            );
            let live = crate::engine::pip_verify::verify_venv_record(&dir).unwrap();
            assert_eq!(
                row.sha256, live,
                "row digest is the reproducible RECORD digest"
            );
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(store.list_engines().unwrap().len(), 1, "row lands");
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        #[tokio::test]
        async fn unit__install_pip_with_rollback__file_two_distributions_ship_registers() {
            use base64::Engine as _;
            use sha2::Digest as _;
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/sglang-9.9.9");
            let row = mgr
                .install_pip_with_rollback("sglang-9.9.9", "lbl", EngineKind::LlamaCpp, |dir| {
                    async move {
                        std::fs::create_dir_all(&dir).unwrap();
                        healthy_server(&dir);
                        fake_venv(&dir);
                        // A second distribution ships a file the first one
                        // already owns, with its own bytes. One path holds
                        // one copy, so its RECORD can never match: the
                        // overlap real wheels leave behind, not a corrupt
                        // install.
                        let site = dir.join("venv/lib/python3.12/site-packages");
                        let other = site.join("otherpkg-2.0.dist-info");
                        std::fs::create_dir_all(&other).unwrap();
                        let theirs = b"# theirs\n";
                        let digest = base64::engine::general_purpose::URL_SAFE_NO_PAD
                            .encode(sha2::Sha256::digest(theirs));
                        std::fs::write(
                            other.join("RECORD"),
                            format!("stubpkg/__init__.py,sha256={digest},{}\n", theirs.len()),
                        )
                        .unwrap();
                        Ok(())
                    }
                })
                .await
                .expect("a path two distributions ship is an upstream overlap, not a corrupt venv");
            assert!(
                row.sha256.starts_with("pip:"),
                "row carries the venv digest, got {:?}",
                row.sha256
            );
            assert_eq!(
                row.sha256,
                crate::engine::pip_verify::verify_venv_record(&dir).unwrap(),
                "row digest is the reproducible RECORD digest"
            );
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(store.list_engines().unwrap().len(), 1, "row lands");
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        #[tokio::test]
        async fn unit__install_pip_with_rollback__record_mismatch_rolls_back_existing_engine() {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/sglang-9.9.9");
            seed_installed_engine(&mgr, &dir, "sglang-9.9.9");
            // No installer cache vouches for the tampered bytes, so the
            // drift has to stand as a hard failure.
            crate::test_env::set_env("UV_CACHE_DIR", tmp.path().join("no-cache"));
            let err = mgr
                .install_pip_with_rollback("sglang-9.9.9", "lbl", EngineKind::LlamaCpp, |dir| {
                    async move {
                        std::fs::create_dir_all(&dir).unwrap();
                        healthy_server(&dir);
                        fake_venv(&dir);
                        // Tamper after the RECORD was written: manifest
                        // and bytes no longer agree - the exact drift a
                        // truncated or corrupted install leaves behind.
                        std::fs::write(
                            dir.join("venv/lib/python3.12/site-packages/stubpkg/__init__.py"),
                            b"# tampered\n",
                        )
                        .unwrap();
                        Ok(())
                    }
                })
                .await
                .expect_err("tampered venv must fail the install");
            crate::test_env::remove_env("UV_CACHE_DIR");
            assert!(
                format!("{err:#}").contains("stubpkg/__init__.py"),
                "error names the drifted file: {err:#}"
            );
            assert!(dir.join("llama-server").exists(), "old binary survives");
            assert!(dir.join("marker").exists(), "old dir content survives");
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(store.list_engines().unwrap().len(), 1, "old row survives");
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        /// Re-point the RECORD line of `stubpkg/__init__.py` at a digest
        /// of bytes the wheel never shipped - the publisher-stale RECORD
        /// some real wheels carry.
        fn stale_record(dir: &std::path::Path, claimed: &[u8]) -> std::path::PathBuf {
            use base64::Engine as _;
            use sha2::Digest as _;
            let record = dir.join("venv/lib/python3.12/site-packages/stubpkg-1.0.dist-info/RECORD");
            let stale = base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(sha2::Sha256::digest(claimed));
            let stale_line = format!("stubpkg/__init__.py,sha256={stale},{}\n", claimed.len());
            let text = std::fs::read_to_string(&record).unwrap();
            let rewritten: String = text
                .lines()
                .map(|line| {
                    if line.starts_with("stubpkg/__init__.py,sha256=") {
                        stale_line.clone()
                    } else {
                        format!("{line}\n")
                    }
                })
                .collect();
            std::fs::write(&record, rewritten).unwrap();
            record
        }

        /// The installer's cache as uv leaves it: the wheel unpacked
        /// under `archive-v0/<id>/`, its RECORD included.
        fn cached_wheel(
            tmp: &std::path::Path,
            record: &std::path::Path,
            wheel_bytes: &[u8],
        ) -> std::path::PathBuf {
            let archive = tmp.join("cache/archive-v0/abc123");
            let dist = archive.join("stubpkg-1.0.dist-info");
            std::fs::create_dir_all(&dist).unwrap();
            std::fs::create_dir_all(archive.join("stubpkg")).unwrap();
            std::fs::copy(record, dist.join("RECORD")).unwrap();
            std::fs::write(archive.join("stubpkg/__init__.py"), wheel_bytes).unwrap();
            tmp.join("cache")
        }

        #[tokio::test]
        async fn unit__install_pip_with_rollback__stale_publisher_record_with_cached_wheel_registers()
         {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            let dir = tmp.path().join("data/engines/sglang-9.9.9");
            let tmp_path = tmp.path().to_path_buf();
            crate::test_env::set_env("UV_CACHE_DIR", tmp.path().join("cache"));
            let outcome = mgr
                .install_pip_with_rollback("sglang-9.9.9", "lbl", EngineKind::LlamaCpp, |dir| {
                    async move {
                        std::fs::create_dir_all(&dir).unwrap();
                        healthy_server(&dir);
                        fake_venv(&dir);
                        let record = stale_record(&dir, b"digest of bytes the wheel never shipped");
                        // The venv is byte-faithful to its wheel, and the
                        // installer's cache still holds that wheel as it
                        // was unpacked.
                        cached_wheel(&tmp_path, &record, b"# lane stub\n");
                        Ok(())
                    }
                })
                .await;
            crate::test_env::remove_env("UV_CACHE_DIR");
            let row = outcome.expect("a venv faithful to its wheel registers");
            assert!(
                row.sha256.starts_with("pip:"),
                "row carries the venv digest, got {:?}",
                row.sha256
            );
            assert_eq!(
                row.sha256,
                crate::engine::pip_verify::verify_venv_record(&dir).unwrap(),
                "row digest is the reproducible RECORD digest"
            );
            let store = Store::open(&mgr.dirs).unwrap();
            assert_eq!(store.list_engines().unwrap().len(), 1, "row lands");
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        #[tokio::test]
        async fn unit__install_pip_with_rollback__stale_publisher_record_without_cached_wheel_rolls_back()
         {
            let tmp = tempfile::tempdir().unwrap();
            let mgr = manager_in(&tmp);
            // An installer cache with nothing in it: nothing proves the
            // venv faithful to its wheel, so the mismatch stands.
            let cache = tmp.path().join("cache");
            std::fs::create_dir_all(cache.join("archive-v0")).unwrap();
            crate::test_env::set_env("UV_CACHE_DIR", &cache);
            let outcome = mgr
                .install_pip_with_rollback(
                    "sglang-9.9.9",
                    "lbl",
                    EngineKind::LlamaCpp,
                    |dir| async move {
                        std::fs::create_dir_all(&dir).unwrap();
                        healthy_server(&dir);
                        fake_venv(&dir);
                        stale_record(&dir, b"digest of bytes the wheel never shipped");
                        Ok(())
                    },
                )
                .await;
            crate::test_env::remove_env("UV_CACHE_DIR");
            let err = outcome.expect_err("an unproven RECORD mismatch must fail the install");
            let text = format!("{err:#}");
            assert!(
                text.contains("stubpkg/__init__.py") && text.contains("drifted from its RECORD"),
                "the verifier's drift error, unchanged: {text}"
            );
            let store = Store::open(&mgr.dirs).unwrap();
            assert!(
                store.list_engines().unwrap().is_empty(),
                "nothing registers"
            );
            assert!(aside_leftovers(&mgr).is_empty(), "no aside lingered");
        }

        #[test]
        fn unit__cache_dir_from__env_then_uv_output() {
            fn env(value: &str) -> &std::ffi::OsStr {
                std::ffi::OsStr::new(value)
            }
            assert_eq!(
                cache_dir_from(Some(env("/c/uv")), Some("/elsewhere")),
                Some(PathBuf::from("/c/uv")),
                "UV_CACHE_DIR wins over what uv reports"
            );
            assert_eq!(
                cache_dir_from(Some(env("")), Some(" /elsewhere \n")),
                Some(PathBuf::from("/elsewhere")),
                "an empty UV_CACHE_DIR falls through to uv's answer"
            );
            assert_eq!(
                cache_dir_from(None, Some("/var/cache/uv\n")),
                Some(PathBuf::from("/var/cache/uv"))
            );
            assert_eq!(
                cache_dir_from(None, Some(" \n")),
                None,
                "uv printed nothing usable"
            );
            assert_eq!(cache_dir_from(None, None), None);
        }
    }

    mod scanback_tests {
        use super::super::*;

        fn cuda_release(tag: &str, asset_names: &[&str]) -> GhRelease {
            GhRelease {
                tag_name: tag.to_string(),
                prerelease: false,
                assets: asset_names
                    .iter()
                    .map(|n| gh::GhAsset {
                        name: (*n).to_string(),
                        digest: None,
                        size: None,
                        browser_download_url: format!("https://x/{n}"),
                    })
                    .collect(),
                published_at: None,
                body: None,
            }
        }

        fn x64_lane(channel_number: u64) -> CudaLane {
            CudaLane {
                driver_cuda: (13, 0),
                sm: Some(89),
                arch: "x64",
                number: channel_number,
            }
        }

        #[test]
        fn unit__scanback_release__picks_newest_assetful_strictly_behind() {
            // The exact 09-17 shape: channel b11027 ships no ubuntu-cuda
            // assets; b11026 does; a NEWER b11028 exists upstream but is
            // not behind the channel target; b11020 also has assets but
            // is older than b11026.
            let releases = vec![
                cuda_release("b11028", &["llama-b11028-bin-ubuntu-cuda-12.8-x64.tar.gz"]),
                cuda_release("b11027", &["llama-b11027-bin-ubuntu-vulkan-x64.tar.gz"]),
                cuda_release("b11026", &["llama-b11026-bin-ubuntu-cuda-12.8-x64.tar.gz"]),
                cuda_release("b11025", &["llama-b11025-bin-ubuntu-vulkan-x64.tar.gz"]),
                cuda_release("b11020", &["llama-b11020-bin-ubuntu-cuda-12.8-x64.tar.gz"]),
            ];
            let hit = scanback_release(&releases, &x64_lane(11027))
                .expect("b11026 is the newest assetful release behind");
            assert_eq!(hit.tag_name, "b11026");
        }

        #[test]
        fn unit__scanback_release__depth_cap_returns_none() {
            // Assets exist 17 builds behind - beyond UPSTREAM_SCANBACK_DEPTH.
            let mut releases = Vec::new();
            for n in (11010..=11027).rev() {
                let assets: Vec<String> = if n == 11010 {
                    vec!["llama-b11010-bin-ubuntu-cuda-12.8-x64.tar.gz".to_string()]
                } else {
                    vec![format!("llama-b{n}-bin-ubuntu-vulkan-x64.tar.gz")]
                };
                releases.push(cuda_release(
                    &format!("b{n}"),
                    &assets.iter().map(String::as_str).collect::<Vec<_>>(),
                ));
            }
            assert!(
                scanback_release(&releases, &x64_lane(11027)).is_none(),
                "scan must not wander past the depth cap into stale runtimes"
            );
        }

        #[test]
        fn unit__scanback_release__driver_cap_skips_overcap_candidates() {
            // b11026 ships only 13.3 assets - over this driver's 13.0
            // ceiling - so the scan continues to b11020's 12.8 asset.
            let releases = vec![
                cuda_release("b11026", &["llama-b11026-bin-ubuntu-cuda-13.3-x64.tar.gz"]),
                cuda_release("b11020", &["llama-b11020-bin-ubuntu-cuda-12.8-x64.tar.gz"]),
            ];
            let hit = scanback_release(&releases, &x64_lane(11027))
                .expect("13.3-only release is skipped, 12.8 picked");
            assert_eq!(hit.tag_name, "b11020");
        }
    }

    mod sdcpp_walk_tests {
        use super::super::*;

        fn sd_release(tag: &str, ubuntu: &str) -> GhRelease {
            let sha = tag.rsplit('-').next().unwrap_or("deadbeef");
            GhRelease {
                tag_name: tag.to_string(),
                prerelease: false,
                assets: [
                    format!("sd-master-{sha}-bin-Linux-Ubuntu-{ubuntu}-x86_64-vulkan.zip"),
                    format!("sd-master-{sha}-bin-Linux-Ubuntu-{ubuntu}-x86_64.zip"),
                ]
                .iter()
                .map(|n| gh::GhAsset {
                    name: n.clone(),
                    digest: None,
                    size: None,
                    browser_download_url: format!("https://x/{n}"),
                })
                .collect(),
                published_at: None,
                body: None,
            }
        }

        #[test]
        fn unit__sdcpp_channel_walk__gated_newest_walks_to_host_compatible() {
            // The live 2026-11 shape: master-1044..1051 prebuilts moved
            // to Ubuntu 26.04 builders (GLIBC_2.43) while this host runs
            // Ubuntu 24.04 - the walk lands on master-1043 and teaches
            // the whole gated episode as ONE rolled-up line.
            let releases = vec![
                sd_release("master-1051-7952693", "26.04"),
                sd_release("master-1050-58bb3c1", "26.04"),
                sd_release("master-1049-aaaaaaaa", "26.04"),
                sd_release("master-1043-3be2378", "24.04"),
            ];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert_eq!(walk.newest_tag, Some("master-1051-7952693"));
            assert_eq!(
                walk.installable
                    .iter()
                    .map(|r| r.tag_name.as_str())
                    .collect::<Vec<_>>(),
                vec!["master-1043-3be2378"],
                "only the host-compatible release is installable"
            );
            assert_eq!(walk.skipped.len(), 1, "{:?}", walk.skipped);
            let entry = &walk.skipped[0];
            assert!(entry.contains("master-1051-7952693"), "{entry}");
            assert!(entry.contains("+ 2 more releases"), "{entry}");
            assert!(entry.contains("26.04"), "{entry}");
        }

        #[test]
        fn unit__sdcpp_channel_walk__gated_run_longer_than_any_count_cap_still_reaches_compatible()
        {
            // Live 2026-11 shape: SIXTEEN consecutive Ubuntu-26.04-gated
            // releases (master-1044..1060, upstream never published 1048)
            // sit above the host-compatible master-1043. A count-based
            // walk cap sized when the gated run was 9 long exhausted at
            // 12 and hid 1043 - and the run grows with every upstream
            // release, so no count can keep up. Walk eligibility is
            // AGE-based: every release here is fresh, so the walk must
            // land on 1043 and teach the whole gated episode as one line.
            let mut releases: Vec<GhRelease> = (1044..=1060)
                .rev()
                .filter(|n| *n != 1048)
                .map(|n| sd_release(&format!("master-{n}-aaaaaaa{n}"), "26.04"))
                .collect();
            releases.push(sd_release("master-1043-3be2378", "24.04"));
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert_eq!(
                walk.installable
                    .iter()
                    .map(|r| r.tag_name.as_str())
                    .collect::<Vec<_>>(),
                vec!["master-1043-3be2378"],
                "the host-compatible release beneath a 16-deep gated run must be found"
            );
            assert_eq!(walk.skipped.len(), 1, "{:?}", walk.skipped);
            assert!(
                walk.skipped[0].contains("+ 15 more releases"),
                "{}",
                walk.skipped[0]
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__gated_runs_of_different_distros_stay_separate() {
            // Two builder-distro episodes: the 26.04 pair rolls up; the
            // lone 26.10 release keeps the per-release shape (tag + its
            // asset count) because its distro set differs.
            let releases = vec![
                sd_release("master-1051-aaa", "26.04"),
                sd_release("master-1050-bbb", "26.04"),
                sd_release("master-1049-ccc", "26.10"),
                sd_release("master-1043-3be2378", "24.04"),
            ];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert_eq!(walk.skipped.len(), 2, "{:?}", walk.skipped);
            assert!(
                walk.skipped[0].contains("master-1051-aaa + 1 more releases"),
                "{}",
                walk.skipped[0]
            );
            assert!(walk.skipped[0].contains("26.04"), "{}", walk.skipped[0]);
            assert!(
                walk.skipped[1].contains("master-1049-ccc: 2 prebuilts target Ubuntu 26.10"),
                "{}",
                walk.skipped[1]
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__noneusable_breaks_gated_run_and_stays_per_release() {
            // A no-match release between two gated ones ends the run:
            // each side flushes on its own and the no-match line keeps
            // its per-release shape.
            let mut orphan = sd_release("master-1049-ddd", "24.04");
            orphan.assets.clear();
            let releases = vec![
                sd_release("master-1051-aaa", "26.04"),
                sd_release("master-1050-bbb", "26.04"),
                orphan,
                sd_release("master-1043-3be2378", "24.04"),
            ];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert_eq!(walk.skipped.len(), 2, "{:?}", walk.skipped);
            assert!(
                walk.skipped[0].contains("master-1051-aaa + 1 more releases"),
                "{}",
                walk.skipped[0]
            );
            assert!(
                walk.skipped[1].contains("master-1049-ddd: no prebuilt for this platform"),
                "{}",
                walk.skipped[1]
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__ungated_latest_is_the_single_candidate() {
            let releases = vec![
                sd_release("master-1051-7952693", "24.04"),
                sd_release("master-1050-58bb3c1", "24.04"),
            ];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert_eq!(walk.newest_tag, Some("master-1051-7952693"));
            assert_eq!(walk.skipped.len(), 0);
            assert_eq!(
                walk.installable.first().map(|r| r.tag_name.as_str()),
                Some("master-1051-7952693")
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__whole_gated_window_rolls_into_one_line() {
            // Supersedes the old depth-cap pin (which asserted a
            // count-based cap of 12): eligibility is AGE-based now, so
            // every fresh release in this list is examined and the
            // whole one-distro episode still rolls up into a single
            // teaching line naming the count.
            let releases: Vec<GhRelease> = (1040..=1052)
                .rev()
                .map(|n| sd_release(&format!("master-{n}-aaaaaaa{n}"), "26.04"))
                .collect();
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert!(walk.installable.is_empty());
            assert_eq!(
                walk.skipped.len(),
                1,
                "the whole gated episode rolls up into one line"
            );
            let entry = &walk.skipped[0];
            assert!(entry.contains("master-1052-aaaaaaa1052"), "{entry}");
            assert!(entry.contains("+ 12 more releases"), "{entry}");
            assert!(entry.contains("26.04"), "{entry}");
        }

        #[test]
        fn unit__sdcpp_channel_walk__compatible_release_older_than_window_is_never_considered() {
            // The anti-stale bound: a host-compatible release OLDER
            // than the walk window is never auto-installed - the
            // fresh gated pair above it teaches, installable stays
            // empty, and the stale release is never even named. Clock
            // pinned so the ages are exact: the gated pair is fresh
            // (no timestamp = eligible), 1043 sits at 181 days, one
            // past the 180-day window.
            let mut stale = sd_release("master-1043-3be2378", "24.04");
            stale.published_at = Some("2026-03-10T06:49:18Z".into()); // 181d before now
            let releases = vec![
                sd_release("master-1060-aaaaaaa1060", "26.04"),
                sd_release("master-1059-bbbbbbb1059", "26.04"),
                stale,
            ];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk_at(&releases, &picks, Some((24, 4)), 1_788_763_758);
            assert!(walk.installable.is_empty(), "{:?}", walk.installable);
            assert_eq!(walk.skipped.len(), 1, "{:?}", walk.skipped);
            assert!(
                walk.skipped[0].contains("master-1060-aaaaaaa1060 + 1 more releases"),
                "{}",
                walk.skipped[0]
            );
            assert!(
                !walk.skipped.iter().any(|l| l.contains("1043")),
                "the out-of-window release is never examined: {:?}",
                walk.skipped
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__release_just_inside_window_is_eligible() {
            // Window edge, near side: 179 days old is still inside the
            // 180-day window, so the host-compatible release beneath a
            // fresh gated pair is found and installed.
            let mut edge = sd_release("master-1043-3be2378", "24.04");
            edge.published_at = Some("2026-03-12T06:49:18Z".into()); // 179d before now
            let releases = vec![sd_release("master-1060-aaaaaaa1060", "26.04"), edge];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk_at(&releases, &picks, Some((24, 4)), 1_788_763_758);
            assert_eq!(
                walk.installable
                    .iter()
                    .map(|r| r.tag_name.as_str())
                    .collect::<Vec<_>>(),
                vec!["master-1043-3be2378"],
                "{:?}",
                walk.skipped
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__release_ceiling_bounds_the_examination() {
            // Defensive ceiling for the pathological case: 150 fresh
            // timestamp-less gated releases -> only the newest
            // SDCPP_WALKBACK_RELEASE_CEILING are examined and the
            // rollup teaches that count; the tail is never considered.
            let releases: Vec<GhRelease> = (0..150)
                .rev()
                .map(|n| sd_release(&format!("master-{}-aaaaaaa{n}", 910 + n), "26.04"))
                .collect();
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, Some((24, 4)));
            assert!(walk.installable.is_empty());
            assert_eq!(walk.skipped.len(), 1, "{:?}", walk.skipped);
            assert!(
                walk.skipped[0].contains(&format!(
                    "+ {} more releases",
                    SDCPP_WALKBACK_RELEASE_CEILING - 1
                )),
                "{}",
                walk.skipped[0]
            );
        }

        #[test]
        fn unit__sdcpp_channel_walk__gate_off_makes_newest_installable() {
            // Pin semantics: host_distro None disables the gate, so the
            // newest gated release becomes the candidate the loud
            // attempt will try.
            let releases = vec![sd_release("master-1051-7952693", "26.04")];
            let picks = gh::sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
            let walk = sdcpp_channel_walk(&releases, &picks, None);
            assert_eq!(walk.skipped.len(), 0);
            assert_eq!(
                walk.installable.first().map(|r| r.tag_name.as_str()),
                Some("master-1051-7952693")
            );
        }
    }
}

#[cfg(test)]
mod debris_tests {
    #![allow(non_snake_case)]
    use super::*;

    #[test]
    fn unit__cancelled_install_guard__drop_while_armed_restores_previous_engine() {
        let tmp = tempfile::tempdir().unwrap();
        let engines = tmp.path().join("engines");
        let dir = engines.join("b1-cuda");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("server"), "previous").unwrap();
        let aside = engines.join(".retired-b1-cuda-999999");
        std::fs::create_dir_all(&aside).unwrap();
        std::fs::write(aside.join("server"), "saved-copy").unwrap();
        // The half-built replacement's debris at the final path.
        std::fs::write(dir.join("partial-download"), "new").unwrap();

        drop(CancelledInstallGuard {
            data_dir: tmp.path().to_path_buf(),
            dir: dir.clone(),
            aside: Some(aside.clone()),
            armed: true,
        });

        assert!(dir.join("server").exists(), "previous engine restored");
        assert!(
            !dir.join("partial-download").exists(),
            "half-built debris removed"
        );
        assert!(!aside.exists(), "aside consumed by the restore");
    }

    #[test]
    fn unit__cancelled_install_guard__disarmed_drop_changes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let engines = tmp.path().join("engines");
        let dir = engines.join("b1-cuda");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("partial-download"), "new").unwrap();
        let aside = engines.join(".retired-b1-cuda-999999");
        std::fs::create_dir_all(&aside).unwrap();

        let mut guard = CancelledInstallGuard {
            data_dir: tmp.path().to_path_buf(),
            dir: dir.clone(),
            aside: Some(aside.clone()),
            armed: true,
        };
        guard.disarm();
        drop(guard);

        assert!(
            dir.join("partial-download").exists(),
            "disarmed: the dir is registration's to own"
        );
        assert!(aside.exists(), "disarmed: aside untouched");
    }

    #[test]
    fn unit__dir_recent__fresh_tree_recent_old_and_missing_protected() {
        let tmp = tempfile::tempdir().unwrap();
        let tree = tmp.path().join("eng");
        std::fs::create_dir_all(&tree).unwrap();
        std::fs::write(tree.join("payload.bin"), "x").unwrap();

        let hour = std::time::Duration::from_secs(3600);
        assert!(dir_recent(&tree, hour), "just-written tree is recent");
        // Aged past the cutoff: the whole tree (dir + payload) is old.
        let stale = filetime::FileTime::from_system_time(
            std::time::SystemTime::now() - std::time::Duration::from_hours(2),
        );
        filetime::set_file_mtime(&tree, stale).unwrap();
        filetime::set_file_mtime(tree.join("payload.bin"), stale).unwrap();
        assert!(!dir_recent(&tree, hour), "fully aged tree is not recent");
        // Zero grace: nothing can be younger than the cutoff.
        assert!(
            !dir_recent(&tree, std::time::Duration::ZERO),
            "zero grace makes everything old"
        );
        assert!(
            dir_recent(&tmp.path().join("nope"), hour),
            "missing dir reads as recent (protected)"
        );
    }
}

#[cfg(test)]
mod supersede_floor_tests {
    use super::EngineManager;

    #[test]
    #[allow(non_snake_case)]
    fn unit__supersede_recency__older_mainstream_cannot_graduate_a_newer_fork() {
        let allows = EngineManager::supersede_recency_allows;
        // The a4cb4c6 false-supersede shape: fork pinned when the newest
        // release was b11349 - that same release (and anything older)
        // must not graduate it; the first release PAST the floor may.
        assert!(!allows(11_349, Some(11_349)));
        assert!(!allows(11_344, Some(11_349)));
        assert!(allows(11_350, Some(11_349)));
        // Unstamped floor (offline build / legacy row): legacy rule.
        assert!(allows(1, None));
    }
}

/// BLZ-7 regression pins: the retire/aside machinery must never move
/// or unlink anything that resolves outside the data root, even when
/// the managed engines dir itself is a symlink to foreign ground.
/// Symlink fixtures need unix; the whole module sits out on Windows.
#[cfg(all(test, unix))]
mod retire_containment_tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected
    use super::*;

    /// BLZ-7: an engine dir reached through a symlinked engines dir
    /// that resolves outside the data root must NOT be renamed into an
    /// aside - the install aborts loudly instead of stranding foreign
    /// copies that guarded cleanup would later refuse to touch.
    #[test]
    fn unit__retire_engine_dir__refuses_dir_outside_the_data_root() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        let foreign = tmp.path().join("foreign-engines");
        std::fs::create_dir_all(foreign.join("b1-cuda")).unwrap();
        std::fs::write(foreign.join("b1-cuda/manifest.json"), b"{}").unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::os::unix::fs::symlink(&foreign, data.join("engines")).unwrap();

        let dir = data.join("engines/b1-cuda");
        let err = retire_engine_dir(&data, &dir)
            .expect_err("external engine dir must be refused")
            .to_string();
        assert!(err.contains("outside the data root"), "{err}");
        // Nothing moved: the tag dir is untouched through the link and
        // no aside name appeared on the foreign side.
        assert!(dir.join("manifest.json").is_file());
        let mut names: Vec<String> = std::fs::read_dir(&foreign)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec!["b1-cuda".to_string()]);
    }

    /// In-ground behavior stays intact: a crashed run's aside is swept
    /// before the rename, and the tag dir moves to a fresh aside.
    #[test]
    fn unit__retire_engine_dir__sweeps_stale_asides_and_retires_in_ground_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        let engines = data.join("engines");
        std::fs::create_dir_all(engines.join("b1-cuda")).unwrap();
        let stale = engines.join(format!("{RETIRED_ENGINE_PREFIX}b1-cuda-111"));
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join("junk.bin"), b"x").unwrap();

        let aside = retire_engine_dir(&data, &engines.join("b1-cuda"))
            .unwrap()
            .expect("existing dir retires into an aside");
        assert!(!stale.exists(), "crashed-run aside is swept");
        assert!(aside.is_dir());
        assert!(aside.starts_with(&engines));
        assert!(!engines.join("b1-cuda").exists(), "tag dir moved aside");
    }

    // --- sglang quant backfill ------------------------------------------

    fn sglang_backfill_lane(data: &std::path::Path, tag: &str, probe_arm: &str) -> String {
        let lane = data.join("engines").join(tag);
        std::fs::create_dir_all(lane.join("venv/bin")).unwrap();
        std::fs::write(lane.join("sglang-server"), "#!/bin/sh\nexit 0\n").unwrap();
        let stub = format!(
            "#!/bin/sh\ncase \"$2\" in\n  *BASE_QUANTIZATION_METHODS*) {probe_arm} ;;\n  *) exit 1 ;;\nesac\n"
        );
        std::fs::write(lane.join("venv/bin/python"), stub).unwrap();
        std::fs::set_permissions(
            lane.join("venv/bin/python"),
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        serde_json::json!({
            "tag": tag,
            "build_number": 5020,
            "version_raw": "sglang 0.5.20",
            "devices": [],
            "flags": ["--api-key"],
            "spec_types": [],
            "server_path": format!("engines/{tag}/sglang-server"),
        })
        .to_string()
    }

    fn sglang_backfill_row(tag: &str, manifest: String, kind: EngineKind) -> EngineRow {
        EngineRow {
            tag: tag.into(),
            asset: "stub".into(),
            sha256: String::new(),
            installed_at: 1_700_000_000,
            active: false,
            manifest,
            kind,
        }
    }

    fn sglang_backfill_dirs(tmp: &std::path::Path) -> BlazarDirs {
        BlazarDirs {
            config_dir: tmp.join("cfg"),
            data_dir: tmp.join("data"),
        }
    }

    #[test]
    fn unit__backfill_sglang_quant_facts__fills_stale_lane_and_leaves_rest_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = sglang_backfill_dirs(tmp.path());
        dirs.ensure().unwrap();
        let stale_manifest =
            sglang_backfill_lane(&dirs.data_dir, "sglang-0.5.20", "echo '[\"awq\", \"fp8\"]'");
        let fresh_manifest = serde_json::json!({
            "tag": "sglang-0.5.23",
            "build_number": 5023,
            "version_raw": "sglang 0.5.23",
            "devices": [],
            "flags": ["--api-key"],
            "spec_types": [],
            "server_path": "engines/sglang-0.5.23/sglang-server",
            "quant_methods": ["gguf"],
        })
        .to_string();
        let store = Store::open(&dirs).unwrap();
        store
            .upsert_engine(&sglang_backfill_row(
                "sglang-0.5.20",
                stale_manifest,
                EngineKind::Sglang,
            ))
            .unwrap();
        store
            .upsert_engine(&sglang_backfill_row(
                "sglang-0.5.23",
                fresh_manifest.clone(),
                EngineKind::Sglang,
            ))
            .unwrap();
        // Non-sglang lanes never reach a venv probe; their manifest stays
        // opaque to this pass by construction.
        store
            .upsert_engine(&sglang_backfill_row(
                "b12189",
                "{}".into(),
                EngineKind::LlamaCpp,
            ))
            .unwrap();

        let updated = backfill_sglang_quant_facts(&dirs);

        assert_eq!(updated, vec!["sglang-0.5.20".to_string()]);
        let rows: Vec<EngineRow> = store.list_engines().unwrap();
        let by_tag = |t: &str| rows.iter().find(|r| r.tag == t).unwrap();
        let backfilled: Manifest = serde_json::from_str(&by_tag("sglang-0.5.20").manifest).unwrap();
        assert_eq!(
            backfilled.quant_methods,
            Some(vec!["awq".into(), "fp8".into()])
        );
        assert_eq!(
            backfilled.server_path, "engines/sglang-0.5.20/sglang-server",
            "stored manifest keeps its data-dir-relative server_path"
        );
        assert_eq!(
            by_tag("sglang-0.5.23").manifest,
            fresh_manifest,
            "a lane that already carries probed facts is not rewritten"
        );
        assert_eq!(by_tag("b12189").manifest, "{}");
    }

    #[test]
    fn unit__backfill_sglang_quant_facts__probe_failure_keeps_const_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = sglang_backfill_dirs(tmp.path());
        dirs.ensure().unwrap();
        let manifest = sglang_backfill_lane(&dirs.data_dir, "sglang-0.5.20", "echo 'not-json'");
        let store = Store::open(&dirs).unwrap();
        store
            .upsert_engine(&sglang_backfill_row(
                "sglang-0.5.20",
                manifest.clone(),
                EngineKind::Sglang,
            ))
            .unwrap();

        assert_eq!(
            backfill_sglang_quant_facts(&dirs),
            [] as [std::string::String; 0]
        );

        let row = store.list_engines().unwrap().remove(0);
        assert_eq!(
            row.manifest, manifest,
            "failed probe leaves the row untouched"
        );
        let m: Manifest = serde_json::from_str(&row.manifest).unwrap();
        assert!(
            m.quant_methods.is_none(),
            "gate stays on the const snapshot"
        );
    }
}
