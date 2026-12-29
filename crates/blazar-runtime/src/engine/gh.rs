//! GitHub release client for upstream llama.cpp binaries.
//! API truth verified live (2026-09-05): releases carry `bNNNNN` tags
//! (prereleases, 27 assets) plus `vX.Y.Z` stable tags whose single asset
//! `nightly-tag.txt` contains the current b-tag. Assets are named
//! `llama-{tag}-bin-{asset}.tar.gz|.zip` and expose `digest:
//! sha256:...` - verified before extraction.

use anyhow::{Context, Result, anyhow, bail};
use blazar_core::config::UpdateChannel;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::build::parse_version_pair;
use super::net_probe::{self, Attempt};

pub const LLAMA_CPP_REPO: &str = "ggml-org/llama.cpp";

/// Base for the no-API release surfaces (the `releases.atom` feed and
/// the `releases/expanded_assets/{tag}` HTML table). These ride
/// github.com - a different, far more generous rate budget than
/// api.github.com - and serve as the anonymous fallback when the API
/// 403s. Mirrors/tests override it with `BLAZAR_ATOM_BASE` (same knob
/// class as `BLAZAR_GH_BASE`).
fn web_base() -> String {
    std::env::var("BLAZAR_ATOM_BASE").unwrap_or_else(|_| "https://github.com".into())
}

/// A 403/429 from api.github.com is an IP-budget exhaustion, not a
/// repo problem - exactly the error class the web fallback covers.
fn is_rate_limited(e: &anyhow::Error) -> bool {
    e.to_string().contains("rate limited")
}

/// Synthesized prerelease flag for web-fallback releases: llama.cpp
/// `bNNNNN` tags are the prerelease firehose (API truth, verified
/// 2026-09-05); every other tag shape is a regular release.
fn web_prerelease(tag: &str) -> bool {
    tag.len() > 1 && tag.starts_with('b') && tag[1..].chars().all(|c| c.is_ascii_digit())
}

/// Percent-decode an asset-name path segment from the asset-table
/// href (spaces arrive as %20, `+` as %2B, ...).
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let hex = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push(hi * 16 + lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Tags from a `releases.atom` document: (tag, ISO-8601 updated). The
/// feed lists the ~10 most recent releases; the tag is the last path
/// segment of each entry's `<id>` (e.g.
/// `tag:github.com,2008:Repository/612354784/b11574`). Plain string
/// scanning - the feed is flat and machine-generated, so an XML
/// dependency would buy nothing.
fn parse_atom_tags(body: &str) -> Vec<(String, Option<String>)> {
    body.split("<entry>")
        .skip(1)
        .filter_map(|entry| {
            let id = entry.split("</id>").next()?;
            let tag = id.rsplit('/').next()?.trim().trim_end_matches('<');
            if tag.is_empty() {
                return None;
            }
            let updated = entry
                .split("<updated>")
                .nth(1)
                .and_then(|rest| rest.split("</updated>").next())
                .map(str::to_string);
            Some((tag.to_string(), updated))
        })
        .collect()
}

/// Assets from a `releases/expanded_assets/{tag}` HTML table: every
/// `href=".../releases/download/{tag}/{name}"` is one asset row. The
/// table does not carry digests (GitHub only puts those in the API), so
/// synthesized assets are `digest: None` - the installer's existing
/// "unverified" path, the same mark pip-installed engine lanes carry.
fn parse_asset_hrefs(body: &str, tag: &str, base: &str) -> Vec<GhAsset> {
    let marker = "/releases/download/";
    let mut assets = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find("href=\"") {
        rest = &rest[i + 6..];
        let Some(end) = rest.find('"') else { break };
        let href = &rest[..end];
        let Some(di) = href.find(marker) else {
            continue;
        };
        let after = &href[di + marker.len()..];
        // href shape: {tag}/{name} - only this release's rows.
        let Some(name) = after.strip_prefix(&format!("{tag}/")) else {
            continue;
        };
        assets.push(GhAsset {
            name: percent_decode(name),
            digest: None,
            size: None,
            browser_download_url: format!("{base}{href}"),
        });
    }
    assets
}

/// Parallel byte-range connections for release-asset downloads - the
/// same lane and default the model-pull client uses (see `hf_parallel`).
const ASSET_DOWNLOAD_CONNECTIONS: u32 = 8;

/// Stall-window for [`GhClient::progress_guard`]: one full window under
/// [`PROGRESS_MIN_BYTES`] of on-disk growth aborts the attempt. 1 MiB in
/// 60 s (~17 KiB/s) sits above deliberate slow-but-real links and below
/// every observed CDN-abuse trickle (~11 KiB/s) - an engine asset at
/// that rate is a multi-hour install either way.
const PROGRESS_WINDOW: std::time::Duration = std::time::Duration::from_secs(60);
const PROGRESS_MIN_BYTES: u64 = 1024 * 1024;
/// Zero-byte grace before the window clock starts counting (TLS,
/// redirect chain, parallel-chunk setup).
const PROGRESS_GRACE: std::time::Duration = std::time::Duration::from_secs(90);

/// Idle-read deadline for every asset-fetch request (reqwest's
/// `read_timeout`). 120 s with ZERO bytes between chunks is a dead
/// connection - dropped NAT state or silently half-open TCP - while
/// real slow links still deliver data inside the window, so the cap
/// bounds the idle gap, never the total request: a 423 MiB companion
/// tarball on a slow link stays legal, a dead read errors in bounded
/// time (live case: a 10+ minute 0.0%-CPU hang on exactly such a
/// download).
const ASSET_READ_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// Whole-download attempt budget (1 try + 3 retries). Each attempt
/// already carries the parallel lane's 6 per-chunk re-requests, so 4
/// attempts bound a flaky-CDN fetch at ~24 range requests before the
/// download fails loud - enough to ride out a 30-60 s CDN blip via the
/// capped backoff, not enough to hold a stuck CLI for an hour.
const ASSET_DOWNLOAD_ATTEMPTS: u32 = 4;

/// Backoff between whole-download attempts: 500 ms growing 4x per
/// attempt, capped at 30 s - the same table the parallel chunk lane
/// paces its retries with, so one CDN blip meets one pacing policy.
/// Jittered (see [`GhClient::retry_backoff`]) so concurrent blazar
/// installs retrying the same CDN do not synchronize into a herd.
const ASSET_RETRY_BACKOFF_BASE: std::time::Duration = std::time::Duration::from_millis(500);
const ASSET_RETRY_BACKOFF_CAP: std::time::Duration = std::time::Duration::from_secs(30);

/// Failure-envelope tuning for one engine-asset fetch. Production uses
/// [`Default`]; the stall-retry pin tests inject a millisecond-scale
/// policy so a hung body fails the test in bounded time instead of
/// after the 120 s production deadline.
#[derive(Debug, Clone, Copy)]
struct DownloadPolicy {
    /// Idle-read deadline per request (see [`ASSET_READ_IDLE_TIMEOUT`]).
    stall: std::time::Duration,
    /// Whole-download attempts before failing loud.
    attempts: u32,
    /// First inter-attempt backoff; grows 4x per attempt.
    backoff_base: std::time::Duration,
    /// Backoff ceiling across the retry ladder.
    backoff_cap: std::time::Duration,
}

impl Default for DownloadPolicy {
    fn default() -> Self {
        Self {
            stall: ASSET_READ_IDLE_TIMEOUT,
            attempts: ASSET_DOWNLOAD_ATTEMPTS,
            backoff_base: ASSET_RETRY_BACKOFF_BASE,
            backoff_cap: ASSET_RETRY_BACKOFF_CAP,
        }
    }
}

/// Verification failure (digest / size guard) on a downloaded asset.
/// Deterministic by nature - re-fetching the same URL reproduces it -
/// so the retry loop fails fast instead of re-paying the download on
/// every attempt. Message text is the same wording the plain errors
/// carried, so user-facing output and error pins stay stable.
#[derive(Debug)]
struct AssetVerifyError(String);

impl std::fmt::Display for AssetVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AssetVerifyError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GhAsset {
    pub name: String,
    #[serde(default)]
    pub digest: Option<String>,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub browser_download_url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GhRelease {
    pub tag_name: String,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub assets: Vec<GhAsset>,
    /// ISO-8601 publish time, e.g. "2026-09-07T06:49:18Z". GitHub serves
    /// release metadata before assets finish uploading (~2 min stagger);
    /// freshness decides whether a missing asset is worth waiting for.
    #[serde(default)]
    pub published_at: Option<String>,
    /// Release-notes markdown as authored upstream (the API `body`).
    /// Absent on the anonymous releases.atom fallback and on bare
    /// build-tag releases (llama.cpp b-tags ship no notes).
    #[serde(default)]
    pub body: Option<String>,
}

impl GhRelease {
    /// Publish time as unix seconds, if present and well-formed.
    #[must_use]
    pub fn published_epoch(&self) -> Option<i64> {
        iso_to_epoch(self.published_at.as_deref()?)
    }
}

/// Parse GitHub's Zulu ISO-8601 ("YYYY-MM-DDTHH:MM:SS[.fff]Z") to unix
/// seconds. No datetime dependency: days-from-civil (Howard Hinnant).
/// Names mirror the published algorithm.
#[allow(clippy::many_single_char_names, clippy::unreadable_literal)]
fn iso_to_epoch(iso: &str) -> Option<i64> {
    let (date, rest) = iso.split_once('T')?;
    let time = rest.trim_end_matches('Z');
    let time = time.split('.').next().unwrap_or(time);
    let mut d_parts = date.split('-');
    let (y, m, d) = (d_parts.next()?, d_parts.next()?, d_parts.next()?);
    let mut t_parts = time.split(':');
    let (h, mi, s) = (t_parts.next()?, t_parts.next()?, t_parts.next()?);
    let (y, m, d): (i64, i64, i64) = (y.parse().ok()?, m.parse().ok()?, d.parse().ok()?);
    let (h, mi, s): (i64, i64, i64) = (h.parse().ok()?, mi.parse().ok()?, s.parse().ok()?);
    let (y_adj, m_adj) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let doy = (153 * m_adj + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days * 86_400 + h * 3_600 + mi * 60 + s)
}

pub struct GhClient {
    http: reqwest::Client,
    base: reqwest::Url,
    token: Option<String>,
    /// Total download speed cap in MB/s for engine asset downloads
    /// (`0` = unlimited). Same knob class as the model-pull lane's
    /// `download_speed_limit_mb`, so one config caps every byte the
    /// daemon fetches.
    download_speed_limit_mb: f64,
    /// On-disk download cache root (see `default_downloads_cache`).
    /// `None` disables reuse - `with_base` (the test/mirror
    /// constructor) always builds cache-off so tests stay hermetic and
    /// never touch the user's cache directory.
    downloads_cache: Option<std::path::PathBuf>,
    /// Failure envelope for asset downloads (see [`DownloadPolicy`]):
    /// idle-read deadline plus the bounded retry ladder.
    download_policy: DownloadPolicy,
}

#[must_use]
pub fn btag_number(tag: &str) -> Option<u64> {
    // Suffix-tolerant: source-built engines carry a provenance suffix
    // (`b10816-cuda`) but compare by their leading upstream build number.
    tag.strip_prefix('b')?
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

/// Same-upstream-build comparison: b-tags compare by build number (so
/// `b10816-cuda` == `b10816`), master-N tags by their counter (`master-
/// 1043-3be2378` == any re-upload of counter 1043 - sd.cpp re-posts
/// assets to a live counter, the counter is the currency); anything
/// else falls back to equality.
#[must_use]
pub fn same_build(a: &str, b: &str) -> bool {
    if let (Some(x), Some(y)) = (sdtag_counter(a), sdtag_counter(b)) {
        return x == y;
    }
    match (btag_number(a), btag_number(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// Upstream's stable marker for the llama.cpp lane: the newest
/// non-prerelease is published as a `vX.Y.Z` tag whose only asset,
/// `nightly-tag.txt`, names the concrete b-build it stamps. Engines
/// install under the b-tag; the v-tag is the stable name users compare
/// against ("v0.6.0"), so currency surfaces carry this pair to bridge
/// the two dialects.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StableMarker {
    /// The stable release tag, e.g. "v0.6.0".
    pub vtag: String,
    /// The b-build the marker stamps, e.g. "b11429".
    pub btag: String,
}

/// Raw llama-arch.cpp URL for an upstream tag. Pure so tests can pin
/// the mapping (engine tag -> source location) without network.
#[must_use]
pub fn llama_arch_source_url(tag: &str) -> String {
    format!("https://raw.githubusercontent.com/{LLAMA_CPP_REPO}/{tag}/src/llama-arch.cpp")
}

/// Authenticated GET builder for probe-retry closures, which cannot
/// borrow `self` (each re-issue needs a fresh owned request); mirrors
/// `GhClient::auth`.
fn authed(
    http: &reqwest::Client,
    token: Option<&str>,
    url: reqwest::Url,
) -> reqwest::RequestBuilder {
    match token {
        Some(t) => http.get(url).bearer_auth(t),
        None => http.get(url),
    }
}

/// Resolve the default engine-download cache root. Precedence:
/// `BLAZAR_DOWNLOADS_CACHE` (absolute override; `"0"` or empty =
/// explicitly off), then `$XDG_CACHE_HOME/blazar/downloads`, then the
/// platform cache dir. `None` when no home/cache dir exists - the
/// cache is always best-effort. Purge is `rm -rf` on the directory;
/// there is deliberately no eviction or TTL.
#[must_use]
pub fn default_downloads_cache() -> Option<std::path::PathBuf> {
    if let Ok(v) = std::env::var("BLAZAR_DOWNLOADS_CACHE") {
        return if v.is_empty() || v == "0" {
            None
        } else {
            Some(std::path::PathBuf::from(v))
        };
    }
    let root = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(dirs::cache_dir)?;
    Some(root.join("blazar").join("downloads"))
}

/// Sanitize an asset name for a cache filename: keep the common
/// release-asset characters, replace everything else with `_`, and cap
/// the total length (the url-hash prefix already guarantees
/// uniqueness).
fn cache_safe_name(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    s.truncate(64);
    s
}

/// Advisory per-blob mutex built on an exclusive directory create -
/// `mkdir` is atomic on every platform we ship (advisory `flock` is
/// unix-only), needs no extra dependency, and its mere existence is
/// the held lock. Holders release by removing the directory on drop.
///
/// A holder that crashed hard leaves the directory behind; a lock
/// older than [`BlobLock::STALE`] is considered abandoned and stolen
/// (remove + retry). The window intentionally matches the slowest
/// engine lane (30 min) so a live download is never stolen from.
pub(crate) struct BlobLock(std::path::PathBuf);

impl BlobLock {
    /// Locks live for the blob's lifetime; a stale threshold equal to
    /// the slowest engine lane tolerates a crashed holder without
    /// punishing a slow-but-alive one. (30 minutes - stable Rust has
    /// no minutes constructor for the lint to rewrite into.)
    #[allow(
        clippy::duration_suboptimal_units,
        reason = "30 * 60 secs is clearer than 1800"
    )]
    const STALE: std::time::Duration = std::time::Duration::from_secs(30 * 60);
    /// Poll cadence while another process holds the lock.
    const POLL: std::time::Duration = std::time::Duration::from_millis(500);

    pub(crate) async fn acquire(
        cache_root: &std::path::Path,
        blob: &std::path::Path,
    ) -> Option<Self> {
        let lock_dir = cache_root.join(format!("{}.lock", blob.file_name()?.to_string_lossy()));
        loop {
            match std::fs::create_dir(&lock_dir) {
                Ok(()) => return Some(Self(lock_dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::metadata(&lock_dir)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|held| held.elapsed().ok())
                        .is_some_and(|age| age > Self::STALE);
                    if stale {
                        // remove_dir only succeeds when empty: a live
                        // holder that re-created its marker keeps the
                        // lock; a crashed one leaves nothing behind.
                        // A failed reclaim is retried by the next stale
                        // poll (bounded by the lock deadline), so warn
                        // rather than fail the download.
                        if let Err(e) = std::fs::remove_dir(&lock_dir) {
                            tracing::warn!(
                                lock = %lock_dir.display(),
                                %e,
                                "stale blob-lock reclaim failed; retrying on next poll"
                            );
                        }
                        continue;
                    }
                    tokio::time::sleep(Self::POLL).await;
                }
                Err(_) => {
                    // Cache fs refuses lock dirs entirely: fall back to
                    // the pre-lock behavior (documented race) rather
                    // than failing the download.
                    tracing::debug!(lock = %lock_dir.display(), "blob lock dir unusable");
                    return None;
                }
            }
        }
    }
}

impl Drop for BlobLock {
    fn drop(&mut self) {
        // Best-effort release: a failed remove leaves a stale marker
        // that the acquire loop's stale-reclaim reaps after STALE.
        if std::fs::remove_dir(&self.0).is_err() {
            tracing::warn!(
                lock = %self.0.display(),
                "blob-lock release failed; stale-reclaim will reap it"
            );
        }
    }
}

/// Link `src` to `dst`, replacing any existing `dst`. Prefers a
/// hardlink (zero copy; the cache blob and the install's archive are
/// the same bytes) and falls back to a copy when the link cannot cross
/// filesystems. Returns the linked byte count.
fn hardlink_or_copy(src: &std::path::Path, dst: &std::path::Path) -> Result<u64> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
    }
    let _ = std::fs::remove_file(dst);
    if std::fs::hard_link(src, dst).is_err() {
        tracing::debug!(from = %src.display(), to = %dst.display(), "hardlink failed - copying");
        return std::fs::copy(src, dst).with_context(|| format!("copy {}", src.display()));
    }
    let len = std::fs::metadata(src)
        .map(|m| m.len())
        .with_context(|| format!("stat {}", src.display()))?;
    Ok(len)
}

/// A blob is a hit when its length matches the manifest-declared
/// size (the digest was verified when it was first written by the
/// stream verifier). A mismatch evicts the blob and any in-flight
/// `.part` state so the next attempt starts clean. `None` = miss.
fn cache_hit(asset: &GhAsset, blob: &std::path::Path) -> Option<u64> {
    let len = std::fs::metadata(blob).ok().map(|m| m.len())?;
    let hit = match asset.size {
        Some(expected) => len == expected,
        // No declared size in the manifest: trust the verified
        // digest from the original write.
        None => true,
    };
    if hit {
        Some(len)
    } else {
        tracing::warn!(
            blob = %blob.display(),
            have = len,
            want = ?asset.size,
            "engine asset cache size mismatch - evicting"
        );
        let _ = std::fs::remove_file(blob);
        let _ = std::fs::remove_file(format!("{}.part", blob.display()));
        let _ = std::fs::remove_file(format!("{}.part.progress", blob.display()));
        None
    }
}

impl GhClient {
    pub fn new(token: Option<String>) -> Result<Self> {
        // BLAZAR_GH_BASE: mirrors/tests override the GitHub API base for
        // the llama.cpp engine lane (same knob class as the installer's
        // BLAZAR_INSTALL_BASE_URL). Unset = the real API.
        let base =
            std::env::var("BLAZAR_GH_BASE").unwrap_or_else(|_| "https://api.github.com".into());
        Ok(Self::with_base(&base, token)?.with_downloads_cache(default_downloads_cache()))
    }

    pub fn with_base(base: &str, token: Option<String>) -> Result<Self> {
        Self::with_base_and_policy(base, token, DownloadPolicy::default())
    }

    /// `with_base` with an explicit failure envelope. Production always
    /// takes [`DownloadPolicy::default`]; the stall-retry pin tests
    /// shrink the deadline and backoff to milliseconds here so a hung
    /// body fails the test in bounded time.
    fn with_base_and_policy(
        base: &str,
        token: Option<String>,
        policy: DownloadPolicy,
    ) -> Result<Self> {
        // An empty env var (GH_TOKEN="") must degrade to anonymous -
        // "Bearer " is an invalid credential and 401s where no-token
        // would succeed.
        let token = token.filter(|t| !t.trim().is_empty());
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("accept", "application/vnd.github+json".parse()?);
        headers.insert("user-agent", "blazar (llama.cpp orchestrator)".parse()?);
        if token.is_some() {
            headers.insert("x-github-api-version", "2022-11-28".parse()?);
        }
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .default_headers(headers)
            // Release assets are 30-400 MB: connect/read timeouts, no total cap.
            .connect_timeout(std::time::Duration::from_secs(30))
            .read_timeout(policy.stall)
            .build()
            .context("build GitHub client")?;
        Ok(Self {
            http,
            base: reqwest::Url::parse(base)?,
            token,
            download_speed_limit_mb: 0.0,
            downloads_cache: None,
            download_policy: policy,
        })
    }

    /// Builder: total download speed cap in MB/s (0 = unlimited),
    /// shared across the classic stream and every parallel chunk
    /// worker of an asset download.
    #[must_use]
    pub fn with_download_speed_limit(mut self, limit_mb: f64) -> Self {
        self.download_speed_limit_mb = limit_mb;
        self
    }

    /// Builder: point the on-disk download cache at `root`. Accepts a
    /// path (tests inject a tempdir) or `None` to disable; production
    /// passes `default_downloads_cache()`.
    #[must_use]
    pub fn with_downloads_cache(mut self, root: impl Into<Option<std::path::PathBuf>>) -> Self {
        self.downloads_cache = root.into();
        self
    }

    /// The configured download-cache root, if any - shared with the
    /// engine verifier so it can re-hash cached install archives.
    pub(crate) fn downloads_cache_root(&self) -> Option<std::path::PathBuf> {
        self.downloads_cache.clone()
    }

    /// Advisory cross-process lock over a NAMED shared resource in the
    /// downloads cache root - used for blob downloads (inside
    /// [`Self::download_asset_file`]) and per-tag engine installs
    /// (`install_with_rollback`). `None` when the cache is off or its
    /// fs refuses lock dirs: callers proceed unlocked and the
    /// documented best-effort race applies.
    pub(crate) async fn cache_lock(&self, name: &str) -> Option<BlobLock> {
        let root = self.downloads_cache.as_ref()?;
        let safe = cache_safe_name(name);
        BlobLock::acquire(root, std::path::Path::new(&safe)).await
    }

    /// Progress-bar suffix naming the active cap, empty when uncapped.
    fn cap_suffix(&self) -> String {
        if self.download_speed_limit_mb > 0.0 {
            format!(" (cap {} MB/s)", self.download_speed_limit_mb)
        } else {
            String::new()
        }
    }

    fn auth(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(t) => rb.bearer_auth(t),
            None => rb,
        }
    }

    /// List recent releases (b-tags and v-tags together).
    pub async fn list_releases(&self) -> Result<Vec<GhRelease>> {
        self.list_releases_repo(LLAMA_CPP_REPO).await
    }

    pub async fn list_releases_repo(&self, repo: &str) -> Result<Vec<GhRelease>> {
        match self.list_releases_api(repo).await {
            Ok(r) => Ok(r),
            Err(e) if is_rate_limited(&e) => {
                tracing::info!(
                    "GitHub API rate limited - listing {repo} via releases.atom \
                     (anonymous web surface, no API budget)"
                );
                self.list_releases_via_web(repo).await.map_err(|web| {
                    anyhow!(
                        "GitHub API rate limited and the anonymous \
                             releases.atom fallback failed: {web:#} - set GH_TOKEN \
                             for 5000 req/hr"
                    )
                })
            }
            Err(e) => Err(e),
        }
    }

    /// Releases published AFTER `installed_tag` (newest first), for the
    /// changelog advisor: what an `engine update --check` "update
    /// available" actually contains before anything downloads. Stops at
    /// the installed tag when the list contains it; caps at `max` when
    /// the installed tag is absent (uninstalled lane, tag renamed away,
    /// or a deeper history than the cap). Zero-asset releases are
    /// skipped: on lanes that dual-tag (whisper.cpp ships a `vX.Y.Z`
    /// marker beside the asset-bearing `bNNNN` of the SAME drop), the
    /// marker is not a newer installable - listing it as "ahead" would
    /// teach a phantom update. Caveat: the rate-limited releases.atom
    /// fallback reports unreadable asset tables as empty; on that path
    /// this filter under-reports (advisor says current when unsure).
    pub async fn releases_newer_than(
        &self,
        repo: &str,
        installed_tag: &str,
        max: usize,
    ) -> Result<Vec<GhRelease>> {
        let all = self.list_releases_repo(repo).await?;
        let mut newer: Vec<GhRelease> = Vec::new();
        for rel in all {
            if rel.tag_name == installed_tag {
                break;
            }
            if rel.assets.is_empty() {
                continue;
            }
            newer.push(rel);
            if newer.len() >= max {
                break;
            }
        }
        Ok(newer)
    }

    async fn list_releases_api(&self, repo: &str) -> Result<Vec<GhRelease>> {
        let url = self
            .base
            .join(&format!("repos/{repo}/releases?per_page=100"))
            .context(
                "GitHub API path failed to resolve - check the repo/tag for invalid characters",
            )?;
        let http = self.http.clone();
        let token = self.token.clone();
        net_probe::retry_probe(move || {
            let rb = authed(&http, token.as_deref(), url.clone());
            async move {
                let sent = tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, rb.send()).await;
                let resp = match sent {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(e)) => {
                        return Attempt::Retry(anyhow!("GitHub releases request failed: {e}"));
                    }
                    Err(_) => {
                        return Attempt::Retry(anyhow!(
                            "GitHub releases request exceeded {}s",
                            net_probe::PROBE_ATTEMPT_CAP.as_secs()
                        ));
                    }
                };
                match resp.status() {
                    reqwest::StatusCode::OK => {}
                    reqwest::StatusCode::FORBIDDEN | reqwest::StatusCode::TOO_MANY_REQUESTS => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub API rate limited ({}). Set GH_TOKEN for 5000 req/hr",
                            resp.status()
                        )));
                    }
                    other if other.is_server_error() => {
                        return Attempt::Retry(anyhow!("GitHub releases API {other}"));
                    }
                    other => {
                        return Attempt::Done(Err(anyhow!("GitHub releases API {other}")));
                    }
                }
                match resp.json::<Vec<GhRelease>>().await {
                    Ok(releases) => Attempt::Done(Ok(releases)),
                    // A connection reset mid-body truncates the 200 -
                    // decode failures are transport-class, worth one
                    // more attempt.
                    Err(e) => Attempt::Retry(anyhow!("decode releases JSON: {e}")),
                }
            }
        })
        .await
    }

    pub async fn release_by(&self, repo: &str, version: Option<&str>) -> Result<GhRelease> {
        match self.release_by_api(repo, version).await {
            Ok(r) => Ok(r),
            Err(e) if is_rate_limited(&e) => {
                tracing::info!(
                    "GitHub API rate limited - resolving {repo} {} via the \
                     anonymous web surface (releases.atom)",
                    version.unwrap_or("latest")
                );
                self.release_by_web(repo, version).await.map_err(|web| {
                    anyhow!(
                        "GitHub API rate limited and the anonymous \
                             releases.atom fallback failed: {web:#} - set GH_TOKEN \
                             for 5000 req/hr"
                    )
                })
            }
            Err(e) => Err(e),
        }
    }

    /// The web-surface variant of [`Self::release_by`]: `None` picks the
    /// newest non-prerelease from the atom feed; a pinned version tries
    /// its (v-normalized) tag's asset table directly - the feed only
    /// carries recent tags, so old pins must bypass it.
    async fn release_by_web(&self, repo: &str, version: Option<&str>) -> Result<GhRelease> {
        match version {
            None => {
                let releases = self.list_releases_via_web(repo).await?;
                releases
                    .into_iter()
                    .find(|r| !r.prerelease)
                    .ok_or_else(|| anyhow!("no non-prerelease releases in {repo} feed"))
            }
            Some(v) => {
                // Same normalization ladder as the API path: bare
                // semver pins name the v-prefixed tag first.
                let mut candidates: Vec<String> = Vec::new();
                if v.starts_with(|c: char| c.is_ascii_digit()) {
                    candidates.push(format!("v{v}"));
                }
                candidates.push(v.to_string());
                for tag in candidates {
                    if let Some(assets) = self.web_assets(repo, &tag).await? {
                        return Ok(GhRelease {
                            tag_name: tag.clone(),
                            prerelease: web_prerelease(&tag),
                            assets,
                            published_at: None,
                            body: None,
                        });
                    }
                }
                bail!("{repo} release {v} has no asset table on the web surface")
            }
        }
    }

    /// The asset table for one tag via the anonymous web surface.
    /// `Ok(None)` on 404 - a tag without assets or a tag that does not
    /// exist are both "not installable from here".
    async fn web_assets(&self, repo: &str, tag: &str) -> Result<Option<Vec<GhAsset>>> {
        let base = web_base();
        let url = format!("{base}/{repo}/releases/expanded_assets/{tag}");
        let resp = tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, self.http.get(&url).send())
            .await
            .context("asset table request timed out")?
            .context("asset table request failed")?;
        match resp.status() {
            reqwest::StatusCode::OK => Ok(Some(parse_asset_hrefs(
                &resp.text().await.context("decode asset table")?,
                tag,
                &base,
            ))),
            reqwest::StatusCode::NOT_FOUND => Ok(None),
            other => bail!("asset table for {tag} returned {other}"),
        }
    }

    /// Releases via the anonymous web surface: the atom feed's recent
    /// tags (newest first), each with its asset table fetched in
    /// parallel. Digests do not exist on this surface - synthesized
    /// assets are `digest: None` and install as "unverified", the same
    /// mark pip-installed engine lanes carry.
    async fn list_releases_via_web(&self, repo: &str) -> Result<Vec<GhRelease>> {
        let base = web_base();
        let feed = format!("{base}/{repo}/releases.atom");
        let body = tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, self.http.get(&feed).send())
            .await
            .context("releases feed request timed out")?
            .context("releases feed request failed")?
            .error_for_status()
            .with_context(|| format!("releases feed for {repo}"))?
            .text()
            .await
            .context("decode releases feed")?;
        let tags = parse_atom_tags(&body);
        if tags.is_empty() {
            bail!("releases feed for {repo} listed no entries");
        }
        let futs: Vec<_> = tags
            .iter()
            .map(|(tag, _)| {
                let http = self.http.clone();
                let base = base.clone();
                let repo = repo.to_string();
                let tag = tag.clone();
                async move {
                    let url = format!("{base}/{repo}/releases/expanded_assets/{tag}");
                    match tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, http.get(&url).send())
                        .await
                    {
                        Ok(Ok(resp)) if resp.status().is_success() => match resp.text().await {
                            // Body-decode failure means "assets unknown for
                            // this tag" (None), never "release ships zero
                            // assets" - find-by-name consumers would
                            // misdiagnose an empty table as a missing build.
                            Ok(body) => Some(parse_asset_hrefs(&body, &tag, &base)),
                            Err(_) => None,
                        },
                        _ => None,
                    }
                }
            })
            .collect();
        let tables = futures::future::join_all(futs).await;
        // The atom feed fetched fine moments ago; every asset table
        // failing after that is a transport/systemic fault, not N
        // releases that all ship zero assets. Surface it so callers
        // fall back or report the fault instead of matching against
        // empty asset lists.
        if tables.iter().all(Option::is_none) {
            bail!(
                "asset tables for {repo} unreadable across all {} feed tags",
                tags.len()
            );
        }
        Ok(tables
            .into_iter()
            .zip(tags)
            .map(|(assets, (tag, updated))| GhRelease {
                prerelease: web_prerelease(&tag),
                tag_name: tag,
                assets: assets.unwrap_or_default(),
                published_at: updated,
                body: None,
            })
            .collect())
    }

    async fn release_by_api(&self, repo: &str, version: Option<&str>) -> Result<GhRelease> {
        match version {
            None => {
                self.release_by_path(&format!("repos/{repo}/releases/latest"))
                    .await
            }
            Some(v) => {
                // A bare semver pin ("0.14.0") names the v-prefixed tag
                // this project publishes (release workflow tags "v*").
                // Try the normalized form first, the verbatim one second
                // so bare-tag mirrors keep resolving.
                if v.starts_with(|c: char| c.is_ascii_digit()) {
                    let normalized = format!("repos/{repo}/releases/tags/v{v}");
                    if let Ok(release) = self.release_by_path(&normalized).await {
                        return Ok(release);
                    }
                }
                self.release_by_path(&format!("repos/{repo}/releases/tags/{v}"))
                    .await
            }
        }
    }

    async fn release_by_path(&self, path: &str) -> Result<GhRelease> {
        let url = self.base.join(path).context(
            "GitHub API path failed to resolve - check the repo/tag for invalid characters",
        )?;
        let http = self.http.clone();
        let token = self.token.clone();
        net_probe::retry_probe(move || {
            let rb = authed(&http, token.as_deref(), url.clone());
            let path = path.to_string();
            async move {
                let sent = tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, rb.send()).await;
                let resp = match sent {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(e)) => {
                        return Attempt::Retry(anyhow!("GitHub release request failed: {e}"));
                    }
                    Err(_) => {
                        return Attempt::Retry(anyhow!(
                            "GitHub release request exceeded {}s",
                            net_probe::PROBE_ATTEMPT_CAP.as_secs()
                        ));
                    }
                };
                match resp.status() {
                    reqwest::StatusCode::OK => {}
                    reqwest::StatusCode::FORBIDDEN | reqwest::StatusCode::TOO_MANY_REQUESTS => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub API rate limited ({}). Set GH_TOKEN",
                            resp.status()
                        )));
                    }
                    other if other.is_server_error() => {
                        return Attempt::Retry(anyhow!("GitHub release API {other} for {path}"));
                    }
                    other => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub release API {other} for {path}"
                        )));
                    }
                }
                match resp.json::<GhRelease>().await {
                    Ok(release) => Attempt::Done(Ok(release)),
                    // Mid-body reset truncates the 200 - retry-worthy.
                    Err(e) => Attempt::Retry(anyhow!("decode release JSON: {e}")),
                }
            }
        })
        .await
    }

    /// Newest `bNNNNN` release by build number.
    pub async fn latest_b_release(&self) -> Result<GhRelease> {
        let releases = self.list_releases().await?;
        releases
            .into_iter()
            .filter(|r| btag_number(&r.tag_name).is_some())
            .max_by_key(|r| btag_number(&r.tag_name).unwrap_or(0))
            .ok_or_else(|| anyhow!("no b-tagged llama.cpp releases found"))
    }

    /// Resolve the llama.cpp target for an update channel.
    /// `Latest` = newest b-tag (the prerelease firehose); `Stable` = the
    /// newest vX.Y.Z via `releases/latest`, dereferenced through its
    /// `nightly-tag.txt` to the concrete b-tag it ships.
    pub async fn channel_b_release(&self, channel: UpdateChannel) -> Result<GhRelease> {
        match channel {
            UpdateChannel::Latest => self.latest_b_release().await,
            UpdateChannel::Stable => {
                let stable = self.release_by(LLAMA_CPP_REPO, None).await?;
                if stable.tag_name.starts_with('v') {
                    self.resolve_tag(&stable.tag_name).await
                } else {
                    Ok(stable)
                }
            }
        }
    }

    /// Read upstream's current stable marker for the llama.cpp lane:
    /// the `vX.Y.Z` release GitHub's `/releases/latest` points at,
    /// dereferenced through its `nightly-tag.txt` asset to the concrete
    /// b-build it stamps. Returns `None` when the latest non-prerelease
    /// is itself a b-tag (no stable marker published yet). Advisory by
    /// design - callers annotate, they never gate on this.
    pub async fn stable_marker(&self) -> Result<Option<StableMarker>> {
        let latest = self.release_by(LLAMA_CPP_REPO, None).await?;
        if !latest.tag_name.starts_with('v') {
            return Ok(None);
        }
        let asset = latest
            .assets
            .iter()
            .find(|a| a.name == "nightly-tag.txt")
            .ok_or_else(|| {
                anyhow!(
                    "stable release {} has no nightly-tag.txt asset",
                    latest.tag_name
                )
            })?;
        let bytes = self.download_asset_bytes(asset).await?;
        let btag = String::from_utf8_lossy(&bytes).trim().to_string();
        if btag.is_empty() {
            anyhow::bail!(
                "stable release {} has an empty nightly-tag.txt",
                latest.tag_name
            );
        }
        Ok(Some(StableMarker {
            vtag: latest.tag_name,
            btag,
        }))
    }

    /// Resolve the target release of an arbitrary repo (whisper.cpp,
    /// blazar self) for an update channel. These upstreams publish
    /// through GitHub's `/releases/latest` only - no prerelease
    /// firehose - so both channels coincide; the knob is meaningful for
    /// the llama.cpp lane (`channel_b_release`).
    pub async fn channel_repo_release(
        &self,
        repo: &str,
        channel: UpdateChannel,
    ) -> Result<GhRelease> {
        let _ = channel;
        self.release_by(repo, None).await
    }

    /// Resolve a user-provided tag: `bNNNN` verbatim; `vX.Y.Z` reads its
    /// `nightly-tag.txt` asset to find the current b-tag.
    pub async fn resolve_tag(&self, tag: &str) -> Result<GhRelease> {
        if tag.starts_with('v') {
            let url = self
                .base
                .join(&format!("repos/{LLAMA_CPP_REPO}/releases/tags/{tag}"))
                .context(
                    "GitHub API path failed to resolve - check the repo/tag for invalid characters",
                )?;
            let resp = self
                .auth(self.http.get(url.clone()))
                .send()
                .await
                .context("GitHub release-by-tag request failed")?;
            if !resp.status().is_success() {
                return Err(anyhow!("release {tag} not found ({})", resp.status()));
            }
            let rel: GhRelease = resp.json().await.context("decode release")?;
            let nightly = rel
                .assets
                .iter()
                .find(|a| a.name == "nightly-tag.txt")
                .ok_or_else(|| anyhow!("release {tag} has no nightly-tag.txt asset"))?;
            let txt = self
                .download_asset_bytes(nightly)
                .await
                .context("download nightly-tag.txt")?;
            let inner = String::from_utf8_lossy(&txt).trim().to_string();
            return self.release_by_tag(&inner).await;
        }
        self.release_by_tag(tag).await
    }

    pub async fn release_by_tag(&self, tag: &str) -> Result<GhRelease> {
        self.release_by_tag_repo(LLAMA_CPP_REPO, tag).await
    }

    pub async fn release_by_tag_repo(&self, repo: &str, tag: &str) -> Result<GhRelease> {
        let url = self
            .base
            .join(&format!("repos/{repo}/releases/tags/{tag}"))
            .context(
                "GitHub API path failed to resolve - check the repo/tag for invalid characters",
            )?;
        let http = self.http.clone();
        let token = self.token.clone();
        let repo = repo.to_string();
        let tag = tag.to_string();
        net_probe::retry_probe(move || {
            let rb = authed(&http, token.as_deref(), url.clone());
            let (repo, tag) = (repo.clone(), tag.clone());
            async move {
                let sent = tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, rb.send()).await;
                let resp = match sent {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(e)) => {
                        return Attempt::Retry(anyhow!(
                            "GitHub release-by-tag request failed: {e}"
                        ));
                    }
                    Err(_) => {
                        return Attempt::Retry(anyhow!(
                            "GitHub release-by-tag request exceeded {}s",
                            net_probe::PROBE_ATTEMPT_CAP.as_secs()
                        ));
                    }
                };
                match resp.status() {
                    reqwest::StatusCode::OK => {}
                    reqwest::StatusCode::NOT_FOUND => {
                        return Attempt::Done(Err(anyhow!("{repo} release {tag} not found")));
                    }
                    reqwest::StatusCode::FORBIDDEN | reqwest::StatusCode::TOO_MANY_REQUESTS => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub API rate limited ({}). Set GH_TOKEN for 5000 req/hr",
                            resp.status()
                        )));
                    }
                    other if other.is_server_error() => {
                        return Attempt::Retry(anyhow!("GitHub API {other} for {repo} tag {tag}"));
                    }
                    other => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub API {other} for {repo} tag {tag}"
                        )));
                    }
                }
                match resp.json::<GhRelease>().await {
                    Ok(release) => Attempt::Done(Ok(release)),
                    // Mid-body reset truncates the 200 - retry-worthy.
                    Err(e) => Attempt::Retry(anyhow!("decode release: {e}")),
                }
            }
        })
        .await
    }

    /// Re-resolve a listing-picked release through the per-tag endpoint
    /// and prefer the result. The paginated listing has served asset
    /// lists that contradicted the per-tag API (observed live
    /// 2026-11-08 while diagnosing the sd.cpp builder-distro walk:
    /// stale mirror data vs authoritative per-tag answers), and an
    /// install eats whatever asset list it is handed - so the install
    /// path trades one extra request for the authoritative row. Verdict
    /// and read paths stay on the cheap listing. A failed re-resolve
    /// never blocks the install: the listing row stands (warned), and
    /// the download + digest + probe still validate the pick end to
    /// end. This mirrors the resolve-then-dereference shape the whisper
    /// and piper lanes already use.
    pub async fn authoritative_release_repo(&self, repo: &str, release: GhRelease) -> GhRelease {
        match self.release_by_tag_repo(repo, &release.tag_name).await {
            Ok(tagged) => tagged,
            Err(e) => {
                tracing::warn!(
                    "per-tag re-resolve of {}/{} failed ({e:#}) - proceeding \
                     on the listing row",
                    repo,
                    release.tag_name
                );
                release
            }
        }
    }

    /// [`Self::authoritative_release_repo`] for the llama.cpp repo.
    pub async fn authoritative_release(&self, release: GhRelease) -> GhRelease {
        self.authoritative_release_repo(LLAMA_CPP_REPO, release)
            .await
    }

    pub async fn resolve_commit(&self, repo: &str, git_ref: &str) -> Result<String> {
        #[derive(serde::Deserialize)]
        struct CommitLookup {
            sha: String,
        }
        let url = self
            .base
            .join(&format!("repos/{repo}/commits/{git_ref}"))
            .context(
                "GitHub API path failed to resolve - check the repo/tag for invalid characters",
            )?;
        let http = self.http.clone();
        let token = self.token.clone();
        let repo = repo.to_string();
        let git_ref = git_ref.to_string();
        net_probe::retry_probe(move || {
            let rb = authed(&http, token.as_deref(), url.clone());
            let (repo, git_ref) = (repo.clone(), git_ref.clone());
            async move {
                let sent = tokio::time::timeout(net_probe::PROBE_ATTEMPT_CAP, rb.send()).await;
                let resp = match sent {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(e)) => {
                        return Attempt::Retry(anyhow!("GitHub commit-lookup request failed: {e}"));
                    }
                    Err(_) => {
                        return Attempt::Retry(anyhow!(
                            "GitHub commit-lookup request exceeded {}s",
                            net_probe::PROBE_ATTEMPT_CAP.as_secs()
                        ));
                    }
                };
                match resp.status() {
                    reqwest::StatusCode::OK => {}
                    reqwest::StatusCode::NOT_FOUND => {
                        return Attempt::Done(Err(anyhow!("{repo} commit {git_ref} not found")));
                    }
                    reqwest::StatusCode::FORBIDDEN | reqwest::StatusCode::TOO_MANY_REQUESTS => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub API rate limited ({}). Set GH_TOKEN for 5000 req/hr",
                            resp.status()
                        )));
                    }
                    other if other.is_server_error() => {
                        return Attempt::Retry(anyhow!(
                            "GitHub API {other} for {repo} commit {git_ref}"
                        ));
                    }
                    other => {
                        return Attempt::Done(Err(anyhow!(
                            "GitHub API {other} for {repo} commit {git_ref}"
                        )));
                    }
                }
                let commit: CommitLookup = match resp.json().await {
                    Ok(commit) => commit,
                    // Mid-body reset truncates the 200 - retry-worthy.
                    Err(e) => return Attempt::Retry(anyhow!("decode commit-lookup response: {e}")),
                };
                Attempt::Done(
                    if commit.sha.len() != 40 || !commit.sha.chars().all(|c| c.is_ascii_hexdigit())
                    {
                        Err(anyhow!(
                            "{repo} commit lookup for {git_ref} returned a non-SHA answer ({})",
                            commit.sha
                        ))
                    } else {
                        Ok(commit.sha)
                    },
                )
            }
        })
        .await
    }

    /// Fetch the raw `src/llama-arch.cpp` at an upstream llama.cpp tag -
    /// the one-time source for mining the architecture set of a
    /// binary-installed lane (release assets carry no source manifest).
    /// Any failure is the caller's fail-open signal: a missing tag or a
    /// network hiccup must never block engine registration.
    pub async fn fetch_llama_arch_source(&self, tag: &str) -> Result<String> {
        let url = llama_arch_source_url(tag);
        let resp = self
            .http
            .get(&url)
            // A raw llama-arch.cpp is a few hundred KB - the client-wide
            // release-asset timeouts (30s connect / 2min read) would let a
            // blackholed route stall daemon startup; this lane only feeds
            // best-effort architecture mining, so cap it tightly and let
            // the next restart retry.
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
            .with_context(|| format!("fetch {url} failed"))?;
        let status = resp.status();
        if !status.is_success() {
            anyhow::bail!("{url} answered HTTP {status}");
        }
        resp.text().await.with_context(|| format!("read {url}"))
    }

    /// Newest mistral.rs release by semver (`vtag_semver`, not string
    /// order - v0.10.0 > v0.9.3).
    pub async fn latest_mistralrs_release(&self) -> Result<GhRelease> {
        let releases = self.list_releases_repo(MISTRALRS_REPO).await?;
        releases
            .into_iter()
            .filter(|r| vtag_semver(&r.tag_name).is_some())
            .max_by_key(|r| vtag_semver(&r.tag_name).unwrap_or((0, 0, 0)))
            .ok_or_else(|| anyhow!("no v-tagged mistral.rs releases found"))
    }

    /// Newest sd.cpp `master-NNN-<sha8>` release by build counter (the
    /// repo cuts no semver tags; lexicographic max would fling on sha
    /// ordering). List endpoint trims `assets`; callers re-fetch the
    /// full release by tag.
    pub async fn latest_sdcpp_release(&self) -> Result<GhRelease> {
        let releases = self.list_releases_repo(SDCPP_REPO).await?;
        releases
            .into_iter()
            .filter(|r| sdtag_counter(&r.tag_name).is_some())
            .max_by_key(|r| sdtag_counter(&r.tag_name).unwrap_or(0))
            .ok_or_else(|| anyhow!("no master-tagged stable-diffusion.cpp releases found"))
    }

    /// Newest whisper.cpp `bNNNN` release. The repo's `vX.Y.Z` tags are
    /// source-only (zero assets - verified v1.9.4); the b-tags carry the
    /// prebuilt binaries, so the b-counter is the currency. List trims
    /// `assets`; callers re-fetch the full release by tag.
    pub async fn latest_whisper_release(&self) -> Result<GhRelease> {
        let releases = self.list_releases_repo(WHISPER_REPO).await?;
        releases
            .into_iter()
            .filter(|r| btag_number(&r.tag_name).is_some())
            .max_by_key(|r| btag_number(&r.tag_name).unwrap_or(0))
            .ok_or_else(|| anyhow!("no b-tagged whisper.cpp releases found"))
    }

    /// Newest rhasspy/piper release that ships a prebuilt for this
    /// platform. Piper tags are date-shaped (`2023.11.14-2`) and every
    /// release carries all six platform assets so far, but currency is
    /// defined by the asset actually existing - a release without the
    /// platform tarball is not installable, so it is never the latest.
    /// List trims `assets`; callers re-fetch the full release by tag.
    pub async fn latest_piper_release(&self) -> Result<GhRelease> {
        let asset = crate::piper::asset_name(std::env::consts::OS, std::env::consts::ARCH)
            .ok_or_else(|| {
                anyhow!(
                    "piper publishes no {}/{} prebuilt - build the CLI from source \
                     (github.com/rhasspy/piper) and place it under the engines dir",
                    std::env::consts::OS,
                    std::env::consts::ARCH
                )
            })?;
        let releases = self.list_releases_repo(PIPER_REPO).await?;
        releases
            .into_iter()
            .find(|r| r.assets.iter().any(|a| a.name == asset))
            .ok_or_else(|| anyhow!("no {PIPER_REPO} release ships the {asset} asset"))
    }

    /// The newest speech.cpp release shipping a prebuilt this machine
    /// can use (asset-existence currency, like piper's).
    pub async fn latest_speech_release(&self) -> Result<GhRelease> {
        let patterns = speech_asset_patterns(std::env::consts::OS, std::env::consts::ARCH)?;
        let releases = self.list_releases_repo(SPEECH_REPO).await?;
        releases
            .into_iter()
            .find(|r| {
                r.assets
                    .iter()
                    .any(|a| patterns.iter().any(|p| p.matches(&a.name)))
            })
            .ok_or_else(|| anyhow!("no {SPEECH_REPO} release ships a prebuilt for this machine"))
    }

    /// The kokoro-onnx release carrying a model line's assets. Model
    /// files do NOT tag-match their version - v1.0 files live under
    /// `model-files-v1.1` (the upstream README's canonical link, live
    /// 2026-11-10) - so resolution is by ASSET PRESENCE, not name
    /// derivation: the pinned map first, then a newest-first scan for
    /// the release shipping both `kokoro-v<version>.onnx` and
    /// `voices-v<version>.bin` (piper's asset-existence currency rule).
    /// List trims `assets`; candidates re-fetch full by tag.
    pub async fn kokoro_model_release(&self, model_version: &str) -> Result<GhRelease> {
        let (model_name, voices_name) = super::kokoro_install::model_asset_names(model_version);
        let has_both = |rel: &GhRelease| {
            rel.assets.iter().any(|a| a.name == model_name)
                && rel.assets.iter().any(|a| a.name == voices_name)
        };
        let pinned_tag = match model_version {
            "1.0" => Some("model-files-v1.1"),
            _ => None,
        };
        if let Some(tag) = pinned_tag
            && let Ok(rel) = self.release_by_tag_repo(KOKORO_ONNX_REPO, tag).await
            && has_both(&rel)
        {
            return Ok(rel);
        }
        let releases = self.list_releases_repo(KOKORO_ONNX_REPO).await?;
        for candidate in &releases {
            if let Ok(full) = self
                .release_by_tag_repo(KOKORO_ONNX_REPO, &candidate.tag_name)
                .await
                && has_both(&full)
            {
                return Ok(full);
            }
        }
        Err(anyhow!(
            "no {KOKORO_ONNX_REPO} release ships {model_name} + {voices_name} \
             (model line {model_version} not published?)"
        ))
    }

    /// The newest published kokoro model version, resolved by ASSET
    /// PRESENCE on the newest release that ships a matched
    /// `kokoro-v<version>.onnx` + `voices-v<version>.bin` pair (the
    /// currency baseline for the kokoro lane; release tags like
    /// `model-files-v1.1` do NOT encode the model version, the asset
    /// names do). List trims `assets`; candidates re-fetch full by tag.
    pub async fn latest_kokoro_model_version(&self) -> Result<String> {
        let releases = self.list_releases_repo(KOKORO_ONNX_REPO).await?;
        for candidate in &releases {
            let Ok(full) = self
                .release_by_tag_repo(KOKORO_ONNX_REPO, &candidate.tag_name)
                .await
            else {
                continue;
            };
            for asset in &full.assets {
                if let Some(version) = asset
                    .name
                    .strip_prefix("kokoro-v")
                    .and_then(|rest| rest.strip_suffix(".onnx"))
                    && full
                        .assets
                        .iter()
                        .any(|a| a.name == format!("voices-v{version}.bin"))
                {
                    return Ok(version.to_string());
                }
            }
        }
        Err(anyhow!(
            "no {KOKORO_ONNX_REPO} release ships a matched kokoro-v*.onnx + voices-v*.bin pair"
        ))
    }

    /// Download an asset fully into memory, verifying its sha256 digest
    /// when the release metadata provides one. Assets are <= ~400 MB.
    /// Same bounded self-healing envelope as the file lane (no `.part`
    /// resume: a buffered fetch has no on-disk prefix to resume from).
    pub async fn download_asset_bytes(&self, asset: &GhAsset) -> Result<Vec<u8>> {
        self.fetch_with_retries(asset, None, || self.fetch_asset_bytes_once(asset))
            .await
    }

    /// Single attempt of [`Self::download_asset_bytes`].
    async fn fetch_asset_bytes_once(&self, asset: &GhAsset) -> Result<Vec<u8>> {
        let url = reqwest::Url::parse(&asset.browser_download_url)
            .with_context(|| format!("asset url {:?}", asset.name))?;
        let mut req = self.http.get(url.clone());
        if url.host_str() == Some("api.github.com") {
            req = self.auth(req);
        }
        let resp = req.send().await.context("asset download failed")?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "asset download {} returned {}",
                asset.name,
                resp.status()
            ));
        }
        let bytes = resp.bytes().await.context("read asset body")?;
        // Truncation guard: a proxy or origin that closes the body early
        // looks like a clean end-of-stream to reqwest - the digest check
        // below only runs when GH published one, so a digest-less asset
        // could install truncated (live case: 14 MiB of a 1+ GiB
        // mistral.rs tarball accepted, gzip EOF mid-extract). The
        // release-API size is authoritative; enforce it.
        if let Some(size) = asset.size
            && bytes.len() as u64 != size
        {
            return Err(AssetVerifyError(format!(
                "asset {} truncated: got {} bytes, release metadata says {size}",
                asset.name,
                bytes.len()
            ))
            .into());
        }
        if let Some(digest) = &asset.digest {
            let expected = digest
                .strip_prefix("sha256:")
                .unwrap_or(digest)
                .to_lowercase();
            let got = hex::encode(Sha256::digest(&bytes));
            if got != expected {
                return Err(AssetVerifyError(format!(
                    "sha256 mismatch for {}: expected {expected}, got {got}",
                    asset.name
                ))
                .into());
            }
        } else {
            tracing::warn!(
                "asset {} has no digest in release metadata; skipping sha verify",
                asset.name
            );
        }
        Ok(bytes.to_vec())
    }

    /// Make the asset sit in the download cache (see
    /// `default_downloads_cache`) and say where: the blob's path and
    /// length, once a cache hit or a fresh download brought it there. A
    /// hit costs zero network; a miss downloads into the cache blob, so
    /// it survives the caller's post-extract archive cleanup and later
    /// installs - and a stalled parallel download's `.part` state -
    /// resumes across runs. `Ok(None)` when the client has no cache or
    /// its directory cannot be created: there is nothing to ensure then.
    pub async fn ensure_asset_cached(
        &self,
        asset: &GhAsset,
    ) -> Result<Option<(std::path::PathBuf, u64)>> {
        let Some(cache_root) = self.downloads_cache.clone() else {
            return Ok(None);
        };
        let blob = cache_root.join(Self::asset_cache_key(asset));
        if let Some(len) = cache_hit(asset, &blob) {
            tracing::info!(
                bytes = len,
                url = %asset.browser_download_url,
                "engine asset cache hit"
            );
            return Ok(Some((blob, len)));
        }
        // Best-effort: a cache dir we cannot create (read-only fs,
        // permissions) degrades to a direct download, never an error.
        if std::fs::create_dir_all(&cache_root).is_err() {
            tracing::debug!(root = %cache_root.display(), "engine asset cache dir unusable");
            return Ok(None);
        }
        // Serialize concurrent downloads of the same blob: the
        // second installer waits for the first to finish, then
        // takes the cache hit instead of racing the same .part.
        // Without this, two `engine update` terminals duplicate
        // every byte and the loser dies at the final rename.
        let _lock = BlobLock::acquire(&cache_root, &blob).await;
        // The winner may have finalized while we waited.
        if let Some(len) = cache_hit(asset, &blob) {
            tracing::info!(
                bytes = len,
                url = %asset.browser_download_url,
                "engine asset cache hit (after wait)"
            );
            return Ok(Some((blob, len)));
        }
        let len = self.download_asset_self_healing(asset, &blob).await?;
        tracing::info!(
            bytes = len,
            blob = %blob.display(),
            "engine asset cached for reuse"
        );
        Ok(Some((blob, len)))
    }

    /// The length of the asset's cache blob when the download cache holds
    /// it; `None` on a miss or without a cache.
    #[must_use]
    pub fn cached_asset(&self, asset: &GhAsset) -> Option<u64> {
        let blob = self
            .downloads_cache
            .as_ref()?
            .join(Self::asset_cache_key(asset));
        cache_hit(asset, &blob)
    }

    /// Download an asset to `dest`, reusing the on-disk cache when the
    /// client has one: the blob is ensured first
    /// ([`Self::ensure_asset_cached`]) and hardlinked (or copied,
    /// cross-device) to `dest`. Cache disabled or unusable -> plain
    /// download straight to `dest`.
    pub async fn download_asset_file(
        &self,
        asset: &GhAsset,
        dest: &std::path::Path,
    ) -> Result<u64> {
        if self.downloads_cache.is_none() {
            return self.download_asset_self_healing(asset, dest).await;
        }
        match self.ensure_asset_cached(asset).await? {
            Some((blob, len)) => {
                hardlink_or_copy(&blob, dest)?;
                Ok(len)
            }
            None => self.download_asset_self_healing(asset, dest).await,
        }
    }

    /// A stalled asset download must fail loud, not grind forever: the
    /// HTTP client's read-timeout only caps IDLE gaps, so a live CDN
    /// trickle (edge rate-limiting, path policing) keeps an install
    /// "progressing" for hours at kilobytes per second. This watchdog
    /// samples the destination's on-disk growth - orthogonal to the
    /// serial/parallel lane internals - and cancels the attempt when a
    /// full window passes under the floor. The cancel counts as one
    /// failed attempt for the retry ladder (see
    /// [`Self::download_asset_self_healing`]); the `.part` state makes
    /// the next attempt resume where this one died, so a retry after
    /// the underlying condition clears pays only for the un-downloaded
    /// remainder. A deliberate speed cap (`speed_limit_mb` configured)
    /// disables the guard: the user owns that slowness.
    ///
    /// Constants are parameters so the unit test can shrink the window.
    async fn progress_guard<F>(
        fut: F,
        dest: &std::path::Path,
        disabled: bool,
        window: std::time::Duration,
        min_bytes: u64,
        grace: std::time::Duration,
    ) -> Result<u64>
    where
        F: std::future::Future<Output = Result<u64>>,
    {
        if disabled {
            return fut.await;
        }
        let (trip_tx, mut trip_rx) = tokio::sync::watch::channel(false);
        let watch_path = dest.to_path_buf();
        let sampler = tokio::spawn(async move {
            let start = std::time::Instant::now();
            // Composite progress: the serial lane grows `dest`
            // monotonically, but the parallel lane PREALLOCATES its
            // `.part` at full (sparse) size before writing a byte -
            // size there is a constant. Real parallel progress lands in
            // the chunk ledger `<dest>.part.progress`, which the
            // parallel machinery rewrites on every chunk completion, so
            // an mtime advance inside the window counts as one floor's
            // worth of growth (a completed chunk is always larger than
            // the floor).
            let ledger = {
                let mut p = watch_path.clone().into_os_string();
                p.push(".part.progress");
                std::path::PathBuf::from(p)
            };
            let mark = || -> (u64, u64) {
                let dest_size = std::fs::metadata(&watch_path).map_or(0, |m| m.len());
                let ledger_ns = std::fs::metadata(&ledger).map_or(0_u64, |m| {
                    m.modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                });
                (dest_size, ledger_ns)
            };
            // Window growth = dest bytes grown + one floor's credit per
            // ledger rewrite (a completed chunk is always larger than
            // the floor, so any mtime advance inside the window is
            // healthy progress).
            let grew = |a: (u64, u64), b: (u64, u64)| {
                b.0.saturating_sub(a.0) + u64::from(b.1 > a.1) * min_bytes
            };
            let mut last_mark = mark();
            let mut last_mark_at = start;
            // Sample at window/4 so the verdict lands within one window
            // of the stall beginning; the grace window protects setup
            // (TLS, redirect chains, chunk prealloc) from tripping the
            // very first check.
            let sleep = std::time::Duration::max(window / 4, std::time::Duration::from_millis(50));
            loop {
                tokio::time::sleep(sleep).await;
                let now = std::time::Instant::now();
                if start.elapsed() < grace {
                    continue;
                }
                if now.duration_since(last_mark_at) >= window {
                    let now_mark = mark();
                    if grew(last_mark, now_mark) < min_bytes {
                        tracing::warn!(
                            window_secs = now.duration_since(last_mark_at).as_secs(),
                            "asset download stalled below progress floor"
                        );
                        let _ = trip_tx.send(true);
                        return;
                    }
                    last_mark = now_mark;
                    last_mark_at = now;
                }
            }
        });
        let out = tokio::select! {
            r = fut => r,
            _ = trip_rx.changed() => Err(anyhow!(
                "asset download stalled: {} grew under {} bytes in {:?} - \
                 the CDN or path is throttling this transfer (rate-limit or \
                 policing). The retry ladder resumes from the on-disk .part \
                 state; if it keeps stalling, wait out the remote rate-limit \
                 window or check BLAZAR_* speed caps",
                dest.display(),
                min_bytes,
                window
            )),
        };
        sampler.abort();
        out
    }

    /// Tabled inter-attempt backoff with full +/-50% jitter: the table
    /// (base * 4^n, capped) mirrors the parallel chunk lane's so one CDN
    /// blip meets one pacing policy, and the jitter keeps concurrent
    /// installs from synchronizing their retries into a herd.
    fn retry_backoff(policy: &DownloadPolicy, attempt: u32) -> std::time::Duration {
        let growth = 4u32.saturating_pow(attempt.saturating_sub(1));
        let tabled = policy
            .backoff_base
            .saturating_mul(growth)
            .min(policy.backoff_cap);
        // OS entropy for the jitter factor; a broken entropy source has
        // no honest fallback value, so fail loud (fleet.rs does the
        // same for its session ids).
        let mut raw = [0u8; 4];
        getrandom::fill(&mut raw).expect("OS entropy source");
        let factor = 0.5 + f64::from(u32::from_be_bytes(raw)) / f64::from(u32::MAX);
        std::time::Duration::from_secs_f64(tabled.as_secs_f64() * factor)
    }

    /// One asset fetch under the bounded self-healing envelope: run the
    /// attempt up to `policy.attempts` times (each resuming whatever the
    /// lane's `.part` state preserved) with jittered exponential backoff
    /// between attempts, then fail loud with the URL, the attempt count,
    /// and both the first and last failure. Verification failures are
    /// deterministic - the same URL can only reproduce them - so they
    /// fail fast instead of re-paying the download per attempt.
    async fn fetch_with_retries<T, F, Fut>(
        &self,
        asset: &GhAsset,
        part_for_context: Option<&std::path::Path>,
        mut attempt: F,
    ) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T>>,
    {
        let policy = self.download_policy;
        let mut first: Option<String> = None;
        let mut last: Option<String> = None;
        // Zero is not a policy: at least one attempt always runs.
        for n in 1..=policy.attempts.max(1) {
            match attempt().await {
                Ok(v) => return Ok(v),
                Err(e) if e.downcast_ref::<AssetVerifyError>().is_some() => return Err(e),
                Err(e) => {
                    if first.is_none() {
                        first = Some(format!("{e:#}"));
                    }
                    last = Some(format!("{e:#}"));
                    if n == policy.attempts.max(1) {
                        break;
                    }
                    let backoff = Self::retry_backoff(&policy, n);
                    tracing::warn!(
                        attempt = n,
                        attempts = policy.attempts,
                        asset = %asset.name,
                        url = %asset.browser_download_url,
                        backoff_secs = backoff.as_secs_f64(),
                        "{e:#} - retrying (resumes from the .part state)"
                    );
                    tokio::time::sleep(backoff).await;
                }
            }
        }
        let resume = part_for_context.map(|dest| {
            let part = crate::hf::sibling_part_path(dest);
            let bytes = std::fs::metadata(&part).map_or(0, |m| m.len());
            format!(
                "; {} bytes already sit in {} and a later retry resumes from them",
                bytes,
                part.display()
            )
        });
        Err(anyhow!(
            "engine asset {} from {} failed after {} attempts: first {}; \
             last {}{}",
            asset.name,
            asset.browser_download_url,
            policy.attempts.max(1),
            first.unwrap_or_else(|| "no attempt ran".into()),
            last.unwrap_or_else(|| "no attempt ran".into()),
            resume.unwrap_or_default()
        ))
    }

    /// One self-healing asset download to `dest`: the bounded retry
    /// ladder around [`Self::download_asset_file_uncached`], each
    /// attempt under the stall watchdog. A configured speed cap or a
    /// cache-less client keeps the guard off (the cap's slowness is
    /// owned by the user; the cache-less shape is the hermetic test
    /// path, matching the pre-retry wiring).
    async fn download_asset_self_healing(
        &self,
        asset: &GhAsset,
        dest: &std::path::Path,
    ) -> Result<u64> {
        let guard_off = self.downloads_cache.is_none() || self.download_speed_limit_mb > 0.0;
        self.fetch_with_retries(asset, Some(dest), || {
            Self::progress_guard(
                self.download_asset_file_uncached(asset, dest),
                dest,
                guard_off,
                PROGRESS_WINDOW,
                PROGRESS_MIN_BYTES,
                PROGRESS_GRACE,
            )
        })
        .await
    }

    /// Cache filename for an asset: a 16-hex-char sha256 of the
    /// download URL (release assets are immutable per tag URL) plus the
    /// sanitized asset name for human legibility.
    fn asset_cache_key(asset: &GhAsset) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(asset.browser_download_url.as_bytes());
        let hex: String = h.finalize().iter().fold(String::new(), |mut acc, b| {
            use std::fmt::Write as _;
            let _ = write!(acc, "{b:02x}");
            acc
        });
        format!("{}-{}", &hex[..16], cache_safe_name(&asset.name))
    }

    /// Stream an asset to `dest` with incremental sha256 - for GiB-class
    /// assets (mistral.rs CUDA prebuilts are 0.8-1.1 GiB) that must not
    /// be buffered whole in memory. The client's read-timeout is an
    /// idle-gap cap, not a total deadline, so slow links survive.
    /// Returns bytes written.
    async fn download_asset_file_uncached(
        &self,
        asset: &GhAsset,
        dest: &std::path::Path,
    ) -> Result<u64> {
        let url = reqwest::Url::parse(&asset.browser_download_url)
            .with_context(|| format!("asset url {:?}", asset.name))?;
        // Same rate knob class as the model-pull lane: one shared token
        // bucket across the parallel and classic paths so the cap holds
        // whichever lane actually serves the download.
        let throttle = crate::throttle::Throttle::shared(self.download_speed_limit_mb * 1e6);
        if throttle.is_some() {
            tracing::info!(
                limit_mb = self.download_speed_limit_mb,
                "engine asset download speed-capped"
            );
        }
        // Parallel byte-range lane first (the model-pull machinery):
        // engages only for size-known assets big enough to pay for chunk
        // setup and hosts that prove Range support on a strict-206 probe.
        // Everything else falls through to the classic single stream
        // below, byte-identical to before.
        if let Some(size) = asset
            .size
            .filter(|s| *s >= crate::hf_parallel::MIN_PARALLEL_BYTES)
            && let Some(n) = self
                .download_asset_file_parallel(asset, &url, dest, size, throttle.as_ref())
                .await?
        {
            return Ok(n);
        }
        self.classic_stream_with_resume(asset, &url, dest, throttle.as_ref())
            .await
    }

    /// Classic single-stream tail of [`Self::download_asset_file_uncached`],
    /// with tail-resume: bytes land in `<dest>.part` (never at `dest`), a
    /// retry or a relaunched CLI re-requests `Range: bytes=<offset>-` from
    /// the verified on-disk prefix, and the file is published by rename
    /// only after it passes verification. Mid-stream failures keep the
    /// `.part` for that resume - the server-authoritative 206 plus the
    /// sha256 gate make a resumed prefix safe, so deleting it would only
    /// re-pay bytes the next attempt can reuse (the parallel lane keeps
    /// its `.part` for the same reason).
    #[allow(clippy::too_many_lines)] // one download cycle: resume, range, verify, atomic rename
    async fn classic_stream_with_resume(
        &self,
        asset: &GhAsset,
        url: &reqwest::Url,
        dest: &std::path::Path,
        throttle: Option<&std::sync::Arc<crate::throttle::Throttle>>,
    ) -> Result<u64> {
        let part = crate::hf::sibling_part_path(dest);
        // Tail-resume seed: hash the existing prefix so the final sha256
        // covers the whole file.
        let (mut have, mut hasher) = crate::hf::seed_partial(&part).await?;
        // A full-length `.part` is a sparse parallel artifact (or stale
        // upstream size): appending past the end can only corrupt, so a
        // size-known asset restarts clean; the sha256 gate still owns
        // correctness.
        if have > 0 && asset.size.is_some_and(|s| have >= s) {
            have = 0;
            hasher = Sha256::new();
            let _ = std::fs::remove_file(&part);
        }
        let mut req = self.http.get(url.clone());
        if url.host_str() == Some("api.github.com") {
            req = self.auth(req);
        }
        if have > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let resp = req.send().await.context("asset download failed")?;
        let status = resp.status();
        if status.as_u16() == 416 {
            // The `.part` claims to sit at/past the end (size metadata
            // drifted, or the size is unknown): drop it and let the
            // retry restart from zero.
            let _ = std::fs::remove_file(&part);
            return Err(anyhow!(
                "asset {} 416 on resume; .part dropped to restart clean",
                asset.name
            ));
        }
        if !status.is_success() {
            return Err(anyhow!(
                "asset download {} returned {}",
                asset.name,
                resp.status()
            ));
        }
        let resumed = status.as_u16() == 206;
        if have > 0 && !resumed {
            // Server ignored the Range: the on-disk prefix is no longer
            // prefix-of-anything, so reset and rewrite from zero.
            have = 0;
            hasher = Sha256::new();
            let _ = std::fs::remove_file(&part);
        }
        // Declared total: a 206's Content-Length counts the REMAINDER.
        let declared_len = match (resumed, resp.content_length()) {
            (true, Some(remaining)) => Some(have + remaining),
            (true, None) => None,
            (false, len) => len,
        };
        if let Some(len) = declared_len {
            tracing::info!(
                "downloading {} ({} MiB) to {}",
                asset.name,
                len / (1024 * 1024),
                dest.display()
            );
        }
        // tty-only progress bar, same style as the model pull lane.
        // indicatif hides itself when stderr is not a terminal, so
        // daemon-driven installs keep their log-only behavior.
        let bar = match declared_len {
            Some(len) => {
                let bar = indicatif::ProgressBar::new(len);
                bar.set_style(
                    indicatif::ProgressStyle::default_bar()
                        .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                        .expect("valid template"),
                );
                bar.set_position(have);
                bar
            }
            None => indicatif::ProgressBar::new_spinner(),
        };
        bar.set_message(format!("engine {}{}", asset.name, self.cap_suffix()));
        let mut file = if resumed && have > 0 {
            std::fs::OpenOptions::new()
                .append(true)
                .open(&part)
                .with_context(|| format!("resume {}", part.display()))?
        } else {
            std::fs::File::create(&part).with_context(|| format!("create {}", part.display()))?
        };
        let mut total: u64 = have;
        let mut resp = resp;
        loop {
            match resp.chunk().await {
                Ok(Some(chunk)) => {
                    use std::io::Write;
                    if let Err(e) = file.write_all(&chunk) {
                        drop(file);
                        return Err(anyhow!("write asset chunk to {}: {e}", part.display()));
                    }
                    hasher.update(&chunk);
                    total += chunk.len() as u64;
                    if let Some(t) = throttle.as_ref() {
                        t.acquire(chunk.len() as u64).await;
                    }
                    bar.inc(chunk.len() as u64);
                }
                Ok(None) => break,
                Err(e) => {
                    // Mid-stream death: keep the `.part` prefix - the
                    // retry resumes from it via `Range: bytes=<offset>-`
                    // and the sha256 gate still covers the whole file.
                    drop(file);
                    return Err(anyhow!("asset {} read stream: {e:#}", asset.name));
                }
            }
        }
        bar.finish_and_clear();
        Self::verify_streamed_asset(asset, &part, file, hasher, declared_len, total)?;
        std::fs::rename(&part, dest).with_context(|| format!("finalize {}", dest.display()))?;
        Ok(total)
    }

    /// Parallel byte-range attempt for [`Self::download_asset_file`]:
    /// `Ok(Some(n))` = downloaded and verified through the chunk lane
    /// (resume sidecar, per-chunk retries, atomic finalize with sha256);
    /// `Ok(None)` = the host proved Range-incapable on the probe, the
    /// classic single stream takes over. The truncation contract matches
    /// the classic tail exactly: the CDN's Content-Range total must equal
    /// the release-API size or the asset fails loudly with no partial
    /// file surviving.
    async fn download_asset_file_parallel(
        &self,
        asset: &GhAsset,
        url: &reqwest::Url,
        dest: &std::path::Path,
        size: u64,
        throttle: Option<&std::sync::Arc<crate::throttle::Throttle>>,
    ) -> Result<Option<u64>> {
        let plan = crate::hf::FilePlan {
            filename: asset.name.clone(),
            bytes: size,
            sha256: asset
                .digest
                .as_deref()
                .map(|d| d.strip_prefix("sha256:").unwrap_or(d).to_lowercase()),
        };
        // Token rides only api.github.com-hosted URLs, exactly like the
        // classic branch (public release assets redirect to a CDN that
        // must never see credentials).
        let token = if url.host_str() == Some("api.github.com") {
            self.token.clone()
        } else {
            None
        };
        // Sized bar, not a spinner: the spinner template renders none of the
        // set_length/set_position calls below, so a GitHub-CDN parallel
        // download showed one dead line for minutes (live case: 566 MiB
        // companion tarball, ~3 min of apparent freeze).
        let bar = indicatif::ProgressBar::new(size);
        bar.set_style(
            indicatif::ProgressStyle::with_template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .unwrap_or_else(|_| indicatif::ProgressStyle::default_bar()),
        );
        bar.set_message(format!(
            "engine {} (parallel){}",
            asset.name,
            self.cap_suffix()
        ));
        let mut progress = |done: u64, _total: u64| {
            bar.set_position(done);
        };
        let Some(got) = crate::hf_parallel::try_parallel(
            &self.http,
            token.as_deref(),
            url,
            &plan,
            dest,
            ASSET_DOWNLOAD_CONNECTIONS,
            throttle.cloned(),
            &mut progress,
        )
        .await?
        else {
            return Ok(None);
        };
        bar.finish_and_clear();
        if got != size {
            let _ = std::fs::remove_file(dest);
            // Deterministic metadata lie: re-fetching can only
            // reproduce it, so fail fast rather than re-pay the chunk
            // lane per retry attempt.
            return Err(AssetVerifyError(format!(
                "asset {} truncated: got {got} bytes, release metadata said {size}",
                asset.name
            ))
            .into());
        }
        if plan.sha256.is_none() {
            tracing::warn!(
                "asset {} has no digest in release metadata; length-verified only",
                asset.name
            );
        }
        Ok(Some(got))
    }

    /// Post-stream verification for `download_asset_file`: truncation
    /// and digest. Truncation is checked against two sources - the
    /// HTTP Content-Length header and the release-API size - because a
    /// cleanly-closed-early body streams to a short total with NO
    /// error; without this check a digest-less asset installs
    /// truncated and dies later at extraction (live case: 14 MiB of a
    /// 1+ GiB tarball accepted). Every failure path removes the
    /// partial file (the classic lane passes its `.part`, the parallel
    /// lane its unfinalized blob) so a retry starts clean instead of
    /// resuming onto a corrupt prefix - and fails as
    /// [`AssetVerifyError`]: deterministic, never re-paid by the retry
    /// ladder.
    fn verify_streamed_asset(
        asset: &GhAsset,
        dest: &std::path::Path,
        file: std::fs::File,
        hasher: Sha256,
        declared_len: Option<u64>,
        total: u64,
    ) -> Result<()> {
        drop(file);
        let truncated = |declared: Option<u64>, actual: u64| -> Option<String> {
            match declared {
                Some(len) if len != actual => {
                    Some(format!("got {actual} bytes, Content-Length said {len}"))
                }
                _ => asset
                    .size
                    .filter(|s| *s != actual)
                    .map(|s| format!("got {actual} bytes, release metadata said {s}")),
            }
        };
        if let Some(why) = truncated(declared_len, total) {
            let _ = std::fs::remove_file(dest);
            return Err(AssetVerifyError(format!("asset {} truncated: {why}", asset.name)).into());
        }
        if let Some(digest) = &asset.digest {
            let expected = digest
                .strip_prefix("sha256:")
                .unwrap_or(digest)
                .to_lowercase();
            let got = hex::encode(hasher.finalize());
            if got != expected {
                let _ = std::fs::remove_file(dest);
                return Err(AssetVerifyError(format!(
                    "sha256 mismatch for {}: expected {expected}, got {got}",
                    asset.name
                ))
                .into());
            }
        } else {
            tracing::warn!(
                "asset {} has no digest in release metadata; length-verified only",
                asset.name
            );
        }
        Ok(())
    }
}

/// One asset preference entry. `Versioned` matches any
/// `llama-{tag}-bin-{prefix}{X.Y}{suffix}.{ext}` and picks the highest
/// version, so upstream bumps (cuda-13.3 -> 13.4, rocm-10.0 -> 11.0)
/// keep working without a blazar release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Candidate {
    Exact(&'static str),
    Versioned {
        prefix: &'static str,
        suffix: &'static str,
    },
    Cpu(&'static str),
}

/// Ordered asset preference for this machine. `Cpu` entries are
/// last-resort: they resolve only when every GPU variant is absent and
/// the caller warns loudly (never a silent CPU fallback).
///
/// `vulkan_device` says whether Vulkan enumerates a discrete GPU on this
/// host. It only matters when `vendor` names no runtime: an AMD or Intel
/// card with neither `ROCm` nor oneAPI installed has no vendor build to
/// run, and the Vulkan build serves it instead of the CPU build. An
/// integrated-only host keeps the CPU build.
#[must_use]
pub fn pick_asset(
    os: &str,
    arch: &str,
    vendor: Option<crate::engine::manifest::Vendor>,
    vulkan_device: bool,
) -> Vec<Candidate> {
    use crate::engine::manifest::Vendor;
    use Candidate::{Cpu, Exact, Versioned};
    match (os, arch) {
        ("linux", "x86_64" | "x64" | "amd64") => match vendor {
            Some(Vendor::Nvidia) => vec![Exact("ubuntu-vulkan-x64"), Cpu("ubuntu-x64")],
            Some(Vendor::Amd) => vec![
                Versioned {
                    prefix: "ubuntu-rocm-",
                    suffix: "-x64",
                },
                Exact("ubuntu-vulkan-x64"),
                Cpu("ubuntu-x64"),
            ],
            Some(Vendor::Intel) => vec![
                Exact("ubuntu-sycl-fp16-x64"),
                Exact("ubuntu-vulkan-x64"),
                Cpu("ubuntu-x64"),
            ],
            _ if vulkan_device => vec![Exact("ubuntu-vulkan-x64"), Cpu("ubuntu-x64")],
            _ => vec![Cpu("ubuntu-x64")],
        },
        ("linux", "aarch64" | "arm64") => vec![Exact("ubuntu-vulkan-arm64"), Cpu("ubuntu-arm64")],
        ("macos", _) => vec![Exact("macos-arm64"), Exact("macos-x64")],
        ("windows", "x86_64" | "x64" | "amd64") => match vendor {
            Some(Vendor::Nvidia) => vec![
                Versioned {
                    prefix: "win-cuda-",
                    suffix: "-x64",
                },
                Exact("win-vulkan-x64"),
                Cpu("win-cpu-x64"),
            ],
            Some(Vendor::Amd) => vec![
                Versioned {
                    prefix: "win-rocm-",
                    suffix: "-x64",
                },
                Exact("win-vulkan-x64"),
                Cpu("win-cpu-x64"),
            ],
            _ => vec![Exact("win-vulkan-x64"), Cpu("win-cpu-x64")],
        },
        ("windows", "aarch64" | "arm64") => vec![Cpu("win-cpu-arm64")],
        _ => vec![Cpu("ubuntu-x64")],
    }
}

/// A resolved asset: exact release-asset file name, the label stored in
/// the engine row, and whether this is a CPU fallback behind missing
/// GPU variants (caller must warn).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetPick {
    pub name: String,
    pub label: String,
    pub cpu_fallback: bool,
}

/// Walk the candidate list against the release's actual assets and
/// return the first match. `None` = nothing usable (not even CPU).
///
/// `driver_cuda` caps `Versioned` CUDA candidates (win-cuda): a
/// prebuilt binary newer than the driver cannot start, so versions
/// above the cap are skipped - when at least one exists - and the
/// lane falls through to Vulkan with a warning instead of a
/// guaranteed probe failure. `None` = cap unknown, pick the newest.
///
/// `vulkan_device` reaches [`pick_asset`]: a host whose discrete GPU only
/// Vulkan can drive prefers the Vulkan build, and a release without it
/// resolves the CPU build as a flagged fallback (the host does have a
/// GPU).
#[must_use]
pub fn resolve_asset(
    release: &GhRelease,
    os: &str,
    arch: &str,
    vendor: Option<crate::engine::manifest::Vendor>,
    driver_cuda: Option<(u32, u32)>,
    vulkan_device: bool,
) -> Option<AssetPick> {
    let candidates = pick_asset(os, arch, vendor, vulkan_device);
    let wants_gpu = candidates.iter().any(|c| !matches!(c, Candidate::Cpu(_)));
    let tag = &release.tag_name;
    for candidate in &candidates {
        match candidate {
            Candidate::Exact(s) | Candidate::Cpu(s) => {
                let name = asset_filename(tag, s);
                if release.assets.iter().any(|a| a.name == name) {
                    let cpu = matches!(candidate, Candidate::Cpu(_)) && wants_gpu;
                    return Some(AssetPick {
                        name,
                        label: (*s).to_string(),
                        cpu_fallback: cpu,
                    });
                }
            }
            Candidate::Versioned { prefix, suffix } => {
                let ext = if prefix.starts_with("win-") {
                    "zip"
                } else {
                    "tar.gz"
                };
                let head = format!("llama-{tag}-bin-{prefix}");
                let tail = format!("{suffix}.{ext}");
                let capped = prefix.contains("cuda");
                let mut best: Option<(Vec<u32>, String)> = None;
                let mut skipped_over_cap = 0usize;
                for a in &release.assets {
                    let Some(middle) = a.name.strip_prefix(&head) else {
                        continue;
                    };
                    let Some(version) = middle.strip_suffix(&tail) else {
                        continue;
                    };
                    let parts: Option<Vec<u32>> =
                        version.split('.').map(|p| p.parse().ok()).collect();
                    let Some(parts) = parts else { continue };
                    if let (true, Some((dmin_maj, dmin_min))) = (capped, driver_cuda)
                        && parts > vec![dmin_maj, dmin_min]
                    {
                        skipped_over_cap += 1;
                        continue;
                    }
                    if best.as_ref().is_none_or(|(b, _)| parts > *b) {
                        best = Some((parts, version.to_string()));
                    }
                }
                if let Some((_, version)) = best {
                    let label = format!("{prefix}{version}{suffix}");
                    return Some(AssetPick {
                        name: format!("llama-{tag}-bin-{label}.{ext}"),
                        label,
                        cpu_fallback: false,
                    });
                }
                if skipped_over_cap > 0 {
                    tracing::warn!(
                        "release {tag} ships {skipped_over_cap} {prefix} asset(s) \
                         but all exceed the driver's CUDA {}.{} - using the \
                         next lane (Vulkan/CPU); update the NVIDIA driver or \
                         pin an older release",
                        driver_cuda.map_or(0, |d| d.0),
                        driver_cuda.map_or(0, |d| d.1),
                    );
                }
            }
        }
    }
    None
}

/// Asset file name for a release tag: `llama-{tag}-bin-{suffix}.tar.gz|zip`.
#[must_use]
pub fn asset_filename(tag: &str, suffix: &str) -> String {
    let ext = if suffix.starts_with("win-") {
        "zip"
    } else {
        "tar.gz"
    };
    format!("llama-{tag}-bin-{suffix}.{ext}")
}

pub const MISTRALRS_REPO: &str = "EricLBuehler/mistral.rs";

pub const SDCPP_REPO: &str = "leejet/stable-diffusion.cpp";

pub const WHISPER_REPO: &str = "ggml-org/whisper.cpp";
pub const PIPER_REPO: &str = "rhasspy/piper";
pub const SPEECH_REPO: &str = "nyosegawa/speech.cpp";
/// kokoro-onnx model assets (kokoro-v*.onnx + voices-v*.bin releases).
pub const KOKORO_ONNX_REPO: &str = "thewh1teagle/kokoro-onnx";

/// Parse an sd.cpp `master-NNN-<sha8>` tag's build counter. sd.cpp does
/// not cut semver releases; the counter is the currency, the sha is the
/// identity (`--version` reports the sha, not a version word).
#[must_use]
pub fn sdtag_counter(tag: &str) -> Option<u32> {
    tag.strip_prefix("master-")?.split('-').next()?.parse().ok()
}

/// One sd.cpp asset candidate: asset names embed the commit sha
/// (`sd-master-<sha8>-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip`), so a
/// pick is a substring predicate, not an exact name. `excludes` keeps
/// the CPU pattern from matching the vulkan/rocm zips of the same build.
#[derive(Clone, Copy, Debug)]
pub struct SdAssetPattern {
    pub includes: &'static [&'static str],
    pub excludes: &'static [&'static str],
    pub label: &'static str,
    pub cpu_fallback: bool,
}

/// Ordered sd.cpp asset preferences for this machine. Vulkan first on
/// every GPU platform: one backend covers NVIDIA/AMD/Intel, and no
/// linux-cuda prebuilt exists upstream. `ROCm` zips stay unpicked (vendor
/// lock; vulkan serves the same cards).
pub fn sdcpp_asset_patterns(os: &str, arch: &str, nvidia: bool) -> Result<Vec<SdAssetPattern>> {
    // Ordering policy: the vendor-native compute backend first when the
    // box is NVIDIA (a CUDA prebuilt outruns the Vulkan build the day
    // upstream ships one - picked up with no code change, pinned by
    // unit__sdcpp_asset_patterns__future_cuda_prebuilt_is_picked_same_day),
    // then Vulkan (one backend covers every GPU vendor), then CPU as the
    // labeled last resort. The cudart zip (CUDA runtime stripped for
    // size) is always excluded in favor of the self-contained build.
    match (os, arch) {
        ("linux", "x86_64" | "x64" | "amd64") => {
            let mut picks = Vec::new();
            if nvidia {
                picks.push(SdAssetPattern {
                    includes: &["bin-Linux", "x86_64", "cuda"],
                    excludes: &["cudart"],
                    label: "cuda",
                    cpu_fallback: false,
                });
            }
            picks.push(SdAssetPattern {
                includes: &["bin-Linux", "x86_64", "vulkan"],
                excludes: &[],
                label: "vulkan",
                cpu_fallback: false,
            });
            picks.push(SdAssetPattern {
                includes: &["bin-Linux", "x86_64"],
                excludes: &["vulkan", "rocm", "cuda"],
                label: "cpu",
                cpu_fallback: true,
            });
            Ok(picks)
        }
        ("macos", "aarch64" | "arm64") => Ok(vec![SdAssetPattern {
            includes: &["bin-Darwin", "arm64"],
            excludes: &[],
            label: "metal",
            cpu_fallback: false,
        }]),
        ("macos", _) => Err(anyhow!(
            "stable-diffusion.cpp publishes no prebuilt for macOS x86_64 (Metal/arm64 only)"
        )),
        ("windows", "x86_64" | "x64" | "amd64") => {
            let mut picks = Vec::new();
            if nvidia {
                picks.push(SdAssetPattern {
                    includes: &["bin-win", "cuda"],
                    excludes: &["cudart"],
                    label: "cuda",
                    cpu_fallback: false,
                });
            }
            picks.push(SdAssetPattern {
                includes: &["bin-win", "vulkan-x64"],
                excludes: &[],
                label: "vulkan",
                cpu_fallback: false,
            });
            picks.push(SdAssetPattern {
                includes: &["bin-win", "cpu-x64"],
                excludes: &[],
                label: "cpu",
                cpu_fallback: true,
            });
            Ok(picks)
        }
        ("windows", _) => Err(anyhow!(
            "stable-diffusion.cpp publishes no prebuilt for Windows ARM64"
        )),
        (os, arch) => Err(anyhow!(
            "stable-diffusion.cpp publishes no prebuilt for {os}/{arch} - build from source \
             (cmake -DSD_BUILD_SERVER=ON) and place sd-server under the engines dir"
        )),
    }
}

/// Ordered whisper.cpp asset preferences for this machine. whisper
/// serving is a CPU contract (verified b5130: no `--list-devices`, CPU
/// dispatch libs ship in the tar), so the pick is platform-shaped, not
/// GPU-shaped. Names verified against the b5130 asset list:
/// `whisper-bin-ubuntu-x64.tar.gz`, `whisper-bin-ubuntu-arm64.tar.gz`,
/// Windows cpu/cuda/opencl zips. macOS ships an xcframework library
/// only - no server binary.
pub fn whisper_asset_patterns(os: &str, arch: &str) -> Result<Vec<SdAssetPattern>> {
    match (os, arch) {
        ("linux", "x86_64" | "x64" | "amd64") => Ok(vec![SdAssetPattern {
            includes: &["whisper-bin-ubuntu-x64"],
            excludes: &[],
            label: "cpu",
            cpu_fallback: false,
        }]),
        ("linux", "aarch64" | "arm64") => Ok(vec![SdAssetPattern {
            includes: &["whisper-bin-ubuntu-arm64"],
            excludes: &[],
            label: "cpu",
            cpu_fallback: false,
        }]),
        // Windows zips: the plain cpu build first; the cublas build as
        // the labeled GPU fallback. `blas` excludes keep the cpu pick
        // off the cublas/opencl zips of the same release.
        ("windows", "x86_64" | "x64" | "amd64") => Ok(vec![
            SdAssetPattern {
                includes: &["win", "x64", "cpu"],
                excludes: &["cuda", "opencl", "blas"],
                label: "cpu",
                cpu_fallback: false,
            },
            SdAssetPattern {
                includes: &["win", "x64", "cublas"],
                excludes: &[],
                label: "cublas",
                cpu_fallback: true,
            },
        ]),
        ("macos", _) => Err(anyhow!(
            "whisper.cpp publishes no server binary for macOS (xcframework library only) - \
             build whisper-server from source and place it under the engines dir"
        )),
        (os, arch) => Err(anyhow!(
            "whisper.cpp publishes no prebuilt for {os}/{arch} - build whisper-server \
             from source and place it under the engines dir"
        )),
    }
}

/// Ordered piper asset preferences for this machine: exactly one
/// platform tarball per release (the six-asset table lives in
/// [`crate::piper::asset_name`], single owner), so the pattern list has
/// one entry and reuses that table instead of duplicating the names.
/// Piper synthesizes on CPU - the pick is platform-shaped, like
/// whisper's.
pub fn piper_asset_patterns(os: &str, arch: &str) -> Result<Vec<SdAssetPattern>> {
    // The const table hands out a `&'static` slice of the matched asset
    // name - the pattern struct requires static lifetimes.
    const PIPER_ASSETS: &[&str] = &[
        "piper_linux_x86_64.tar.gz",
        "piper_linux_aarch64.tar.gz",
        "piper_linux_armv7l.tar.gz",
        "piper_macos_x64.tar.gz",
        "piper_macos_aarch64.tar.gz",
        "piper_windows_amd64.zip",
    ];
    let asset = crate::piper::asset_name(os, arch).ok_or_else(|| {
        anyhow!(
            "piper publishes no {os}/{arch} prebuilt - build the CLI from source \
             (github.com/rhasspy/piper) and place it under the engines dir"
        )
    })?;
    let includes: &'static [&'static str] = PIPER_ASSETS
        .iter()
        .position(|a| *a == asset)
        .and_then(|i| PIPER_ASSETS.get(i..i + 1))
        .unwrap_or(&[]);
    Ok(vec![SdAssetPattern {
        includes,
        excludes: &[],
        label: "cpu",
        cpu_fallback: false,
    }])
}

impl SdAssetPattern {
    /// Does `name` satisfy this pattern's include/exclude substrings?
    #[must_use]
    pub fn matches(&self, name: &str) -> bool {
        self.includes.iter().all(|f| name.contains(f))
            && self.excludes.iter().all(|f| !name.contains(f))
    }
}

/// Ordered speech.cpp asset preferences for this machine. Names
/// verified against the v0.11.3 release list:
/// `speech-<ver>-linux-x64-cpu.zip`, `speech-<ver>-linux-x64-vulkan.zip`,
/// `speech-<ver>-macos-arm64-metal.zip`,
/// `speech-<ver>-windows-x64-vulkan.zip` (plus wasm, never picked).
/// Linux serving is a CPU contract for this lane (the ASR models this
/// lane pulls run on CPU); on Windows the Vulkan build is the only
/// prebuilt; macOS ships arm64 only.
pub fn speech_asset_patterns(os: &str, arch: &str) -> Result<Vec<SdAssetPattern>> {
    match (os, arch) {
        ("linux", "x86_64" | "x64" | "amd64") => Ok(vec![
            SdAssetPattern {
                includes: &["linux", "x64", "cpu"],
                excludes: &["vulkan"],
                label: "cpu",
                cpu_fallback: false,
            },
            SdAssetPattern {
                includes: &["linux", "x64", "vulkan"],
                excludes: &[],
                label: "vulkan",
                cpu_fallback: true,
            },
        ]),
        ("macos", "aarch64" | "arm64") => Ok(vec![SdAssetPattern {
            includes: &["macos", "arm64"],
            excludes: &[],
            label: "metal",
            cpu_fallback: false,
        }]),
        ("windows", "x86_64" | "x64" | "amd64") => Ok(vec![SdAssetPattern {
            includes: &["windows", "x64"],
            excludes: &[],
            label: "vulkan",
            cpu_fallback: false,
        }]),
        (os, arch) => Err(anyhow!(
            "speech.cpp publishes no prebuilt for {os}/{arch} - build `speech` from \
             source and place it under the engines dir"
        )),
    }
}

/// Ubuntu version token embedded in a prebuilt asset name, when the
/// uploader named the build distro:
/// `sd-master-<sha8>-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip` ->
/// (26, 4). Upstream CI started stamping the builder distro into
/// Linux zip names when the builder fleet mixed Ubuntu versions
/// (master-1044+ Linux zips are built on Ubuntu 26.04 and linked
/// against its `GLIBC_2.43`). Token-less names parse to None and stay
/// ungated - which covers every whisper/piper/mistral.rs asset and
/// every macOS/Windows zip today.
#[must_use]
pub fn asset_ubuntu_distro(name: &str) -> Option<(u32, u32)> {
    const TOKEN: &str = "Ubuntu-";
    // Boundary-honest: the token must start the name or follow a
    // hyphen, so a substring like `notUbuntu-26.04` does not parse.
    let start = name
        .match_indices(TOKEN)
        .map(|(i, _)| i)
        .find(|&i| i == 0 || name[..i].ends_with('-'))?
        + TOKEN.len();
    let segment = name[start..].split('-').next()?;
    let mut parts = segment.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// Host Ubuntu version parsed from an os-release file's text (pure
/// seam for the truth-table pins): `ID=ubuntu` + `VERSION_ID=24.04`
/// -> (24, 4). Any other distro, a missing field, or an unparsable
/// version yields None - the gate below is an Ubuntu-vs-Ubuntu
/// presumption only and stays inert everywhere else.
#[must_use]
pub fn parse_os_release_ubuntu(text: &str) -> Option<(u32, u32)> {
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key).map(str::trim))
    };
    if field("ID=")?.trim_matches('"') != "ubuntu" {
        return None;
    }
    let version = field("VERSION_ID=")?.trim_matches('"');
    let mut parts = version.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// The Ubuntu base version named by an upstream-release lsb file
/// (pure seam): `DISTRIB_ID=Ubuntu` + `DISTRIB_RELEASE=24.04` ->
/// (24, 4). Ubuntu derivatives carry this file naming the base they
/// are built from (verified on Linux Mint 22.3:
/// `/etc/upstream-release/lsb-release` -> Ubuntu 24.04, glibc 2.39);
/// anything else parses to None.
#[must_use]
pub fn parse_lsb_release_ubuntu(text: &str) -> Option<(u32, u32)> {
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key).map(str::trim))
    };
    if field("DISTRIB_ID=")?.trim_matches('"') != "Ubuntu" {
        return None;
    }
    let version = field("DISTRIB_RELEASE=")?.trim_matches('"');
    let mut parts = version.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// Host Ubuntu-base version from the two release files, pure over
/// their texts (test seam): a plain Ubuntu host reports itself in
/// os-release (`ID=ubuntu`); a derivative reports its Ubuntu BASE in
/// the upstream-release lsb file. os-release wins when it is Ubuntu
/// itself - on a derivative its `VERSION_ID` is the derivative's own
/// numbering (Mint 22.3 != Ubuntu 22.03) and must never gate.
#[must_use]
pub fn ubuntu_base_from(os_release: &str, upstream_lsb: &str) -> Option<(u32, u32)> {
    parse_os_release_ubuntu(os_release).or_else(|| parse_lsb_release_ubuntu(upstream_lsb))
}

/// Host Ubuntu-base version (plain Ubuntu or derivative via
/// `/etc/upstream-release/lsb-release`), cached for the process
/// lifetime (a host does not change distro mid-run). None on any
/// other distro or unreadable files - the gate stays inert rather
/// than presume.
pub fn host_ubuntu_distro() -> Option<(u32, u32)> {
    static HOST: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *HOST.get_or_init(|| {
        let os_release = std::fs::read_to_string("/etc/os-release").ok()?;
        let upstream = std::fs::read_to_string("/etc/upstream-release/lsb-release").ok();
        ubuntu_base_from(&os_release, upstream.as_deref().unwrap_or(""))
    })
}

/// Gate verdict for one asset name against the host distro:
/// `Some(reason)` when the asset's Ubuntu token is NEWER than the
/// host's - such prebuilts are linked against the newer userspace's
/// glibc and are presumed unloadable here (observed live: sd-server
/// exits 127 with `error while loading shared libraries: ... needs
/// GLIBC_2.43` and prints nothing to stdout). Equal/older tokens,
/// token-less names, and non-Ubuntu hosts are fine (None). This is a
/// presumption, not proof: channel installs still probe their result,
/// and explicit pins are never auto-skipped on it.
#[must_use]
pub fn asset_distro_gate_reason(name: &str, host: Option<(u32, u32)>) -> Option<String> {
    let asset = asset_ubuntu_distro(name)?;
    let host = host?;
    (asset > host).then(|| {
        format!(
            "{name} targets Ubuntu {major}.{minor:02} (newer than this host's Ubuntu \
             {hmajor}.{hminor:02})",
            major = asset.0,
            minor = asset.1,
            hmajor = host.0,
            hminor = host.1,
        )
    })
}

/// One pattern-matching asset skipped by the host-distro gate.
#[derive(Debug, Clone)]
pub struct GatedAsset {
    pub name: String,
    /// The Ubuntu token parsed from `name` - why it was skipped.
    pub distro: (u32, u32),
}

/// Outcome of walking [`SdAssetPattern`]s against a release's assets
/// with the host-distro gate applied.
#[derive(Debug)]
pub enum SdAssetPick<'a, 'p> {
    /// A usable asset plus the pattern that selected it.
    Matched(&'a GhAsset, &'p SdAssetPattern),
    /// Pattern-matching assets existed but every one was skipped by
    /// the host-distro gate; carries the skipped assets with their
    /// parsed distro. Install-shaped callers treat it as "nothing
    /// usable", but it stays distinguishable from a plain no-match so
    /// walk-back lanes can teach WHY a release was passed over and
    /// pin flows can pre-warn.
    Gated(Vec<GatedAsset>),
    /// Nothing matched any pattern at all.
    NoneUsable,
}

impl<'a, 'p> SdAssetPick<'a, 'p> {
    #[must_use]
    pub fn matched(self) -> Option<(&'a GhAsset, &'p SdAssetPattern)> {
        match self {
            Self::Matched(asset, pattern) => Some((asset, pattern)),
            _ => None,
        }
    }
}

/// Walk the pattern list against the release's actual assets,
/// returning the first match with its pattern (label + fallback flag
/// ride along). Assets the host-distro gate presumes unloadable on
/// this host are skipped - pass `host_distro = None` to disable the
/// gate (the explicit-pin path does exactly that: a pin attempts the
/// truth, never a presumption). `NoneUsable` = nothing usable (not
/// even CPU); `Gated` = candidates existed but all were skipped.
#[must_use]
pub fn resolve_sdcpp_asset<'a, 'p>(
    release: &'a GhRelease,
    patterns: &'p [SdAssetPattern],
    host_distro: Option<(u32, u32)>,
) -> SdAssetPick<'a, 'p> {
    let mut gated: Vec<GatedAsset> = Vec::new();
    for pattern in patterns {
        for asset in &release.assets {
            if !pattern.matches(&asset.name) {
                continue;
            }
            if let Some(distro) = asset_ubuntu_distro(&asset.name)
                && host_distro.is_some_and(|host| distro > host)
            {
                gated.push(GatedAsset {
                    name: asset.name.clone(),
                    distro,
                });
                continue;
            }
            return SdAssetPick::Matched(asset, pattern);
        }
    }
    if gated.is_empty() {
        SdAssetPick::NoneUsable
    } else {
        SdAssetPick::Gated(gated)
    }
}

/// Human rendering of a gate skip for one asset (the honest single
/// failure line; walk summaries use the structured fields instead).
#[must_use]
pub fn gated_asset_reason(gated: &GatedAsset, host: Option<(u32, u32)>) -> String {
    format!(
        "{} targets Ubuntu {major}.{minor:02} (newer than this host's Ubuntu {hmajor}.{hminor:02})",
        gated.name,
        major = gated.distro.0,
        minor = gated.distro.1,
        hmajor = host.map_or(0, |h| h.0),
        hminor = host.map_or(0, |h| h.1),
    )
}

/// CUDA toolkit variants mistral.rs publishes prebuilts for, as the
/// digit-run used in asset names (12.8 -> 128). Ordered oldest-first;
/// derivation walks it descending to find the newest the driver allows.
pub const MISTRALRS_CUDAS: [u32; 6] = [128, 129, 130, 131, 132, 133];

/// GPU compute caps (sm) mistral.rs publishes prebuilts for.
pub const MISTRALRS_SMS: [u32; 7] = [80, 86, 89, 90, 100, 120, 121];

/// Parse `vX.Y.Z` numerically: missing patch = 0, `-rc.N` style
/// pre-release suffixes ignored. Currency for v-tagged repos (mistral.rs,
/// blazar self) must compare numerically - lexicographic order calls
/// v0.10.0 a "downgrade" from v0.9.3.
#[must_use]
pub fn vtag_semver(tag: &str) -> Option<(u64, u64, u64)> {
    let core = tag.strip_prefix('v')?;
    let core = core.split('-').next()?;
    let mut it = core.split('.');
    let maj: u64 = it.next()?.parse().ok()?;
    let min: u64 = it.next()?.parse().ok()?;
    let patch: u64 = it.next().map_or(0, |p| p.parse().unwrap_or(0));
    Some((maj, min, patch))
}

/// Ordered mistral.rs asset preferences for this machine (exact names:
/// mistral.rs asset names carry no tag component). The list is derived
/// from live driver/GPU facts, never from a compat matrix:
/// - Linux + Nvidia: `mistralrs-cuda{NNN}-sm{SM}-x86_64-unknown-linux-gnu`
///   for every published NNN the driver supports (driver CUDA 13.0
///   allows 130, not 131), newest first; a trailing CPU build marked
///   `cpu_fallback` covers driver < 12.8. `sm` is the compute cap
///   verbatim (8.9 -> 89); caps outside the published set are a
///   teaching error, not a silent mismatch.
/// - Everything else: the CPU/Metal build that exists for the platform.
pub fn mistralrs_asset_picks(
    os: &str,
    arch: &str,
    vendor: Option<crate::engine::manifest::Vendor>,
    driver_cuda: Option<(u32, u32)>,
    compute_cap: Option<(u32, u32)>,
) -> Result<Vec<AssetPick>> {
    use crate::engine::manifest::Vendor;
    let cpu_linux = |a: &str, fallback: bool| AssetPick {
        name: format!("mistralrs-cpu-{a}-unknown-linux-gnu.tar.gz"),
        label: "cpu".into(),
        cpu_fallback: fallback,
    };
    match (os, arch) {
        ("macos", "aarch64" | "arm64") => Ok(vec![AssetPick {
            name: "mistralrs-metal-aarch64-apple-darwin.tar.gz".into(),
            label: "metal".into(),
            cpu_fallback: false,
        }]),
        ("macos", _) => Err(anyhow!(
            "mistral.rs publishes no prebuilt for macOS x86_64 (Metal/arm64 only)"
        )),
        ("windows", "x86_64" | "x64" | "amd64") => Ok(vec![AssetPick {
            name: "mistralrs-cpu-x86_64-pc-windows-msvc.zip".into(),
            label: "cpu".into(),
            cpu_fallback: false,
        }]),
        ("windows", _) => Err(anyhow!(
            "mistral.rs publishes no prebuilt for Windows ARM64"
        )),
        ("linux", "x86_64" | "x64" | "amd64") => {
            if vendor == Some(Vendor::Nvidia) {
                let Some((dmaj, dmin)) = driver_cuda else {
                    return Ok(vec![cpu_linux("x86_64", true)]);
                };
                let Some((cmaj, cmin)) = compute_cap else {
                    return Ok(vec![cpu_linux("x86_64", true)]);
                };
                let sm = cmaj * 10 + cmin;
                if !MISTRALRS_SMS.contains(&sm) {
                    return Err(anyhow!(
                        "GPU compute cap {cmaj}.{cmin} (sm{sm}) is outside the mistral.rs \
                         prebuilt set (sm{MISTRALRS_SMS:?}); install the CPU build or compile from source"
                    ));
                }
                let floor = dmaj * 10 + dmin;
                let mut picks: Vec<AssetPick> = MISTRALRS_CUDAS
                    .iter()
                    .rev()
                    .filter(|&&nnn| nnn <= floor)
                    .map(|&nnn| AssetPick {
                        name: format!("mistralrs-cuda{nnn}-sm{sm}-x86_64-unknown-linux-gnu.tar.gz"),
                        label: format!("cuda{nnn}-sm{sm}"),
                        cpu_fallback: false,
                    })
                    .collect();
                picks.push(cpu_linux("x86_64", true));
                Ok(picks)
            } else {
                Ok(vec![cpu_linux("x86_64", false)])
            }
        }
        ("linux", "aarch64" | "arm64") => Ok(vec![cpu_linux("aarch64", false)]),
        _ => Err(anyhow!("mistral.rs publishes no prebuilt for {os}/{arch}")),
    }
}

/// First preference whose exact asset name exists on the release.
#[must_use]
pub fn resolve_mistralrs_asset(release: &GhRelease, picks: &[AssetPick]) -> Option<AssetPick> {
    picks
        .iter()
        .find(|p| release.assets.iter().any(|a| a.name == p.name))
        .cloned()
}

/// Release repo env var for the self-hosted CUDA overlay channel
/// (`bNNNN-cuda` releases of upstream llama.cpp). The project builds
/// and publishes no llama.cpp artifacts anywhere: the default prebuilt
/// channel consumes upstream's official ubuntu-cuda assets directly,
/// and this env exists purely for operators who publish their own
/// overlay builds.
pub const ENGINE_OVERLAY_REPO_ENV: &str = "BLAZAR_ENGINE_REPO";

/// Overlay repo for the prebuilt CUDA channel: `BLAZAR_ENGINE_REPO`
/// (e.g. a fork publishing `bNNNN-cuda` releases) when set to a
/// non-empty value, else `None`. The project publishes no llama.cpp
/// artifacts of its own - the default channel consumes upstream's
/// official ubuntu-cuda assets directly - so an unset or empty env
/// means "no overlay lane" and callers skip it without a probe.
#[must_use]
pub fn engine_overlay_repo() -> Option<String> {
    std::env::var(ENGINE_OVERLAY_REPO_ENV)
        .ok()
        .map(|r| r.trim().to_string())
        .filter(|r| !r.is_empty())
}

/// Pick the CUDA asset a driver can run from a release: the highest
/// `ubuntu-cuda-{X.Y}[-smNN]-{arch}` variant whose toolkit version does
/// not exceed the driver's reported CUDA version. Works unchanged on
/// upstream `bNNNN` releases (official ubuntu-cuda assets since b10969)
/// and overlay `bNNNN-cuda` releases - the tag's lane suffix is
/// stripped before matching. `arch` is `x64` or `arm64`: an x64 box must
/// never resolve the arm64 asset and vice versa. The bundled
/// cudart/cublas minor-version compatibility is deliberately NOT
/// trusted - a driver older than the asset stays on the Vulkan lane
/// (today's behavior) instead of risking a child that cannot boot.
#[must_use]
pub fn resolve_cuda_asset(
    release: &GhRelease,
    driver_cuda: (u32, u32),
    sm: Option<u32>,
    arch: &str,
) -> Option<AssetPick> {
    // Release tag carries the lane suffix (`b10941-cuda`) but the ASSET
    // name embeds the bare upstream tag (`llama-b10941-bin-...`) - match
    // run-8+ reality, verified against the published overlay release.
    let tag = release
        .tag_name
        .strip_suffix("-cuda")
        .unwrap_or(&release.tag_name);
    let head = format!("llama-{tag}-bin-ubuntu-cuda-");
    let tail = format!("-{arch}.tar.gz");
    // Per-arch channel: slim `-smNN` assets (SASS for exactly that arch)
    // plus one `-sm120` build carrying SASS+PTX for forward JIT. Ranking:
    // exact-GPU-arch slim beats the legacy fat (no -smNN) build; the
    // PTX-carrying sm120 build only serves GPUs NEWER than every shipped
    // SASS arch (PTX JITs forward, never backward).
    let mut exact: Option<((u32, u32), String)> = None;
    let mut fat: Option<((u32, u32), String)> = None;
    let mut jit: Option<((u32, u32), String)> = None;
    for a in &release.assets {
        let Some(middle) = a.name.strip_prefix(&head) else {
            continue;
        };
        let Some(version) = middle.strip_suffix(&tail) else {
            continue;
        };
        let (base, asset_sm) = match version.split_once("-sm") {
            Some((b, s)) => match s.parse::<u32>() {
                Ok(n) => (b, Some(n)),
                Err(_) => continue,
            },
            None => (version, None),
        };
        let Some(ver) = parse_version_pair(base) else {
            continue;
        };
        if ver > driver_cuda {
            continue; // driver cannot run this toolkit build
        }
        let slot = match asset_sm {
            Some(a) if Some(a) == sm => &mut exact,
            None => &mut fat,
            Some(120) if sm.is_some_and(|s| s > 120) => &mut jit,
            // SASS for a different arch, and its PTX (if any) cannot
            // JIT backward onto this GPU.
            Some(_) => continue,
        };
        if slot.as_ref().is_none_or(|(b, _)| ver > *b) {
            *slot = Some((ver, version.to_string()));
        }
    }
    exact.or(fat).or(jit).map(|(_, version)| AssetPick {
        name: format!("llama-{tag}-bin-ubuntu-cuda-{version}-{arch}.tar.gz"),
        label: format!("ubuntu-cuda-{version}-{arch}"),
        cpu_fallback: false,
    })
}

/// The cudart runtime companion for a picked CUDA asset: upstream splits
/// the CUDA runtime out of the main tarball/zip. Name shapes (verified
/// against b11011): linux embeds the tag
/// (`llama-bN-bin-...` -> `cudart-llama-bN-bin-...`), windows does not
/// (`llama-bN-bin-win-...zip` -> `cudart-llama-bin-win-...zip`).
/// `None` when this release ships no companion.
#[must_use]
pub fn resolve_cudart_companion(release: &GhRelease, pick: &AssetPick) -> Option<GhAsset> {
    let companion_name = if pick.name.to_ascii_lowercase().ends_with(".zip") {
        // llama-{tag}-bin-{flavor}.zip -> cudart-llama-bin-{flavor}.zip
        let after_tag = pick.name.strip_prefix("llama-")?.split_once("-bin-")?.1;
        format!("cudart-llama-bin-{after_tag}")
    } else {
        pick.name.replacen("llama-", "cudart-llama-", 1)
    };
    release
        .assets
        .iter()
        .find(|a| a.name == companion_name)
        .cloned()
}

/// Newest CUDA toolkit an overlay release's assets were built with,
/// ignoring any driver ceiling. Feeds the lane-drop warning so the
/// operator learns exactly how far their driver is from the prebuilt
/// lane ("needs CUDA 13.0, this driver runs 12.8").
#[must_use]
pub fn newest_asset_cuda(release: &GhRelease) -> Option<(u32, u32)> {
    // Same lane-suffix contract as resolve_cuda_asset: tag carries
    // `-cuda`, asset names embed the bare tag.
    let tag = release
        .tag_name
        .strip_suffix("-cuda")
        .unwrap_or(&release.tag_name);
    let head = format!("llama-{tag}-bin-ubuntu-cuda-");
    let tail = "-x64.tar.gz";
    release
        .assets
        .iter()
        .filter_map(|a| {
            let middle = a.name.strip_prefix(&head)?;
            let version = middle.strip_suffix(tail)?;
            parse_version_pair(version)
        })
        .max()
}

/// Newest overlay release (`bNNNN-cuda`) at or below `target` whose
/// release carries a driver-runnable CUDA asset. Pure selection over
/// the overlay's release list - feeds the overlay-lag fallback (the
/// channel target is not published yet, so take the newest build that
/// IS). Never returns anything newer than `target` and never one whose
/// every asset exceeds the driver (that would recreate the very
/// Vulkan-lane demotion the caller is trying to avoid). `arch` matches
/// the caller's CPU (`x64`/`arm64`) so the selection never picks a
/// release whose only runnable asset is for the wrong architecture.
#[must_use]
pub fn newest_runnable_overlay<'a>(
    releases: &'a [GhRelease],
    driver_cuda: (u32, u32),
    sm: Option<u32>,
    target: u64,
    arch: &str,
) -> Option<&'a GhRelease> {
    releases
        .iter()
        .filter(|r| r.tag_name.ends_with("-cuda"))
        .filter_map(|r| btag_number(&r.tag_name).map(|n| (r, n)))
        .filter(|(_, n)| *n <= target)
        .filter(|(r, _)| resolve_cuda_asset(r, driver_cuda, sm, arch).is_some())
        .max_by_key(|(_, n)| *n)
        .map(|(r, _)| r)
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;
    use crate::engine::manifest::Vendor;
    use Candidate::{Cpu, Exact, Versioned};
    use std::sync::{Arc, Mutex};

    fn rel(tag: &str, assets: &[&str]) -> GhRelease {
        GhRelease {
            tag_name: tag.to_string(),
            prerelease: true,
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

    #[test]
    fn unit__btag_number__plain_and_suffixed() {
        assert_eq!(btag_number("b10816"), Some(10816));
        assert_eq!(btag_number("b10816-cuda"), Some(10816));
        assert_eq!(btag_number("b10816-cpu"), Some(10816));
        assert_eq!(btag_number("local"), None);
        assert_eq!(btag_number("v0.1.0"), None);
        assert_eq!(btag_number("b-cuda"), None);
    }

    #[test]
    fn unit__same_build__number_first() {
        assert!(same_build("b10816", "b10816-cuda"));
        assert!(same_build("b10816-cuda", "b10816"));
        assert!(!same_build("b10816", "b10817"));
        assert!(same_build("local", "local"));
        assert!(!same_build("local", "b10816"));
    }

    #[tokio::test]
    async fn unit__progress_guard__trips_on_stalled_growth() {
        let dir = std::env::temp_dir().join(format!("blazar-stall-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("asset.part");
        // A file that exists and never grows - the CDN-abuse trickle
        // shape. Tiny window so the test runs in milliseconds.
        std::fs::write(&dest, vec![0u8; 4096]).unwrap();
        let never = std::future::pending::<()>();
        let r = GhClient::progress_guard(
            async {
                never.await;
                unreachable!("guard must cancel before the future resolves")
            },
            &dest,
            false,
            std::time::Duration::from_millis(300),
            1024 * 1024,
            std::time::Duration::ZERO,
        )
        .await;
        let err = match r {
            Err(e) => e,
            Ok(n) => panic!("stalled download must abort, got Ok({n})"),
        };
        assert!(err.to_string().contains("stalled"), "{err:#}");
        assert!(err.to_string().contains("throttling"), "{err:#}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn unit__progress_guard__passes_on_healthy_growth() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("blazar-grow-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("asset.part");
        std::fs::write(&dest, vec![0u8; 4096]).unwrap();
        // A writer growing the file well past the floor every window.
        let writer_dest = dest.clone();
        let writer = tokio::spawn(async move {
            for _ in 0..20 {
                tokio::time::sleep(std::time::Duration::from_millis(60)).await;
                let mut f = std::fs::OpenOptions::new()
                    .append(true)
                    .open(&writer_dest)
                    .unwrap();
                f.write_all(&vec![0u8; 2 * 1024 * 1024]).unwrap();
            }
        });
        let r = GhClient::progress_guard(
            async {
                tokio::time::sleep(std::time::Duration::from_millis(900)).await;
                Ok(64_u64)
            },
            &dest,
            false,
            std::time::Duration::from_millis(300),
            1024 * 1024,
            std::time::Duration::ZERO,
        )
        .await;
        assert_eq!(r.unwrap(), 64, "healthy growth must complete");
        writer.abort();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn unit__progress_guard__parallel_prealloc_shape_passes_via_ledger() {
        // The parallel lane's footprint: `.part` PREALLOCATED at full
        // (sparse) size - constant for the whole download - plus a
        // `.part.progress` ledger rewritten per completed chunk. Size-
        // only watching false-trips this shape; the ledger credit must
        // carry it.
        let dir = std::env::temp_dir().join(format!("blazar-par-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("asset.part");
        std::fs::write(&dest, vec![0u8; 16 * 1024 * 1024]).unwrap(); // sparse prealloc stand-in
        let ledger = {
            let mut p = dest.clone().into_os_string();
            p.push(".part.progress");
            std::path::PathBuf::from(p)
        };
        let toucher = tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                std::fs::write(&ledger, b"{\"done\":[0]}").unwrap();
            }
        });
        let r = GhClient::progress_guard(
            async {
                tokio::time::sleep(std::time::Duration::from_millis(900)).await;
                Ok(16 * 1024 * 1024_u64)
            },
            &dest,
            false,
            std::time::Duration::from_millis(300),
            1024 * 1024,
            std::time::Duration::ZERO,
        )
        .await;
        assert_eq!(
            r.unwrap(),
            16 * 1024 * 1024,
            "ledger rewrites count as growth"
        );
        toucher.abort();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn unit__progress_guard__disabled_passthrough_and_grace_holds() {
        // Deliberate speed caps own their slowness: the guard must not
        // fire at all.
        let dir = std::env::temp_dir().join(format!("blazar-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("asset.part");
        std::fs::write(&dest, vec![0u8; 4096]).unwrap();
        let r = GhClient::progress_guard(
            async {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                Ok(7_u64)
            },
            &dest,
            true,
            std::time::Duration::from_millis(200),
            u64::MAX,
            std::time::Duration::ZERO,
        )
        .await;
        assert_eq!(r.unwrap(), 7, "disabled guard never trips");

        // Grace: a download that produced nothing yet within the grace
        // window keeps waiting instead of aborting.
        let r2 = GhClient::progress_guard(
            async {
                tokio::time::sleep(std::time::Duration::from_millis(800)).await;
                Ok(9_u64)
            },
            &dest,
            false,
            std::time::Duration::from_millis(200),
            1024,
            std::time::Duration::from_secs(5),
        )
        .await;
        assert_eq!(r2.unwrap(), 9, "grace holds the window open pre-first-byte");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn integration__release_by__bare_semver_pin_normalizes_to_v_tag() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/repos/test/releases/tags/v9.9.9"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "tag_name": "v9.9.9", "assets": []
            })))
            .mount(&server)
            .await;
        let gh = GhClient::with_base(&server.uri(), None).unwrap();
        let rel = gh.release_by("test", Some("9.9.9")).await.unwrap();
        assert_eq!(rel.tag_name, "v9.9.9");
        // The normalized v-tag resolved on the first request - no
        // verbatim fallback attempt was made.
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn integration__release_by__bare_tag_serves_when_v_tag_absent() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/repos/test/releases/tags/v1.2.3"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/repos/test/releases/tags/1.2.3"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "tag_name": "1.2.3", "assets": []
            })))
            .mount(&server)
            .await;
        let gh = GhClient::with_base(&server.uri(), None).unwrap();
        let rel = gh.release_by("test", Some("1.2.3")).await.unwrap();
        assert_eq!(rel.tag_name, "1.2.3");
    }

    #[tokio::test]
    async fn integration__list_releases_repo__5xx_transients_retry_to_success() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        // Transient 500s mounted first with a 2-hit cap, healthy answer
        // second: wiremock matches mounts in mount order, so the first
        // two connections "drop" and the third serves - the same shape
        // as an ISP resetting the first connections of a probe.
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"tag_name": "b1"}
            ])))
            .mount(&server)
            .await;
        let gh = GhClient::with_base(&server.uri(), None).unwrap();
        let releases = gh.list_releases_repo(LLAMA_CPP_REPO).await.unwrap();
        assert_eq!(releases[0].tag_name, "b1");
        // Both transient 500s were consumed before the 200 - the retry
        // policy did the recovering, not luck.
        assert_eq!(server.received_requests().await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn integration__list_releases_repo__rate_limit_falls_back_once_then_teaches() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;
        // A dead web surface: the anonymous fallback gets exactly one
        // shot here, then the combined error teaches GH_TOKEN.
        let web = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&web)
            .await;
        let saved = std::env::var("BLAZAR_ATOM_BASE").ok();
        crate::test_env::set_env("BLAZAR_ATOM_BASE", web.uri());
        let gh = GhClient::with_base(&server.uri(), None).unwrap();
        let err = gh
            .list_releases_repo(LLAMA_CPP_REPO)
            .await
            .unwrap_err()
            .to_string();
        crate::test_env::remove_env("BLAZAR_ATOM_BASE");
        if let Some(v) = saved {
            crate::test_env::set_env("BLAZAR_ATOM_BASE", v);
        }
        assert!(
            err.contains("rate limited") && err.contains("GH_TOKEN"),
            "combined teaching error: {err}"
        );
        // Re-issuing past a 403 is what the rate limit asks us not to
        // do - the API took exactly one hit, the web fallback one more.
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
        assert_eq!(web.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn integration__stable_marker__latest_v_release_derefs_to_b() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        let marker_url = format!("{}/stable/nightly-tag.txt", server.uri());
        Mock::given(method("GET"))
            .and(path("/repos/ggml-org/llama.cpp/releases/latest"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "tag_name": "v0.6.0",
                "assets": [{
                    "name": "nightly-tag.txt",
                    "browser_download_url": marker_url,
                    "digest": null,
                    "size": null
                }]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/stable/nightly-tag.txt"))
            .respond_with(ResponseTemplate::new(200).set_body_string("b11429\n"))
            .mount(&server)
            .await;
        let gh = GhClient::with_base(&server.uri(), None).unwrap();
        let marker = gh
            .stable_marker()
            .await
            .unwrap()
            .expect("v-release yields a marker");
        assert_eq!(
            marker,
            StableMarker {
                vtag: "v0.6.0".to_string(),
                btag: "b11429".to_string()
            }
        );
    }

    #[tokio::test]
    async fn integration__stable_marker__non_v_latest_is_none() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/repos/ggml-org/llama.cpp/releases/latest"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "tag_name": "b11429"
            })))
            .mount(&server)
            .await;
        let gh = GhClient::with_base(&server.uri(), None).unwrap();
        assert!(gh.stable_marker().await.unwrap().is_none());
    }

    #[test]
    fn unit__vtag_semver__numeric_order() {
        assert_eq!(vtag_semver("v0.9.3"), Some((0, 9, 3)));
        assert_eq!(vtag_semver("v0.10.0"), Some((0, 10, 0)));
        assert_eq!(vtag_semver("v1.8"), Some((1, 8, 0)));
        assert_eq!(vtag_semver("v2.0.0-rc.1"), Some((2, 0, 0)));
        assert_eq!(vtag_semver("b10857"), None);
        assert_eq!(vtag_semver("vx.y.z"), None);
        assert!(vtag_semver("v0.10.0") > vtag_semver("v0.9.3"));
    }

    #[test]
    fn unit__sdtag_counter__master_tags_counter_not_lexical() {
        assert_eq!(sdtag_counter("master-890-74988b2"), Some(890));
        assert_eq!(sdtag_counter("master-1234-abcdef12"), Some(1234));
        // counter is the currency: lexicographic max on these tags would
        // fling on the sha half
        assert!(sdtag_counter("master-1234-abcdef12") > sdtag_counter("master-890-74988b2"));
        assert_eq!(sdtag_counter("local"), None);
        assert_eq!(sdtag_counter("v0.1.0"), None);
        assert_eq!(sdtag_counter("b10816"), None);
        assert_eq!(sdtag_counter("master-x"), None);
    }

    #[test]
    fn unit__sdcpp_asset_patterns__vulkan_first_cpu_resort_unsupported_teaches() {
        // non-NVIDIA keeps the universal lanes; cpu pattern must not
        // swallow the vulkan/rocm/cuda zips of the same build
        let picks = sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
        assert_eq!(picks.len(), 2);
        assert_eq!(picks[0].label, "vulkan");
        assert!(!picks[0].cpu_fallback);
        assert_eq!(picks[0].includes, &["bin-Linux", "x86_64", "vulkan"]);
        assert_eq!(picks[1].label, "cpu");
        assert!(picks[1].cpu_fallback);
        assert_eq!(picks[1].excludes, &["vulkan", "rocm", "cuda"]);

        // NVIDIA gains the cuda lane ahead of vulkan
        let nv = sdcpp_asset_patterns("linux", "x86_64", true).unwrap();
        assert_eq!(nv.len(), 3);
        assert_eq!(nv[0].label, "cuda");
        assert_eq!(nv[0].includes, &["bin-Linux", "x86_64", "cuda"]);
        assert_eq!(nv[0].excludes, &["cudart"]);
        assert_eq!(nv[1].label, "vulkan");

        let mac = sdcpp_asset_patterns("macos", "aarch64", true).unwrap();
        assert_eq!(mac.len(), 1);
        assert_eq!(mac[0].label, "metal");
        assert_eq!(mac[0].includes, &["bin-Darwin", "arm64"]);

        let win = sdcpp_asset_patterns("windows", "x64", false).unwrap();
        assert_eq!(win.len(), 2);
        assert_eq!(win[0].label, "vulkan");
        assert_eq!(win[1].label, "cpu");
        let win_nv = sdcpp_asset_patterns("windows", "x64", true).unwrap();
        assert_eq!(win_nv[0].label, "cuda");
        assert_eq!(win_nv[0].includes, &["bin-win", "cuda"]);

        assert!(sdcpp_asset_patterns("macos", "x86_64", false).is_err());
        assert!(sdcpp_asset_patterns("windows", "aarch64", false).is_err());
        let err = sdcpp_asset_patterns("freebsd", "x86_64", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("build from source"), "err: {err}");
    }

    #[test]
    fn unit__resolve_sdcpp_asset__first_pattern_with_matching_zip_wins() {
        let picks = sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
        let release = rel(
            "master-890-74988b2",
            &[
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64.zip",
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64-rocm.zip",
            ],
        );
        let (asset, pattern) = resolve_sdcpp_asset(&release, &picks, None)
            .matched()
            .unwrap();
        assert!(asset.name.ends_with("vulkan.zip"));
        assert_eq!(pattern.label, "vulkan");

        // vulkan zip missing from the release -> cpu resort, rocm must
        // stay unpicked even though it matches every cpu include
        let cpu_only = rel(
            "master-890-74988b2",
            &[
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64.zip",
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64-rocm.zip",
            ],
        );
        let (asset, pattern) = resolve_sdcpp_asset(&cpu_only, &picks, None)
            .matched()
            .unwrap();
        assert!(!asset.name.contains("rocm"));
        assert_eq!(pattern.label, "cpu");
        assert!(pattern.cpu_fallback);

        // nothing usable -> None (caller teaching-errors with wanted list)
        let empty = rel("master-890-74988b2", &["source-code.tar.gz"]);
        assert!(
            resolve_sdcpp_asset(&empty, &picks, None)
                .matched()
                .is_none()
        );
    }

    #[test]
    fn unit__asset_ubuntu_distro__parses_stamped_token_with_boundaries() {
        let vulkan = "sd-master-7952693-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip";
        assert_eq!(asset_ubuntu_distro(vulkan), Some((26, 4)));
        let cpu = "sd-master-3be2378-bin-Linux-Ubuntu-24.04-x86_64.zip";
        assert_eq!(asset_ubuntu_distro(cpu), Some((24, 4)));
        // token-less names stay ungated (every whisper/piper/macos asset)
        assert_eq!(asset_ubuntu_distro("whisper-bin-ubuntu-x64.tar.gz"), None);
        assert_eq!(
            asset_ubuntu_distro("sd-master-74988b2-bin-Darwin-arm64.zip"),
            None
        );
        // a mid-word hit without a start/hyphen boundary is NOT the token
        assert_eq!(asset_ubuntu_distro("notUbuntu-26.04.zip"), None);
        // leading position of the name is a boundary too
        assert_eq!(asset_ubuntu_distro("Ubuntu-26.04.zip"), Some((26, 4)));
    }

    #[test]
    fn unit__parse_os_release_ubuntu__truth_table() {
        let ubuntu2404 = "NAME=\"Ubuntu\"\nID=ubuntu\nID_LIKE=debian\nVERSION_ID=24.04\n";
        assert_eq!(parse_os_release_ubuntu(ubuntu2404), Some((24, 4)));
        // quoted values parse the same
        let quoted = "ID=\"ubuntu\"\nVERSION_ID=\"24.04\"\n";
        assert_eq!(parse_os_release_ubuntu(quoted), Some((24, 4)));
        // another distro, a missing VERSION_ID, a non-numeric version:
        // no gate - never a false presumption
        assert_eq!(parse_os_release_ubuntu("ID=debian\nVERSION_ID=12\n"), None);
        assert_eq!(parse_os_release_ubuntu("ID=ubuntu\n"), None);
        assert_eq!(
            parse_os_release_ubuntu("ID=ubuntu\nVERSION_ID=rolling\n"),
            None
        );
    }

    #[test]
    fn unit__ubuntu_base_from__derivative_reports_upstream_base() {
        // Verified live on Linux Mint 22.3: os-release carries Mint's
        // own numbering (which must NEVER gate - Mint 22.3 is an
        // Ubuntu 24.04 base, not 22.03), the upstream-release lsb file
        // names the Ubuntu base.
        let mint_os = "NAME=\"Linux Mint\"\nID=linuxmint\nID_LIKE=\"ubuntu debian\"\n\
                       VERSION_ID=\"22.3\"\nUBUNTU_CODENAME=noble\n";
        let mint_upstream = "DISTRIB_ID=Ubuntu\nDISTRIB_RELEASE=24.04\n\
                             DISTRIB_CODENAME=noble\n";
        assert_eq!(ubuntu_base_from(mint_os, mint_upstream), Some((24, 4)));
        // derivative without the upstream file: no gate, never guess
        assert_eq!(ubuntu_base_from(mint_os, ""), None);
        // plain Ubuntu wins over anything the upstream file says
        let ubuntu_os = "ID=ubuntu\nVERSION_ID=24.04\n";
        assert_eq!(
            ubuntu_base_from(ubuntu_os, "DISTRIB_ID=Ubuntu\nDISTRIB_RELEASE=26.04\n"),
            Some((24, 4))
        );
        // non-Ubuntu upstream (a Debian-based derivative) stays ungated
        let deepin_upstream = "DISTRIB_ID=Debian\nDISTRIB_RELEASE=12\n";
        assert_eq!(ubuntu_base_from(mint_os, deepin_upstream), None);
    }

    #[test]
    fn unit__asset_distro_gate_reason__only_newer_ubuntu_assets_gate() {
        let host = Some((24, 4));
        let newer = "sd-master-7952693-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip";
        let reason = asset_distro_gate_reason(newer, host).unwrap();
        assert!(
            reason.contains("Ubuntu 26.04") && reason.contains("24.04"),
            "{reason}"
        );
        // equal, older, token-less, and gate-disabled all pass
        assert_eq!(
            asset_distro_gate_reason("sd-x-bin-Linux-Ubuntu-24.04-x86_64.zip", host),
            None
        );
        assert_eq!(
            asset_distro_gate_reason("sd-x-bin-Linux-Ubuntu-22.04-x86_64.zip", host),
            None
        );
        assert_eq!(
            asset_distro_gate_reason("whisper-bin-ubuntu-x64.tar.gz", host),
            None
        );
        assert_eq!(asset_distro_gate_reason(newer, None), None);
    }

    #[test]
    fn unit__resolve_sdcpp_asset__distro_gate_skips_and_reports() {
        let picks = sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
        let host = Some((24, 4));
        // every tier of the release is built on Ubuntu 26.04 -> Gated
        // with one reason per pattern-matching asset (vulkan + cpu)
        let release = rel(
            "master-1051-7952693",
            &[
                "sd-master-7952693-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip",
                "sd-master-7952693-bin-Linux-Ubuntu-26.04-x86_64.zip",
                "sd-master-7952693-bin-Linux-Ubuntu-24.04-x86_64-rocm.zip",
            ],
        );
        match resolve_sdcpp_asset(&release, &picks, host) {
            SdAssetPick::Gated(skipped) => {
                assert_eq!(skipped.len(), 2, "{skipped:?}");
                assert!(skipped.iter().all(|g| g.distro == (26, 4)));
            }
            other => panic!("expected Gated, got {other:?}"),
        }
        // gate disabled (explicit pin path): the same release resolves
        // the vulkan zip exactly as before the gate existed
        let (asset, pattern) = resolve_sdcpp_asset(&release, &picks, None)
            .matched()
            .unwrap();
        assert!(asset.name.ends_with("vulkan.zip"));
        assert_eq!(pattern.label, "vulkan");
        // mixed release: a gated vulkan tier falls THROUGH to the cpu
        // tier's host-compatible zip instead of killing the release
        let mixed = rel(
            "master-1051-7952693",
            &[
                "sd-master-7952693-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip",
                "sd-master-7952693-bin-Linux-Ubuntu-24.04-x86_64.zip",
            ],
        );
        let (_, pattern) = resolve_sdcpp_asset(&mixed, &picks, host).matched().unwrap();
        assert_eq!(pattern.label, "cpu");
        assert!(pattern.cpu_fallback);
    }

    #[test]
    fn unit__sdcpp_asset_patterns__future_cuda_prebuilt_is_picked_same_day() {
        // The day upstream publishes a linux CUDA zip, an NVIDIA box must
        // pick it with no code change here; the cudart (runtime-stripped)
        // variant stays excluded, non-NVIDIA keeps vulkan, and the cpu
        // pattern must never wear a cuda zip as a fallback.
        let nv = sdcpp_asset_patterns("linux", "x86_64", true).unwrap();
        let amd = sdcpp_asset_patterns("linux", "x86_64", false).unwrap();
        let future = rel(
            "master-891-ffffffff",
            &[
                "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
                "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64-cuda12-cudart.zip",
                "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64.zip",
            ],
        );
        let (asset, pattern) = resolve_sdcpp_asset(&future, &nv, None).matched().unwrap();
        assert_eq!(
            asset.name,
            "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip"
        );
        assert_eq!(pattern.label, "cuda");
        assert!(!pattern.cpu_fallback);

        let (asset, pattern) = resolve_sdcpp_asset(&future, &amd, None).matched().unwrap();
        assert!(asset.name.ends_with("vulkan.zip"));
        assert_eq!(pattern.label, "vulkan");

        // today's release (no CUDA zip yet) on an NVIDIA box: vulkan
        // wins by absence - no error, no cpu mislabel
        let today = rel(
            "master-890-74988b2",
            &[
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                "sd-master-74988b2-bin-Linux-Ubuntu-24.04-x86_64.zip",
            ],
        );
        let (asset, pattern) = resolve_sdcpp_asset(&today, &nv, None).matched().unwrap();
        assert!(asset.name.ends_with("vulkan.zip"));
        assert_eq!(pattern.label, "vulkan");

        // cuda-only release on a non-NVIDIA box: no cuda-as-cpu mislabel
        let cuda_only = rel(
            "master-891-ffffffff",
            &[
                "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
                "sd-master-ffffffff-bin-Linux-Ubuntu-24.04-x86_64.zip",
            ],
        );
        let (asset, pattern) = resolve_sdcpp_asset(&cuda_only, &amd, None)
            .matched()
            .unwrap();
        assert!(!asset.name.contains("cuda"), "cpu fallback must stay cpu");
        assert_eq!(pattern.label, "cpu");
        assert!(pattern.cpu_fallback);

        // Windows ships CUDA builds TODAY: same same-day pickup contract
        let win_nv = sdcpp_asset_patterns("windows", "x86_64", true).unwrap();
        let win_rel = rel(
            "master-890-74988b2",
            &[
                "sd-master-74988b2-bin-win-cuda12-x64.zip",
                "sd-master-74988b2-bin-win-vulkan-x64.zip",
                "sd-master-74988b2-bin-win-cpu-x64.zip",
            ],
        );
        let (asset, pattern) = resolve_sdcpp_asset(&win_rel, &win_nv, None)
            .matched()
            .unwrap();
        assert_eq!(asset.name, "sd-master-74988b2-bin-win-cuda12-x64.zip");
        assert_eq!(pattern.label, "cuda");
    }

    #[test]
    fn unit__whisper_asset_patterns__single_linux_tar_cpu_first_windows_no_mislabel() {
        // Linux x86_64 has exactly one asset family (the ubuntu tar) -
        // no fallback tier exists upstream.
        let lin = whisper_asset_patterns("linux", "x86_64").unwrap();
        assert_eq!(lin.len(), 1);
        assert!(lin[0].includes.iter().all(|i| i.contains("ubuntu-x64")));
        assert!(!lin[0].cpu_fallback);

        // Windows: plain cpu first (accelerated variants excluded so the
        // cpu pattern can never wear a cublas/opencl zip), cublas as the
        // labeled fallback.
        let win = whisper_asset_patterns("windows", "x86_64").unwrap();
        assert_eq!(win.len(), 2);
        assert!(win[0].includes.contains(&"cpu"));
        for excl in win[0].excludes {
            assert!(
                excl.contains("cuda") || excl.contains("opencl") || excl.contains("blas"),
                "cpu pattern must exclude accelerated zips: {excl}"
            );
        }
        assert!(win[1].includes.contains(&"cublas"));
        assert!(win[1].cpu_fallback);

        // macOS upstream ships an xcframework library only: the lane
        // must teach a source build instead of pretending.
        let err = whisper_asset_patterns("macos", "aarch64").unwrap_err();
        assert!(
            err.to_string().contains("source"),
            "mac must teach build-from-source: {err}"
        );
    }

    #[test]
    fn unit__mistralrs_picks__nvidia_newest_allowed_cuda_first() {
        let picks = mistralrs_asset_picks(
            "linux",
            "x86_64",
            Some(Vendor::Nvidia),
            Some((13, 0)),
            Some((8, 9)),
        )
        .unwrap();
        assert_eq!(
            picks[0].name,
            "mistralrs-cuda130-sm89-x86_64-unknown-linux-gnu.tar.gz"
        );
        assert_eq!(picks[0].label, "cuda130-sm89");
        assert!(!picks[0].cpu_fallback);
        // newer-than-driver variants excluded, older kept as fallbacks
        assert!(picks.iter().take(3).map(|p| p.name.as_str()).eq([
            "mistralrs-cuda130-sm89-x86_64-unknown-linux-gnu.tar.gz",
            "mistralrs-cuda129-sm89-x86_64-unknown-linux-gnu.tar.gz",
            "mistralrs-cuda128-sm89-x86_64-unknown-linux-gnu.tar.gz",
        ]));
        let cpu = picks.last().unwrap();
        assert_eq!(cpu.label, "cpu");
        assert!(cpu.cpu_fallback);
    }

    #[test]
    fn unit__mistralrs_picks__old_driver_cpu_only_loud_fallback() {
        let picks = mistralrs_asset_picks(
            "linux",
            "x86_64",
            Some(Vendor::Nvidia),
            Some((12, 2)),
            Some((8, 9)),
        )
        .unwrap();
        assert_eq!(picks.len(), 1);
        assert_eq!(picks[0].label, "cpu");
        assert!(picks[0].cpu_fallback);
    }

    #[test]
    fn unit__mistralrs_picks__unknown_driver_or_cap_falls_back() {
        for driver in [None, Some((11, 0))] {
            let picks = mistralrs_asset_picks(
                "linux",
                "x86_64",
                Some(Vendor::Nvidia),
                driver,
                Some((8, 9)),
            )
            .unwrap();
            assert_eq!(picks.len(), 1);
            assert!(picks[0].cpu_fallback);
        }
        let picks =
            mistralrs_asset_picks("linux", "x86_64", Some(Vendor::Nvidia), Some((13, 0)), None)
                .unwrap();
        assert_eq!(picks.len(), 1);
        assert!(picks[0].cpu_fallback);
    }

    #[test]
    fn unit__mistralrs_picks__unsupported_compute_cap_teaches() {
        let err = mistralrs_asset_picks(
            "linux",
            "x86_64",
            Some(Vendor::Nvidia),
            Some((13, 0)),
            Some((11, 0)),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("sm110"), "err: {err}");
        assert!(err.contains("CPU build"));
    }

    #[test]
    fn unit__mistralrs_picks__non_nvidia_and_other_platforms() {
        let picks =
            mistralrs_asset_picks("linux", "x86_64", Some(Vendor::Amd), None, None).unwrap();
        assert_eq!(picks.len(), 1);
        assert_eq!(picks[0].label, "cpu");
        assert!(!picks[0].cpu_fallback);
        let picks = mistralrs_asset_picks("macos", "arm64", None, None, None).unwrap();
        assert_eq!(picks[0].name, "mistralrs-metal-aarch64-apple-darwin.tar.gz");
        let picks =
            mistralrs_asset_picks("windows", "x64", Some(Vendor::Nvidia), None, None).unwrap();
        assert_eq!(picks[0].name, "mistralrs-cpu-x86_64-pc-windows-msvc.zip");
        assert!(mistralrs_asset_picks("macos", "x86_64", None, None, None).is_err());
    }

    #[test]
    fn unit__resolve_mistralrs_asset__first_present_wins() {
        let picks = mistralrs_asset_picks(
            "linux",
            "x86_64",
            Some(Vendor::Nvidia),
            Some((13, 0)),
            Some((8, 9)),
        )
        .unwrap();
        // release carries only the cuda128 fallback variant
        let release = rel(
            "v0.9.3",
            &["mistralrs-cuda128-sm89-x86_64-unknown-linux-gnu.tar.gz"],
        );
        let got = resolve_mistralrs_asset(&release, &picks).unwrap();
        assert_eq!(got.label, "cuda128-sm89");
        // nothing present -> None (caller teaching-errors)
        let empty = rel("v0.9.3", &["some-other-asset.txt"]);
        assert!(resolve_mistralrs_asset(&empty, &picks).is_none());
    }

    #[test]
    fn unit__asset_matrix__linux_nvidia__vulkan_then_cpu_resort() {
        assert_eq!(
            pick_asset("linux", "x86_64", Some(Vendor::Nvidia), false),
            vec![Exact("ubuntu-vulkan-x64"), Cpu("ubuntu-x64")]
        );
    }

    #[test]
    fn unit__asset_matrix__linux_amd__rocm_glob_then_vulkan_then_cpu() {
        assert_eq!(
            pick_asset("linux", "x86_64", Some(Vendor::Amd), false),
            vec![
                Versioned {
                    prefix: "ubuntu-rocm-",
                    suffix: "-x64"
                },
                Exact("ubuntu-vulkan-x64"),
                Cpu("ubuntu-x64"),
            ]
        );
    }

    #[test]
    fn unit__asset_matrix__linux_intel__sycl_then_vulkan_then_cpu() {
        assert_eq!(
            pick_asset("linux", "x86_64", Some(Vendor::Intel), false),
            vec![
                Exact("ubuntu-sycl-fp16-x64"),
                Exact("ubuntu-vulkan-x64"),
                Cpu("ubuntu-x64"),
            ]
        );
    }

    #[test]
    fn unit__asset_matrix__linux_cpu__plain() {
        assert_eq!(
            pick_asset("linux", "x86_64", None, false),
            vec![Cpu("ubuntu-x64")]
        );
        assert_eq!(
            pick_asset("linux", "x86_64", Some(Vendor::Other), false),
            vec![Cpu("ubuntu-x64")]
        );
    }

    /// An AMD or Intel card without its vendor runtime (no `ROCm`, no
    /// oneAPI) is still a GPU: the Vulkan build serves it. The runtime
    /// hint reads `Other` on such a host, which used to mean CPU-only.
    #[test]
    fn unit__asset_matrix__gpu_without_its_vendor_runtime__vulkan_then_cpu() {
        let expected = vec![Exact("ubuntu-vulkan-x64"), Cpu("ubuntu-x64")];
        assert_eq!(
            pick_asset("linux", "x86_64", Some(Vendor::Other), true),
            expected
        );
        assert_eq!(pick_asset("linux", "x86_64", None, true), expected);
    }

    #[test]
    fn unit__asset_matrix__linux_arm__vulkan_then_cpu() {
        assert_eq!(
            pick_asset("linux", "aarch64", None, false),
            vec![Exact("ubuntu-vulkan-arm64"), Cpu("ubuntu-arm64")]
        );
    }

    #[test]
    fn unit__asset_matrix__macos_arm_first() {
        assert_eq!(
            pick_asset("macos", "arm64", None, false),
            vec![Exact("macos-arm64"), Exact("macos-x64")]
        );
    }

    #[test]
    fn unit__asset_matrix__windows_variants() {
        assert_eq!(
            pick_asset("windows", "x64", Some(Vendor::Nvidia), false),
            vec![
                Versioned {
                    prefix: "win-cuda-",
                    suffix: "-x64"
                },
                Exact("win-vulkan-x64"),
                Cpu("win-cpu-x64"),
            ]
        );
        assert_eq!(
            pick_asset("windows", "x64", Some(Vendor::Amd), false),
            vec![
                Versioned {
                    prefix: "win-rocm-",
                    suffix: "-x64"
                },
                Exact("win-vulkan-x64"),
                Cpu("win-cpu-x64"),
            ]
        );
        assert_eq!(
            pick_asset("windows", "x64", None, false),
            vec![Exact("win-vulkan-x64"), Cpu("win-cpu-x64")]
        );
        assert_eq!(
            pick_asset("windows", "arm64", None, false),
            vec![Cpu("win-cpu-arm64")]
        );
    }

    #[test]
    fn unit__asset_filename__extension_by_platform() {
        assert_eq!(
            asset_filename("b10816", "ubuntu-vulkan-x64"),
            "llama-b10816-bin-ubuntu-vulkan-x64.tar.gz"
        );
        assert_eq!(
            asset_filename("b10816", "win-cuda-13.3-x64"),
            "llama-b10816-bin-win-cuda-13.3-x64.zip"
        );
    }

    #[test]
    fn unit__resolve__version_bump__max_version_wins() {
        let r = rel(
            "b10833",
            &[
                "llama-b10833-bin-ubuntu-rocm-10.0-x64.tar.gz",
                "llama-b10833-bin-ubuntu-rocm-11.2-x64.tar.gz",
            ],
        );
        let p = resolve_asset(&r, "linux", "x86_64", Some(Vendor::Amd), None, false).unwrap();
        assert_eq!(p.name, "llama-b10833-bin-ubuntu-rocm-11.2-x64.tar.gz");
        assert_eq!(p.label, "ubuntu-rocm-11.2-x64");
        assert!(!p.cpu_fallback);
    }

    #[test]
    fn unit__resolve__cuda_major_minor__numeric_order_not_lexical() {
        // 9.1 vs 10.0: lexical compare would call "9.1" bigger.
        let r = rel(
            "b1",
            &[
                "llama-b1-bin-win-cuda-9.1-x64.zip",
                "llama-b1-bin-win-cuda-10.0-x64.zip",
            ],
        );
        let p = resolve_asset(&r, "windows", "x86_64", Some(Vendor::Nvidia), None, false).unwrap();
        assert_eq!(p.label, "win-cuda-10.0-x64");
    }

    #[test]
    fn unit__resolve__upload_race__vulkan_missing_cpu_present__fallback_flagged() {
        // The exact live b10833 scenario: nvidia box, vulkan asset not
        // uploaded yet, CPU asset visible.
        let r = rel("b10833", &["llama-b10833-bin-ubuntu-x64.tar.gz"]);
        let p = resolve_asset(&r, "linux", "x86_64", Some(Vendor::Nvidia), None, false).unwrap();
        assert_eq!(p.label, "ubuntu-x64");
        assert!(p.cpu_fallback, "must be flagged, never silent");
    }

    #[test]
    fn unit__resolve__no_assets__none() {
        let r = rel("b10833", &[]);
        assert!(resolve_asset(&r, "linux", "x86_64", Some(Vendor::Nvidia), None, false).is_none());
    }

    #[test]
    fn unit__resolve__vendor_falls_through_to_vulkan() {
        let r = rel(
            "b1",
            &[
                "llama-b1-bin-ubuntu-sycl-fp32-x64.tar.gz",
                "llama-b1-bin-ubuntu-vulkan-x64.tar.gz",
            ],
        );
        // Intel: fp16 exact miss -> vulkan (sycl-fp32 is not a candidate).
        let p = resolve_asset(&r, "linux", "x86_64", Some(Vendor::Intel), None, false).unwrap();
        assert_eq!(p.label, "ubuntu-vulkan-x64");
        assert!(!p.cpu_fallback);
    }

    #[test]
    fn unit__resolve__gpu_without_its_vendor_runtime__vulkan_build_resolves() {
        let r = rel(
            "b1",
            &[
                "llama-b1-bin-ubuntu-vulkan-x64.tar.gz",
                "llama-b1-bin-ubuntu-x64.tar.gz",
            ],
        );
        let p = resolve_asset(&r, "linux", "x86_64", Some(Vendor::Other), None, true).unwrap();
        assert_eq!(p.label, "ubuntu-vulkan-x64");
        assert!(!p.cpu_fallback);
    }

    /// The Vulkan build is not up yet: the CPU build answers, and the
    /// caller must say so, because this host does have a GPU.
    #[test]
    fn unit__resolve__gpu_without_its_vendor_runtime__missing_vulkan_build_is_a_flagged_cpu_fallback()
     {
        let r = rel("b1", &["llama-b1-bin-ubuntu-x64.tar.gz"]);
        let p = resolve_asset(&r, "linux", "x86_64", Some(Vendor::Other), None, true).unwrap();
        assert_eq!(p.label, "ubuntu-x64");
        assert!(p.cpu_fallback, "a GPU host must never land on CPU silently");
    }

    /// A host where Vulkan enumerates no device keeps the quiet CPU-only
    /// list: nothing is missing when only the CPU asset resolves.
    #[test]
    fn unit__resolve__no_gpu_host__cpu_build_resolves_unflagged() {
        let r = rel("b1", &["llama-b1-bin-ubuntu-x64.tar.gz"]);
        let p = resolve_asset(&r, "linux", "x86_64", Some(Vendor::Other), None, false).unwrap();
        assert_eq!(p.label, "ubuntu-x64");
        assert!(!p.cpu_fallback);
    }

    #[test]
    fn unit__resolve__non_numeric_version_ignored() {
        let r = rel(
            "b1",
            &[
                "llama-b1-bin-win-cuda-hipx-x64.zip",
                "llama-b1-bin-win-vulkan-x64.zip",
            ],
        );
        let p = resolve_asset(&r, "windows", "x86_64", Some(Vendor::Nvidia), None, false).unwrap();
        assert_eq!(p.label, "win-vulkan-x64");
    }

    #[test]
    fn unit__resolve_asset__win_cuda_driver_cap_picks_runnable_version() {
        // Live shape from b11011-era releases: two win-cuda flavors ship
        // side by side; the driver ceiling must select the older one.
        let r = rel(
            "b11011",
            &[
                "llama-b11011-bin-win-cuda-12.4-x64.zip",
                "llama-b11011-bin-win-cuda-13.4-x64.zip",
                "llama-b11011-bin-win-vulkan-x64.zip",
            ],
        );
        let pick = |cap: Option<(u32, u32)>| {
            resolve_asset(&r, "windows", "x86_64", Some(Vendor::Nvidia), cap, false).unwrap()
        };
        assert_eq!(pick(Some((12, 6))).label, "win-cuda-12.4-x64");
        assert_eq!(pick(Some((13, 9))).label, "win-cuda-13.4-x64");
        // Uncapped keeps today's newest-wins behavior.
        assert_eq!(pick(None).label, "win-cuda-13.4-x64");
    }

    #[test]
    fn unit__resolve_asset__win_cuda_all_over_cap_falls_to_vulkan() {
        // Every cuda asset exceeds the driver: the Vulkan lane answers
        // instead of a binary that cannot start.
        let r = rel(
            "b11011",
            &[
                "llama-b11011-bin-win-cuda-13.4-x64.zip",
                "llama-b11011-bin-win-vulkan-x64.zip",
            ],
        );
        let p = resolve_asset(
            &r,
            "windows",
            "x86_64",
            Some(Vendor::Nvidia),
            Some((12, 4)),
            false,
        )
        .unwrap();
        assert_eq!(p.label, "win-vulkan-x64");
        assert!(!p.cpu_fallback);
    }

    #[test]
    fn unit__resolve_asset__driver_cap_ignores_non_cuda_versioned_lanes() {
        // The cap exists for CUDA only; a rocm Versioned lane must stay
        // newest-wins regardless of the NVIDIA driver ceiling.
        let r = rel(
            "b11011",
            &[
                "llama-b11011-bin-ubuntu-rocm-10.0-x64.tar.gz",
                "llama-b11011-bin-ubuntu-x64.tar.gz",
            ],
        );
        let p = resolve_asset(
            &r,
            "linux",
            "x86_64",
            Some(Vendor::Amd),
            Some((12, 0)),
            false,
        )
        .unwrap();
        assert_eq!(p.label, "ubuntu-rocm-10.0-x64");
    }

    #[test]
    fn unit__iso_epoch__github_formats() {
        // Pinned to the live b10833 publish time observed via the API.
        assert_eq!(iso_to_epoch("2026-09-07T06:49:18Z"), Some(1_788_763_758));
        assert_eq!(
            iso_to_epoch("2026-09-07T06:49:18.123Z"),
            Some(1_788_763_758)
        );
        assert_eq!(iso_to_epoch("bogus"), None);
    }

    #[test]
    fn unit__published_epoch__field_routing() {
        let mut r = rel("b1", &[]);
        assert_eq!(r.published_epoch(), None);
        r.published_at = Some("2026-09-07T06:49:18Z".into());
        assert_eq!(r.published_epoch(), Some(1_788_763_758));
    }

    #[test]
    fn unit__resolve_cuda_asset__ceiling_and_highest() {
        let r = rel(
            "b10896-cuda",
            &[
                "llama-b10896-bin-ubuntu-cuda-13.0-x64.tar.gz",
                "llama-b10896-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b10896-bin-ubuntu-vulkan-x64.tar.gz",
                "llama-b10896-bin-ubuntu-cuda-11.8-x64.tar.gz",
            ],
        );
        // Driver 13.0: highest runnable is 13.0 itself.
        let p = resolve_cuda_asset(&r, (13, 0), Some(89), "x64").unwrap();
        assert_eq!(p.name, "llama-b10896-bin-ubuntu-cuda-13.0-x64.tar.gz");
        assert_eq!(p.label, "ubuntu-cuda-13.0-x64");
        assert!(!p.cpu_fallback);
        // Driver 12.x: 13.0 filtered out, 12.8 wins.
        let p = resolve_cuda_asset(&r, (12, 9), Some(89), "x64").unwrap();
        assert_eq!(p.name, "llama-b10896-bin-ubuntu-cuda-12.8-x64.tar.gz");
        // Old 12.0-only driver still has a runnable asset (11.8).
        let p = resolve_cuda_asset(&r, (12, 0), Some(89), "x64").unwrap();
        assert_eq!(p.label, "ubuntu-cuda-11.8-x64");
    }

    #[test]
    fn unit__newest_asset_cuda__ignores_driver_ceiling() {
        let r = rel(
            "b10896-cuda",
            &[
                "llama-b10896-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b10896-bin-ubuntu-vulkan-x64.tar.gz",
                "llama-b10896-bin-ubuntu-cuda-13.0-x64.tar.gz",
            ],
        );
        // Names the newest toolkit regardless of any driver.
        assert_eq!(newest_asset_cuda(&r), Some((13, 0)));
        // Non-CUDA-only release: nothing to name.
        let r = rel(
            "b10896-cuda",
            &["llama-b10896-bin-ubuntu-vulkan-x64.tar.gz"],
        );
        assert_eq!(newest_asset_cuda(&r), None);
    }

    #[test]
    fn unit__resolve_cuda_asset__per_arch_ranking() {
        let r = rel(
            "b200-cuda",
            &[
                "llama-b200-bin-ubuntu-cuda-12.8-sm89-x64.tar.gz",
                "llama-b200-bin-ubuntu-cuda-13.0-sm120-x64.tar.gz",
                "llama-b200-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b200-bin-ubuntu-cuda-12.8-sm61-x64.tar.gz",
            ],
        );
        // Exact-arch slim beats the fat build even at lower toolkit.
        let p = resolve_cuda_asset(&r, (13, 0), Some(89), "x64").unwrap();
        assert_eq!(p.name, "llama-b200-bin-ubuntu-cuda-12.8-sm89-x64.tar.gz");
        // GPU newer than every SASS arch: the legacy fat build still
        // serves via its embedded sm120 PTX (forward JIT).
        let q = resolve_cuda_asset(&r, (13, 0), Some(121), "x64").unwrap();
        assert_eq!(q.name, "llama-b200-bin-ubuntu-cuda-12.8-x64.tar.gz");
        // Other-arch slim only: not runnable (PTX never JITs backward).
        let only61 = rel(
            "b201-cuda",
            &["llama-b201-bin-ubuntu-cuda-12.8-sm61-x64.tar.gz"],
        );
        assert!(resolve_cuda_asset(&only61, (13, 0), Some(89), "x64").is_none());
        // sm120-only release: serves newer GPUs, never older ones.
        let only120 = rel(
            "b202-cuda",
            &["llama-b202-bin-ubuntu-cuda-13.0-sm120-x64.tar.gz"],
        );
        let j = resolve_cuda_asset(&only120, (13, 0), Some(121), "x64").unwrap();
        assert_eq!(j.name, "llama-b202-bin-ubuntu-cuda-13.0-sm120-x64.tar.gz");
        assert!(resolve_cuda_asset(&only120, (13, 0), Some(89), "x64").is_none());
    }

    #[test]
    fn unit__newest_runnable_overlay__lag_target_skips_newer_and_unrunnable() {
        // Fixture builder: release with one cuda asset (12.8 = runnable
        // by a 12.8 driver; 13.0-only = unrunnable by it).
        fn rel_cuda(tag: &str, ver: &str) -> GhRelease {
            rel(
                tag,
                &[&format!(
                    "llama-{}-bin-ubuntu-cuda-{ver}-x64.tar.gz",
                    tag.strip_suffix("-cuda").unwrap_or(tag)
                )],
            )
        }
        let releases = vec![
            rel_cuda("b100-cuda", "12.8"),
            rel_cuda("b101-cuda", "13.0"), // newest <= target, unrunnable
            rel_cuda("b102-cuda", "12.8"), // newer than target - excluded
            rel_cuda("b99-cuda", "13.0"),  // unrunnable AND older
            rel("b103", &[]),              // not an overlay tag
        ];
        let got = newest_runnable_overlay(&releases, (12, 8), Some(89), 101, "x64").unwrap();
        assert_eq!(got.tag_name, "b100-cuda");
        // Target itself runnable wins when present.
        let got = newest_runnable_overlay(&releases, (13, 0), Some(89), 101, "x64").unwrap();
        assert_eq!(got.tag_name, "b101-cuda");
        // Nothing runnable at all: driver ceiling filters everything.
        assert!(newest_runnable_overlay(&releases, (12, 0), Some(89), 101, "x64").is_none());
    }

    #[test]
    fn unit__resolve_cuda_asset__no_runnable_asset_is_none() {
        let r = rel(
            "b10896-cuda",
            &[
                "llama-b10896-bin-ubuntu-cuda-13.0-x64.tar.gz",
                "llama-b10896-bin-ubuntu-cuda-12.8-x64.tar.gz",
            ],
        );
        assert_eq!(resolve_cuda_asset(&r, (11, 8), Some(89), "x64"), None);
        // Vulkan-only release: nothing CUDA-shaped to pick.
        let v = rel(
            "b10896-cuda",
            &["llama-b10896-bin-ubuntu-vulkan-x64.tar.gz"],
        );
        assert_eq!(resolve_cuda_asset(&v, (13, 0), Some(89), "x64"), None);
        // Wrong shapes never match (prefix/suffix discipline).
        let w = rel(
            "b10896-cuda",
            &[
                "llama-b10896-bin-win-cuda-12.8-x64.zip",
                "llama-b10896-bin-ubuntu-cuda-12.8-arm64.tar.gz",
                "llama-b10896-bin-ubuntu-cuda-x64.tar.gz",
            ],
        );
        assert_eq!(resolve_cuda_asset(&w, (13, 0), Some(89), "x64"), None);
    }

    #[test]
    fn unit__resolve_cuda_asset__upstream_menu_and_arch_lanes() {
        // Shape mirrors real upstream releases since b10969: multiple
        // toolkit majors + an arm64 build for Grace-class boxes.
        let r = rel(
            "b11011",
            &[
                "llama-b11011-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b11011-bin-ubuntu-cuda-13.3-x64.tar.gz",
                "llama-b11011-bin-ubuntu-cuda-13.3-arm64.tar.gz",
                "llama-b11011-bin-ubuntu-vulkan-x64.tar.gz",
            ],
        );
        // Driver 13.0 ceiling: 13.3 excluded, 12.8-x64 wins.
        let p = resolve_cuda_asset(&r, (13, 0), Some(89), "x64").unwrap();
        assert_eq!(p.name, "llama-b11011-bin-ubuntu-cuda-12.8-x64.tar.gz");
        assert_eq!(p.label, "ubuntu-cuda-12.8-x64");
        // Driver above every toolkit: newest (13.3) x64.
        let p = resolve_cuda_asset(&r, (13, 5), Some(89), "x64").unwrap();
        assert_eq!(p.label, "ubuntu-cuda-13.3-x64");
        // arm64 box gets the arm64 asset, never an x64 one.
        let p = resolve_cuda_asset(&r, (13, 5), Some(95), "arm64").unwrap();
        assert_eq!(p.name, "llama-b11011-bin-ubuntu-cuda-13.3-arm64.tar.gz");
        assert!(
            resolve_cuda_asset(&r, (13, 5), Some(89), "x64")
                .is_none_or(|p| !p.name.ends_with("arm64.tar.gz"))
        );
        // Driver too old for every toolkit: lane declines.
        assert!(resolve_cuda_asset(&r, (12, 4), Some(89), "x64").is_none());
    }

    #[test]
    fn unit__resolve_cudart_companion__name_shapes() {
        let linux = rel(
            "b11011",
            &[
                "llama-b11011-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "cudart-llama-b11011-bin-ubuntu-cuda-12.8-x64.tar.gz",
            ],
        );
        let pick = resolve_cuda_asset(&linux, (13, 0), Some(89), "x64").unwrap();
        let c = resolve_cudart_companion(&linux, &pick).unwrap();
        assert_eq!(
            c.name,
            "cudart-llama-b11011-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        // Windows companion drops the tag: llama-bN-bin-win-cuda-X.zip
        // -> cudart-llama-bin-win-cuda-X.zip (verified against b11011).
        let win = rel(
            "b11011",
            &[
                "llama-b11011-bin-win-cuda-12.4-x64.zip",
                "cudart-llama-bin-win-cuda-12.4-x64.zip",
            ],
        );
        let pick = AssetPick {
            name: "llama-b11011-bin-win-cuda-12.4-x64.zip".into(),
            label: "win-cuda-12.4-x64".into(),
            cpu_fallback: false,
        };
        let c = resolve_cudart_companion(&win, &pick).unwrap();
        assert_eq!(c.name, "cudart-llama-bin-win-cuda-12.4-x64.zip");
        // Release without a companion (overlay ships its runtime
        // inside the main tarball): None, never a guess.
        let bare = rel(
            "b11011-cuda",
            &["llama-b11011-bin-ubuntu-cuda-12.8-x64.tar.gz"],
        );
        let pick = resolve_cuda_asset(&bare, (13, 0), Some(89), "x64").unwrap();
        assert!(resolve_cudart_companion(&bare, &pick).is_none());
    }

    #[test]
    fn unit__engine_overlay_repo__env_override_and_default() {
        // Env-dependent: assert both states without assuming the ambient
        // value by pinning it explicitly. No default home exists - the
        // channel is upstream-direct, so unset/empty env disables the
        // overlay lanes rather than pointing them at a project repo.
        let saved = std::env::var(ENGINE_OVERLAY_REPO_ENV).ok();
        crate::test_env::remove_env(ENGINE_OVERLAY_REPO_ENV);
        assert_eq!(engine_overlay_repo(), None);
        crate::test_env::set_env(ENGINE_OVERLAY_REPO_ENV, "");
        assert_eq!(
            engine_overlay_repo(),
            None,
            "empty env means no overlay lane"
        );
        crate::test_env::set_env(ENGINE_OVERLAY_REPO_ENV, "  acme/blazar  ");
        assert_eq!(engine_overlay_repo(), Some("acme/blazar".to_string()));
        match saved {
            Some(v) => crate::test_env::set_env(ENGINE_OVERLAY_REPO_ENV, v),
            None => crate::test_env::remove_env(ENGINE_OVERLAY_REPO_ENV),
        }
    }

    // Minimal one-shot HTTP/1.1 server on a loopback listener; serves
    // `body` in two flushes so the client's chunk loop iterates more
    // than once (progress bar increments ride the same path).
    fn serve_once(body: &'static [u8]) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 1024];
            let mut seen = 0;
            while seen < buf.len() {
                let n = sock.read(&mut buf).expect("read request");
                if n == 0 {
                    break;
                }
                seen += n;
                if buf[..seen].windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            sock.write_all(head.as_bytes()).expect("write head");
            let (a, b) = body.split_at(body.len() / 2);
            sock.write_all(a).expect("write body a");
            sock.flush().expect("flush a");
            sock.write_all(b).expect("write body b");
        });
        url
    }

    fn asset(url: &str, digest: Option<&str>) -> GhAsset {
        GhAsset {
            name: "asset.bin".to_string(),
            digest: digest.map(str::to_string),
            size: None,
            browser_download_url: url.to_string(),
        }
    }

    #[test]
    fn unit__asset_cache_key__stable_sanitized_and_capped() {
        let tmp = tempfile::tempdir().expect("tmp");
        let _ = tmp; // key tests are pure: no client, no cache dir needed
        let a = GhAsset {
            name: "blazar-cuda-b11981-x64.zip".into(),
            digest: None,
            size: None,
            browser_download_url: "https://example.com/rel/b11981/blazar-cuda.zip".into(),
        };
        let k1 = GhClient::asset_cache_key(&a);
        let k2 = GhClient::asset_cache_key(&a);
        assert_eq!(k1, k2, "same asset -> same key");
        assert_eq!(
            k1.split('-').next().map(str::len),
            Some(16),
            "16-hex url-hash prefix: {k1}"
        );
        assert!(
            k1.ends_with("blazar-cuda-b11981-x64.zip"),
            "legible name: {k1}"
        );
        // Hostile name: unsafe chars sanitized, absurd length capped.
        let b = GhAsset {
            name: "we!!ird/na..me  \u{2603}".into(),
            ..a.clone()
        };
        let kb = GhClient::asset_cache_key(&b);
        assert!(
            kb.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')),
            "sanitized: {kb}"
        );
        assert!(kb.len() <= 16 + 1 + 64, "capped: {kb}");
        // Different URL -> different hash prefix (immutability keying).
        let key_a = GhClient::asset_cache_key(&a);
        let c = GhAsset {
            browser_download_url: "https://example.com/rel/b11982/x.zip".into(),
            ..a
        };
        assert_ne!(key_a, GhClient::asset_cache_key(&c));
    }

    #[test]
    fn unit__cache_hit__size_match_evicts_mismatch_and_trusts_verified() {
        let tmp = tempfile::tempdir().expect("tmp");
        let blob = tmp.path().join("deadbeefdeadbeef-asset.bin");
        std::fs::write(&blob, vec![1u8; 1024]).expect("blob");
        // Declared size matches -> hit.
        let a = GhAsset {
            name: "asset.bin".into(),
            digest: None,
            size: Some(1024),
            browser_download_url: "https://example.com/a.bin".into(),
        };
        assert_eq!(cache_hit(&a, &blob), Some(1024));
        // Mismatch -> None, and the blob plus any in-flight part state
        // is evicted so the redownload starts clean.
        let stale = GhAsset {
            size: Some(4096),
            ..a.clone()
        };
        assert_eq!(cache_hit(&stale, &blob), None);
        assert!(!blob.exists(), "mismatched blob evicted");
        // Undeclared size: trust the digest-verified original write.
        std::fs::write(&blob, vec![1u8; 512]).expect("blob again");
        let undeclared = GhAsset { size: None, ..a };
        assert_eq!(cache_hit(&undeclared, &blob), Some(512));
        // Eviction also clears .part sidecars when present.
        std::fs::write(tmp.path().join("deadbeefdeadbeef-asset.bin.part"), b"x").expect("part");
        std::fs::write(
            tmp.path().join("deadbeefdeadbeef-asset.bin.part.progress"),
            b"{}",
        )
        .expect("progress");
        std::fs::write(&blob, vec![1u8; 999]).expect("blob third");
        let stale2 = GhAsset {
            size: Some(1),
            ..undeclared.clone()
        };
        assert_eq!(cache_hit(&stale2, &blob), None);
        assert!(
            !tmp.path().join("deadbeefdeadbeef-asset.bin.part").exists()
                && !tmp
                    .path()
                    .join("deadbeefdeadbeef-asset.bin.part.progress")
                    .exists(),
            "part state evicted with the blob"
        );
    }

    #[tokio::test]
    async fn unit__download_asset_file__second_download_hits_cache_not_network() {
        // serve_once drops its listener after one request: if the
        // second download goes to the network it errors - only a cache
        // hit can satisfy it.
        let body: &'static [u8] = Box::leak(vec![7u8; 300_000].into_boxed_slice());
        let url = serve_once(body);
        let cache = tempfile::tempdir().expect("cache dir");
        let client = GhClient::with_base("http://127.0.0.1", None)
            .expect("client")
            .with_downloads_cache(cache.path().to_path_buf());
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let a = asset(&url, Some(&digest));
        let first = cache.path().join("install-one").join("asset.bin");
        let wrote = client
            .download_asset_file(&a, &first)
            .await
            .expect("first download");
        assert_eq!(wrote, body.len() as u64);
        assert!(
            std::fs::read(&first)
                .expect("first")
                .iter()
                .all(|&b| b == 7)
        );
        // Blob landed in the cache dir under the hashed key.
        let blobs = std::fs::read_dir(cache.path())
            .expect("cache dir")
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .collect::<Vec<_>>();
        assert_eq!(blobs.len(), 1, "exactly one cache blob");
        // Second install to a different dest: zero network.
        let second = cache.path().join("install-two").join("asset.bin");
        let wrote2 = client
            .download_asset_file(&a, &second)
            .await
            .expect("cache hit");
        assert_eq!(wrote2, body.len() as u64);
        let back = std::fs::read(&second).expect("second");
        assert_eq!(back.len(), body.len(), "same length via cache");
        assert!(back.iter().all(|&b| b == 7), "same content via cache");
    }

    #[tokio::test]
    async fn unit__ensure_asset_cached__a_cache_miss_downloads_once_and_answers_from_then_on() {
        let body: &'static [u8] = Box::leak(vec![9u8; 200_000].into_boxed_slice());
        let url = serve_once(body);
        let cache = tempfile::tempdir().expect("cache dir");
        let client = GhClient::with_base("http://127.0.0.1", None)
            .expect("client")
            .with_downloads_cache(cache.path().to_path_buf());
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let a = asset(&url, Some(&digest));
        assert_eq!(client.cached_asset(&a), None, "nothing is cached yet");
        let (blob, len) = client
            .ensure_asset_cached(&a)
            .await
            .expect("fetch the asset")
            .expect("a download cache is configured");
        assert_eq!(len, body.len() as u64);
        assert_eq!(std::fs::read(&blob).expect("blob"), body);
        assert_eq!(client.cached_asset(&a), Some(body.len() as u64));
        // serve_once dropped its listener: only a cache hit can answer now.
        let again = client
            .ensure_asset_cached(&a)
            .await
            .expect("second call")
            .expect("still cached");
        assert_eq!(again, (blob, len));
        // Without a download cache there is nothing to ensure.
        let bare = GhClient::with_base("http://127.0.0.1", None).expect("client");
        assert!(
            bare.ensure_asset_cached(&a)
                .await
                .expect("no cache")
                .is_none()
        );
    }

    #[tokio::test]
    async fn unit__cache_lock__second_acquire_blocks_until_release() {
        // Primitive behind same-tag install serialization: while one
        // holder lives, a second acquire on the same name must still
        // be pending after several poll cycles, then succeed promptly
        // after release.
        let tmp = tempfile::tempdir().expect("tmp");
        let held = BlobLock::acquire(tmp.path(), std::path::Path::new("install-x"))
            .await
            .expect("first acquire");
        let raced = tokio::time::timeout(
            std::time::Duration::from_millis(1_200),
            BlobLock::acquire(tmp.path(), std::path::Path::new("install-x")),
        )
        .await;
        assert!(raced.is_err(), "second acquire must block while held");
        drop(held);
        let next = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            BlobLock::acquire(tmp.path(), std::path::Path::new("install-x")),
        )
        .await
        .expect("acquire after release")
        .expect("lock dir");
        drop(next);
        let leftovers: Vec<_> = std::fs::read_dir(tmp.path())
            .expect("cache root readable")
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(leftovers.is_empty(), "locks clean up: {leftovers:?}");
    }

    #[tokio::test]
    async fn unit__download_asset_file__concurrent_calls_serialize_on_blob_lock() {
        // Two installers racing the same asset must not both hit the
        // network: serve_once allows exactly ONE request - the loser
        // either waits for the blob lock and takes the cache hit, or
        // this test fails outright.
        let body: &'static [u8] = Box::leak(vec![9u8; 300_000].into_boxed_slice());
        let url = serve_once(body);
        let cache = tempfile::tempdir().expect("cache dir");
        let client = GhClient::with_base("http://127.0.0.1", None)
            .expect("client")
            .with_downloads_cache(cache.path().to_path_buf());
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let a = asset(&url, Some(&digest));
        let d1 = cache.path().join("a").join("asset.bin");
        let d2 = cache.path().join("b").join("asset.bin");
        let (r1, r2) = tokio::join!(
            client.download_asset_file(&a, &d1),
            client.download_asset_file(&a, &d2)
        );
        let (l1, l2) = (r1.expect("first"), r2.expect("second via cache"));
        assert_eq!(l1, body.len() as u64);
        assert_eq!(l2, body.len() as u64);
        assert_eq!(std::fs::read(&d1).expect("d1").len(), body.len());
        assert!(std::fs::read(&d2).expect("d2").iter().all(|&b| b == 9));
        // The lock dir must not outlive its holders (the a/ b/ dirs are
        // this test's own install destinations, not locks).
        let leftovers = std::fs::read_dir(cache.path())
            .expect("cache dir")
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_type().is_ok_and(|t| t.is_dir())
                    && e.file_name().to_string_lossy().ends_with(".lock")
            })
            .count();
        assert_eq!(leftovers, 0, "blob lock dir released after download");
    }

    #[tokio::test]
    async fn unit__download_asset_file__streams_verifies_and_counts() {
        let body: &'static [u8] = Box::leak(vec![7u8; 300_000].into_boxed_slice());
        let url = serve_once(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin.bin");
        let wrote = client
            .download_asset_file(&asset(&url, Some(&digest)), &dest)
            .await
            .expect("download");
        assert_eq!(wrote, body.len() as u64, "byte count");
        let on_disk = std::fs::read(&dest).expect("read back");
        assert_eq!(on_disk.len(), body.len(), "file length");
        assert!(on_disk.iter().all(|&b| b == 7), "file content");
    }

    #[tokio::test]
    async fn unit__download_asset_file__digest_mismatch_is_an_error() {
        let body: &'static [u8] = b"tiny-but-hashed-wrong";
        let url = serve_once(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-mismatch.bin");
        let err = client
            .download_asset_file(&asset(&url, Some("sha256:deadbeef")), &dest)
            .await
            .expect_err("mismatch must fail");
        assert!(
            err.to_string().contains("sha256 mismatch"),
            "error names the mismatch: {err}"
        );
        assert!(
            !dest.exists(),
            "partial file removed on digest mismatch - a retry starts clean"
        );
    }

    /// One-shot server that ADVERTISES a Content-Length larger than the
    /// body it sends, then closes - the truncated-download failure shape
    /// (live case: 14 MiB of a 1+ GiB mistral.rs tarball accepted).
    fn serve_truncated(advertised_len: usize, send_len: usize) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 1024];
            let mut seen = 0;
            while seen < buf.len() {
                let n = sock.read(&mut buf).expect("read request");
                if n == 0 {
                    break;
                }
                seen += n;
                if buf[..seen].windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {advertised_len}\r\nConnection: close\r\n\r\n"
            );
            sock.write_all(head.as_bytes()).expect("write head");
            sock.write_all(&vec![7u8; send_len])
                .expect("write short body");
        });
        url
    }

    #[tokio::test]
    async fn unit__download_asset_file__truncated_stream_is_an_error_and_partial_removed() {
        // Digest-less asset (GH releases without digests). hyper itself
        // rejects most header/body mismatches as a decode error; when the
        // transport instead ends cleanly short (HTTP/2 END_STREAM, some
        // proxies) the Content-Length guard fires. Either way the CONTRACT
        // is: the download fails and no partial file survives. A
        // millisecond-scale retry envelope keeps the pin fast even though
        // the truncated-stream failure class is now (correctly) retried.
        let url = serve_truncated(1_000_000, 140_000);
        let client =
            GhClient::with_base_and_policy("http://127.0.0.1", None, test_policy(2_000, 3))
                .expect("client");
        let mut a = asset(&url, None);
        a.size = None; // no API size either - header/stream guard is the only net
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-trunc.bin");
        let err = client
            .download_asset_file(&a, &dest)
            .await
            .expect_err("truncation must fail");
        assert!(
            err.to_string().contains("read stream") || err.to_string().contains("truncated"),
            "error names the failure: {err}"
        );
        assert!(!dest.exists(), "partial file removed");
    }

    #[tokio::test]
    async fn unit__download_asset_file__api_size_mismatch_is_an_error() {
        // Honest Content-Length but a LYING release-API size: the
        // metadata cross-check catches it even when the header matches.
        let body: &'static [u8] = b"complete-body-but-wrong-metadata-size";
        let url = serve_once(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let mut a = asset(&url, None);
        a.size = Some((body.len() as u64) + 999);
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-size.bin");
        let err = client
            .download_asset_file(&a, &dest)
            .await
            .expect_err("size mismatch must fail");
        assert!(
            err.to_string().contains("release metadata"),
            "error names the metadata source: {err}"
        );
        assert!(!dest.exists(), "partial file removed");
    }

    #[tokio::test]
    async fn unit__download_asset_bytes__api_size_mismatch_is_an_error() {
        let body: &'static [u8] = b"buffered-asset-wrong-size";
        let url = serve_once(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let mut a = asset(&url, None);
        a.size = Some((body.len() as u64) + 5);
        let err = client
            .download_asset_bytes(&a)
            .await
            .expect_err("size mismatch must fail");
        assert!(
            err.to_string().contains("truncated"),
            "error names truncation: {err}"
        );
    }

    // Deterministic pseudo-random body (LCG): every 8 MiB chunk differs,
    // so a chunk written to the wrong offset cannot pass the final sha.
    fn patterned(len: usize) -> &'static [u8] {
        let mut v = Vec::with_capacity(len);
        let mut x: u64 = 0x243F_6A88_85A3_08D3;
        for _ in 0..len {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            v.push(u8::try_from(x >> 56).expect("top byte always fits"));
        }
        Box::leak(v.into_boxed_slice())
    }

    const PARALLEL_BODY_BYTES: usize = 32 * 1024 * 1024;

    /// Loopback HTTP/1.1 server that honors `Range` requests with strict
    /// 206 + `Content-Range` semantics (keep-alive, multiple connections)
    /// and records every served range so a test can pin the wire shape:
    /// one `bytes=0-0` probe, then the exact chunk set. Range-less GETs
    /// get the full 200 body.
    fn serve_ranges(body: &'static [u8]) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::{Read, Write};
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        let logger = Arc::clone(&log);
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                let logger = Arc::clone(&logger);
                std::thread::spawn(move || {
                    loop {
                        let mut buf = Vec::with_capacity(2048);
                        loop {
                            let mut byte = [0u8; 1024];
                            let n = match sock.read(&mut byte) {
                                Ok(0) | Err(_) => return,
                                Ok(n) => n,
                            };
                            buf.extend_from_slice(&byte[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        let head = String::from_utf8_lossy(&buf).to_ascii_lowercase();
                        let range = head
                            .lines()
                            .find_map(|l| l.strip_prefix("range:"))
                            .map(str::trim)
                            .map(str::to_string);
                        let resp = match range.as_deref() {
                            Some(spec) => {
                                let spec = spec
                                    .strip_prefix("bytes=")
                                    .expect("probe/chunks send byte ranges");
                                let (a, b) = spec.split_once('-').expect("A-B form");
                                let a: usize = a.parse().expect("range start");
                                let b: usize = b.parse().expect("range end");
                                logger
                                    .lock()
                                    .expect("log lock")
                                    .push(format!("bytes={spec}"));
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\n\r\n",
                                    a,
                                    b,
                                    body.len(),
                                    b - a + 1
                                )
                            }
                            None => {
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len())
                            }
                        };
                        if sock.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        let slice_start = range.as_deref().and_then(|r| {
                            r.strip_prefix("bytes=")
                                .and_then(|s| s.split_once('-'))
                                .and_then(|(a, _)| a.parse::<usize>().ok())
                        });
                        let payload = match slice_start {
                            Some(start) => {
                                let end = start
                                    + resp
                                        .lines()
                                        .find_map(|l| {
                                            l.strip_prefix("Content-Length: ")
                                                .map(str::trim)
                                                .and_then(|v| v.parse::<usize>().ok())
                                        })
                                        .expect("length known");
                                &body[start..end]
                            }
                            None => body,
                        };
                        if sock.write_all(payload).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (url, log)
    }

    /// Loopback server that ALWAYS answers 200 with the full body, even
    /// to Range requests - the Range-incapable host shape. Serves any
    /// number of requests across connections.
    fn serve_200_loop(body: &'static [u8]) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                std::thread::spawn(move || {
                    loop {
                        let mut buf = Vec::with_capacity(2048);
                        loop {
                            let mut byte = [0u8; 1024];
                            let n = match sock.read(&mut byte) {
                                Ok(0) | Err(_) => return,
                                Ok(n) => n,
                            };
                            buf.extend_from_slice(&byte[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        let head =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                        if sock.write_all(head.as_bytes()).is_err() {
                            return;
                        }
                        if sock.write_all(body).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        url
    }

    #[tokio::test]
    async fn unit__download_asset_file__parallel_ranges_complete_with_probe_shape() {
        // Size-known asset >= MIN_PARALLEL_BYTES from a Range-capable
        // host: the chunk lane engages (probe + 8 MiB chunks on the wire)
        // and the finalized file passes the full sha256.
        let body = patterned(PARALLEL_BODY_BYTES);
        let (url, ranges) = serve_ranges(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let mut a = asset(&url, Some(&digest));
        a.size = Some(body.len() as u64);
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-parallel.bin");
        let wrote = client
            .download_asset_file(&a, &dest)
            .await
            .expect("parallel download");
        assert_eq!(wrote, body.len() as u64, "byte count");
        let on_disk = std::fs::read(&dest).expect("read back");
        assert_eq!(on_disk.len(), body.len(), "file length");
        assert_eq!(
            hex::encode(Sha256::digest(&on_disk)),
            digest.strip_prefix("sha256:").unwrap(),
            "finalized file hashes to the release digest"
        );
        let served = ranges.lock().expect("log lock").clone();
        assert!(
            served.contains(&"bytes=0-0".to_string()),
            "strict-206 probe on the wire: {served:?}"
        );
        for chunk in [
            "bytes=0-8388607",
            "bytes=8388608-16777215",
            "bytes=16777216-25165823",
            "bytes=25165824-33554431",
        ] {
            assert!(
                served.contains(&chunk.to_string()),
                "8 MiB chunk {chunk} on the wire: {served:?}"
            );
        }
    }

    #[tokio::test]
    async fn unit__download_asset_file__rangeless_host_falls_back_to_classic_stream() {
        // The host ignores Range (plain 200 to the probe): the parallel
        // attempt steps aside and the classic single stream completes.
        let body = patterned(PARALLEL_BODY_BYTES);
        let url = serve_200_loop(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let mut a = asset(&url, Some(&digest));
        a.size = Some(body.len() as u64);
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-fallback.bin");
        let wrote = client
            .download_asset_file(&a, &dest)
            .await
            .expect("classic fallback download");
        assert_eq!(wrote, body.len() as u64, "byte count");
        let on_disk = std::fs::read(&dest).expect("read back");
        assert_eq!(on_disk.len(), body.len(), "file length");
    }

    #[tokio::test]
    async fn unit__download_asset_file__parallel_size_mismatch_is_an_error_and_partial_removed() {
        // Range-capable host, honest Content-Range total, but a LYING
        // release-API size: the metadata cross-check fires after the
        // chunk lane finishes and no partial file survives.
        let body = patterned(PARALLEL_BODY_BYTES);
        let (url, _ranges) = serve_ranges(body);
        let client = GhClient::with_base("http://127.0.0.1", None).expect("client");
        let mut a = asset(&url, None);
        a.size = Some((body.len() as u64) + 999);
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-par-size.bin");
        let err = client
            .download_asset_file(&a, &dest)
            .await
            .expect_err("size mismatch must fail");
        assert!(
            err.to_string().contains("release metadata"),
            "error names the metadata source: {err}"
        );
        assert!(!dest.exists(), "partial file removed");
    }

    /// Millisecond-scale failure envelope for the stall pins: a hung
    /// body must fail the test in bounded time, not after the
    /// production 120 s idle-read window.
    fn test_policy(stall_ms: u64, attempts: u32) -> DownloadPolicy {
        DownloadPolicy {
            stall: std::time::Duration::from_millis(stall_ms),
            attempts,
            backoff_base: std::time::Duration::from_millis(5),
            backoff_cap: std::time::Duration::from_millis(10),
        }
    }

    /// Read one HTTP/1.1 request head off `sock`; `None` when the peer
    /// closed. Shared by the stall-server helpers below.
    fn read_request_head(sock: &mut std::net::TcpStream) -> Option<String> {
        use std::io::Read;
        let mut buf = Vec::with_capacity(2048);
        loop {
            let mut byte = [0u8; 1024];
            let n = match sock.read(&mut byte) {
                Ok(0) | Err(_) => return None,
                Ok(n) => n,
            };
            buf.extend_from_slice(&byte[..n]);
            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        Some(String::from_utf8_lossy(&buf).to_ascii_lowercase())
    }

    /// Range line of a request head (`bytes=N-` / `bytes=A-B`), `full`
    /// when the request carries no Range header.
    fn request_range(head: &str) -> String {
        head.lines()
            .find_map(|l| l.strip_prefix("range:"))
            .map_or_else(|| "full".into(), |r| r.trim().to_string())
    }

    /// Hold a connection open with no further bytes: the client's
    /// idle-read deadline must be the only way out.
    fn hold_silent_forever() {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    }

    /// Loopback server for the stall pins: every request gets a 200
    /// head advertising `advertised` bytes, exactly `sent` body bytes,
    /// and then silence - a connection that died mid-body without a
    /// FIN (the observed 10-minute hang shape). Requests are logged by
    /// range line so tests can count attempts and pin resume shapes.
    fn serve_stalling_forever(advertised: usize, sent: usize) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let logger = Arc::clone(&log);
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                let logger = Arc::clone(&logger);
                std::thread::spawn(move || {
                    while let Some(head) = read_request_head(&mut sock) {
                        logger.lock().expect("log lock").push(request_range(&head));
                        let resp =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {advertised}\r\n\r\n");
                        if sock.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        if sock.write_all(&vec![7u8; sent]).is_err() {
                            return;
                        }
                        hold_silent_forever();
                    }
                });
            }
        });
        (url, log)
    }

    /// Stall-once-then-resume server: the FIRST connection serves half
    /// the body then goes silent; later connections answer `bytes=N-`
    /// with a strict 206 + `Content-Range`, and Range-less requests
    /// with a plain 200. Logs every request's range line.
    fn serve_stall_then_resume(body: &'static [u8]) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let logger = Arc::clone(&log);
        let first = Arc::new(AtomicBool::new(true));
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                let logger = Arc::clone(&logger);
                let first = Arc::clone(&first);
                std::thread::spawn(move || {
                    while let Some(head) = read_request_head(&mut sock) {
                        let range = request_range(&head);
                        logger.lock().expect("log lock").push(range.clone());
                        let open_ended = range
                            .strip_prefix("bytes=")
                            .and_then(|spec| spec.strip_suffix('-'))
                            .and_then(|n| n.parse::<usize>().ok());
                        if let (false, Some(start)) = (first.load(Ordering::SeqCst), open_ended) {
                            // Resume ask: strict 206 with the remainder.
                            let end = body.len() - 1;
                            let resp = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes \
                                 {start}-{end}/{}\r\nContent-Length: {}\r\n\r\n",
                                body.len(),
                                body.len() - start
                            );
                            if sock.write_all(resp.as_bytes()).is_err() {
                                return;
                            }
                            if sock.write_all(&body[start..]).is_err() {
                                return;
                            }
                            continue;
                        }
                        let fresh = first.swap(false, Ordering::SeqCst);
                        let resp =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                        if sock.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        if fresh {
                            // First request: half the body, then dead air.
                            if sock.write_all(&body[..body.len() / 2]).is_err() {
                                return;
                            }
                            hold_silent_forever();
                        } else if sock.write_all(body).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (url, log)
    }

    /// 200 + full body for every request; counts requests so a pin can
    /// prove a failure class was NOT retried.
    fn serve_counted_200(body: &'static [u8]) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        let count = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&count);
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                let counter = Arc::clone(&counter);
                std::thread::spawn(move || {
                    while read_request_head(&mut sock).is_some() {
                        counter.fetch_add(1, Ordering::SeqCst);
                        let resp =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                        if sock.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        if sock.write_all(body).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (url, count)
    }

    /// `serve_ranges` with one scripted stall: the FIRST request for
    /// `stall_range` gets a correct 206 head plus a partial slice and
    /// then silence; every later ask (and every other range) serves in
    /// full. The probe and Range-less GETs behave like `serve_ranges`.
    fn serve_ranges_with_one_stall(
        body: &'static [u8],
        stall_range: &str,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/asset.bin");
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let logger = Arc::clone(&log);
        let stalled = Arc::new(AtomicBool::new(false));
        let stall_range = stall_range.to_string();
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                let logger = Arc::clone(&logger);
                let stalled = Arc::clone(&stalled);
                let stall_range = stall_range.clone();
                std::thread::spawn(move || {
                    while let Some(head) = read_request_head(&mut sock) {
                        let range = request_range(&head);
                        let parsed = range
                            .strip_prefix("bytes=")
                            .and_then(|spec| spec.split_once('-'));
                        let resp = if let Some((a, b)) = parsed {
                            let a: usize = a.parse().expect("range start");
                            let b: usize = b.parse().expect("range end");
                            logger
                                .lock()
                                .expect("log lock")
                                .push(format!("bytes={a}-{b}"));
                            format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes \
                                 {a}-{b}/{}\r\nContent-Length: {}\r\n\r\n",
                                body.len(),
                                b - a + 1
                            )
                        } else {
                            logger.lock().expect("log lock").push("full".to_string());
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len())
                        };
                        if sock.write_all(resp.as_bytes()).is_err() {
                            return;
                        }
                        let slice = match range
                            .strip_prefix("bytes=")
                            .and_then(|spec| spec.split_once('-'))
                            .and_then(|(a, _)| a.parse::<usize>().ok())
                        {
                            Some(start) => {
                                let end = start
                                    + resp
                                        .lines()
                                        .find_map(|l| {
                                            l.strip_prefix("Content-Length: ")
                                                .map(str::trim)
                                                .and_then(|v| v.parse::<usize>().ok())
                                        })
                                        .expect("length known");
                                &body[start..end]
                            }
                            None => body,
                        };
                        if range == stall_range && !stalled.swap(true, Ordering::SeqCst) {
                            // Scripted stall: a 206 head that promises
                            // the whole chunk, one slice delivered, then
                            // dead air.
                            if sock.write_all(&slice[..slice.len() / 2]).is_err() {
                                return;
                            }
                            hold_silent_forever();
                        } else if sock.write_all(slice).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (url, log)
    }

    #[tokio::test]
    async fn unit__download_asset_file__stalled_body_fails_after_bounded_retries_not_a_hang() {
        // A connection that dies mid-body WITHOUT a FIN is the observed
        // hang (live case: 423 MiB cudart companion, 10+ min at 0.0%
        // CPU): the idle-read deadline must turn it into an error, the
        // attempt budget must bound the retries, and exhaustion must
        // fail loud with the URL and attempt count in the message.
        let (url, log) = serve_stalling_forever(300_000, 100_000);
        let client = GhClient::with_base_and_policy("http://127.0.0.1", None, test_policy(200, 3))
            .expect("client");
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-stall.bin");
        let started = std::time::Instant::now();
        let err = client
            .download_asset_file(&asset(&url, None), &dest)
            .await
            .expect_err("a stalled body must fail, not hang");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "bounded failure window, took {:?}",
            started.elapsed()
        );
        assert!(
            err.to_string().contains("failed after 3 attempts"),
            "error names the attempt budget: {err}"
        );
        assert_eq!(
            log.lock().expect("log").len(),
            3,
            "exactly one request per bounded attempt"
        );
        assert!(!dest.exists(), "no partial file at the final path");
        assert_eq!(
            std::fs::metadata(crate::hf::sibling_part_path(&dest))
                .ok()
                .map(|m| m.len()),
            Some(100_000),
            "stalled partial kept in .part for the resume of a retry"
        );
    }

    #[tokio::test]
    async fn unit__download_asset_file__retry_after_stall_resumes_from_the_part_offset() {
        // First connection stalls mid-body; the retry must resume with
        // `Range: bytes=<offset>-` and finish from the .part instead of
        // restarting from zero - the self-healing the user previously
        // had to supply by killing and relaunching the CLI.
        let body: &'static [u8] = Box::leak(vec![5u8; 300_000].into_boxed_slice());
        let (url, log) = serve_stall_then_resume(body);
        let client = GhClient::with_base_and_policy("http://127.0.0.1", None, test_policy(200, 3))
            .expect("client");
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-resume.bin");
        let wrote = client
            .download_asset_file(&asset(&url, Some(&digest)), &dest)
            .await
            .expect("download self-heals after the stall");
        assert_eq!(wrote, body.len() as u64, "byte count");
        assert_eq!(std::fs::read(&dest).expect("read back"), body);
        let served = log.lock().expect("log").clone();
        assert_eq!(
            served.len(),
            2,
            "one stalled attempt plus one resume: {served:?}"
        );
        assert!(
            served[1].contains("bytes=150000-"),
            "retry resumes from the .part offset: {served:?}"
        );
        assert!(
            !crate::hf::sibling_part_path(&dest).exists(),
            "part finalized away on success"
        );
    }

    #[tokio::test]
    async fn unit__download_asset_file__verification_failure_is_not_retried() {
        // A digest mismatch is deterministic: the same URL can only
        // reproduce it, so the retry budget must not re-pay the
        // download - one request, then the loud failure.
        let body: &'static [u8] = b"body-hashed-wrong";
        let (url, served) = serve_counted_200(body);
        let client = GhClient::with_base_and_policy("http://127.0.0.1", None, test_policy(200, 3))
            .expect("client");
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-verify.bin");
        let err = client
            .download_asset_file(&asset(&url, Some("sha256:deadbeef")), &dest)
            .await
            .expect_err("mismatch must fail");
        assert!(
            err.to_string().contains("sha256 mismatch"),
            "error names the mismatch: {err}"
        );
        assert_eq!(
            served.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "verification failures fail fast, no re-download"
        );
        assert!(!dest.exists(), "no partial file at the final path");
        assert!(
            !crate::hf::sibling_part_path(&dest).exists(),
            "corrupt partial deleted"
        );
    }

    #[tokio::test]
    async fn unit__download_asset_file__parallel_chunk_stall_is_bounded_and_refetches() {
        // The 423 MiB companion shape: a sized asset takes the parallel
        // chunk lane; a chunk body that goes silent mid-flight must hit
        // the idle-read deadline, and the chunk lane's re-request
        // (positional writes make it overwrite-safe) must complete the
        // download under the same bounded envelope.
        let body = patterned(PARALLEL_BODY_BYTES);
        let (url, ranges) = serve_ranges_with_one_stall(body, "bytes=8388608-16777215");
        let client = GhClient::with_base_and_policy("http://127.0.0.1", None, test_policy(300, 3))
            .expect("client");
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(body)));
        let mut a = asset(&url, Some(&digest));
        a.size = Some(body.len() as u64);
        let dest = std::env::temp_dir().join("blazar-gh-dl-pin-par-stall.bin");
        let wrote = client
            .download_asset_file(&a, &dest)
            .await
            .expect("parallel download self-heals past the stalled chunk");
        assert_eq!(wrote, body.len() as u64, "byte count");
        let on_disk = std::fs::read(&dest).expect("read back");
        assert_eq!(on_disk.len(), body.len(), "file length");
        assert_eq!(
            hex::encode(Sha256::digest(&on_disk)),
            digest.strip_prefix("sha256:").unwrap(),
            "finalized file hashes to the release digest"
        );
        let served = ranges.lock().expect("log").clone();
        let stalled = served
            .iter()
            .filter(|r| r.as_str() == "bytes=8388608-16777215")
            .count();
        assert_eq!(
            stalled, 2,
            "stalled chunk re-requested exactly once: {served:?}"
        );
    }

    #[test]
    fn unit__percent_decode__passthrough_and_escapes() {
        assert_eq!(
            percent_decode("llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            "llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(percent_decode("my%20asset.zip"), "my asset.zip");
        assert_eq!(percent_decode("plus%2Bslash%2F.bin"), "plus+slash/.bin");
        // Truncated escapes and stray % pass through untouched.
        assert_eq!(percent_decode("a%2"), "a%2");
        assert_eq!(percent_decode("100%"), "100%");
    }

    #[test]
    fn unit__parse_atom_tags__extracts_tags_newest_first() {
        // Shape captured live from ggml-org/llama.cpp releases.atom
        // (2026-10-12, while api.github.com 403'd the same IP).
        let feed = concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
            "<feed xmlns=\"http://www.w3.org/2005/Atom\">",
            "<entry><id>tag:github.com,2008:Repository/612354784/b11574</id>",
            "<updated>2026-10-12T15:16:58Z</updated></entry>",
            "<entry><id>tag:github.com,2008:Repository/612354784/b11571</id>",
            "<updated>2026-10-11T18:02:11Z</updated></entry>",
            "<entry><id>tag:github.com,2008:Repository/612354784/v0.6.0</id>",
            "<updated>2026-10-01T09:00:00Z</updated></entry>",
            "</feed>"
        );
        let tags = parse_atom_tags(feed);
        assert_eq!(tags.len(), 3);
        assert_eq!(
            tags[0],
            ("b11574".into(), Some("2026-10-12T15:16:58Z".into()))
        );
        assert_eq!(tags[1].0, "b11571");
        assert_eq!(tags[2].0, "v0.6.0");
        assert_eq!(parse_atom_tags("<feed></feed>").len(), 0);
    }

    #[test]
    fn unit__parse_asset_hrefs__names_urls_and_filtering() {
        // Shape captured live from releases/expanded_assets/b11574
        // (2026-10-12): hrefs are root-relative download links inside
        // markup; only this tag's rows count.
        let html = concat!(
            "<div class=\"Box\">",
            "<a href=\"/ggml-org/llama.cpp/releases/download/b11574/llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz\">x</a>",
            "<a href=\"/ggml-org/llama.cpp/releases/download/b11574/my%20companion.zip\">y</a>",
            "<a href=\"/ggml-org/llama.cpp/releases/download/b11573/other-tag.tar.gz\">z</a>",
            "<a href=\"/ggml-org/llama.cpp/blob/master/README.md\">w</a>",
            "</div>"
        );
        let assets = parse_asset_hrefs(html, "b11574", "https://github.com");
        assert_eq!(assets.len(), 2, "other-tag and blob rows excluded");
        assert_eq!(
            assets[0].name,
            "llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(
            assets[0].browser_download_url,
            "https://github.com/ggml-org/llama.cpp/releases/download/b11574/llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(assets[1].name, "my companion.zip", "percent-decoded");
        assert!(
            assets
                .iter()
                .all(|a| a.digest.is_none() && a.size.is_none())
        );
    }

    #[tokio::test]
    async fn integration__list_releases_repo__api_rate_limit_falls_back_to_atom() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let api = MockServer::start().await;
        let web = MockServer::start().await;
        // The API is hard-rate-limited for this IP.
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&api)
            .await;
        // The anonymous web surface serves the feed and two asset
        // tables (b-tag present, v-tag table missing -> empty assets).
        Mock::given(method("GET"))
            .and(path("/test/repo/releases.atom"))
            .respond_with(ResponseTemplate::new(200).set_body_string(concat!(
                "<feed><entry><id>tag:github.com,2008:Repository/1/b11574</id>",
                "<updated>2026-10-12T15:16:58Z</updated></entry>",
                "<entry><id>tag:github.com,2008:Repository/1/v0.6.0</id>",
                "<updated>2026-10-01T09:00:00Z</updated></entry></feed>",
            )))
            .mount(&web)
            .await;
        Mock::given(method("GET")).and(path("/test/repo/releases/expanded_assets/b11574"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "<a href=\"/test/repo/releases/download/b11574/llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz\">x</a>",
            ))
            .mount(&web)
            .await;
        Mock::given(method("GET"))
            .and(path("/test/repo/releases/expanded_assets/v0.6.0"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&web)
            .await;

        let saved = std::env::var("BLAZAR_ATOM_BASE").ok();
        crate::test_env::set_env("BLAZAR_ATOM_BASE", web.uri());
        let gh = GhClient::with_base(&api.uri(), None).unwrap();
        let releases = gh
            .list_releases_repo("test/repo")
            .await
            .expect("web fallback");
        crate::test_env::remove_env("BLAZAR_ATOM_BASE");
        if let Some(v) = saved {
            crate::test_env::set_env("BLAZAR_ATOM_BASE", v);
        }

        assert_eq!(releases.len(), 2);
        assert_eq!(releases[0].tag_name, "b11574");
        assert!(releases[0].prerelease, "b-tags are the prerelease firehose");
        assert_eq!(releases[0].assets.len(), 1);
        assert_eq!(
            releases[0].assets[0].name,
            "llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(releases[1].tag_name, "v0.6.0");
        assert!(!releases[1].prerelease);
        assert!(releases[1].assets.is_empty(), "404 table = no assets");
    }

    #[tokio::test]
    async fn integration__release_by__rate_limit_resolves_latest_and_pins_via_web() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let api = MockServer::start().await;
        let web = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&api)
            .await;
        let feed = concat!(
            "<feed><entry><id>tag:github.com,2008:Repository/1/b11574</id>",
            "<updated>2026-10-12T15:16:58Z</updated></entry>",
            "<entry><id>tag:github.com,2008:Repository/1/v0.6.0</id>",
            "<updated>2026-10-01T09:00:00Z</updated></entry></feed>",
        );
        Mock::given(method("GET"))
            .and(path("/test/repo/releases.atom"))
            .respond_with(ResponseTemplate::new(200).set_body_string(feed))
            .mount(&web)
            .await;
        Mock::given(method("GET")).and(path("/test/repo/releases/expanded_assets/b11574"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "<a href=\"/test/repo/releases/download/b11574/llama-b11574-bin-ubuntu-cuda-12.8-x64.tar.gz\">x</a>",
            ))
            .mount(&web)
            .await;
        Mock::given(method("GET"))
            .and(path("/test/repo/releases/expanded_assets/v0.6.0"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "<a href=\"/test/repo/releases/download/v0.6.0/nightly-tag.txt\">n</a>",
            ))
            .mount(&web)
            .await;

        let saved = std::env::var("BLAZAR_ATOM_BASE").ok();
        crate::test_env::set_env("BLAZAR_ATOM_BASE", web.uri());
        let gh = GhClient::with_base(&api.uri(), None).unwrap();
        // Latest: the feed's newest NON-prerelease wins (v0.6.0).
        let latest = gh
            .release_by("test/repo", None)
            .await
            .expect("latest via web");
        assert_eq!(latest.tag_name, "v0.6.0");
        assert_eq!(latest.assets[0].name, "nightly-tag.txt");
        // Pin: bare semver normalizes to the v-tag's asset table.
        let pinned = gh
            .release_by("test/repo", Some("0.6.0"))
            .await
            .expect("pin via web");
        assert_eq!(pinned.tag_name, "v0.6.0");
        crate::test_env::remove_env("BLAZAR_ATOM_BASE");
        if let Some(v) = saved {
            crate::test_env::set_env("BLAZAR_ATOM_BASE", v);
        }
    }
}
