//! Hugging Face model registry client + pull orchestration.
//!
//! Security invariants (ollama complaint #7 / CVE-2025-51471 class):
//! - outbound HTTPS only to HF hosts via a redirect-host allowlist
//! - the HF token is attached ONLY to first-party `huggingface.co` requests
//!   and is never logged, stored, or forwarded to CDN hosts
//! - LFS sha256 (when the API provides it) is verified; mismatch deletes
//!   the partial file and fails the pull
//!
//! Store layout stays plain files (`models/*.gguf`) so any tool can use
//! them directly - no blob storage, ever (complaint #4).

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use blazar_core::BlazarDirs;
use blazar_core::engine_kind::EngineKind;
use blazar_core::gguf;
use blazar_core::store::{EngineRow, ModelRow, Store};

use crate::events::BlazarEvent;

use crate::events::EventBus;

pub const HF_API_BASE: &str = "https://huggingface.co";
pub const DEFAULT_QUANT: &str = "Q4_K_M";

/// Redirect-host allowlist. Anything else is refused mid-redirect.
const EXTRA_DOWNLOAD_HOSTS: &[&str] = &["cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co"];

#[must_use]
pub fn is_allowed_download_host(host: &str) -> bool {
    host == "huggingface.co"
        || host.ends_with(".huggingface.co")
        || host == "hf.co"
        || host.ends_with(".hf.co")
        || EXTRA_DOWNLOAD_HOSTS.contains(&host)
}

/// Extra-host match with wildcard support: an exact pattern matches only
/// itself; a `*.suffix` pattern admits any subdomain of `suffix` (the
/// apex itself is NOT matched - presigned-CDN families live on
/// subdomains, e.g. `*.r2.cloudflarestorage.com`).
#[must_use]
pub(crate) fn extra_host_matches(host: &str, pattern: &str) -> bool {
    if pattern == host {
        return true;
    }
    pattern.strip_prefix("*.").is_some_and(|suffix| {
        host.strip_suffix(suffix)
            .is_some_and(|prefix| prefix.ends_with('.'))
    })
}

// ---------------------------------------------------------------------------
// Naming (complaint #6: registry name = actual repo name, never an alias)
// ---------------------------------------------------------------------------

/// `Qwen/Qwen2.5-0.5B-Instruct-GGUF` -> `qwen2.5-0.5b-instruct`.
#[must_use]
pub fn registry_name(repo: &str) -> String {
    let tail = repo.rsplit('/').next().unwrap_or(repo);
    let lowered = tail.to_lowercase();
    lowered
        .strip_suffix("-gguf")
        .unwrap_or(&lowered)
        .to_string()
}

/// Row name for a pull: the repo tail, or - when the quant slot carries
/// an exact `.gguf` filename (drafter-in-same-repo pulls) - that file's
/// stem, so `dflash-Qwen3-8B-Q8_0.gguf` and `Qwen3-8B-Q8_0.gguf` from
/// one repo land as distinct rows (`dflash-qwen3-8b-q8_0` vs
/// `qwen3-8b-q8_0`).
#[must_use]
#[allow(clippy::case_sensitive_file_extension_comparisons)] // operand pre-lowercased
pub fn draft_aware_name(repo: &str, quant_slot: Option<&str>) -> String {
    let Some(slot) = quant_slot else {
        return registry_name(repo);
    };
    let lowered = slot.to_lowercase();
    if lowered.ends_with(".gguf") {
        return lowered.trim_end_matches(".gguf").to_string();
    }
    // Same exact-file rule for `.litertlm` bundles (openaihost lane):
    // the stem becomes BOTH the row name and the vendor registry alias,
    // so a repo hosting several bundles disambiguates via the slot.
    if lowered.ends_with(".litertlm") {
        return lowered.trim_end_matches(".litertlm").to_string();
    }
    registry_name(repo)
}

#[derive(Debug, Clone, PartialEq)]
pub struct PullTarget {
    pub repo: String,
    /// The quant tag the user typed, uppercased. `None` when the target
    /// carried no `:TAG`: the parse never fabricates a default here - the
    /// GGUF lane applies its default where a slot is actually needed, and
    /// the safetensors admission gate can tell an explicit `:Q4_K_M` ask
    /// on a repo with no such artifact apart from a plain pull.
    pub quant: Option<String>,
}

/// Accepts `owner/repo:QUANT`, `owner/repo` (no quant slot), or a catalog
/// short name (resolved via the embedded catalog).
pub fn parse_pull_target(input: &str) -> Result<PullTarget> {
    let input = input.trim();
    if input.contains('/') {
        let (repo, quant) = match input.split_once(':') {
            Some((r, q)) => (r, Some(q.to_uppercase())),
            None => (input, None),
        };
        if repo.is_empty() || quant.as_deref().is_some_and(str::is_empty) {
            return Err(anyhow!(
                "invalid pull target {input:?}: empty repo or quant"
            ));
        }
        return Ok(PullTarget {
            repo: repo.to_string(),
            quant,
        });
    }
    let entry = blazar_core::resolve(input).map_err(|e| anyhow!("{e}"))?;
    Ok(PullTarget {
        repo: entry.repo.clone(),
        quant: None,
    })
}

// ---------------------------------------------------------------------------
// HF API shapes (verified against a live `?blobs=true` response; fixture:
// crates/blazar-runtime/tests/fixtures/qwen2.5-0.5b-blobs.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct HfLfs {
    pub sha256: String,
    #[serde(default)]
    pub size: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HfSibling {
    pub rfilename: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub lfs: Option<HfLfs>,
}

/// One entry of the Hub tree API (`api/models/{repo}/tree/main/...`):
/// files carry `size`; directories do not. Unlike the siblings
/// expansion - which the Hub truncates on big repos (live:
/// `rhasspy/piper-voices` returned 3301 of thousands of files) - the
/// tree endpoint lists everything through cursor pagination.
#[derive(Debug, Clone, Deserialize)]
pub struct HfTreeEntry {
    #[serde(default)]
    pub path: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub size: Option<u64>,
    /// LFS detail, present on tree listings requested with
    /// `expand=true`. The tree API names the content hash `oid` where
    /// the siblings API calls it `sha256`.
    #[serde(default)]
    pub lfs: Option<HfTreeLfs>,
}

/// LFS block on tree entries (see [`HfTreeEntry::lfs`]).
#[derive(Debug, Clone, Deserialize)]
pub struct HfTreeLfs {
    pub oid: String,
    #[serde(default)]
    pub size: Option<u64>,
}

impl HfTreeEntry {
    #[must_use]
    pub fn is_file(&self) -> bool {
        self.kind == "file"
    }

    #[must_use]
    pub fn is_dir(&self) -> bool {
        self.kind == "directory"
    }

    /// View this entry as a siblings-list row so the file planners
    /// (`select_files`, `select_safetensors_files`) work identically on
    /// tree listings. LFS files carry their real size and sha256; plain
    /// git files keep the tree size and verify nothing.
    #[must_use]
    pub fn as_sibling(&self) -> Option<HfSibling> {
        self.is_file().then(|| HfSibling {
            rfilename: self.path.clone(),
            size: self.lfs.as_ref().and_then(|l| l.size).or(self.size),
            lfs: self.lfs.as_ref().map(|l| HfLfs {
                sha256: l.oid.clone(),
                size: l.size,
            }),
        })
    }
}

/// `expand[]=gguf` aggregate over a repo's GGUF files. `total` is the
/// PARAMETER COUNT (not bytes - never render it as a size); the actual
/// on-disk bytes live in `totalFileSize` (sum over every `.gguf`, all
/// quants). `architecture`/`context_length` are read from the first
/// GGUF's header metadata and may be absent when the Hub could not
/// parse a file (live: leejet/* image GGUFs carry no architecture).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfGgufInfo {
    #[serde(default)]
    pub total: Option<u64>,
    #[serde(default, rename = "totalFileSize")]
    pub total_file_size: Option<u64>,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub context_length: Option<u64>,
}

/// `expand[]=safetensors` summary - the Hub's per-repo parameter
/// histogram. `parameters` maps safetensors dtype keys to tensor-element
/// counts (MLX/GPTQ quants pack 8 weights per U32/I32, so counts are
/// ELEMENTS, not on-disk cells); `total` is the element sum.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfSafetensorsInfo {
    #[serde(default)]
    pub parameters: Option<std::collections::BTreeMap<String, u64>>,
    #[serde(default)]
    pub total: Option<u64>,
}

impl HfSafetensorsInfo {
    /// On-disk byte estimate = Σ dtype-width x element count - exactly
    /// what `pull` downloads (a U32-packed MLX 4-bit cell is still 4
    /// bytes on disk). `None` when the histogram is empty or carries an
    /// unknown dtype (never guess a size).
    #[must_use]
    pub fn byte_estimate(&self) -> Option<u64> {
        let params = self.parameters.as_ref()?;
        if params.is_empty() {
            return None;
        }
        let mut total = 0u64;
        for (dtype, count) in params {
            total = total.checked_add(count.checked_mul(dtype_width_bytes(dtype)?)?)?;
        }
        Some(total)
    }
}

/// On-disk bytes per safetensors element for the Hub's dtype keys.
#[must_use]
fn dtype_width_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

/// `expand[]=config` summary - enough to label ARCH without pulling
/// `config.json` per repo (`max_position_embeddings` is NOT part of the
/// search expansion, so context stays a GGUF-only column). Diffusers
/// repos have no root `config.json`; their pipeline class arrives under
/// `diffusers._class_name` (live: `QwenImage21Pipeline`) and is the only
/// arch signal the search response carries for them.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfConfigSummary {
    #[serde(default)]
    pub architectures: Option<Vec<String>>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub diffusers: Option<HfDiffusersSummary>,
}

/// The `config.diffusers` sub-object of the search expansion.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfDiffusersSummary {
    #[serde(default, rename = "_class_name")]
    pub class_name: Option<String>,
}

impl HfConfigSummary {
    /// ARCH ladder for one repo: `model_type` > first `architectures`
    /// entry (lowercased) > diffusers pipeline class as a snake-case
    /// token (`QwenImage21Pipeline` -> `qwen_image21`, `FluxPipeline`
    /// -> `flux`). `None` when the Hub carried none of the three.
    #[must_use]
    pub fn arch_hint(&self) -> Option<String> {
        if let Some(mt) = self.model_type.as_ref().filter(|m| !m.is_empty()) {
            return Some(mt.clone());
        }
        if let Some(first) = self.architectures.as_ref().and_then(|a| a.first()) {
            return Some(first.to_ascii_lowercase());
        }
        self.diffusers
            .as_ref()
            .and_then(|d| d.class_name.as_deref())
            .and_then(pipeline_class_to_arch)
    }
}

/// `QwenImage21Pipeline` -> `qwen_image21`: strip the trailing
/// `Pipeline`, split camel-case words, lowercase, join with `_`.
/// Digits stay glued to the preceding word (`Image21` -> `image21`).
fn pipeline_class_to_arch(class: &str) -> Option<String> {
    let stem = class.strip_suffix("Pipeline").unwrap_or(class);
    if stem.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(stem.len() + 4);
    for (i, ch) in stem.chars().enumerate() {
        if i > 0 && ch.is_uppercase() {
            out.push('_');
        }
        out.push(ch.to_ascii_lowercase());
    }
    Some(out)
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfModelInfo {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub siblings: Vec<HfSibling>,
    #[serde(default)]
    pub gguf: Option<HfGgufInfo>,
    /// Model-card front matter from the Hub models API; carries the
    /// upstream licence when the card declares one.
    #[serde(default, rename = "cardData")]
    pub card_data: Option<HfCardData>,
    // Everything below feeds the `search --repo` detail card. All are
    // additive with `#[serde(default)]`: the single-repo endpoint
    // already returns these keys (live-verified on
    // unsloth/Inkling-2-Mini-GGUF, 2026-11-28) and older cached
    // response shapes decode with them absent - pulls never read them.
    /// Dtype-derived weight estimate for safetensors repos.
    #[serde(default)]
    pub safetensors: Option<HfSafetensorsInfo>,
    /// Config summary (arch hint) - empty object on GGUF-only repos.
    #[serde(default)]
    pub config: Option<HfConfigSummary>,
    #[serde(default)]
    pub downloads: Option<u64>,
    #[serde(default)]
    pub likes: Option<u64>,
    #[serde(default)]
    pub tags: Vec<String>,
    /// ISO timestamp of the last file push.
    #[serde(default, rename = "lastModified")]
    pub last_modified: Option<String>,
    /// Total bytes the repo stores on the Hub, all revisions included.
    #[serde(default, rename = "usedStorage")]
    pub used_storage: Option<u64>,
}

/// `cardData` block of the Hub models API response. Unknown keys are
/// ignored so new Hub card fields never break a pull.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfCardData {
    #[serde(default)]
    pub license: Option<String>,
}

/// Best-effort licence text from the model card; `None` when the card
/// declares none (imported and adopted models legitimately have none).
#[must_use]
fn license_from_info(info: &HfModelInfo) -> Option<String> {
    info.card_data
        .as_ref()
        .and_then(|card| card.license.clone())
}

/// One file to download (a model shard or an mmproj).
#[derive(Debug, Clone)]
pub struct FilePlan {
    pub filename: String,
    pub bytes: u64,
    pub sha256: Option<String>,
}

/// Result of file selection for a pull.
#[derive(Debug, Clone)]
pub struct SelectedFiles {
    /// Shards in order; single-element vec for unsplit models.
    pub shards: Vec<FilePlan>,
    /// Parsed quant actually chosen (may differ from requested on fallback).
    pub quant: String,
    pub quant_fallback: bool,
    pub mmproj: Option<FilePlan>,
}

/// Pick model files from repo siblings: quant match (case-insensitive),
/// shard sets (`-00001-of-0000N`), and an optional mmproj projector.
/// Falls back to the smallest single GGUF (flagged) when the requested
/// quant is absent - never silently: the fallback is recorded in the row.
#[allow(clippy::case_sensitive_file_extension_comparisons)] // operand pre-lowercased
pub fn select_files(siblings: &[HfSibling], wanted_quant: &str) -> Result<SelectedFiles> {
    let wanted = wanted_quant.to_lowercase();
    let ggufs: Vec<&HfSibling> = siblings
        .iter()
        .filter(|s| s.rfilename.to_lowercase().ends_with(".gguf")) // pre-lowercased above
        .filter(|s| !is_sidecar_gguf(&s.rfilename))
        .collect();
    if ggufs.is_empty() {
        return Err(anyhow!("repo has no .gguf files"));
    }

    // Group: unsplit vs sharded, keyed by quant-bearing base name.
    // Shard marker: `-00001-of-00002.gguf` (gguf-split convention).
    let mut sharded: std::collections::BTreeMap<(String, u32), Vec<(u32, &HfSibling)>> =
        std::collections::BTreeMap::new();
    let mut singles: Vec<&HfSibling> = Vec::new();
    for s in &ggufs {
        match parse_shard_marker(&s.rfilename) {
            Some((idx, count, base)) => {
                sharded.entry((base, count)).or_default().push((idx, s));
            }
            None => singles.push(s),
        }
    }

    // Same grammar as the search table (`quant_token_of`): shard bases
    // and full filenames both parse, lowercase to match `wanted`.
    let quant_of = |fname: &str| -> Option<String> { quant_token_of(fname) };

    // Exact-filename request (the quant slot carries a `.gguf` leaf,
    // e.g. `owner/repo:dflash-Model-Q8_0.gguf`): unambiguous single-file
    // selection - how drafter artifacts that share a quant token with
    // their target get pulled.
    if wanted.ends_with(".gguf") {
        return exact_filename_selection(siblings, &wanted);
    }

    // Try requested quant among singles first, then shard sets. When
    // several singles share the quant token (a repo hosting both a model
    // and its drafter, or mmproj-F16 beside model-F16), the LARGEST file
    // is the model - deterministic, no filename-prefix heuristics - and
    // the skipped same-quant siblings are named in a warning.
    let mut quant_hits: Vec<&HfSibling> = singles
        .iter()
        .copied()
        .filter(|s| quant_of(&s.rfilename).as_deref() == Some(wanted.as_str()))
        .collect();
    if quant_hits.len() > 1 {
        quant_hits.sort_by_key(|s| std::cmp::Reverse(plan(s).bytes));
        let skipped: Vec<&str> = quant_hits[1..]
            .iter()
            .map(|s| s.rfilename.as_str())
            .collect();
        tracing::warn!(
            "quant {wanted:?} matches {} files; taking {} (largest), skipping {}",
            quant_hits.len(),
            quant_hits[0].rfilename,
            skipped.join(", ")
        );
    }
    if let Some(chosen) = quant_hits.first() {
        return Ok(finish(
            vec![plan(chosen)],
            wanted_quant.to_string(),
            false,
            siblings,
        ));
    }
    for ((base, _count), group) in &sharded {
        if quant_of(base).as_deref() == Some(wanted.as_str()) {
            let mut ordered: Vec<&HfSibling> = group.iter().map(|(_, s)| *s).collect();
            ordered.sort_by_key(|s| parse_shard_marker(&s.rfilename).map_or(0, |m| m.0));
            let plans: Vec<FilePlan> = ordered.iter().map(|s| plan(s)).collect();
            return Ok(finish(plans, wanted_quant.to_string(), false, siblings));
        }
    }

    // Fallback: smallest single GGUF (deterministic, most likely to run).
    if let Some(smallest) = singles.iter().min_by_key(|s| plan(s).bytes) {
        let q = quant_of(&smallest.rfilename).unwrap_or_else(|| "unknown".into());
        return Ok(finish(
            vec![plan(smallest)],
            q.to_uppercase(),
            true,
            siblings,
        ));
    }
    // No singles at all: pick the smallest shard set by total size.
    let (_, group) = sharded
        .iter()
        .min_by_key(|(_, g)| g.iter().map(|(_, s)| plan(s).bytes).sum::<u64>())
        .ok_or_else(|| anyhow!("repo has GGUFs but no complete file set"))?;
    let mut ordered: Vec<&HfSibling> = group.iter().map(|(_, s)| *s).collect();
    ordered.sort_by_key(|s| parse_shard_marker(&s.rfilename).map_or(0, |m| m.0));
    let plans: Vec<FilePlan> = ordered.iter().map(|s| plan(s)).collect();
    let q = quant_of(&ordered[0].rfilename).unwrap_or_else(|| "unknown".into());
    Ok(finish(plans, q.to_uppercase(), true, siblings))
}

/// Exact-`.gguf`-filename selection for the quant slot. A filename-shaped
/// slot NEVER falls back to a quant guess: no match is a named error.
fn exact_filename_selection(siblings: &[HfSibling], wanted: &str) -> Result<SelectedFiles> {
    let hit = siblings.iter().find(|s| {
        let lower = s.rfilename.to_lowercase();
        lower.ends_with(&format!("/{wanted}")) || lower == wanted
    });
    let Some(hit) = hit else {
        return Err(anyhow!("repo has no file matching {wanted:?}"));
    };
    // The slot is a selector, not a display quant: the row shows the
    // trailing quant-looking token of the actual filename ("...-Q8_0.gguf"
    // -> "Q8_0") so `blazar list` and est_params see a real quant
    // instead of the whole uppercased filename.
    let stem = wanted.trim_end_matches(".gguf").to_lowercase();
    let display_quant = stem.rsplit('-').next().unwrap_or(&stem).to_uppercase();
    Ok(finish(vec![plan(hit)], display_quant, false, siblings))
}

/// `base-q4_k_m-00001-of-00002.gguf` -> `(1, 2, "base-q4_k_m")`.
/// Accepts only the gguf-split 5-digit `-of-` tail with idx in 1..=count.
fn parse_shard_marker(fname: &str) -> Option<(u32, u32, String)> {
    parse_shard_marker_pub(fname)
}

/// Drafter/projector sidecar, not a runnable main model: eagle3 speculator
/// heads (`eagle3-gpt-oss-120b-BF16.gguf`), dflash/dspark draft artifacts
/// (the exact spellings spec-pair pulls reference), and multimodal
/// projector files. These share quant tokens with the main model, so
/// quant matching and size fallbacks must skip them - only an explicit
/// exact-filename request (`owner/repo:dflash-Model-Q8_0.gguf`) may pull
/// one. Basename is matched so sharded subdirs (`BF16/...`) stay main.
#[must_use]
pub fn is_sidecar_gguf(rfilename: &str) -> bool {
    let base = rfilename
        .rsplit('/')
        .next()
        .unwrap_or(rfilename)
        .to_lowercase();
    base.starts_with("mmproj")
        || base.starts_with("dflash-")
        || base.starts_with("dspark-")
        || base.contains("eagle3")
}

/// Public wrapper (shard-set file enumeration is shared with model removal).
#[must_use]
pub fn parse_shard_marker_pub(fname: &str) -> Option<(u32, u32, String)> {
    let lower = fname.to_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let of_pos = stem.rfind("-of-")?;
    let count: u32 = stem[of_pos + 4..].parse().ok()?;
    let before = &stem[..of_pos];
    let idx_start = before.rfind('-')? + 1;
    let idx: u32 = before[idx_start..].parse().ok()?;
    if idx < 1 || idx > count || count < 2 {
        return None;
    }
    let base = before[..idx_start - 1].to_string();
    Some((idx, count, base))
}

/// Enumerate every leaf of a gguf-split set from one leaf of it.
///
/// `Ok(None)` means the file is not a split leaf (an ordinary single-file
/// GGUF). `Err` names the first missing sibling: a partial set must
/// refuse the import instead of recording a model that can never load
/// (ollama issue 5245). Returns `(count, original-case base, leaves in
/// index order)`; sibling names are rebuilt with the source's own digit
/// width and marker spelling so `%05d` and short forms both resolve.
pub fn shard_set_leaves(leaf: &Path) -> Result<Option<(u32, String, Vec<PathBuf>)>> {
    let Some(file_name) = leaf.file_name().and_then(|n| n.to_str()) else {
        return Ok(None); // non-UTF-8 names take the single-file path
    };
    let Some((given_idx, count, _)) = parse_shard_marker_pub(file_name) else {
        return Ok(None);
    };
    // Marker math above ran on a lowercased copy; redo the offsets on the
    // original bytes so case survives. ASCII markers are length-stable -
    // any other spelling falls back to single-file import rather than
    // risk a mis-sliced name.
    let lower = file_name.to_lowercase();
    if lower.len() != file_name.len() {
        return Ok(None);
    }
    let Some(stem_len) = lower.strip_suffix(".gguf").map(str::len) else {
        return Ok(None);
    };
    let stem = &file_name[..stem_len];
    let lower_stem = &lower[..stem_len];
    let Some(of_pos) = lower_stem.rfind("-of-") else {
        return Ok(None);
    };
    let Some(dash) = lower_stem[..of_pos].rfind('-') else {
        return Ok(None);
    };
    let base = stem[..dash].to_string();
    let idx_width = stem[dash + 1..of_pos].len();
    let of_tok = &stem[of_pos..of_pos + 4];
    let count_tok = &stem[of_pos + 4..];
    let ext = &file_name[stem_len..];
    let parent = leaf.parent().unwrap_or_else(|| Path::new("."));
    let mut leaves = Vec::with_capacity(count as usize);
    for i in 1..=count {
        if i == given_idx {
            leaves.push(leaf.to_path_buf());
            continue;
        }
        let sibling = parent.join(format!("{base}-{i:0idx_width$}{of_tok}{count_tok}{ext}"));
        if !sibling.is_file() {
            return Err(anyhow!(
                "shard set is incomplete: {} is missing (found {} of {} \
                 leaves beside {}); split models import only as a full set",
                sibling.display(),
                leaves.len(),
                count,
                leaf.display()
            ));
        }
        leaves.push(sibling);
    }
    Ok(Some((count, base, leaves)))
}

fn plan(s: &HfSibling) -> FilePlan {
    FilePlan {
        filename: s.rfilename.clone(),
        bytes: s.lfs.as_ref().and_then(|l| l.size).or(s.size).unwrap_or(0),
        sha256: s.lfs.as_ref().map(|l| l.sha256.clone()),
    }
}

#[allow(clippy::case_sensitive_file_extension_comparisons)] // operand pre-lowercased
fn finish(
    shards: Vec<FilePlan>,
    quant: String,
    quant_fallback: bool,
    siblings: &[HfSibling],
) -> SelectedFiles {
    let mmproj = siblings
        .iter()
        .filter(|s| {
            let lower = s.rfilename.to_lowercase();
            lower.starts_with("mmproj") && lower.ends_with(".gguf")
        })
        .min_by_key(|s| plan(s).bytes)
        .map(plan);
    SelectedFiles {
        shards,
        quant,
        quant_fallback,
        mmproj,
    }
}

/// Root-level non-weight files of an HF model repo that the
/// safetensors lane downloads alongside the shards.
const HF_AUX_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "vocab.txt",
    "preprocessor_config.json",
    "processor_config.json",
];

/// Selection for the safetensors (sglang) lane.
#[derive(Debug, Clone)]
pub struct SafetensorsSelection {
    /// Aux files (config/tokenizer/index) first, then shards in filename
    /// order - a partial pull keeps the small metadata early.
    pub files: Vec<FilePlan>,
    pub shard_count: usize,
}

/// Pick the safetensors file set from repo siblings: every ROOT-level
/// `*.safetensors` shard plus the loader/config/tokenizer allowlist.
/// Nested trees (`original/`, `onnx/`, `consolidated/`) and foreign
/// formats (`.bin`, `.pth`) are skipped - the sglang lane loads the
/// canonical HF layout only. `config.json` is mandatory (H1: a dir
/// without it is unloadable; fail at pull time with a teaching error).
#[allow(clippy::case_sensitive_file_extension_comparisons)] // operand pre-lowercased
pub fn select_safetensors_files(siblings: &[HfSibling]) -> Result<SafetensorsSelection> {
    let mut aux = Vec::new();
    let mut shards = Vec::new();
    for s in siblings.iter().filter(|s| !s.rfilename.contains('/')) {
        let lower = s.rfilename.to_lowercase();
        if lower.ends_with(".safetensors") {
            shards.push(plan(s));
        } else if lower.ends_with(".jinja") || HF_AUX_FILES.contains(&lower.as_str()) {
            aux.push(plan(s));
        }
    }
    if shards.is_empty() {
        return Err(anyhow!("repo has no root-level .safetensors shards"));
    }
    if !aux
        .iter()
        .any(|a| a.filename.eq_ignore_ascii_case("config.json"))
    {
        return Err(anyhow!(
            "repo has safetensors shards but no config.json - not a loadable HF model repo"
        ));
    }
    aux.sort_by(|a, b| a.filename.cmp(&b.filename));
    shards.sort_by(|a, b| a.filename.cmp(&b.filename));
    let shard_count = shards.len();
    aux.extend(shards);
    Ok(SafetensorsSelection {
        files: aux,
        shard_count,
    })
}

/// Stable identity of a repo revision for dir rows: sha256 over the
/// sorted `filename:bytes:sha` lines of the full selection.
fn revision_digest(files: &[FilePlan]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    let mut lines: Vec<String> = files
        .iter()
        .map(|f| {
            format!(
                "{}:{}:{}",
                f.filename,
                f.bytes,
                f.sha256.as_deref().unwrap_or("-")
            )
        })
        .collect();
    lines.sort();
    for l in lines {
        h.update(l.as_bytes());
        h.update(b"\n");
    }
    hex::encode(h.finalize())
}

/// Is the pulled dir complete? Every planned file present with the
/// exact listed size (cheap metadata check - downloads already
/// sha-verified each file).
fn safetensors_dir_intact(dir: &Path, sel: &SafetensorsSelection) -> bool {
    sel.files.iter().all(|f| {
        std::fs::metadata(dir.join(&f.filename)).is_ok_and(|m| {
            // A missing sibling size (0) can only be confirmed by
            // re-download; treat as not intact.
            f.bytes > 0 && m.len() == f.bytes
        })
    })
}

/// Post-download integrity: every shard named by
/// `model.safetensors.index.json` (the repo's own manifest) must be on
/// disk. Missing = the download is incomplete or the repo layout is
/// non-canonical - refuse now instead of at engine spawn.
fn verify_index_coverage(dir: &Path) -> Result<()> {
    let idx = dir.join("model.safetensors.index.json");
    if !idx.is_file() {
        return Ok(());
    }
    let raw = std::fs::read_to_string(&idx).with_context(|| format!("read {}", idx.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parse {}", idx.display()))?;
    let Some(map) = v.get("weight_map").and_then(serde_json::Value::as_object) else {
        return Ok(());
    };
    for shard in map.values().filter_map(serde_json::Value::as_str) {
        if !dir.join(shard).is_file() {
            return Err(anyhow!(
                "shard {shard} named by model.safetensors.index.json is missing from the download"
            ));
        }
    }
    Ok(())
}

/// Display quant label for an HF model dir: quantization bits when the
/// repo carries a readable `quantization_config`, else the quant method
/// name, else the weight dtype. Uses the HF-side vocabulary
/// (BIT/BF16/FP16/F32/FP8), not llama quant names - labels stay
/// truthful for `est_params`.
pub(crate) fn hf_quant_label(meta: &blazar_core::hfmeta::HfMeta) -> String {
    if let Some(bits) = meta.quant_bits {
        return format!("{bits}BIT");
    }
    // torchao-style configs nest `bits` too deep for `quant_bits` to
    // see, but the method name still identifies the format truthfully;
    // the weight dtype would lie (a packed torchao dir is not BF16).
    if let Some(method) = meta.quant_method.as_deref().filter(|m| !m.is_empty()) {
        return method.to_uppercase();
    }
    let d = meta.dtype.as_deref().map(str::to_lowercase);
    match d.as_deref() {
        Some(x) if x.starts_with("float8") || x.starts_with("fp8") => "FP8".to_string(),
        Some("bfloat16" | "bf16") => "BF16".to_string(),
        Some("float16" | "f16" | "fp16") => "FP16".to_string(),
        Some("float32" | "f32") => "F32".to_string(),
        Some(x) => x.to_uppercase(),
        None => "SAFETENSORS".to_string(),
    }
}

/// Rough bits-per-weight for a quant label; display-only param estimation.
fn quant_bpw(quant: &str) -> f64 {
    let q = quant.to_lowercase();
    match q.as_str() {
        "q2_k" | "q2_k_s" => 3.35,
        "q3_k_s" => 3.5,
        "q3_k_m" => 3.91,
        "q3_k_l" => 4.27,
        "q4_0" | "q4_1" => 4.55,
        "iq4_xs" => 4.25,
        "q4_k_m" => 4.85,
        "q5_0" | "q5_1" => 5.7,
        "q5_k_s" => 5.54,
        "q5_k_m" => 5.69,
        "q6_k" => 6.59,
        "q8_0" | "fp8" | "8bit" => 8.5,
        "fp16" | "f16" | "bf16" => 16.0,
        "f32" => 32.0,
        // HF-side labels from the safetensors lane (hf_quant_label).
        "q4_k_s" | "4bit" => 4.5,
        _ => 5.0,
    }
}

/// Estimated parameter count from file size + quant (labeled estimate,
/// never used for launch decisions).
#[must_use]
#[allow(clippy::cast_precision_loss)] // display-only estimate
pub fn est_params(bytes: u64, quant: &str) -> f64 {
    let bpw = quant_bpw(quant);
    if bpw <= 0.0 {
        return 0.0;
    }
    (bytes as f64 * 8.0 / bpw) / 1e9
}

// ---------------------------------------------------------------------------
// HTTP client
// ---------------------------------------------------------------------------

pub struct HfClient {
    pub(crate) http: reqwest::Client,
    pub(crate) api_base: reqwest::Url,
    dl_base: reqwest::Url,
    token: Option<String>,
    /// Parallel byte-range connections for large downloads (see
    /// `hf_parallel`). 1 = classic single-stream lane.
    pub(crate) download_connections: u32,
    /// Total download speed cap in MB/s shared across every connection
    /// of one file (`0` = unlimited). See `throttle`.
    pub(crate) download_speed_limit_mb: f64,
    /// Test-only extra redirect-allowed hosts (wiremock).
    extra_hosts: Vec<String>,
}

impl HfClient {
    pub fn new(token: Option<String>) -> Result<Self> {
        Self::with_bases(HF_API_BASE, HF_API_BASE, token, Vec::new())
    }

    /// Builder: set parallel download connections.
    #[must_use]
    pub fn with_download_connections(mut self, connections: u32) -> Self {
        self.download_connections = connections;
        self
    }

    /// Builder: total download speed cap in MB/s (0 = unlimited).
    /// Applies to the classic single-stream lane and to every parallel
    /// chunk worker - one shared bucket per file, so the cap holds the
    /// WHOLE download, not each connection.
    #[must_use]
    pub fn with_download_speed_limit(mut self, limit_mb: f64) -> Self {
        self.download_speed_limit_mb = limit_mb;
        self
    }

    /// Progress-bar suffix naming the active cap, empty when uncapped.
    fn cap_suffix(&self) -> String {
        if self.download_speed_limit_mb > 0.0 {
            format!(" (cap {} MB/s)", self.download_speed_limit_mb)
        } else {
            String::new()
        }
    }

    #[allow(clippy::needless_pass_by_value)] // Vec is stored
    pub fn with_bases(
        api_base: &str,
        dl_base: &str,
        token: Option<String>,
        extra_hosts: Vec<String>,
    ) -> Result<Self> {
        // Empty env token degrades to anonymous (an empty Bearer is an
        // invalid credential, not a missing one).
        let token = token.filter(|t| !t.trim().is_empty());
        let extra = extra_hosts.clone();
        let policy = reqwest::redirect::Policy::custom(move |attempt| {
            let host = attempt.url().host_str().unwrap_or_default().to_string();
            if host.is_empty() {
                return attempt.error("redirect target has no host");
            }
            if is_allowed_download_host(&host) || extra.iter().any(|p| extra_host_matches(&host, p))
            {
                attempt.follow()
            } else {
                attempt.error(format!(
                    "blocked redirect to non-allowlisted host {host:?} (HF hosts only)"
                ))
            }
        });
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .redirect(policy)
            // Downloads are multi-hundred-MB: no total cap, bounded stalls.
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_mins(2))
            .build()
            .context("build HF http client")?;
        Ok(Self {
            http,
            api_base: reqwest::Url::parse(api_base)?,
            dl_base: reqwest::Url::parse(dl_base)?,
            token,
            download_connections: 8,
            download_speed_limit_mb: 0.0,
            extra_hosts,
        })
    }

    /// Token rides ONLY on first-party huggingface.co requests (test
    /// stand-ins included); CDN hops never see it. Wildcard extra-host
    /// patterns ("*.suffix") never receive the token by construction -
    /// the equality below can't match them; presigned CDN URLs are
    /// already authorized and forwarding credentials there would be
    /// exfiltration.
    pub(crate) fn token_for(&self, url: &reqwest::Url) -> Option<String> {
        let host = url.host_str()?;
        let first_party = host == "huggingface.co" || host.ends_with(".huggingface.co");
        (first_party || self.extra_hosts.iter().any(|h| h == host))
            .then(|| self.token.clone())
            .flatten()
    }

    /// GET /api/models/{repo}?blobs=true
    pub async fn model_info(&self, repo: &str) -> Result<HfModelInfo> {
        self.model_info_at(repo, "main").await
    }

    /// Revision-scoped model info. NOTE: on non-`main` revisions the
    /// Hub's siblings list silently omits LFS files (live:
    /// `openai/clip-vit-base-patch32@refs/pr/15` drops
    /// `model.safetensors` from siblings while the tree endpoint lists
    /// it) - revision pulls must plan files from [`Self::list_tree_at`],
    /// never from these siblings.
    pub async fn model_info_at(&self, repo: &str, revision: &str) -> Result<HfModelInfo> {
        let url = self
            .api_base
            .join(&format!(
                "api/models/{repo}?blobs=true&revision={}",
                encode_revision(revision)
            ))
            .map_err(|e| anyhow!("bad repo {repo:?}: {e}"))?;
        let mut req = self.http.get(url.clone());
        if let Some(token) = self.token_for(&url) {
            req = req.bearer_auth(token);
        }
        let resp = req.send().await.context("HF models API request failed")?;
        match resp.status() {
            reqwest::StatusCode::OK => {}
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
                return Err(anyhow!(
                    "repo {repo} is gated or private (status {}). Set HF_TOKEN if you have access",
                    resp.status()
                ));
            }
            reqwest::StatusCode::NOT_FOUND => {
                return Err(anyhow!("repo {repo} not found on Hugging Face"));
            }
            reqwest::StatusCode::TOO_MANY_REQUESTS => {
                let retry = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("a while");
                return Err(anyhow!("HF rate limited; retry after {retry}"));
            }
            other => {
                return Err(anyhow!("HF models API {other} for {repo}"));
            }
        }
        let info: HfModelInfo = resp.json().await.context("decode models API JSON")?;
        Ok(info)
    }

    /// Stream one file to `dest` (via `.part` + atomic rename), resuming
    /// from a previous partial when present. Returns final byte count.
    /// `on_progress` is called with (downloaded, total) after each chunk.
    pub async fn download_file(
        &self,
        repo: &str,
        plan: &FilePlan,
        dest: &Path,
        mut on_progress: impl FnMut(u64, u64) + Send,
    ) -> Result<u64> {
        self.download_file_at(repo, plan, dest, &mut on_progress, "main")
            .await
    }

    /// Revision-scoped download (see [`Self::download_file`]).
    pub async fn download_file_at(
        &self,
        repo: &str,
        plan: &FilePlan,
        dest: &Path,
        on_progress: &mut (dyn FnMut(u64, u64) + Send),
        revision: &str,
    ) -> Result<u64> {
        let url = self
            .dl_base
            .join(&format!(
                "{repo}/resolve/{}/{}",
                encode_revision(revision),
                url_encode_path(&plan.filename)
            ))
            .map_err(|e| anyhow!("bad download URL for {}: {e}", plan.filename))?;
        self.download_to(url, plan, dest, on_progress).await
    }

    /// Generic streaming-download core: `.part` resume, Range, sha256
    /// verify, atomic rename. The URL arrives prebuilt by the caller (HF
    /// resolve path, ollama-registry blob path, ...), so this client's
    /// redirect allowlist and token policy apply uniformly.
    #[allow(clippy::too_many_lines)] // one download cycle: resume, range, verify, atomic rename
    pub(crate) async fn download_to(
        &self,
        url: reqwest::Url,
        plan: &FilePlan,
        dest: &Path,
        mut on_progress: impl FnMut(u64, u64),
    ) -> Result<u64> {
        // Parallel byte-range lane first: engages only when the expected
        // size (from pull metadata) can pay for it and the server proves
        // Range support on a probe; every other shape falls through to
        // the classic lane below.
        // One shared bucket per file: the cap holds the WHOLE download
        // (classic lane and every parallel chunk worker draw from it).
        let throttle = crate::throttle::Throttle::shared(self.download_speed_limit_mb * 1e6);
        if throttle.is_some() {
            tracing::info!(
                filename = %plan.filename,
                limit_mb = %self.download_speed_limit_mb,
                "download speed-capped"
            );
        }
        if self.download_connections > 1
            && (plan.bytes == 0 || plan.bytes >= crate::hf_parallel::MIN_PARALLEL_BYTES)
        {
            let token = self.token_for(&url);
            if let Some(bytes) = crate::hf_parallel::try_parallel(
                &self.http,
                token.as_deref(),
                &url,
                plan,
                dest,
                self.download_connections,
                throttle.clone(),
                &mut on_progress,
            )
            .await?
            {
                return Ok(bytes);
            }
        }
        let part = sibling_part_path(dest);
        let (mut have, mut hasher) = seed_partial(&part).await?;

        // A full-length `.part` reaching this lane is a sparse parallel
        // artifact (or a stale upstream size): `bytes=have-` would 416 and
        // appending past the end can only corrupt. Restart from zero -
        // the sha256 gate still owns correctness.
        if have > 0 && plan.bytes > 0 && have >= plan.bytes {
            have = 0;
            hasher = Sha256::new();
            let _ = tokio::fs::remove_file(&part).await;
        }
        let mut req = self.http.get(url.clone());
        if let Some(token) = self.token_for(&url) {
            req = req.bearer_auth(token);
        }
        if have > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let mut resp = req.send().await.context("download request failed")?;
        let status = resp.status();
        if !status.is_success() && status.as_u16() != 206 {
            // 401/403 on the resolve URL is the gated-repo wall (BFL FLUX
            // VAE and friends): name the license step instead of a bare
            // Forbidden, mirroring the model_info mapping above.
            let gated = matches!(
                status,
                reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
            )
            .then(
                || " - the repo is gated or private: accept its license on huggingface.co and set HF_TOKEN if you have access",
            )
            .unwrap_or("");
            return Err(anyhow!(
                "download {} failed: {} {}{}",
                plan.filename,
                status.as_str(),
                status.canonical_reason().unwrap_or(""),
                gated
            ));
        }
        // Server ignored the Range: restart from zero.
        if have > 0 && status.as_u16() != 206 {
            have = 0;
            hasher = Sha256::new();
        }
        let total = if status.as_u16() == 206 {
            have + resp.content_length().unwrap_or(0)
        } else {
            resp.content_length().unwrap_or(plan.bytes)
        };

        let mut file = if status.as_u16() == 206 {
            tokio::fs::OpenOptions::new()
                .append(true)
                .open(&part)
                .await?
        } else {
            tokio::fs::File::create(&part).await?
        };
        let mut downloaded = have;
        on_progress(downloaded, total);
        while let Some(chunk) = resp.chunk().await? {
            file.write_all(&chunk).await?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;
            if let Some(t) = throttle.as_ref() {
                t.acquire(chunk.len() as u64).await;
            }
            on_progress(downloaded, total);
        }
        file.flush().await?;
        drop(file);

        if let Some(expected) = &plan.sha256 {
            let got = hex::encode(hasher.finalize());
            if !got.eq_ignore_ascii_case(expected) {
                let _ = tokio::fs::remove_file(&part).await;
                return Err(anyhow!(
                    "sha256 mismatch for {}: expected {expected}, got {got}; partial deleted",
                    plan.filename
                ));
            }
        }
        tokio::fs::rename(&part, dest)
            .await
            .with_context(|| format!("finalize {}", dest.display()))?;
        Ok(downloaded)
    }
}

fn url_encode_path(path: &str) -> String {
    path.split('/')
        .map(|seg| {
            seg.bytes()
                .map(|b| match b {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                        char::from(b).to_string()
                    }
                    _ => format!("%{b:02X}"),
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Percent-encode a revision for use as a single URL path segment.
/// Ref-style revisions contain `/` (`refs/pr/15`), which the Hub
/// accepts both raw and encoded; encoded is unambiguous.
fn encode_revision(rev: &str) -> String {
    rev.replace('/', "%2F")
}

/// Tail-resume seed for the classic lane: hash the existing `.part` bytes
/// so the final sha256 covers the whole file, and report its length.
/// Shared with the engine-asset classic lane, whose retry ladder resumes
/// the same way.
pub(crate) async fn seed_partial(part: &Path) -> Result<(u64, Sha256)> {
    let mut hasher = Sha256::new();
    if !part.exists() {
        return Ok((0, hasher));
    }
    let len = std::fs::metadata(part)
        .map_err(|e| anyhow!("stat {}: {e}", part.display()))?
        .len();
    let existing = tokio::fs::File::open(part).await?;
    let mut reader = tokio::io::BufReader::new(existing);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok((len, hasher))
}

pub(crate) fn sibling_part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

// ---------------------------------------------------------------------------
// Search + fit (no download)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct SearchEntry {
    pub id: String,
    #[serde(default)]
    pub downloads: Option<u64>,
    #[serde(default)]
    pub likes: Option<u64>,
    #[serde(default)]
    pub siblings: Vec<HfSibling>,
    #[serde(default)]
    pub gguf: Option<HfGgufInfo>,
    #[serde(default)]
    pub safetensors: Option<HfSafetensorsInfo>,
    #[serde(default)]
    pub config: Option<HfConfigSummary>,
    /// Hub format tags (`gguf`, `mlx`, `safetensors`, `awq`, `onnx`, ...).
    /// MLX repos carry BOTH `mlx` and `safetensors` - callers display with
    /// most-specific-first priority, not first-match.
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Extract the quantization token from a filename or shard base, in
/// lowercase. One grammar shared by the search-table listing
/// (`quant_tokens`) and the actual file selection (`select_files`) so
/// the two can never disagree on what counts as a quant:
///
/// - the leaf (path-free) segment, lowercased, `mmproj*` excluded;
/// - `.gguf` suffix optional (shard base names have none);
/// - a trailing `-NNNNN-of-NNNNN` shard marker is stripped first;
/// - the token is the last `.`/`-`-separated segment, matching either
///   the literal `fp16` or an `iq`/`tq`/`bf`/`q`/`f` prefix followed by
///   a required ASCII digit and `[A-Za-z0-9_]*`;
/// - segments are scanned right-to-left, so the trailing segment stays
///   authoritative (`model.q4` is q4) and a double extension
///   (`Q4_K_M.GGUF.gguf`) still finds the quant past the `gguf` noise
///   segment;
/// - when a whole segment carries a leading release token glued with `_`
///   (live: `qwen_image_2.1_Q5_K_M` - the version dot ends the
///   `-`/`.`-segment at `1_Q5_K_M`), the longest `_`-separated suffix
///   tail that matches the grammar is the token;
/// - when the leaf carries no token at all, the parent folder is tried
///   (`Q4_K_M/model.gguf` layouts name the quant in the folder).
///
/// `q4_k_m`, `iq4_xs`, `f16`, `bf16`, `f32` match; model-size tags
/// (`3b`), dates (`2511`) and finetune words (`heretic`) don't - the
/// required digit after the prefix is what separates them.
fn quant_token_of(fname: &str) -> Option<String> {
    let lower = fname.to_ascii_lowercase();
    let mut path = lower.rsplit('/');
    let leaf = path.next().unwrap_or(&lower);
    if leaf.starts_with("mmproj") {
        return None;
    }
    let stem = strip_shard_tail(leaf.strip_suffix(".gguf").unwrap_or(leaf));
    if let Some(token) = quant_token_in_stem(stem) {
        return Some(token);
    }
    let parent = path.next()?;
    if parent.starts_with("mmproj") {
        return None;
    }
    quant_token_in_stem(parent)
}

/// First quant token in one file stem: `.`/`-` segments right-to-left,
/// each tried whole then as `_`-suffix tails. Right-to-left keeps the
/// trailing segment authoritative; earlier segments only fire when the
/// last one carries no token (double-extension `Q4_K_M.GGUF` shapes).
fn quant_token_in_stem(stem: &str) -> Option<String> {
    for seg in stem.rsplit(['.', '-']) {
        if let Some(token) = quant_prefix_match(seg) {
            return Some(token);
        }
        let parts: Vec<&str> = seg.split('_').collect();
        if let Some(token) =
            (1..parts.len()).find_map(|k| quant_prefix_match(&parts[k..].join("_")))
        {
            return Some(token);
        }
    }
    None
}

/// One grammar atom: `fp16` verbatim, or an `iq`/`tq`/`bf`/`q`/`f`
/// prefix followed by a required ASCII digit and `[A-Za-z0-9_]*`.
fn quant_prefix_match(seg: &str) -> Option<String> {
    if seg == "fp16" {
        return Some(seg.to_string());
    }
    // gpt-oss native format: not prefix+digit shaped, but llama.cpp
    // ships and quant-matches it like any other token.
    if seg == "mxfp4" {
        return Some(seg.to_string());
    }
    for prefix in ["iq", "tq", "bf", "q", "f"] {
        if let Some(rest) = seg.strip_prefix(prefix) {
            let mut chars = rest.chars();
            if matches!(chars.next(), Some(d) if d.is_ascii_digit())
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                return Some(seg.to_string());
            }
        }
    }
    None
}

/// Strip a trailing `-00001-of-00005` gguf-split marker, if present.
/// `parse_shard_marker_pub` needs the `.gguf` suffix, so this walks the
/// last 14 bytes by hand instead.
fn strip_shard_tail(stem: &str) -> &str {
    const TAIL: usize = "-00000-of-00000".len();
    if stem.len() < TAIL {
        return stem;
    }
    let (head, tail) = stem.split_at(stem.len() - TAIL);
    let b = tail.as_bytes();
    // `-NNNNN-of-NNNNN` layout: digits at 1..=5 and 10..=14.
    let digits = |from: usize, to: usize| (from..to).all(|i| b[i].is_ascii_digit());
    if b[0] == b'-' && &tail[6..9] == "-of" && digits(1, 6) && digits(10, TAIL) {
        head
    } else {
        stem
    }
}

/// Quant names advertised by a repo's GGUF filenames, canonical uppercase,
/// deduped, alphabetically sorted. Powers the search table's QUANTS column
/// so `blazar pull <REPO>[:quant]` can be chosen from the listing itself.
///
/// A filename segment qualifies only if it parses as `(IQ|TQ|BF|F|Q)` +
/// digit + `[A-Za-z0-9_]*` - model-size tags (`3B`), dates (`2511`) and
/// finetune words (`heretic`, `fable`) don't. Shards (`-00002-of-00005`,
/// digit-only tail) and `mmproj-*` projectors are excluded by the same
/// rules.
pub fn quant_tokens(names: impl IntoIterator<Item = impl AsRef<str>>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in names {
        let Some(quant) = quant_token(name.as_ref()) else {
            continue;
        };
        if !out.contains(&quant) {
            out.push(quant);
        }
    }
    out.sort();
    out
}

/// `.gguf`-gated variant of [`quant_token_of`] for the search table:
/// only real GGUF files contribute tokens, canonical uppercase.
#[must_use]
pub fn quant_token(filename: &str) -> Option<String> {
    if !std::path::Path::new(filename)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return None;
    }
    quant_token_of(filename).map(|t| t.to_ascii_uppercase())
}

/// The quant a search row's SIZE should price: the community default
/// (`Q4_K_M`) when the candidates carry it, else the nearest ladder
/// rung, else the alphabetically-first candidate so exotic repos still
/// resolve deterministically. The candidate set is the caller's
/// business - unfiltered rows pass every advertised token, filtered
/// rows pass only the `--quant`-matched family so the priced quant
/// stays inside what the filter selected.
#[must_use]
pub fn default_quant_token(candidates: &[String]) -> Option<String> {
    // Quality-first around the Q4_K_M default: K-quant siblings, the
    // legacy quants, then coarser/finer grades, full-precision last.
    const LADDER: [&str; 17] = [
        "Q4_K_M", "Q4_K_S", "Q4_K_L", "Q4_0", "IQ4_XS", "Q5_K_M", "Q5_K_S", "Q5_0", "Q3_K_M",
        "Q3_K_L", "Q3_K_XL", "Q3_K_S", "Q6_K", "Q8_0", "Q2_K", "F16", "BF16",
    ];
    for rung in LADDER {
        if let Some(hit) = candidates.iter().find(|c| c.eq_ignore_ascii_case(rung)) {
            return Some(hit.clone());
        }
    }
    candidates.iter().min().cloned()
}

/// True when a bare search token IS a quant name (`q4`, `Q4_K_M`,
/// `iq4_xs`, `f16`) - the CLI lifts such tokens out of the text query
/// into its client-side quant filter. Strict by construction: `qwen`,
/// `gguf`, `awq`, `int4` fail the grammar and stay query text.
#[must_use]
pub fn is_quant_token(token: &str) -> bool {
    quant_prefix_match(&token.to_ascii_lowercase()).is_some()
}

impl HfClient {
    /// List a repo subtree via the Hub tree API, following cursor
    /// pagination (`Link: rel="next"`, 1000 entries/page) to
    /// exhaustion. `recursive` walks the whole subtree in one walk -
    /// the piper voice index hides thousands of files below a single
    /// locale root. `path` is relative to the repo root ("" = root).
    pub async fn list_tree(
        &self,
        repo: &str,
        path: &str,
        recursive: bool,
    ) -> Result<Vec<HfTreeEntry>> {
        self.list_tree_at(repo, path, recursive, "main").await
    }

    /// Revision-scoped tree listing (see [`Self::list_tree`]). Requested
    /// with `expand=true` so LFS entries carry their `oid`/size - the
    /// planner needs real sha256s for revision pulls.
    pub async fn list_tree_at(
        &self,
        repo: &str,
        path: &str,
        recursive: bool,
        revision: &str,
    ) -> Result<Vec<HfTreeEntry>> {
        let recursive_param = if recursive { "&recursive=true" } else { "" };
        // No `limit` here: the HF API rejects expand=true combined with a
        // limit (400 Bad Request), and the default page size already
        // matches the old explicit 1000 - the Link-header loop below
        // paginates the remainder.
        let mut url = self
            .api_base
            .join(&format!(
                "api/models/{repo}/tree/{}/{}?expand=true{recursive_param}",
                encode_revision(revision),
                path
            ))
            .map_err(|e| anyhow!("bad tree URL: {e}"))?;
        let mut out = Vec::new();
        loop {
            let resp = self
                .http
                .get(url.clone())
                .send()
                .await
                .context("HF tree request")?;
            if !resp.status().is_success() {
                return Err(anyhow!("HF tree returned {}", resp.status()));
            }
            // The next page rides the Link header; no rel="next" means
            // the listing is complete. Captured before `json()` - that
            // call consumes the response.
            let next = resp
                .headers()
                .get(reqwest::header::LINK)
                .and_then(|v| v.to_str().ok())
                .and_then(next_link)
                .map(str::to_string);
            let page: Vec<HfTreeEntry> = resp.json().await.context("decode tree entries")?;
            out.extend(page);
            match next {
                Some(target) => {
                    url = reqwest::Url::parse(&target)
                        .map_err(|e| anyhow!("bad tree next page: {e}"))?;
                }
                None => return Ok(out),
            }
        }
    }

    /// Hub model search across every weight format (complaint #15:
    /// discovery beyond a registry; any community quant is findable).
    /// `format` picks the lane - see [`search_path`].
    ///
    /// With a query, the Hub's `sort=downloads` order is re-ranked for
    /// relevance (`relevance_rank`): the 30-day download count is
    /// bot-farmable (live: a derivative finetune sat at the exact same
    /// 1.5M as the official mirror), so downloads only ever breaks ties.
    /// Empty queries keep the Hub order verbatim (browse-most-popular
    /// has no relevance signal to add).
    pub async fn search(&self, query: &str, format: &str, limit: u32) -> Result<Vec<SearchEntry>> {
        let rerank = !query.trim().is_empty();
        let fetch = if rerank {
            // Overfetch so the local re-rank has candidates beyond the
            // download-sorted head; cap at the Hub's 100/page anyway.
            limit.saturating_mul(4).min(100).max(limit)
        } else {
            limit
        };
        let url = self
            .api_base
            .join(&search_path(query, format, fetch))
            .map_err(|e| anyhow!("bad search URL: {e}"))?;
        // Bounded retry on transient failures: the Hub search API throws
        // short 5xx blips (and connection resets) far more often than it
        // runs cold-down, and every caller is a one-shot CLI invocation
        // (`blazar search`, `blazar drafts` with 4 queries) that would
        // otherwise die on the first blip. Fixed steps, no jitter - a
        // single client retrying itself is not a herd, and deterministic
        // steps keep the hard-failure path quick.
        let attempts = 3usize;
        let backoff = [Duration::from_secs(1), Duration::from_secs(3)];
        let mut last_failure = String::new();
        for attempt in 0..attempts {
            if attempt > 0 {
                tokio::time::sleep(backoff[attempt - 1]).await;
            }
            let resp = match self.http.get(url.clone()).send().await {
                Ok(r) => r,
                // Transport errors (DNS, TLS, reset) sit in the same
                // transient class as a 5xx for a one-shot CLI call.
                Err(e) => {
                    last_failure = format!("transport error: {e}");
                    continue;
                }
            };
            let status = resp.status();
            if status.is_success() {
                let entries: Vec<SearchEntry> =
                    resp.json().await.context("decode search results")?;
                return Ok(if rerank {
                    let mut ranked = relevance_rank(&entries, query);
                    ranked.truncate(limit as usize);
                    ranked
                } else {
                    entries
                });
            }
            if status.as_u16() == 429 {
                // The Hub's anonymous window is 5 minutes wide - sleeping
                // it out inside a CLI call is wrong. Teach and abort.
                let retry_after = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("the announced window")
                    .to_string();
                return Err(anyhow!(
                    "HF search rate limited - set HF_TOKEN for the higher quota, retry after {retry_after}"
                ));
            }
            if status.is_server_error() {
                last_failure = format!("HTTP {status}");
                continue;
            }
            // 4xx: this request is wrong; retrying an identical request
            // cannot fix it.
            return Err(anyhow!(
                "HF search rejected the request with {status} - check the query text, --format tag, or token"
            ));
        }
        Err(anyhow!(
            "HF search API is failing upstream ({last_failure} on all {attempts} attempts) - the Hub itself is in \
             trouble, not this query; retry in a few minutes or check status.huggingface.co (browse mode \
             `blazar search ''` rides a separate, usually healthy path)"
        ))
    }
}

/// Re-rank Hub search results by name relevance to the query.
///
/// Ordering is lexicographic over: (1) query-token coverage desc - a
/// token matches when some repo-name segment contains it; (2) unmatched
/// name-segment count ASC - derivative finetunes carry long advertising
/// tails (`-The-Defiant-Fable-Uncensored-Heretic-NEO`) that clean
/// mirrors (`Qwen3.5-9B-GGUF`) never have; (3) likes desc - the
/// community-curated signal, far costlier to farm than downloads;
/// (4) downloads desc - tiebreak only. Name evidence only: no owner
/// lists, no heuristics about who "should" win.
#[must_use]
pub fn relevance_rank(entries: &[SearchEntry], query: &str) -> Vec<SearchEntry> {
    let tokens: Vec<String> = query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        // No tokens, no relevance signal: keep the caller's (Hub) order.
        return entries.to_vec();
    }
    let mut scored: Vec<RankKey> = Vec::with_capacity(entries.len());
    for (idx, e) in entries.iter().enumerate() {
        let (coverage, unmatched) = name_match_stats(&e.id, &tokens);
        scored.push((
            std::cmp::Reverse(coverage),
            unmatched,
            std::cmp::Reverse(e.likes.unwrap_or(0)),
            std::cmp::Reverse(e.downloads.unwrap_or(0)),
            idx,
            e.clone(),
        ));
    }
    scored.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
            .then(a.4.cmp(&b.4))
    });
    scored.into_iter().map(|(_, _, _, _, _, e)| e).collect()
}

/// Re-rank sort key: coverage desc, unmatched asc, likes desc, downloads
/// desc, input index (determinism on identical keys).
type RankKey = (
    std::cmp::Reverse<u32>,
    u32,
    std::cmp::Reverse<u64>,
    std::cmp::Reverse<u64>,
    usize,
    SearchEntry,
);

/// (query tokens matched by some name segment, name segments no token
/// matched). The org prefix (`owner/`) is excluded from the penalty
/// count - every repo has one and it is never a query target.
fn name_match_stats(repo_id: &str, tokens: &[String]) -> (u32, u32) {
    let lower = repo_id.to_ascii_lowercase();
    let segments: Vec<&str> = lower
        .split(['/', '-', '_', '.'])
        .filter(|s| !s.is_empty())
        .collect();
    let name = lower.split_once('/').map_or(lower.as_str(), |(_, n)| n);
    let name_segments: Vec<&str> = segments
        .iter()
        .copied()
        .filter(|s| name.contains(s))
        .collect();
    let coverage = u32::try_from(
        tokens
            .iter()
            .filter(|t| segments.iter().any(|s| s.contains(t.as_str())))
            .count(),
    )
    .unwrap_or(u32::MAX);
    let unmatched = u32::try_from(
        name_segments
            .iter()
            .filter(|s| !tokens.iter().any(|t| s.contains(t.as_str())))
            .count(),
    )
    .unwrap_or(u32::MAX);
    (coverage, unmatched)
}

/// `rel="next"` target from a Link header, or `None` when this is the
/// last page. Comma-split is safe: Hub cursor URLs never carry commas.
fn next_link(link: &str) -> Option<&str> {
    link.split(',').find_map(|part| {
        let part = part.trim();
        part.ends_with(r#"rel="next""#).then(|| {
            part.trim_start_matches('<')
                .split('>')
                .next()
                .unwrap_or_default()
        })
    })
}

/// Build the `api/models` query for [`HfClient::search`]. `format` is a
/// Hub tag filter passed through verbatim (`gguf`, `safetensors`, `mlx`,
/// `awq`, `gptq`, `fp8`, `onnx`, ... - case-insensitive, trimmed); the
/// sentinels `any`/`all` drop the filter entirely so every format is
/// browsable. An empty `query` omits `search=` (browse-most-popular).
/// `expand[]=tags` feeds the per-row FORMAT column; `expand[]=gguf` and
/// `expand[]=safetensors` + `expand[]=config` fill SIZE/ARCH for GGUF and
/// safetensors rows respectively (each is simply absent on the other
/// format - one code path for every format, zero extra round-trips).
#[must_use]
pub fn search_path(query: &str, format: &str, limit: u32) -> String {
    let mut path = format!(
        "api/models?limit={limit}&sort=downloads&direction=-1\
         &expand[]=gguf&expand[]=safetensors&expand[]=config\
         &expand[]=likes&expand[]=siblings&expand[]=tags"
    );
    if !query.is_empty() {
        path.push_str("&search=");
        path.push_str(&url_encode_path(query));
    }
    let format = format.trim().to_ascii_lowercase();
    if !format.is_empty() && format != "any" && format != "all" {
        path.push_str("&filter=");
        path.push_str(&url_encode_path(&format));
    }
    path
}

/// One row of a fit preview.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FitRow {
    pub quant: String,
    pub file: String,
    pub bytes: u64,
    pub fits_vram: bool,
    pub kv_bytes_at_default_ctx: u64,
    pub recommended_ctx: u32,
    /// ctx that fits when the KV cache runs `q8_0` (halved): shows the
    /// headroom the profile ladder's `q8_0` grade buys on this GPU.
    pub recommended_ctx_q8: u32,
}

/// Rule-6 KV ladder outcome for `bytes` of weights against `vram_bytes`:
/// (fits at default ctx, recommended ctx, ctx with `q8_0` KV). The same
/// f16 -> q8 -> q4 halving the profile compiler applies, pre-download.
fn kv_ladder(bytes: u64, vram_bytes: u64, default_ctx: u32) -> (bool, u32, u32) {
    let kv_f16 = kv_estimate_f16(default_ctx);
    // F105: mirror the compiler's rule-6 KV ladder (f16 -> q8 -> q4)
    // instead of the degenerate `kv_f16.min(kv_f16 / 2)`, which only
    // ever tested the q8 grade.
    let fits = bytes + kv_f16 <= vram_bytes
        || bytes + kv_f16 / 2 <= vram_bytes
        || bytes + kv_f16 / 4 <= vram_bytes;
    let recommended = if fits {
        default_ctx
    } else {
        // shrink ctx until KV fits alongside the weights
        let mut ctx = default_ctx;
        while ctx > 1024 && bytes + kv_estimate_f16(ctx) > vram_bytes {
            ctx /= 2;
        }
        ctx
    };
    // Same shrink loop with halved KV: what q8_0 KV buys (rule-6 grade).
    let mut ctx_q8 = default_ctx;
    while ctx_q8 > 1024 && bytes + kv_estimate_f16(ctx_q8) / 2 > vram_bytes {
        ctx_q8 /= 2;
    }
    (fits, recommended, ctx_q8)
}

/// Pre-download compatibility preview (complaint #14): given a repo's
/// sibling list, produce per-quant fit rows against the local hardware.
/// Uses the same KV math as the profile compiler's rule 6.
#[must_use]
pub fn fit_rows(siblings: &[HfSibling], vram_bytes: u64, default_ctx: u32) -> Vec<FitRow> {
    let mut rows = Vec::new();
    // GGUF shard sets aggregate to ONE row per complete set: a split
    // model pulls as a unit, so fit must charge the summed bytes, and
    // each shard alone would understate the footprint. Keyed by the
    // shard marker's parsed base; value is (bytes_sum, parts_seen,
    // first_file).
    let mut shard_sets: std::collections::BTreeMap<(String, u32), (u64, u32, String)> =
        std::collections::BTreeMap::new();
    for s in siblings {
        let lower = s.rfilename.to_lowercase();
        let Some(stem) = lower.strip_suffix(".gguf") else {
            continue;
        };
        if stem.contains("-of-") {
            // Shard part: accumulate toward the set total.
            if let Some((_, count, base)) = parse_shard_marker_pub(&s.rfilename)
                && let Some(bytes) = s.lfs.as_ref().and_then(|l| l.size).or(s.size)
            {
                let entry = shard_sets
                    .entry((base, count))
                    .or_insert_with(|| (0, 0, s.rfilename.clone()));
                entry.0 = entry.0.saturating_add(bytes);
                entry.1 += 1;
            }
            continue;
        }
        // Drafter/projector sidecars are not runnable variants.
        if is_sidecar_gguf(&s.rfilename) {
            continue;
        }
        let bytes = s.lfs.as_ref().and_then(|l| l.size).or(s.size).unwrap_or(0);
        if bytes == 0 {
            continue;
        }
        let quant = stem.rsplit('-').next().unwrap_or("unknown").to_uppercase();
        let (fits, recommended, ctx_q8) = kv_ladder(bytes, vram_bytes, default_ctx);
        rows.push(FitRow {
            quant,
            file: s.rfilename.clone(),
            bytes,
            fits_vram: fits,
            kv_bytes_at_default_ctx: kv_estimate_f16(default_ctx),
            recommended_ctx: recommended,
            recommended_ctx_q8: ctx_q8,
        });
    }
    // Complete shard sets only: a partial set cannot be pulled whole.
    // Quant comes from the set's base name (marker already stripped).
    for ((base, count), (bytes, parts, first_file)) in shard_sets {
        if parts != count {
            continue;
        }
        let quant = base.rsplit('-').next().unwrap_or("unknown").to_uppercase();
        let (fits, recommended, ctx_q8) = kv_ladder(bytes, vram_bytes, default_ctx);
        rows.push(FitRow {
            quant,
            file: first_file,
            bytes,
            fits_vram: fits,
            kv_bytes_at_default_ctx: kv_estimate_f16(default_ctx),
            recommended_ctx: recommended,
            recommended_ctx_q8: ctx_q8,
        });
    }
    // Safetensors lane (sglang/mistralrs): one AGGREGATE row - shards are
    // parts of a single quantization state, unlike GGUF where each file
    // is a separate quant choice. Same conservative KV allowance; the
    // arch-true number is measured at serve time.
    if rows.is_empty() {
        let mut total: u64 = 0;
        let mut shards = 0u32;
        for s in siblings {
            if !s.rfilename.to_lowercase().ends_with(".safetensors") {
                continue;
            }
            if let Some(bytes) = s.lfs.as_ref().and_then(|l| l.size).or(s.size)
                && bytes > 0
            {
                total = total.saturating_add(bytes);
                shards += 1;
            }
        }
        if total > 0 {
            let (fits, recommended, ctx_q8) = kv_ladder(total, vram_bytes, default_ctx);
            rows.push(FitRow {
                quant: "safetensors".to_string(),
                file: format!("{shards} safetensors shard(s)"),
                bytes: total,
                fits_vram: fits,
                kv_bytes_at_default_ctx: kv_estimate_f16(default_ctx),
                recommended_ctx: recommended,
                recommended_ctx_q8: ctx_q8,
            });
        }
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.bytes));
    rows
}

fn kv_estimate_f16(ctx: u32) -> u64 {
    // Without per-arch metadata pre-download, report a conservative
    // 1.5 GiB-per-16k KV allowance; the real number comes from GGUF at
    // load time (profile rule 6) and is shown in `blazar show`.
    1_572_864_000u64.saturating_mul(u64::from(ctx)) / 16_384
}

// ---------------------------------------------------------------------------
// Pull orchestration
// ---------------------------------------------------------------------------

pub struct Puller {
    pub dirs: BlazarDirs,
    pub client: HfClient,
    pub bus: EventBus,
    /// Allow a pull to flip the model's format (safetensors dir <->
    /// GGUF file) over an existing row. Guarded by [`flip_guard`] -
    /// see the incident note there.
    pub force: bool,
}

/// Format-flip refusal for pulls: replacing an existing model row with
/// a DIFFERENT format (GGUF file over a safetensors `.d` directory, or
/// the reverse) is almost never what the user asked for - a short-name
/// catalog resolve can silently flip formats (live incident 2026-09-17:
/// `pull qwen2.5-0.5b` replaced a 954 MiB safetensors row with a GGUF
/// under the same canonical name). Refuse without `--force`; a forced
/// flip keeps the superseded files on disk - boot preflight re-adopts
/// them under a derived name.
pub(crate) fn flip_guard(
    name: &str,
    existing: Option<&blazar_core::store::ModelRow>,
    incoming_is_dir: bool,
    force: bool,
) -> Result<()> {
    let Some(row) = existing else {
        return Ok(());
    };
    let existing_is_dir = Path::new(&row.path).is_dir();
    if existing_is_dir == incoming_is_dir || force {
        return Ok(());
    }
    let (have, want) = if existing_is_dir {
        ("a safetensors directory", "a GGUF")
    } else {
        ("a GGUF", "a safetensors directory")
    };
    anyhow::bail!(
        "model {name} is already pulled as {have} ({}); this pull would replace it with \
         {want} - pass --force to flip (the old files stay on disk; boot preflight \
         re-adopts them) or pull the exact repo",
        row.path
    )
}

/// RAII lockfile guard: released (removed) on drop, panic-safe.
#[derive(Debug)]
pub(crate) struct PullLock {
    path: PathBuf,
}

impl PullLock {
    pub(crate) fn acquire(dirs: &BlazarDirs, name: &str) -> Result<Self> {
        std::fs::create_dir_all(dirs.run_dir())?;
        let path = dirs.run_dir().join(format!("pull-{name}.lock"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut f) => {
                use std::io::Write;
                let _ = writeln!(f, "{}", std::process::id());
                Ok(Self { path })
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                // The lockfile carries the owning pid: a dead owner means
                // the pull crashed (kill -9, power loss) and the lock is
                // stale - steal it immediately instead of blocking for the
                // 6h age fallback. Live owner -> refuse, naming the pid.
                let path_display = path.display().to_string();
                let owner = std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|raw| raw.trim().parse::<u32>().ok());
                let owner_alive = owner.is_some_and(pid_alive);
                if !owner_alive {
                    // Unknown/corrupt lockfile with no parseable pid falls
                    // back to the age heuristic so a corrupt file cannot
                    // wedge pulls forever either.
                    let age = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .unwrap_or_default();
                    if owner.is_none() && age < Duration::from_hours(6) {
                        return Err(anyhow!(
                            "pull already in progress for {name} (lockfile {path_display}, unreadable owner); delete it if you are sure no pull is running"
                        ));
                    }
                    let _ = std::fs::remove_file(&path);
                    return Self::acquire(dirs, name);
                }
                Err(anyhow!(
                    "pull already in progress for {name} by pid {} (lockfile {path_display})",
                    owner.unwrap_or_default()
                ))
            }
            Err(e) => Err(anyhow!("create lock {}: {e}", path.display())),
        }
    }
}

impl Drop for PullLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Is a process with this pid alive? Linux: `/proc` - no shell-out.
/// Other unixes: `kill -0` (signal 0 = existence probe, no delivery).
/// Windows: `tasklist` filter. Pid reuse can false-positive; the age
/// fallback and manual delete remain as escape hatches.
fn pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        std::process::Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(windows)]
    {
        std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .output()
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(&pid.to_string()))
    }
}

/// What a pull produced: the stored row and whether the model was already
/// present (idempotent fast path - zero bytes moved).
#[derive(Debug, Clone)]
pub struct PullOutcome {
    pub row: ModelRow,
    pub already_present: bool,
}

/// Catalog-pinned chat-template guidance. When a pulled model's GGUF
/// family ships without an embedded template (live case: glm-ocr,
/// upstream llama.cpp #31298 - the server's default framing can
/// repetition-loop), vendor the official template into the config dir
/// and teach the `[model_overrides.<name>] chat_template_file` pin.
/// Idempotent (an existing vendored file is never overwritten) and
/// best-effort by design: a vendoring failure never fails the pull.
#[must_use]
pub fn chat_template_hint(dirs: &BlazarDirs, row: &ModelRow) -> Option<String> {
    let entry = blazar_core::catalog::catalog()
        .entries
        .iter()
        .find(|e| e.repo.eq_ignore_ascii_case(&row.repo))?;
    let file = entry.chat_template.as_deref()?;
    let body = blazar_core::catalog::chat_template_source(file)?;
    let dest = dirs.config_dir.join("chat-templates").join(file);
    if !dest.exists() {
        let vendored =
            std::fs::create_dir_all(dest.parent()?).and_then(|()| std::fs::write(&dest, body));
        if let Err(e) = vendored {
            tracing::warn!(
                "chat-template vendoring skipped for {}: {e}",
                dest.display()
            );
            return None;
        }
    }
    let shown = dest.display();
    Some(format!(
        "note: {} GGUFs ship without an embedded chat template (upstream llama.cpp #31298) \
         - vendored the official one to {shown}\n      \
         pin it with: [model_overrides.{}] chat_template_file = \"{shown}\"",
        row.name, row.name
    ))
}

/// What a re-pull of an already-stored model must do.
#[derive(Debug)]
pub(crate) enum Repull {
    /// Files on disk match repo+quant+sha and are intact - zero bytes.
    Present(Box<ModelRow>),
    /// Model file intact but the mmproj sidecar differs - download (or
    /// drop) ONLY the sidecar instead of the multi-GiB model.
    DeltaMmproj { expected: bool },
    /// Diffusion row with an intact `DiT` but a dead required component
    /// (`VAE` / text encoder) - re-fetch the component set only.
    DeltaComponents,
    /// Full download (any dead leaves were already pruned where safe).
    Full,
}

/// Derive every shard leaf of a sharded download from its recorded launch
/// path (`...-00001-of-0000N.gguf` is the HF naming convention). `None`
/// when the recorded path does not follow the pattern - the caller then
/// keeps the old files and falls back to collision-disambiguation.
fn shard_set(model_path: &str, shards: i64) -> Option<Vec<PathBuf>> {
    let p = Path::new(model_path);
    let dir = p.parent()?;
    let name = p.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let total = u32::try_from(shards).ok()?;
    let first = format!("-{:05}-of-{:05}", 1, total);
    let base = stem.strip_suffix(first.as_str())?;
    Some(
        (1..=total)
            .map(|n| dir.join(format!("{base}-{n:05}-of-{total:05}.gguf")))
            .collect(),
    )
}

/// Is the row's main file plausibly intact? Single-shard rows verify the
/// exact recorded length AND a parseable GGUF header; sharded rows can
/// only afford a header check on the launch shard (`bytes` is the SUM
/// across files, not any single file's length).
/// Enumerate a safetensors index row's files: the index itself plus
/// every shard its `weight_map` references, resolved relative to the
/// index (exactly how sd.cpp loads it). Absolute references are
/// rejected: the value comes from an untrusted listing, and the
/// gateway only installs repo-relative shards. `None` = unreadable
/// or unsafe to act on.
pub(crate) fn safetensors_index_files(index_path: &Path) -> Option<Vec<PathBuf>> {
    let text = std::fs::read_to_string(index_path).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let refs = value.get("weight_map")?.as_object()?;
    let mut shards = std::collections::BTreeSet::new();
    for shard in refs.values() {
        let shard = shard.as_str()?;
        // `is_absolute` alone is not enough: a leading-slash ref like
        // "/etc/passwd" is rooted without a drive on windows, so it
        // parses as relative there - yet `join` still resolves it to
        // the drive root, escaping the index directory. Reject any
        // ref that carries a prefix (drive or UNC) or a root
        // component, which on every platform is the set that joins
        // outside the directory.
        if Path::new(shard).components().any(|component| {
            matches!(
                component,
                std::path::Component::Prefix(_) | std::path::Component::RootDir
            )
        }) {
            return None;
        }
        shards.insert(shard.to_string());
    }
    let dir = index_path.parent()?;
    let mut files = vec![index_path.to_path_buf()];
    files.extend(shards.into_iter().map(|shard| dir.join(shard)));
    Some(files)
}

pub(crate) fn model_file_intact(row: &ModelRow) -> bool {
    let path = Path::new(&row.path);
    if !path.is_file() {
        return false;
    }
    // Safetensors index rows: intact = the index parses and every
    // referenced shard exists, together matching the recorded size.
    if row
        .path
        .rsplit('/')
        .next()
        .unwrap_or(&row.path)
        .to_lowercase()
        .ends_with(".index.json")
    {
        let Some(files) = safetensors_index_files(path) else {
            return false;
        };
        let mut total = 0u64;
        let all_present = files.iter().all(|file| match std::fs::metadata(file) {
            Ok(meta) => {
                total = total.saturating_add(meta.len());
                true
            }
            Err(_) => false,
        });
        return all_present && total == u64::try_from(row.bytes).unwrap_or(u64::MAX);
    }
    if row.shards <= 1 {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        meta.len() == u64::try_from(row.bytes).unwrap_or(u64::MAX) && gguf_container_ok(path)
    } else {
        gguf::read_metadata_file(path).is_ok()
    }
}

/// Container-level GGUF check: header + KV section must parse.
/// `read_metadata_file` additionally requires
/// `general.architecture`, which diffusion component files (`DiT` /
/// encoder splits - 0-KV GGUFs) never carry; for them that exact
/// error still proves the container walked clean (magic, version,
/// every KV entry). Same string-match precedent as the reconcile and
/// `read_model_meta` guards. Any other parse error is real corruption.
fn gguf_container_ok(path: &Path) -> bool {
    match gguf::read_metadata_file(path) {
        Ok(_) => true,
        Err(e) => e.to_string().contains("missing general.architecture"),
    }
}

/// The mmproj sidecar agrees with the selection: expected + present, or
/// absent on both sides.
pub(crate) fn mmproj_matches(row: &ModelRow, expects_mmproj: bool) -> bool {
    match (&row.mmproj_path, expects_mmproj) {
        (Some(p), true) => Path::new(p).is_file(),
        (None, false) => true,
        _ => false,
    }
}

/// Drop a leftover `.part` (+ its parallel-download sidecar) once the
/// final leaf is verified present - a stale partial from an interrupted
/// attempt is pure garbage at that point.
pub(crate) fn sweep_stale_part(final_path: &str) {
    for suffix in [".part", ".part.progress"] {
        let stale = format!("{final_path}{suffix}");
        if let Err(e) = std::fs::remove_file(&stale)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("could not remove stale partial {stale}: {e}");
        }
    }
}

/// Decide what a re-pull must do given the row already stored under
/// `name` (if any). Shared by the HF and registry lanes.
pub(crate) fn repull_gate(
    existing: Option<&ModelRow>,
    name: &str,
    repo: &str,
    quant: &str,
    expected_sha: Option<&str>,
    expects_mmproj: bool,
) -> Repull {
    let Some(row) = existing else {
        return Repull::Full;
    };
    let same_model = row.repo == repo && row.quant.eq_ignore_ascii_case(quant);
    if !same_model {
        return Repull::Full;
    }
    // Upstream revision check: recorded sha vs the freshly listed one
    // (metadata compare - instant, no re-hash of the local file).
    // Unknown on either side (non-LFS files, legacy rows) trusts the
    // local file rather than forcing a multi-GiB redownload.
    let sha_current = expected_sha.is_none_or(|s| {
        row.sha256
            .as_deref()
            .is_none_or(|r| r.eq_ignore_ascii_case(s))
    });
    if !sha_current {
        tracing::warn!(
            model = %name,
            "upstream revision changed for {}:{} - replacing the local copy",
            row.repo,
            row.quant
        );
        prune_replaced(name, row, &[], "upstream revision changed");
        return Repull::Full;
    }
    if model_file_intact(row) {
        if !mmproj_matches(row, expects_mmproj) {
            return Repull::DeltaMmproj {
                expected: expects_mmproj,
            };
        }
        // Component rows: an intact `DiT` with a dead component file is a
        // component-only repair - never a multi-GiB `DiT` redownload.
        if required_component_missing(row) {
            return Repull::DeltaComponents;
        }
        tracing::info!(
            model = %name,
            "already present ({}, {} shards) - skipping download",
            row.quant,
            row.shards
        );
        Repull::Present(Box::new(row.clone()))
    } else {
        prune_replaced(name, row, &[], "integrity check failed");
        Repull::Full
    }
}

/// Whether a pulled single-shard GGUF belongs to the diffusion domain and
/// must carry its component set. A curated family repo is diffusion
/// regardless of GGUF metadata: `city96` `FLUX` `DiTs` ship a proper `flux`
/// architecture tag while `QuantStack` `Qwen-Image` `DiTs` are kvless - both
/// boot on the sdcpp lane only with their `VAE`/TE sidecars. Kvless
/// files from unknown families also route here so the attach path can
/// emit its teaching note; text-model repos (architecture known, no
/// family) never do.
fn should_attach_diffusion_set(arch_known: bool, repo: &str) -> bool {
    !arch_known || crate::diffusion::diffusion_family(repo).is_some()
}

/// A diffusion component row whose REQUIRED sidecar (`VAE` or text
/// encoder) is absent - deleted from disk, or never attached because
/// the row predates the component-set pull. Known-family rows must
/// CARRY the set: `None` is as missing as a dead path. The optional
/// vision encoder is not a repair trigger - its loss only disables
/// image edits.
pub(crate) fn required_component_missing(row: &ModelRow) -> bool {
    match crate::diffusion::diffusion_family(&row.repo) {
        Some(family) => crate::diffusion::required_component_missing(row, family),
        // A set recorded without a curated family (hand-attached): every
        // recorded component must still be alive.
        None => row.components.iter().any(|c| !Path::new(&c.path).is_file()),
    }
}

/// Assemble the store row for a fully-downloaded safetensors dir:
/// metadata from config.json, quant label from `quantization_config` /
/// dtype, byte totals from the selection. Kept beside the GGUF row
/// builders so the row dialect stays in one place.
/// Quant-slot honesty for the safetensors lane: a `:tag` that names
/// nothing on this lane must refuse BEFORE any bytes move, not pull
/// silently as something else. The lane's artifacts are the repo's own
/// safetensors files - their quant is whatever the repo ships (BF16
/// unless the repo name/config says otherwise, e.g. MLX `-4bit`
/// repos). A tag therefore passes when it names the lane's format
/// truth or appears in the repo name itself (the MLX convention);
/// anything else (`repo:q8_0` on a BF16-only repo) is a wrong-lane
/// ask and gets the working alternative instead of a surprise.
fn safetensors_quant_gate(repo: &str, quant: Option<&str>) -> Result<()> {
    let Some(tag) = quant else {
        return Ok(());
    };
    let tag = tag.to_lowercase();
    if matches!(
        tag.as_str(),
        "bf16" | "f16" | "fp16" | "safetensors" | "safetensor"
    ) || repo.to_lowercase().contains(&tag)
    {
        return Ok(());
    }
    Err(anyhow!(
        "repo {repo} ships safetensors as-is - there is no `{tag}` artifact on this \
         lane (safetensors repos are not quant menus). Pull without the tag for the \
         repo's own weights, or use a GGUF repo for that quant (e.g. \
         `{repo}-GGUF:{tag}` where published)"
    ))
}

/// Pull-time admission preview for the safetensors lane: a successful
/// download is not the whole story - when every installed sglang lane
/// would refuse this model at spawn (the torchao case: bytes land, no
/// load path ever works), say so now on the same warning channel the
/// GGUF health checks use. MLX-layout repos are exempt: they ride this
/// lane for storage but serve on MLX-capable lanes, so an sglang
/// refusal states nothing useful (same MLX repo-name convention
/// `safetensors_quant_gate` honors).
fn sglang_admission_warning(engines: &[EngineRow], repo: &str, dir: &Path) -> Option<String> {
    if repo.to_lowercase().contains("mlx") {
        return None;
    }
    let meta = blazar_core::hfmeta::read_hf_config(dir).ok()?;
    let mut first_teach: Option<String> = None;
    let mut sglang_lanes = 0usize;
    for lane in engines.iter().filter(|e| e.kind == EngineKind::Sglang) {
        sglang_lanes += 1;
        let facts = crate::Manifest::from_row(lane)
            .map(|m| m.sglang_lane_facts())
            .unwrap_or_default();
        // `?` here = this installed lane can load it, so there is nothing to warn about.
        first_teach.get_or_insert(blazar_core::hfmeta::sglang_lane_teach(&meta, dir, &facts)?);
    }
    if sglang_lanes == 0 {
        return None; // no sglang lane installed - routing decides, not us
    }
    first_teach.map(|t| format!("no installed sglang lane can load this model: {t}"))
}

fn safetensors_model_row(
    name: &str,
    repo: &str,
    dir: &std::path::Path,
    sel: &SafetensorsSelection,
    digest: String,
    license: Option<String>,
) -> Result<ModelRow> {
    let meta = blazar_core::hfmeta::read_hf_config(dir)
        .map_err(|e| anyhow!("hf model dir {} unusable: {e}", dir.display()))?;
    let quant = hf_quant_label(&meta);
    let bytes: u64 = sel.files.iter().map(|f| f.bytes).sum();
    // 0.0 means the label gave no usable bits-per-weight; a fake
    // `Some(0.0)` would render as "0B params" - absent is the honest row.
    let est = est_params(bytes, &quant);
    Ok(ModelRow {
        name: name.to_string(),
        repo: repo.to_string(),
        quant: quant.clone(),
        path: dir.display().to_string(),
        bytes: i64::try_from(bytes).unwrap_or(i64::MAX),
        sha256: Some(digest),
        mmproj_path: None,
        components: vec![],
        shards: i64::try_from(sel.shard_count).unwrap_or(i64::MAX),
        arch: (!meta.architecture.is_empty()).then(|| meta.architecture.clone()),
        params: (est > 0.0).then_some(est),
        ctx_train: meta.ctx_train.and_then(|c| i64::try_from(c).ok()),
        pulled_at: i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
            .unwrap_or(i64::MAX),
        last_used_at: i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
            .unwrap_or(i64::MAX),
        license,
    })
}

impl Puller {
    /// Pull a model into the store. `target` = `owner/repo[:QUANT]` or a
    /// catalog short name. The quant slot may instead carry an exact
    /// `.gguf` filename (`owner/repo:draft-Model-Q8_0.gguf`) - used for
    /// drafter artifacts living in the target's own repo; those rows are
    /// named after the file stem so they never collide with the model row.
    pub async fn pull(&self, target: &str) -> Result<PullOutcome> {
        let parsed = parse_pull_target(target)?;
        let name = draft_aware_name(&parsed.repo, parsed.quant.as_deref());
        let _lock = PullLock::acquire(&self.dirs, &name)?;
        self.pull_locked(&parsed, &name, None).await
    }

    /// Revision-scoped pull (`blazar pull <repo> --revision <ref>`).
    /// Needed when the wanted files do not live on `main` - live case:
    /// `openai/clip-vit-base-patch32` only carries safetensors on
    /// `refs/pr/15`. On non-main revisions the siblings listing omits
    /// LFS files, so the file plan comes from the tree API instead.
    pub async fn pull_at(&self, target: &str, revision: &str) -> Result<PullOutcome> {
        let parsed = parse_pull_target(target)?;
        let name = draft_aware_name(&parsed.repo, parsed.quant.as_deref());
        let _lock = PullLock::acquire(&self.dirs, &name)?;
        self.pull_locked(&parsed, &name, Some(revision)).await
    }

    // pull pipeline stages share the plan/bar/done handles
    #[allow(clippy::too_many_lines)]
    async fn pull_locked(
        &self,
        target: &PullTarget,
        name: &str,
        revision: Option<&str>,
    ) -> Result<PullOutcome> {
        let info = match revision {
            Some(rev) => {
                let mut at = self.client.model_info_at(&target.repo, rev).await?;
                // Siblings from the info API silently drop LFS files on
                // non-main revisions - rebuild the file list from the
                // tree so the planners see every file with real shas.
                let entries = self
                    .client
                    .list_tree_at(&target.repo, "", false, rev)
                    .await?;
                at.siblings = entries.iter().filter_map(HfTreeEntry::as_sibling).collect();
                tracing::info!(
                    model = %name,
                    "planning {} from revision {rev} via tree listing ({} files)",
                    target.repo,
                    at.siblings.len()
                );
                at
            }
            None => self.client.model_info(&target.repo).await?,
        };
        // Standalone diffusion checkpoints (SD 1.5, SDXL) take their own
        // lane BEFORE the gguf/safetensors fork: these repos also carry
        // diffusers shards, which the safetensors lane would register as
        // a text model no engine can serve.
        if let Some(outcome) = self
            .pull_standalone_lane(target, name, &info, revision)
            .await
        {
            return outcome;
        }
        // LiteRT lane: `.litertlm` bundles are an exclusive format
        // domain (openaihost engine) - route before the gguf/safetensors
        // fork so a bundle repo never lands on a weights lane.
        if info
            .siblings
            .iter()
            .any(|s| s.rfilename.to_lowercase().ends_with(".litertlm"))
        {
            return self.pull_litert_locked(target, name, &info, revision).await;
        }
        // Lane fork: GGUF files (llamacpp/mistralrs engines) vs a
        // safetensors model directory (sglang engine). A repo with BOTH
        // keeps the GGUF lane - existing behavior unchanged; the log
        // teaches the safetensors half exists.
        let has_gguf = info
            .siblings
            .iter()
            .any(|s| s.rfilename.to_lowercase().ends_with(".gguf"));
        if !has_gguf {
            if info
                .siblings
                .iter()
                .any(|s| s.rfilename.to_lowercase().ends_with(".safetensors"))
            {
                return self
                    .pull_safetensors_locked(target, name, &info, revision)
                    .await;
            }
            return Err(anyhow!(
                "repo {} has no .gguf or .safetensors model files",
                target.repo
            ));
        }
        if info
            .siblings
            .iter()
            .any(|s| s.rfilename.to_lowercase().ends_with(".safetensors"))
        {
            tracing::info!(
                model = %name,
                "repo {} also hosts safetensors weights; pulling the GGUF lane (llamacpp/mistralrs)",
                target.repo
            );
        }
        // The GGUF lane is where the default quant belongs: an untagged
        // target still pulls Q4_K_M exactly as before, while the tag's
        // absence stays visible to the safetensors admission gate.
        let gguf_slot = target
            .quant
            .clone()
            .unwrap_or_else(|| DEFAULT_QUANT.to_string());
        let selected = select_files(&info.siblings, &gguf_slot)?;

        let store = Store::open(&self.dirs)?;

        // Idempotent re-pull ladder, shared with the registry lane:
        //   Present      - repo+quant+sha match, files intact: no-op.
        //   DeltaMmproj  - model intact, sidecar differs: sidecar-only pull.
        //   Full         - replace (dead/replaced leaves pruned where the
        //                  shard set is derivable, so the fresh download
        //                  lands on the canonical filename instead of the
        //                  `owner--repo--leaf` collision slug).
        let existing = store.get_model(name)?;
        // Present rows count too: an ollama-rename row can never boot, so a
        // pull that would answer "already present" must teach instead -
        // this is the arm a user with a pre-existing ollama-export row
        // hits first. Fresh downloads steer again after the header lands.
        if let Some(row) = existing.as_ref()
            && let Some((official_repo, short_name)) =
                blazar_core::hfmeta::ollama_remapped_arch(row.arch.as_deref())
        {
            anyhow::bail!(
                "existing row for {name} declares arch '{}' - an ollama export rename that llama-server cannot load; \
                 pull the official build instead: `blazar pull {short_name}` ({official_repo}), then `blazar rm {name}`",
                row.arch.as_deref().unwrap_or("?")
            );
        }
        flip_guard(name, existing.as_ref(), false, self.force)?;
        let expected_sha = selected.shards[0].sha256.clone();
        let decision = repull_gate(
            existing.as_ref(),
            name,
            &target.repo,
            &selected.quant,
            expected_sha.as_deref(),
            selected.mmproj.is_some(),
        );
        if let Some(outcome) = self
            .handle_repull_decision(
                name,
                target,
                &info,
                &selected,
                existing.as_ref(),
                decision,
                revision,
            )
            .await?
        {
            return Ok(outcome);
        }

        let (shard_paths, mmproj_dest) = self
            .download_full_selection(name, target, &selected, revision)
            .await?;

        let (mut row, pull_warning) = build_model_row(
            name,
            target,
            &info,
            &selected,
            &shard_paths,
            mmproj_dest.as_ref(),
        )?;
        // Ollama-export renames (`glmocr`, `ggmlc`) download fine but can
        // never boot - llama-server loads these models under their native
        // tokens. Refuse before the row lands and steer to the official
        // repo, rather than letting the engine lane crash at spawn time.
        if let Some((official_repo, short_name)) =
            blazar_core::hfmeta::ollama_remapped_arch(row.arch.as_deref())
        {
            let mut doomed: Vec<&Path> = shard_paths.iter().map(Path::new).collect();
            if let Some(mm) = mmproj_dest.as_deref() {
                doomed.push(Path::new(mm));
            }
            for file in &doomed {
                if let Err(e) = std::fs::remove_file(file)
                    && e.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(model = %name, "steering cleanup skipped {}: {e}", file.display());
                }
            }
            tracing::warn!(
                model = %name,
                arch = row.arch.as_deref().unwrap_or(""),
                "steered away from ollama-export rename toward {official_repo}"
            );
            anyhow::bail!(
                "the GGUF declares arch '{}' - an ollama export rename that llama-server cannot load; \
                 pull the official build instead: `blazar pull {short_name}` ({official_repo})",
                row.arch.as_deref().unwrap_or("?")
            );
        }
        let mut pull_warning = pull_warning;
        if should_attach_diffusion_set(row.arch.is_some(), &target.repo) && shard_paths.len() == 1 {
            self.attach_diffusion_set(target, name, &selected.quant, &mut row, &mut pull_warning)
                .await?;
        }
        // Catalog-pinned template guidance rides the existing warning
        // channel: journal + ModelPulled event + (CLI side) the pull
        // banner all surface it without a new outcome field.
        if let Some(hint) = chat_template_hint(&self.dirs, &row) {
            pull_warning = Some(match pull_warning.take() {
                Some(w) => format!("{w}; {hint}"),
                None => hint,
            });
        }
        if let Some(w) = &pull_warning {
            tracing::warn!(model = %name, "{w}");
        }
        store.upsert_model(&row)?;
        // The replaced quant's files are orphaned otherwise (rows are
        // quant-independent by name; a re-quant swap overwrites the row).
        if let Some(old) = existing.as_ref() {
            let keep_model = Path::new(&row.path);
            let keep_mmproj = row.mmproj_path.as_deref().map(Path::new);
            let keep: Vec<&Path> = keep_mmproj
                .as_ref()
                .map_or_else(|| vec![keep_model], |mm| vec![keep_model, mm]);
            prune_replaced(name, old, &keep, "superseded by a different quant");
        }
        self.bus.publish(BlazarEvent::ModelPulled {
            name: name.to_string(),
            warning: pull_warning.clone(),
        });
        if selected.quant_fallback {
            tracing::warn!(
                "quant {} not found in {}; pulled {} instead",
                gguf_slot,
                target.repo,
                selected.quant
            );
        }
        Ok(PullOutcome {
            row,
            already_present: false,
        })
    }

    /// Download through the revision scoping this pull, if any.
    async fn fetch_file(
        &self,
        repo: &str,
        plan: &FilePlan,
        dest: &Path,
        progress: &mut (dyn FnMut(u64, u64) + Send),
        revision: Option<&str>,
    ) -> Result<u64> {
        match revision {
            Some(rev) => {
                self.client
                    .download_file_at(repo, plan, dest, progress, rev)
                    .await
            }
            None => self.client.download_file(repo, plan, dest, progress).await,
        }
    }

    /// Safetensors lane: the repo has no GGUFs, so the model is an HF
    /// transformers repo (sharded `*.safetensors` + config + tokenizer).
    /// Everything lands in a `models/<name>.d/` directory consumed by the
    /// sglang engine; the row's `path` is the directory. Identity = a
    /// digest over the full file listing (name+size+sha), so a re-pull
    /// of the same revision is a no-op and a moved tag replaces cleanly.
    async fn pull_safetensors_locked(
        &self,
        target: &PullTarget,
        name: &str,
        info: &HfModelInfo,
        revision: Option<&str>,
    ) -> Result<PullOutcome> {
        // Quant tag gate: only an explicitly typed `:TAG` is judged - a
        // plain pull carries no slot by parse contract, so it always passes.
        safetensors_quant_gate(&target.repo, target.quant.as_deref())?;
        let sel = select_safetensors_files(&info.siblings)?;
        let digest = revision_digest(&sel.files);
        let dir = self.dirs.models_dir().join(format!("{name}.d"));
        let store = Store::open(&self.dirs)?;

        let existing = store.get_model(name)?;
        flip_guard(name, existing.as_ref(), true, self.force)?;
        if let Some(outcome) = self.safetensors_repull_outcome(
            existing.as_ref(),
            &dir,
            &sel,
            &digest,
            &target.repo,
            name,
        ) {
            return Ok(outcome);
        }

        if dir.exists() {
            tracing::info!(
                model = %name,
                "reusing {} - completed files re-verify, files dropped upstream are left in place",
                dir.display()
            );
        }
        std::fs::create_dir_all(&dir)?;

        let total_bytes: u64 = sel.files.iter().map(|f| f.bytes).sum();
        crate::storage::gate_disk(
            &self.dirs,
            total_bytes,
            &format!("{name} (safetensors lane)"),
        )?;
        let bar = indicatif::ProgressBar::new(total_bytes);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .expect("valid template"),
        );
        bar.set_message(format!(
            "pull {name} (safetensors){}",
            self.client.cap_suffix()
        ));
        let mut last_publish = 0u64;
        let mut progress = |downloaded: u64, total: u64| {
            bar.set_position(downloaded);
            if downloaded.saturating_sub(last_publish) >= 16 << 20 || downloaded == total {
                last_publish = downloaded;
                self.bus.publish(BlazarEvent::PullProgress {
                    name: name.to_string(),
                    downloaded,
                    total,
                });
            }
        };

        for (i, file) in sel.files.iter().enumerate() {
            let before: u64 = sel.files[..i].iter().map(|f| f.bytes).sum();
            let mut progress_one = |d: u64, t: u64| progress(before + d.min(t), total_bytes);
            let dest = dir.join(&file.filename);
            // Dir-scoped lane: no bare-leaf candidate (shards never lived
            // in the models dir root) - dest + hub cache only.
            if let Some(_reused) = reuse_on_disk(name, &target.repo, file, &dest, None) {
                bar.set_position(before + file.bytes);
                continue;
            }
            self.fetch_file(&target.repo, file, &dest, &mut progress_one, revision)
                .await
                .inspect_err(|e| {
                    self.bus.publish(BlazarEvent::PullFailed {
                        name: name.to_string(),
                        error: e.to_string(),
                    });
                })?;
        }
        bar.finish_and_clear();

        // Integrity: the shard index is the repo's own manifest - every
        // shard it names must be on disk (H1: fail now, not at load).
        verify_index_coverage(&dir)?;

        let row = safetensors_model_row(
            name,
            &target.repo,
            &dir,
            &sel,
            digest,
            license_from_info(info),
        )?;
        // Admission preview rides the pull banner: warn at download
        // time when no installed sglang lane could ever load this
        // format, instead of letting the first spawn discover it.
        let pull_warning = sglang_admission_warning(
            &store.list_engines().unwrap_or_default(),
            &target.repo,
            &dir,
        );
        if let Some(w) = &pull_warning {
            tracing::warn!(model = %name, "{w}");
        }
        store.upsert_model(&row)?;
        self.bus.publish(BlazarEvent::ModelPulled {
            name: name.to_string(),
            warning: pull_warning,
        });
        Ok(PullOutcome {
            row,
            already_present: false,
        })
    }

    /// `litert-lm import` off the async runtime and under an explicit
    /// ceiling: the vendor CLI is a blocking child whose wedge would
    /// otherwise hold the pull lock (and its runtime thread) forever.
    /// Every failure mode is named - timeout, task crash, CLI failure.
    async fn litert_import_bounded(bin: &Path, bundle: &Path, alias: &str) -> Result<()> {
        const IMPORT_CAP: std::time::Duration = std::time::Duration::from_secs(120);
        let bin = bin.to_path_buf();
        let bundle = bundle.to_path_buf();
        let alias = alias.to_string();
        let task = tokio::task::spawn_blocking(move || {
            crate::engine::litert_install::litert_import(&bin, &bundle, &alias)
        });
        match tokio::time::timeout(IMPORT_CAP, task).await {
            Err(_) => Err(anyhow!(
                "litert-lm import exceeded {}s - the vendor CLI is unresponsive; re-run the pull",
                IMPORT_CAP.as_secs()
            )),
            Ok(Err(join)) => Err(anyhow!("litert-lm import task crashed: {join}")),
            Ok(Ok(res)) => res,
        }
    }

    /// `LiteRT` lane: the repo hosts `.litertlm` bundles (openaihost
    /// engine). One root-level bundle file lands flat in the models dir
    /// (like a GGUF) and is hardlinked into the vendor registry
    /// (`~/.litert-lm/models/<name>/`) via `litert-lm import` - the
    /// alias IS the row name, so the serve child resolves requests
    /// verbatim. Import needs the engine's CLI, so the engine is
    /// resolved BEFORE any bytes move (fail fast beats a 400 MB orphan
    /// download on a machine that cannot serve the lane anyway).
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::case_sensitive_file_extension_comparisons)] // operands pre-lowercased
    async fn pull_litert_locked(
        &self,
        target: &PullTarget,
        name: &str,
        info: &HfModelInfo,
        revision: Option<&str>,
    ) -> Result<PullOutcome> {
        let bin = crate::engine::litert_install::find_litert_bin(&self.dirs)?;

        // Bundle selection: an explicit `:File.litertlm` quant slot wins;
        // otherwise exactly one root-level bundle must exist (H1: list
        // the candidates instead of guessing).
        let bundles: Vec<&HfSibling> = info
            .siblings
            .iter()
            .filter(|s| {
                let lower = s.rfilename.to_lowercase();
                !lower.contains('/') && lower.ends_with(".litertlm")
            })
            .collect();
        let slot_lower = target.quant.as_deref().unwrap_or_default().to_lowercase();
        let sibling = if slot_lower.ends_with(".litertlm") {
            *bundles
                .iter()
                .find(|s| s.rfilename.to_lowercase() == slot_lower)
                .ok_or_else(|| {
                    anyhow!(
                        "repo {repo} has no bundle named {slot_lower}; available: {avail}",
                        repo = target.repo,
                        avail = bundles
                            .iter()
                            .map(|s| s.rfilename.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?
        } else if bundles.len() == 1 {
            bundles[0]
        } else if bundles.is_empty() {
            return Err(anyhow!(
                "repo {} carries no root-level .litertlm bundle",
                target.repo
            ));
        } else {
            return Err(anyhow!(
                "repo {} hosts multiple .litertlm bundles - name one exactly: {}",
                target.repo,
                bundles
                    .iter()
                    .map(|s| format!("{}:{}", target.repo, s.rfilename))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        };
        let file = plan(sibling);
        let dest = self.dirs.models_dir().join(&file.filename);
        let store = Store::open(&self.dirs)?;

        let existing = store.get_model(name)?;
        flip_guard(name, existing.as_ref(), true, self.force)?;
        if let Some(row) = existing
            && dest.exists()
        {
            // The vendor-registry alias (`~/.litert-lm/models/<name>/`) is
            // NOT part of the row: it lives outside the store and can be
            // wiped independently (user cleanup, reinstall). Re-running the
            // import is idempotent hardlink work, and it verifies the alias
            // resolves post-success - skipping it here would let an
            // "already present" model 404 at serve time with no teaching.
            Self::litert_import_bounded(&bin, &dest, name).await?;
            return Ok(PullOutcome {
                row,
                already_present: true,
            });
        }

        crate::storage::gate_disk(&self.dirs, file.bytes, &format!("{name} (litertlm lane)"))?;
        let bar = indicatif::ProgressBar::new(file.bytes);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .expect("valid template"),
        );
        bar.set_message(format!(
            "pull {name} (litertlm){}",
            self.client.cap_suffix()
        ));
        let mut last_publish = 0u64;
        let mut progress = |downloaded: u64, total: u64| {
            bar.set_position(downloaded);
            if downloaded.saturating_sub(last_publish) >= 16 << 20 || downloaded == total {
                last_publish = downloaded;
                self.bus.publish(BlazarEvent::PullProgress {
                    name: name.to_string(),
                    downloaded,
                    total,
                });
            }
        };
        self.fetch_file(&target.repo, &file, &dest, &mut progress, revision)
            .await
            .inspect_err(|e| {
                self.bus.publish(BlazarEvent::PullFailed {
                    name: name.to_string(),
                    error: e.to_string(),
                });
            })?;
        bar.finish_and_clear();

        // H1: a zero-byte bundle is a truncated download, not a model.
        let bytes = std::fs::metadata(&dest)
            .map_err(|e| anyhow!("stat {}: {e}", dest.display()))?
            .len();
        if bytes == 0 {
            return Err(anyhow!("{} downloaded as 0 bytes", dest.display()));
        }
        Self::litert_import_bounded(&bin, &dest, name)
            .await
            .inspect_err(|e| {
                self.bus.publish(BlazarEvent::PullFailed {
                    name: name.to_string(),
                    error: e.to_string(),
                });
            })?;

        let now = i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
            .unwrap_or(i64::MAX);
        let row = ModelRow {
            name: name.to_string(),
            repo: target.repo.clone(),
            // Bundles are pre-quantized XNNPACK packs; the format marker
            // is the honest label (per-file quant lives in the filename).
            quant: "LITERT".to_string(),
            path: dest.display().to_string(),
            bytes: i64::try_from(bytes).unwrap_or(i64::MAX),
            sha256: file.sha256.clone(),
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: now,
            last_used_at: now,
            license: license_from_info(info),
        };
        store.upsert_model(&row)?;
        self.bus.publish(BlazarEvent::ModelPulled {
            name: name.to_string(),
            warning: None,
        });
        Ok(PullOutcome {
            row,
            already_present: false,
        })
    }

    /// Idempotence + supersede for the safetensors lane:
    /// `Some(outcome)` = resolved (no-op re-pull; caller returns it),
    /// `None` = proceed with the download - stale files already cleaned.
    fn safetensors_repull_outcome(
        &self,
        existing: Option<&blazar_core::store::ModelRow>,
        dir: &Path,
        sel: &SafetensorsSelection,
        digest: &str,
        repo: &str,
        name: &str,
    ) -> Option<PullOutcome> {
        let row = existing?;
        let same_revision = row.repo == repo
            && row
                .sha256
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case(digest));
        if same_revision && safetensors_dir_intact(dir, sel) {
            let total = u64::try_from(row.bytes).unwrap_or(0);
            self.bus.publish(BlazarEvent::PullProgress {
                name: name.to_string(),
                downloaded: total,
                total,
            });
            self.bus.publish(BlazarEvent::ModelPulled {
                name: name.to_string(),
                warning: None,
            });
            return Some(PullOutcome {
                row: row.clone(),
                already_present: true,
            });
        }
        // Different revision (or damaged dir): replace. A previous
        // dir row at a different path is removed wholesale; a GGUF
        // row under the same name goes through the shared pruner.
        let old_path = Path::new(&row.path);
        if old_path.is_dir() {
            if old_path != dir
                && let Err(e) = std::fs::remove_dir_all(old_path)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                tracing::warn!(
                    model = %name,
                    "could not remove replaced dir {}: {e}",
                    old_path.display()
                );
            }
        } else {
            prune_replaced(name, row, &[], "replaced by a safetensors pull");
        }
        None
    }

    /// Full-download phase of [`Self::pull_locked`]: one shared progress bar
    /// across all shards plus the mmproj sidecar.
    async fn download_full_selection(
        &self,
        name: &str,
        target: &PullTarget,
        selected: &SelectedFiles,
        revision: Option<&str>,
    ) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
        let models_dir = self.dirs.models_dir();
        std::fs::create_dir_all(&models_dir)?;

        let total_bytes: u64 = selected.shards.iter().map(|s| s.bytes).sum::<u64>()
            + selected.mmproj.as_ref().map_or(0, |m| m.bytes);
        crate::storage::gate_disk(
            &self.dirs,
            total_bytes,
            &format!("{name}:{}", selected.quant),
        )?;
        let bar = indicatif::ProgressBar::new(total_bytes);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .expect("valid template"),
        );
        bar.set_message(format!(
            "pull {name}:{},{}",
            selected.quant,
            self.client.cap_suffix()
        ));

        let mut last_publish = 0u64;
        let mut progress = |downloaded: u64, total: u64| {
            bar.set_position(downloaded);
            // Throttle bus traffic: ~every 16 MiB.
            if downloaded.saturating_sub(last_publish) >= 16 << 20 || downloaded == total {
                last_publish = downloaded;
                self.bus.publish(BlazarEvent::PullProgress {
                    name: name.to_string(),
                    downloaded,
                    total,
                });
            }
        };

        let mut shard_paths = Vec::new();
        for (i, shard) in selected.shards.iter().enumerate() {
            let mut progress_one = |d: u64, t: u64| {
                // Aggregate across files for the shared bar.
                let before: u64 = selected.shards[..i].iter().map(|s| s.bytes).sum();
                progress(before + d.min(t), total_bytes);
            };
            let dest = unique_dest(&models_dir, &shard.filename, &target.repo);
            // Bare-leaf adoption only for single-file pulls: the shard
            // set is derived from the first shard's recorded path, so a
            // bare hit must never strand the set at the disambiguated
            // dest (or vice versa).
            let bare =
                (selected.shards.len() == 1).then(|| models_dir.join(leaf_of(&shard.filename)));
            if let Some(reused) = reuse_on_disk(name, &target.repo, shard, &dest, bare.as_deref()) {
                bar.set_position(bar.position() + shard.bytes);
                shard_paths.push(reused);
                continue;
            }
            self.fetch_file(&target.repo, shard, &dest, &mut progress_one, revision)
                .await
                .inspect_err(|e| {
                    self.bus.publish(BlazarEvent::PullFailed {
                        name: name.to_string(),
                        error: e.to_string(),
                    });
                })?;
            shard_paths.push(dest);
        }
        let mmproj_dest = if let Some(mm) = selected.mmproj.as_ref() {
            let dest = unique_dest(&models_dir, &mm.filename, &target.repo);
            let bare = models_dir.join(leaf_of(&mm.filename));
            if let Some(reused) = reuse_on_disk(name, &target.repo, mm, &dest, Some(&bare)) {
                bar.set_position(bar.position() + mm.bytes);
                Some(reused)
            } else {
                self.fetch_file(&target.repo, mm, &dest, &mut progress, revision)
                    .await
                    .inspect_err(|e| {
                        // F104: mmproj failure must reach /api/pull watchers
                        // like a shard failure does, not vanish via `?`.
                        self.bus.publish(BlazarEvent::PullFailed {
                            name: name.to_string(),
                            error: format!("mmproj: {e}"),
                        });
                    })?;
                Some(dest)
            }
        } else {
            None
        };
        bar.finish_and_clear();
        Ok((shard_paths, mmproj_dest))
    }

    /// Fetch the diffusion component set for a kvless `DiT` pull: `VAE` and
    /// text encoder are required (missing files fail the pull loudly);
    /// the vision encoder for edits is best-effort. Component files are
    /// shared, read-only weights: an intact file at the canonical dest
    /// is re-used byte-for-byte, never re-downloaded.
    ///
    /// Complete a kvless `DiT` pull with its component set: a known
    /// diffusion family fetches the `VAE`/`TE` files (vision optional)
    /// onto the row; an unknown family keeps the file but records the
    /// boot-blocking warning that spawn time will teach verbatim.
    /// Standalone-checkpoint pull (SD 1.5, SDXL): the family's pinned
    /// file IS the whole model - `VAE` and text encoders live inside
    /// the checkpoint, so the row stores a single self-referencing
    /// `--model` component that routes it to the sdcpp lane and emits
    /// `-m/--model <file>` at compile. Quant tags are meaningless here
    /// (there is exactly one file); the pull ignores them.
    /// `Some(outcome)` when `target.repo` belongs to a standalone-checkpoint
    /// diffusion family (SD 1.5, SDXL): the pull is fully served on that
    /// lane. `None` falls through to the gguf/safetensors lanes. The family
    /// table pins the exact single checkpoint file sd-server boots with
    /// `-m/--model`.
    async fn pull_standalone_lane(
        &self,
        target: &PullTarget,
        name: &str,
        info: &HfModelInfo,
        revision: Option<&str>,
    ) -> Option<Result<PullOutcome>> {
        let family = crate::diffusion::diffusion_family(&target.repo)?;
        family.standalone_files?;
        match crate::diffusion::standalone_housing(info, family) {
            // Repo hosts the pinned checkpoint: this lane owns the pull.
            // Single-file form first (a repo hosting both keeps the
            // historical path), else the index+shards set.
            crate::diffusion::StandaloneHousing::CheckpointHosted => {
                if crate::diffusion::standalone_file_plan(info, family).is_some() {
                    Some(
                        self.pull_standalone_checkpoint(target, name, info, family, revision)
                            .await,
                    )
                } else {
                    Some(
                        self.pull_standalone_shard_set(target, name, info, family, revision)
                            .await,
                    )
                }
            }
            // DiT GGUF mirror of the same family (MOSS-Image, SD 3.5):
            // the gguf lane serves it and `attach_diffusion_set`
            // completes the identical component set.
            crate::diffusion::StandaloneHousing::GgufMirror => None,
            crate::diffusion::StandaloneHousing::DiffusersShards => Some(Err(anyhow!(
                "repo {} hosts none of the {} checkpoint files ({}) - a \
                 diffusers shard is not the standalone model",
                target.repo,
                family.display,
                family.standalone_files.unwrap_or(&[]).join(", ")
            ))),
        }
    }

    // One linear checkpoint walk per pull target: splitting it would hide the
    // family/file decision ladder behind helpers without shrinking the logic.
    #[allow(clippy::too_many_lines)]
    async fn pull_standalone_checkpoint(
        &self,
        target: &PullTarget,
        name: &str,
        info: &HfModelInfo,
        family: &crate::diffusion::DiffusionFamily,
        revision: Option<&str>,
    ) -> Result<PullOutcome> {
        let plan = crate::diffusion::standalone_file_plan(info, family).ok_or_else(|| {
            anyhow!(
                "repo {} hosts none of the {} checkpoint files ({}) - a \
                 diffusers shard is not the standalone model",
                target.repo,
                family.display,
                family.standalone_files.unwrap_or(&[]).join(", ")
            )
        })?;
        let store = Store::open(&self.dirs)?;
        let existing = store.get_model(name)?;
        flip_guard(name, existing.as_ref(), false, self.force)?;
        // Present = same repo with its checkpoint alive on disk. A dead
        // path (deleted file, stale row) falls through to re-download -
        // byte-exact reuse keeps that repair cheap.
        if let Some(row) = existing.as_ref() {
            let intact = row.repo == target.repo
                && Path::new(&row.path).is_file()
                && if family.components.is_empty() {
                    row.component("--model").is_some()
                } else {
                    !crate::diffusion::required_component_missing(row, family)
                };
            if intact {
                return Ok(PullOutcome {
                    row: row.clone(),
                    already_present: true,
                });
            }
        }
        let bar = indicatif::ProgressBar::new(plan.bytes);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .expect("valid template"),
        );
        bar.set_message(format!("pull {name}{}", self.client.cap_suffix()));
        let mut done = 0u64;
        // required=true: without the checkpoint there is no model.
        let dest = self
            .fetch_component_file(name, &target.repo, &plan, true, &bar, &mut done, revision)
            .await?
            .ok_or_else(|| anyhow!("checkpoint {} failed without an error", plan.filename))?;
        bar.finish_and_clear();
        let dest_str = dest.display().to_string();
        // Standalone-with-components families (Wan video): the exact
        // checkpoint is the DiT, booted via `--diffusion-model` with its
        // VAE/text encoder attached. Bare standalone families (SDXL,
        // SD 1.5) embed everything and self-reference through
        // `--model` - that path is preserved verbatim below.
        let mut components = if family.components.is_empty() {
            vec![blazar_core::store::ComponentFile::new("--model", &dest_str)]
        } else {
            let mut pull_warning = None;
            let mut row = blazar_core::ModelRow {
                name: name.to_string(),
                repo: String::new(),
                quant: String::new(),
                path: String::new(),
                bytes: 0,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,
                license: license_from_info(info),
            };
            // Untagged diffusion pulls carry no slot; the GGUF default
            // is the family's usual pick.
            let family_quant = target.quant.as_deref().unwrap_or(DEFAULT_QUANT);
            self.attach_diffusion_set(target, name, family_quant, &mut row, &mut pull_warning)
                .await?;
            if let Some(w) = pull_warning {
                tracing::warn!(model = %name, "{w}");
            }
            row.components
        };
        components.sort_by(|a, b| a.flag.cmp(&b.flag));
        let row = blazar_core::ModelRow {
            name: name.to_string(),
            repo: target.repo.clone(),
            quant: "-".to_string(),
            path: dest_str.clone(),
            bytes: i64::try_from(plan.bytes).unwrap_or(i64::MAX),
            sha256: plan.sha256.clone(),
            mmproj_path: None,
            components,
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
                .unwrap_or(i64::MAX),
            last_used_at: i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
                .unwrap_or(i64::MAX),

            license: license_from_info(info),
        };
        store.upsert_model(&row)?;
        self.bus.publish(BlazarEvent::ModelPulled {
            name: name.to_string(),
            warning: None,
        });
        Ok(PullOutcome {
            row,
            already_present: false,
        })
    }

    // A standalone checkpoint that ships as a diffusers-style
    // index + N shards (the Wan 2.2 S2V DiT convention): installs as
    // one set under models/<name>/ - the index and every shard in
    // their repo-relative positions, so sd.cpp (which takes the
    // index path and resolves shards relative to it) boots it whole.
    #[allow(clippy::too_many_lines)]
    async fn pull_standalone_shard_set(
        &self,
        target: &PullTarget,
        name: &str,
        info: &HfModelInfo,
        family: &crate::diffusion::DiffusionFamily,
        revision: Option<&str>,
    ) -> Result<PullOutcome> {
        let set = crate::diffusion::standalone_shard_set(info, family).ok_or_else(|| {
            anyhow!(
                "repo {} hosts no complete {} index+shards set - a \
                 missing shard is unbootable",
                target.repo,
                family.display
            )
        })?;
        if name.contains('/') {
            return Err(anyhow!(
                "shard-set installs need a plain model name (got {name:?}) - \
                 the set lands in one directory named after it"
            ));
        }
        let store = Store::open(&self.dirs)?;
        let existing = store.get_model(name)?;
        flip_guard(name, existing.as_ref(), false, self.force)?;
        // Present = same repo with the whole set alive on disk.
        if let Some(row) = existing.as_ref() {
            let intact = row.repo == target.repo
                && Path::new(&row.path).is_file()
                && model_file_intact(row)
                && if family.components.is_empty() {
                    row.component("--model").is_some()
                } else {
                    !crate::diffusion::required_component_missing(row, family)
                };
            if intact {
                return Ok(PullOutcome {
                    row: row.clone(),
                    already_present: true,
                });
            }
        }
        crate::storage::gate_disk(&self.dirs, set.total_bytes, "standalone shard set")?;
        let models_dir = self.dirs.models_dir();
        let set_root = models_dir.join(name);
        std::fs::create_dir_all(&set_root)?;
        let bar = indicatif::ProgressBar::new(set.total_bytes);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .expect("valid template"),
        );
        bar.set_message(format!("pull {name}{}", self.client.cap_suffix()));
        let mut done = 0u64;
        // Index first: its weight_map is the authoritative shard list,
        // cross-checked against the planned set before any shard moves.
        let index_dest = set_root.join(&set.index.filename);
        if let Some(parent) = index_dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let index_bytes = self
            .fetch_file(
                &target.repo,
                &set.index,
                &index_dest,
                &mut |_, _| {},
                revision,
            )
            .await
            .inspect_err(|e| {
                self.bus.publish(BlazarEvent::PullFailed {
                    name: name.to_string(),
                    error: format!("index {}: {e}", set.index.filename),
                });
            })?;
        done += index_bytes.max(set.index.bytes);
        bar.set_position(done);
        let planned: std::collections::BTreeSet<String> =
            set.shards.iter().map(|s| s.filename.clone()).collect();
        let referenced = safetensors_index_files(&index_dest)
            .map(|files| {
                files
                    .iter()
                    .filter(|file| *file != &index_dest)
                    .filter_map(|f| f.strip_prefix(&set_root).ok())
                    .map(|p| p.display().to_string())
                    .collect::<std::collections::BTreeSet<String>>()
            })
            .unwrap_or_default();
        if referenced != planned {
            return Err(anyhow!(
                "index {} references shards the set plan does not match \
                 (index: {:?}; planned: {:?}) - upstream reshaped the set, \
                 re-run the pull on a newer release",
                set.index.filename,
                referenced.iter().take(4).collect::<Vec<_>>(),
                planned.iter().take(4).collect::<Vec<_>>()
            ));
        }
        for shard in &set.shards {
            let dest = set_root.join(&shard.filename);
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let before = done;
            let mut progress = |d: u64, t: u64| {
                bar.set_position(before + d.min(t));
            };
            let bytes = self
                .fetch_file(&target.repo, shard, &dest, &mut progress, revision)
                .await
                .inspect_err(|e| {
                    self.bus.publish(BlazarEvent::PullFailed {
                        name: name.to_string(),
                        error: format!("shard {}: {e}", shard.filename),
                    });
                })?;
            done += bytes.max(shard.bytes);
        }
        // Fail fast: a set row must never record a half-set.
        if !model_file_intact(&blazar_core::ModelRow {
            name: name.to_string(),
            repo: target.repo.clone(),
            quant: "-".to_string(),
            path: index_dest.display().to_string(),
            bytes: i64::try_from(set.total_bytes).unwrap_or(i64::MAX),
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,
            license: None,
        }) {
            return Err(anyhow!(
                "shard set incomplete on disk after the pull - re-run to resume"
            ));
        }
        bar.finish_and_clear();
        // Same component story as the single-file checkpoint: bare
        // families self-reference through `--model` (the index path),
        // component families attach their set.
        let mut components = if family.components.is_empty() {
            vec![blazar_core::store::ComponentFile::new(
                "--model",
                &index_dest.display().to_string(),
            )]
        } else {
            let mut pull_warning = None;
            let mut row = blazar_core::ModelRow {
                name: name.to_string(),
                repo: String::new(),
                quant: String::new(),
                path: String::new(),
                bytes: 0,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,
                license: license_from_info(info),
            };
            let family_quant = target.quant.as_deref().unwrap_or(DEFAULT_QUANT);
            self.attach_diffusion_set(target, name, family_quant, &mut row, &mut pull_warning)
                .await?;
            if let Some(w) = pull_warning {
                tracing::warn!(model = %name, "{w}");
            }
            row.components
        };
        components.sort_by(|a, b| a.flag.cmp(&b.flag));
        let now = i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
            .unwrap_or(i64::MAX);
        let row = blazar_core::ModelRow {
            name: name.to_string(),
            repo: target.repo.clone(),
            quant: "-".to_string(),
            path: index_dest.display().to_string(),
            bytes: i64::try_from(set.total_bytes).unwrap_or(i64::MAX),
            sha256: set.index.sha256.clone(),
            mmproj_path: None,
            components,
            shards: i64::try_from(set.shards.len()).unwrap_or(i64::MAX),
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: now,
            last_used_at: now,
            license: license_from_info(info),
        };
        store.upsert_model(&row)?;
        self.bus.publish(BlazarEvent::ModelPulled {
            name: name.to_string(),
            warning: None,
        });
        Ok(PullOutcome {
            row,
            already_present: false,
        })
    }

    async fn attach_diffusion_set(
        &self,
        target: &PullTarget,
        name: &str,
        quant: &str,
        row: &mut blazar_core::ModelRow,
        pull_warning: &mut Option<String>,
    ) -> Result<()> {
        let Some(family) = crate::diffusion::diffusion_family(&target.repo) else {
            let note = format!(
                "diffusion component GGUF with no known model family (supported: {}); \
                 pulled the `DiT` file only - it cannot boot without its VAE/text encoder",
                crate::diffusion::supported_families().join(", ")
            );
            tracing::warn!(model = %name, "{note}");
            pull_warning.get_or_insert(note);
            return Ok(());
        };
        row.components = self
            .pull_diffusion_components(name, family, quant)
            .await?
            .into_iter()
            .map(|(flag, path)| blazar_core::store::ComponentFile::new(&flag, &path))
            .collect();
        Ok(())
    }

    async fn pull_diffusion_components(
        &self,
        name: &str,
        family: &crate::diffusion::DiffusionFamily,
        quant: &str,
    ) -> Result<Vec<(String, String)>> {
        let models_dir = self.dirs.models_dir();
        std::fs::create_dir_all(&models_dir)?;

        // Per-spec plans: exact quant first, else the spec's fallback
        // quant (component repos publish fewer quants than `DiT`
        // converters cut). Optional components that are absent upstream
        // skip with a warning - the set still boots, edits just disable.
        let mut plans: Vec<(&crate::diffusion::ComponentSpec, FilePlan, Option<String>)> =
            Vec::new();
        for spec in family.components {
            let info = match self.client.model_info(spec.source.repo).await {
                Ok(info) => info,
                Err(e) if !spec.required => {
                    tracing::warn!(model = %name,
                        "optional {} listing failed ({e}); skipping", spec.flag);
                    continue;
                }
                Err(e) => return Err(e),
            };
            if let Some(plan) = crate::diffusion::component_plan(&info, &spec.source, quant) {
                plans.push((spec, plan, None));
                continue;
            }
            if let Some(fallback_quant) = spec.fallback_quant {
                let plan = crate::diffusion::component_plan(&info, &spec.source, fallback_quant)
                    .ok_or_else(|| {
                        anyhow!(
                            "component {} for quant {quant} (and fallback \
                                 {fallback_quant}) not found in {}",
                            spec.flag,
                            spec.source.repo
                        )
                    })?;
                let note = format!(
                    "component {} quant {quant} unavailable; pulled {fallback_quant} instead",
                    spec.flag
                );
                plans.push((spec, plan, Some(note)));
                continue;
            }
            if spec.required {
                return Err(anyhow!(
                    "{} {} not found in {}",
                    spec.flag,
                    spec.source.repo_path,
                    spec.source.repo
                ));
            }
            tracing::warn!(model = %name,
                "optional {} has no {} in {}; skipping", spec.flag,
                spec.source.repo_path, spec.source.repo);
        }

        let total_bytes: u64 = plans.iter().map(|(_, p, _)| p.bytes).sum();
        crate::storage::gate_disk(&self.dirs, total_bytes, "diffusion component set")?;
        let bar = indicatif::ProgressBar::new(total_bytes);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                .expect("valid template"),
        );
        bar.set_message(format!(
            "pull {name}: components{}",
            self.client.cap_suffix()
        ));

        let mut done: u64 = 0;
        let mut components: Vec<(String, String)> = Vec::new();
        for (spec, plan, note) in &plans {
            if let Some(dest) = self
                .fetch_component_file(
                    name,
                    spec.source.repo,
                    plan,
                    spec.required,
                    &bar,
                    &mut done,
                    None,
                )
                .await?
            {
                components.push((spec.flag.to_string(), dest.display().to_string()));
            }
            if let Some(note) = note {
                tracing::warn!(model = %name, "{note}");
            }
        }
        bar.finish_and_clear();
        Ok(components)
    }

    // one param per download concern (repo, file, plan, progress,
    // revision); this is the transport seam
    #[allow(clippy::too_many_arguments)]
    /// Fetch one component file with the shared progress bar. Returns
    /// the destination when the file is on disk (fetched now, or
    /// re-used intact from an earlier pull); `None` for an optional
    /// component that failed (warned, set continues without it).
    async fn fetch_component_file(
        &self,
        name: &str,
        repo: &str,
        plan: &FilePlan,
        required: bool,
        bar: &indicatif::ProgressBar,
        done: &mut u64,
        revision: Option<&str>,
    ) -> Result<Option<PathBuf>> {
        let models_dir = self.dirs.models_dir();
        let bare = models_dir.join(leaf_of(&plan.filename));
        let dest = unique_dest(&models_dir, &leaf_of(&plan.filename), repo);
        if let Some(reused) = reuse_on_disk(name, repo, plan, &dest, Some(&bare)) {
            *done += plan.bytes;
            bar.set_position(*done);
            return Ok(Some(reused));
        }
        let before = *done;
        let mut progress = |d: u64, t: u64| {
            bar.set_position(before + d.min(t));
        };
        let fetched = self
            .fetch_file(repo, plan, &dest, &mut progress, revision)
            .await
            .inspect_err(|e| {
                self.bus.publish(BlazarEvent::PullFailed {
                    name: name.to_string(),
                    error: format!("component {}: {e}", plan.filename),
                });
            });
        match fetched {
            Ok(bytes) => {
                *done += bytes.max(plan.bytes);
                Ok(Some(dest))
            }
            Err(e) if !required => {
                tracing::warn!(model = %name, "optional component {} failed ({e}) - skipped", plan.filename);
                Ok(None)
            }
            Err(e) => Err(anyhow!(
                "component set incomplete: {}/{} failed: {e}; re-run the pull to resume",
                repo,
                plan.filename
            )),
        }
    }

    // repull arbitration inputs arrive one per axis
    #[allow(clippy::too_many_arguments)]
    /// Act on the gate's decision. `Some(outcome)` = the pull is already
    /// finished (no-op or delta); `None` = proceed with the full download
    /// (any pre-download pruning is done here).
    async fn handle_repull_decision(
        &self,
        name: &str,
        target: &PullTarget,
        info: &HfModelInfo,
        selected: &SelectedFiles,
        existing: Option<&ModelRow>,
        decision: Repull,
        revision: Option<&str>,
    ) -> Result<Option<PullOutcome>> {
        if let Repull::Present(row) = decision {
            let total = u64::try_from(row.bytes).unwrap_or(0);
            self.bus.publish(BlazarEvent::PullProgress {
                name: name.to_string(),
                downloaded: total,
                total,
            });
            self.bus.publish(BlazarEvent::ModelPulled {
                name: name.to_string(),
                warning: None,
            });
            sweep_stale_part(&row.path);
            return Ok(Some(PullOutcome {
                row: *row,
                already_present: true,
            }));
        }
        if let Repull::DeltaComponents = decision {
            // The `DiT` is intact (gate proved it); only the component set
            // needs fetching. Family comes from the row's own repo -
            // the gate reaches here for never-attached rows (predating
            // the component-set pull) and for dead-sidecar rows alike.
            if let Some(old) = existing {
                let family = crate::diffusion::diffusion_family(&old.repo).ok_or_else(|| {
                    anyhow!(
                        "component repair for {} has no known family (supported: {})",
                        old.repo,
                        crate::diffusion::supported_families().join(", ")
                    )
                })?;
                let components = self
                    .pull_diffusion_components(name, family, &old.quant)
                    .await?;
                let mut row = old.clone();
                row.components = components
                    .into_iter()
                    .map(|(flag, path)| blazar_core::store::ComponentFile::new(&flag, &path))
                    .collect();
                Store::open(&self.dirs)?.upsert_model(&row)?;
                tracing::info!(model = %name, "component set repaired - DiT untouched");
                self.bus.publish(BlazarEvent::ModelPulled {
                    name: name.to_string(),
                    warning: None,
                });
                return Ok(Some(PullOutcome {
                    row,
                    already_present: false,
                }));
            }
        }
        if let Repull::DeltaMmproj { expected } = decision {
            // Shard paths are only fully known for single-shard rows
            // (multi-shard rows record just the launch leaf); escalate
            // those to a full download.
            if let Some(old) = existing.filter(|r| r.shards <= 1) {
                let (row, pull_warning) = self
                    .delta_mmproj(name, target, info, selected, old, expected, revision)
                    .await?;
                if let Some(w) = &pull_warning {
                    tracing::warn!(model = %name, "{w}");
                }
                Store::open(&self.dirs)?.upsert_model(&row)?;
                self.bus.publish(BlazarEvent::ModelPulled {
                    name: name.to_string(),
                    warning: pull_warning,
                });
                return Ok(Some(PullOutcome {
                    row,
                    already_present: false,
                }));
            }
        }
        if let Some(old) = existing {
            if old.repo != target.repo {
                tracing::warn!(
                    model = %name,
                    "replacing row previously pulled from {} with {}",
                    old.repo,
                    target.repo
                );
            }
            // Same canonical filename as the new selection means the
            // download would collide - prune BEFORE it so the fresh bytes
            // land on the canonical leaf (upstream revision change).
            let new_leaf = selected.shards[0].filename.as_str();
            if Path::new(&old.path)
                .file_name()
                .and_then(|f| f.to_str())
                .is_some_and(|f| f.eq_ignore_ascii_case(new_leaf))
            {
                prune_replaced(name, old, &[], "upstream revision changed");
            }
        }
        Ok(None)
    }

    /// Sidecar-only pull: the model file is intact and only the mmproj
    // projector differs (repo added one, or dropped it). Moves megabytes,
    // not gigabytes.
    // delta-download seam mirrors fetch_component_file
    #[allow(clippy::too_many_arguments)]
    async fn delta_mmproj(
        &self,
        name: &str,
        target: &PullTarget,
        info: &HfModelInfo,
        selected: &SelectedFiles,
        old: &ModelRow,
        expected: bool,
        revision: Option<&str>,
    ) -> Result<(ModelRow, Option<String>)> {
        let models_dir = self.dirs.models_dir();
        std::fs::create_dir_all(&models_dir)?;
        let mut mmproj_dest = None;
        if expected {
            let mm = selected.mmproj.as_ref().ok_or_else(|| {
                anyhow!("delta pull requested a projector but the selection has none")
            })?;
            let dest = unique_dest(&models_dir, &mm.filename, &target.repo);
            let bare = models_dir.join(leaf_of(&mm.filename));
            if let Some(reused) = reuse_on_disk(name, &target.repo, mm, &dest, Some(&bare)) {
                mmproj_dest = Some(reused);
                return build_model_row(
                    name,
                    target,
                    info,
                    selected,
                    &[PathBuf::from(&old.path)],
                    mmproj_dest.as_ref(),
                );
            }
            let bar = indicatif::ProgressBar::new(mm.bytes);
            bar.set_style(
                indicatif::ProgressStyle::default_bar()
                    .template("{msg} {bar:30} {bytes}/{total_bytes} ({eta})")
                    .expect("valid template"),
            );
            bar.set_message(format!(
                "pull {name}:{},{}",
                selected.quant,
                self.client.cap_suffix()
            ));
            let mut last_publish = 0u64;
            let mut progress = |downloaded: u64, total: u64| {
                bar.set_position(downloaded);
                if downloaded.saturating_sub(last_publish) >= 16 << 20 || downloaded == total {
                    last_publish = downloaded;
                    self.bus.publish(BlazarEvent::PullProgress {
                        name: name.to_string(),
                        downloaded,
                        total,
                    });
                }
            };
            self.fetch_file(&target.repo, mm, &dest, &mut progress, revision)
                .await
                .inspect_err(|e| {
                    self.bus.publish(BlazarEvent::PullFailed {
                        name: name.to_string(),
                        error: format!("mmproj: {e}"),
                    });
                })?;
            bar.finish_and_clear();
            mmproj_dest = Some(dest);
        } else if let Some(old_mm) = &old.mmproj_path {
            // Repo dropped the projector: forget it from the row and
            // remove the dead sidecar file.
            if let Err(e) = std::fs::remove_file(old_mm)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                tracing::warn!(model = %name, "could not remove stale mmproj {old_mm}: {e}");
            }
        }
        build_model_row(
            name,
            target,
            info,
            selected,
            &[PathBuf::from(&old.path)],
            mmproj_dest.as_ref(),
        )
    }
}

/// Remove the replaced row's files (model shard set + sidecar),
/// skipping `keep`. Best-effort with named warnings; a shard set that
/// cannot be derived from the recorded leaf is left untouched (the
/// replacement then lands slug-disambiguated instead).
pub(crate) fn prune_replaced(name: &str, old: &ModelRow, keep: &[&Path], reason: &str) {
    let is_index_row = old
        .path
        .rsplit('/')
        .next()
        .unwrap_or(&old.path)
        .to_lowercase()
        .ends_with(".index.json");
    let leaves = if is_index_row {
        // Safetensors set rows: the index enumerates the whole set.
        let Some(files) = safetensors_index_files(Path::new(&old.path)) else {
            tracing::warn!(
                model = %name,
                "cannot read the index of the previous {}-shard download ({reason}); leaving files in place",
                old.shards
            );
            return;
        };
        files
    } else if old.shards <= 1 {
        vec![PathBuf::from(&old.path)]
    } else {
        let Some(set) = shard_set(&old.path, old.shards) else {
            tracing::warn!(
                model = %name,
                "cannot derive the {}-shard set of the previous download ({reason}); leaving files in place",
                old.shards
            );
            return;
        };
        set
    };
    let mmproj_leaf = old.mmproj_path.as_deref().map(Path::new);
    for leaf in leaves.iter().map(PathBuf::as_path).chain(mmproj_leaf) {
        if keep.contains(&leaf) {
            continue;
        }
        match std::fs::remove_file(leaf) {
            Ok(()) => {
                tracing::info!(model = %name, "pruned replaced file {} ({reason})", leaf.display());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => tracing::warn!(
                model = %name,
                "could not prune replaced file {} ({e}) - remove it manually if disk space matters",
                leaf.display()
            ),
        }
    }
}

/// Post-download metadata + store row. Health warning: `None` when the
/// header parses; a LOUD warning otherwise (the engine will most likely
/// refuse to load the file - the qwen3.5-9b quantizer-metadata class of
/// failure). GGUF header facts win over HF-provided metadata.
#[allow(clippy::too_many_arguments)] // cohesive pull-facts tuple; splitting hides the fallback chain
fn build_model_row(
    name: &str,
    target: &PullTarget,
    info: &HfModelInfo,
    selected: &SelectedFiles,
    shard_paths: &[PathBuf],
    mmproj_dest: Option<&PathBuf>,
) -> Result<(ModelRow, Option<String>)> {
    let pull_warning = gguf_health_warning(&shard_paths[0], &target.repo, &info.siblings);
    let gguf_meta = gguf::read_metadata_file(&shard_paths[0]).ok();
    let arch = gguf_meta
        .as_ref()
        .map(|m| m.architecture.clone())
        .or_else(|| info.gguf.as_ref().and_then(|g| g.architecture.clone()));
    let ctx_train = gguf_meta
        .as_ref()
        .and_then(|m| m.context_length)
        .or_else(|| info.gguf.as_ref().and_then(|g| g.context_length));

    let bytes: u64 = selected.shards.iter().map(|s| s.bytes).sum();
    Ok((
        ModelRow {
            name: name.to_string(),
            repo: target.repo.clone(),
            quant: selected.quant.clone(),
            path: shard_paths[0].display().to_string(),
            bytes: i64::try_from(bytes).unwrap_or(i64::MAX),
            sha256: selected.shards[0].sha256.clone(),
            mmproj_path: mmproj_dest.as_ref().map(|d| d.display().to_string()),
            components: vec![],
            shards: i64::try_from(selected.shards.len()).unwrap_or(i64::MAX),
            arch,
            params: Some(est_params(bytes, &selected.quant)),
            ctx_train: ctx_train.and_then(|c| i64::try_from(c).ok()),
            pulled_at: i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
                .unwrap_or(i64::MAX),
            last_used_at: i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
                .unwrap_or(i64::MAX),

            license: license_from_info(info),
        },
        pull_warning,
    ))
}

/// Post-download GGUF health check: `None` when the header parses;
/// otherwise a warning naming the failure and the other quants of the
/// same repo (precheck for the load-refusal class of breakage).
#[must_use]
pub fn gguf_health_warning(path: &Path, repo: &str, siblings: &[HfSibling]) -> Option<String> {
    if gguf::read_metadata_file(path).is_ok() {
        return None;
    }
    let mut alts: Vec<String> = siblings
        .iter()
        .filter(|s| {
            let lower = s.rfilename.to_lowercase();
            let is_gguf = std::path::Path::new(&s.rfilename)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            is_gguf && !lower.contains("-of-")
        })
        .filter_map(|s| {
            let lower = s.rfilename.to_lowercase();
            let stem = lower.strip_suffix(".gguf")?;
            stem.rsplit('-').next().map(str::to_uppercase)
        })
        .collect();
    alts.sort();
    alts.dedup();
    Some(format!(
        "GGUF metadata unreadable in {} - the engine will likely refuse to load it; `blazar rm` and try another quant of {repo}: {}",
        path.display(),
        alts.join(", ")
    ))
}

pub(crate) fn unique_dest(dir: &Path, filename: &str, repo: &str) -> PathBuf {
    let flat = Path::new(filename);
    let leaf = flat.file_name().unwrap_or_default();
    let dest = dir.join(leaf);
    if !dest.exists() {
        return dest;
    }
    // Collision: disambiguate with repo-derived path parts so two repos
    // shipping the same leaf name never clobber each other. Subdir path
    // first (matches the repo's internal layout), then the repo slug for
    // flat filenames (e.g. two Qwen3.5-9B-Q4_K_M.gguf from different
    // repos - verified live: unsloth base vs unsloth MTP collide).
    if let Some(parent) = flat.parent()
        && !parent.as_os_str().is_empty()
    {
        let slug: String = parent.to_string_lossy().replace(['/', '\\'], "--");
        return dir.join(format!("{slug}--{}", leaf.to_string_lossy()));
    }
    let repo_slug = repo.replace(['/', '\\'], "--");
    dir.join(format!("{repo_slug}--{}", leaf.to_string_lossy()))
}

/// Final path component of a repo-side filename (subdirs flattened by
/// the download lanes; a bare name is its own leaf).
fn leaf_of(filename: &str) -> String {
    Path::new(filename).file_name().map_or_else(
        || filename.to_string(),
        |f| f.to_string_lossy().into_owned(),
    )
}

/// A file at `candidate` that is byte-exact for `plan`: size gates a
/// full sha256 (hashing only runs on a size match, so the common miss
/// costs one stat - the rare hit is a multi-second multi-GiB read that
/// beats re-downloading the same bytes). Unknown published sha falls
/// back to size-only, matching the download lane's own verification
/// trust level.
pub(crate) fn reuse_byte_exact(candidate: &Path, plan: &FilePlan) -> Option<PathBuf> {
    let meta = std::fs::metadata(candidate).ok()?;
    if !meta.is_file() || meta.len() != plan.bytes || plan.bytes == 0 {
        return None;
    }
    match plan.sha256.as_deref() {
        Some(expected) if !expected.is_empty() => {
            let mut f = std::fs::File::open(candidate).ok()?;
            let mut h = Sha256::new();
            // digest 0.11 dropped the io::Write impl on hashers, so the
            // stream is fed explicitly instead of via io::copy.
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = std::io::Read::read(&mut f, &mut buf).ok()?;
                if n == 0 {
                    break;
                }
                h.update(&buf[..n]);
            }
            if hex::encode(h.finalize()).eq_ignore_ascii_case(expected) {
                Some(candidate.to_path_buf())
            } else {
                None
            }
        }
        _ => Some(candidate.to_path_buf()),
    }
}

/// Hugging Face hub cache root, honoring the same environment overrides
/// as `huggingface_hub` itself: `HF_HUB_CACHE`, then `HF_HOME/hub`, then the
/// per-user default `~/.cache/huggingface/hub`.
pub(crate) fn hf_hub_root() -> Option<PathBuf> {
    if let Some(root) = std::env::var_os("HF_HUB_CACHE")
        && !root.is_empty()
    {
        return Some(PathBuf::from(root));
    }
    if let Some(home) = std::env::var_os("HF_HOME")
        && !home.is_empty()
    {
        return Some(Path::new(&home).join("hub"));
    }
    let home = dirs::home_dir()?;
    Some(home.join(".cache").join("huggingface").join("hub"))
}

/// Every hub-cache copy of `repo/filename`, newest-agnostic: snapshots are
/// per-revision directories mirroring the repo's internal layout, so the
/// candidate for `vae/ae.safetensors` in repo `black-forest-labs/FLUX.1-schnell`
/// is `.../models--black-forest-labs--FLUX.1-schnell/snapshots/<rev>/vae/ae.safetensors`.
/// Content is NOT checked here - `reuse_byte_exact` gates on size + sha256.
pub(crate) fn hf_hub_candidates_at(root: &Path, repo: &str, filename: &str) -> Vec<PathBuf> {
    let model_dir = format!("models--{}", repo.replace(['/', '\\'], "--"));
    let snapshots = root.join(model_dir).join("snapshots");
    let Ok(revs) = std::fs::read_dir(&snapshots) else {
        return Vec::new();
    };
    revs.filter_map(std::result::Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path().join(filename))
        .collect()
}

fn hf_hub_candidates(repo: &str, filename: &str) -> Vec<PathBuf> {
    hf_hub_root()
        .map(|root| hf_hub_candidates_at(&root, repo, filename))
        .unwrap_or_default()
}

/// Bring a hub-cache hit into the models dir under its own name so the
/// store row never points into the user's hub cache (a later `blazar rm`
/// must unlink blazar's file, not the hub blob). Hardlink first - same
/// filesystem, zero bytes copied - then a real copy when the cache lives
/// on another filesystem, still far cheaper than re-downloading GiB.
pub(crate) fn materialize_hub_hit(src: &Path, dest: &Path) -> std::io::Result<()> {
    if std::fs::hard_link(src, dest).is_ok() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(src, dest).map(|_| ())
}

/// Content-first reuse decision shared by EVERY pull lane (gguf shards,
/// mmproj sidecars, safetensors shards, diffusion components): before
/// downloading, look for a byte-exact copy of `plan` at the bare leaf,
/// the collision-resolved dest, or the huggingface hub cache (hardlinked
/// in). `bare` is the pre-collision leaf path for lanes that download
/// into the models dir root - pass `None` when the dest is dir-scoped
/// (safetensors shards) or when adopting a bare leaf would strand a
/// multi-shard set whose siblings sit at the disambiguated dest.
/// A hit also sweeps a stale `dest.part` from an interrupted attempt
/// (the disk-eating orphan class). Returns the path the row should
/// record; `None` = download.
fn reuse_on_disk(
    name: &str,
    repo: &str,
    plan: &FilePlan,
    dest: &Path,
    bare: Option<&Path>,
) -> Option<PathBuf> {
    for candidate in bare.into_iter().chain(std::iter::once(dest)) {
        if let Some(reused) = reuse_byte_exact(candidate, plan) {
            tracing::info!(model = %name, "file {} already on disk (byte-exact) - reusing", plan.filename);
            if let Some(bare) = bare {
                sweep_stale_part(&bare.display().to_string());
            }
            sweep_stale_part(&dest.display().to_string());
            return Some(reused);
        }
    }
    // Third reuse source: the huggingface hub cache (diffusers
    // pipelines, ComfyUI installs, `hf download` runs). The hit is
    // hardlinked into the models dir so the row never points at the
    // user's cache and `blazar rm` stays scoped to blazar's files.
    for candidate in hf_hub_candidates(repo, &plan.filename) {
        if reuse_byte_exact(&candidate, plan).is_some() {
            return match materialize_hub_hit(&candidate, dest) {
                Ok(()) => {
                    tracing::info!(model = %name, "file {} found in the huggingface hub cache - hardlinked", plan.filename);
                    sweep_stale_part(&dest.display().to_string());
                    Some(dest.to_path_buf())
                }
                Err(e) => {
                    tracing::warn!(model = %name, "hub cache hit for {} but linking failed ({e}) - downloading", plan.filename);
                    None
                }
            };
        }
    }
    None
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn unit__safetensors_quant_gate__refuses_wrong_lane_tags_and_passes_truth() {
        // No tag, lane-truth tags, and the MLX repo-name convention pass.
        assert!(safetensors_quant_gate("unsloth/gemma-3-270m", None).is_ok());
        assert!(safetensors_quant_gate("unsloth/gemma-3-270m", Some("BF16")).is_ok());
        assert!(safetensors_quant_gate("unsloth/gemma-3-270m", Some("safetensors")).is_ok());
        assert!(
            safetensors_quant_gate("mlx-community/gemma-3-270m-4bit", Some("4BIT")).is_ok(),
            "the quant named in the repo itself is reality"
        );
        // A GGUF-lane quant on a safetensors-only repo refuses BEFORE
        // any bytes move, naming the working alternative.
        let err = safetensors_quant_gate("unsloth/gemma-3-270m", Some("q8_0")).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("q8_0"), "names the refused tag: {msg}");
        assert!(msg.contains("-GGUF"), "teaches the quant lane: {msg}");
    }

    #[test]
    fn unit__shard_set_leaves__enumerates_all_leaves_in_index_order() {
        let tmp = tempfile::tempdir().unwrap();
        let l1 = tmp.path().join("Model-Q4_K_M-00001-of-00002.gguf");
        let l2 = tmp.path().join("Model-Q4_K_M-00002-of-00002.gguf");
        std::fs::write(&l1, b"leaf-one").unwrap();
        std::fs::write(&l2, b"leaf-two").unwrap();
        // Asking from either leaf yields the same full set, base case intact.
        let (count, base, leaves) = shard_set_leaves(&l2).unwrap().unwrap();
        assert_eq!(count, 2);
        assert_eq!(base, "Model-Q4_K_M");
        assert_eq!(leaves, vec![l1.clone(), l2.clone()]);
        let (_, _, leaves) = shard_set_leaves(&l1).unwrap().unwrap();
        assert_eq!(leaves, vec![l1, l2]);
    }

    #[test]
    fn unit__shard_set_leaves__missing_sibling_is_a_loud_error() {
        let tmp = tempfile::tempdir().unwrap();
        let l1 = tmp.path().join("set-q8_0-00001-of-00002.gguf");
        std::fs::write(&l1, b"only-leaf").unwrap();
        let err = shard_set_leaves(&l1).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("shard set is incomplete"), "{msg}");
        assert!(msg.contains("00002-of-00002.gguf"), "names the file: {msg}");
        assert!(msg.contains("1 of 2"), "counts what was found: {msg}");
    }

    #[test]
    fn unit__shard_set_leaves__plain_single_file_is_none() {
        let tmp = tempfile::tempdir().unwrap();
        let plain = tmp.path().join("model-q4_k_m.gguf");
        std::fs::write(&plain, b"x").unwrap();
        assert!(shard_set_leaves(&plain).unwrap().is_none());
        // `count < 2` markers are not split sets either.
        let one = tmp.path().join("model-00001-of-00001.gguf");
        std::fs::write(&one, b"x").unwrap();
        assert!(shard_set_leaves(&one).unwrap().is_none());
    }

    #[test]
    fn unit__shard_set_leaves__marker_case_and_suffix_survive() {
        let tmp = tempfile::tempdir().unwrap();
        let l1 = tmp.path().join("M-Q4-00001-OF-00002.GGUF");
        let l2 = tmp.path().join("M-Q4-00002-OF-00002.GGUF");
        std::fs::write(&l1, b"a").unwrap();
        std::fs::write(&l2, b"b").unwrap();
        // Reconstruction must reuse the source's own marker spelling and
        // suffix case, not assume the canonical lowercase form.
        let (count, base, leaves) = shard_set_leaves(&l1).unwrap().unwrap();
        assert_eq!((count, base.as_str()), (2, "M-Q4"));
        assert_eq!(leaves, vec![l1, l2]);
    }

    #[test]
    fn unit__shard_set_leaves__non_ascii_name_falls_back_to_single_file() {
        let tmp = tempfile::tempdir().unwrap();
        // U+0130 lowercases to two bytes, so offsets computed on the
        // lowercased copy would mis-slice - refuse instead of guessing.
        let f = tmp.path().join("İ-00001-of-00002.gguf");
        std::fs::write(&f, b"x").unwrap();
        assert!(shard_set_leaves(&f).unwrap().is_none());
    }

    fn engine_lane(tag: &str, kind: EngineKind, manifest: &str) -> EngineRow {
        EngineRow {
            tag: tag.to_string(),
            asset: String::new(),
            sha256: String::new(),
            installed_at: 0,
            active: true,
            manifest: manifest.to_string(),
            kind,
        }
    }

    fn sglang_lane_manifest(quant_methods: &[&str]) -> String {
        serde_json::json!({
            "tag": "sglang-0.5.23",
            "build_number": 5023,
            "version_raw": "sglang 0.5.23",
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": "engines/sglang-0.5.23/sglang-server",
            "quant_methods": quant_methods,
        })
        .to_string()
    }

    fn torchao_model_dir() -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("config.json"),
            r#"{"architectures":["Qwen3ForCausalLM"],"torch_dtype":"bfloat16","quantization_config":{"quant_method":"torchao"}}"#,
        )
        .unwrap();
        tmp
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__sglang_admission_warning__fires_when_every_sglang_lane_refuses() {
        let tmp = torchao_model_dir();
        let engines = vec![
            engine_lane("llamacpp-b12189", EngineKind::LlamaCpp, "{}"),
            engine_lane(
                "sglang-0.5.23",
                EngineKind::Sglang,
                &sglang_lane_manifest(&["awq", "fp8"]),
            ),
        ];
        let w = sglang_admission_warning(&engines, "liangel/Qwen3-8B-AWQ-INT4", tmp.path())
            .expect("the only sglang lane refuses torchao");
        assert!(w.starts_with("no installed sglang lane"), "{w}");
        assert!(w.contains("torchao"), "names the format: {w}");
        assert!(w.contains("0.5.23"), "names the lane version: {w}");
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__sglang_admission_warning__silent_for_mlx_loadable_and_laneless() {
        let tmp = torchao_model_dir();
        // A lane that CAN load it keeps the pull quiet.
        let loadable = vec![engine_lane(
            "sglang-0.5.23",
            EngineKind::Sglang,
            &sglang_lane_manifest(&["torchao", "awq"]),
        )];
        assert!(
            sglang_admission_warning(&loadable, "liangel/Qwen3-8B-AWQ-INT4", tmp.path()).is_none()
        );
        // MLX repos ride this lane for storage; an sglang refusal there
        // would be noise, not news.
        let refusing = vec![engine_lane(
            "sglang-0.5.23",
            EngineKind::Sglang,
            &sglang_lane_manifest(&["awq"]),
        )];
        assert!(
            sglang_admission_warning(&refusing, "mlx-community/gemma-3-270m-4bit", tmp.path())
                .is_none()
        );
        // No sglang lane installed: routing decides, pull stays quiet.
        let laneless = vec![engine_lane("llamacpp-b12189", EngineKind::LlamaCpp, "{}")];
        assert!(
            sglang_admission_warning(&laneless, "liangel/Qwen3-8B-AWQ-INT4", tmp.path()).is_none()
        );
    }

    fn glm_ocr_row() -> ModelRow {
        ModelRow {
            name: "glm-ocr".into(),
            repo: "ggml-org/GLM-OCR-GGUF".into(),
            quant: "Q8_0".into(),
            path: String::new(),
            bytes: 0,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: Some("glm4".into()),
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__chat_template_hint__vendors_official_template_and_teaches_pin() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let hint = chat_template_hint(&dirs, &glm_ocr_row()).expect("glm-ocr is pinned");
        let vendored = dirs.config_dir.join("chat-templates/glm-ocr.jinja");
        assert!(vendored.is_file(), "template vendored next to the config");
        let body = std::fs::read_to_string(&vendored).unwrap();
        assert!(body.starts_with("[gMASK]<sop>"), "official template body");
        assert!(
            hint.contains("model_overrides.glm-ocr] chat_template_file"),
            "teaches the pin: {hint}"
        );
        assert!(hint.contains("#31298"), "cites the upstream issue: {hint}");
        // Idempotent and never clobbers: a user-edited vendored file
        // survives a re-pull untouched, guidance still fires.
        std::fs::write(&vendored, "[gMASK]<sop> edited-by-user").unwrap();
        let _again = chat_template_hint(&dirs, &glm_ocr_row()).expect("guidance still fires");
        assert_eq!(
            std::fs::read_to_string(&vendored).unwrap(),
            "[gMASK]<sop> edited-by-user",
            "existing vendored file is never overwritten"
        );
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__chat_template_hint__unpinned_repo_is_silent() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let mut row = glm_ocr_row();
        row.repo = "unsloth/Qwen3.5-0.8B-MTP-GGUF".into();
        row.name = "qwen3.5-0.8b-mtp".into();
        assert!(chat_template_hint(&dirs, &row).is_none());
        assert!(
            !dirs.config_dir.join("chat-templates").exists(),
            "nothing vendored for unpinned repos"
        );
    }

    #[test]
    fn unit__next_link__rel_next_target_or_none() {
        // Real Hub shape: cursor URL + rel="next", prev/first alongside.
        let link = r#"<https://huggingface.co/api/models/rhasspy/piper-voices/tree/main/en?limit=1000&cursor=abc>; rel="next", <https://huggingface.co/first>; rel="first""#;
        assert_eq!(
            next_link(link),
            Some(
                "https://huggingface.co/api/models/rhasspy/piper-voices/tree/main/en?limit=1000&cursor=abc"
            )
        );
        // Last page: other rels but no next.
        assert_eq!(next_link(r#"<https://huggingface.co/x>; rel="prev""#), None);
        assert_eq!(next_link(""), None);
    }

    #[test]
    fn unit__reuse_byte_exact__truth_table() {
        let tmp = tempfile::tempdir().unwrap();
        let body = b"component-bytes".to_vec();
        let f = tmp.path().join("te.gguf");
        std::fs::write(&f, &body).unwrap();
        let sha = {
            use sha2::Digest;
            let mut h = sha2::Sha256::new();
            h.update(&body);
            hex::encode(h.finalize())
        };
        let plan = |bytes: u64, sha: Option<&str>| FilePlan {
            filename: "te.gguf".into(),
            bytes,
            sha256: sha.map(str::to_string),
        };
        // Byte-exact (size + sha) reuses.
        assert_eq!(
            reuse_byte_exact(&f, &plan(body.len() as u64, Some(&sha))),
            Some(f.clone())
        );
        // Same size, different sha (hand-placed imposter) never reuses.
        let wrong = {
            use sha2::Digest;
            let mut h = sha2::Sha256::new();
            h.update(b"other");
            hex::encode(h.finalize())
        };
        assert_eq!(
            reuse_byte_exact(&f, &plan(body.len() as u64, Some(&wrong))),
            None
        );
        // Size mismatch short-circuits before any hashing.
        assert_eq!(reuse_byte_exact(&f, &plan(5, Some(&sha))), None);
        // Unknown published sha falls back to size-only (download-lane
        // verification trust level).
        assert_eq!(
            reuse_byte_exact(&f, &plan(body.len() as u64, None)),
            Some(f.clone())
        );
        // Missing file / zero-byte plan never reuse.
        assert_eq!(
            reuse_byte_exact(&tmp.path().join("nope"), &plan(1, Some(&sha))),
            None
        );
        assert_eq!(reuse_byte_exact(&f, &plan(0, None)), None);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__should_attach_diffusion_set__arch_tag_does_not_escape_the_family_domain() {
        // city96 FLUX DiTs carry general.architecture=flux - still diffusion.
        assert!(should_attach_diffusion_set(true, "city96/FLUX.1-dev-gguf"));
        assert!(should_attach_diffusion_set(
            true,
            "silveroxides/Chroma-GGUF"
        ));
        // Kvless DiTs (QuantStack Qwen-Image) attach via the kvless arm.
        assert!(should_attach_diffusion_set(
            false,
            "QuantStack/Qwen-Image-GGUF"
        ));
        assert!(should_attach_diffusion_set(
            false,
            "unknown-orphan/diT-only"
        ));
        // A text model with known architecture never enters the diffusion path.
        assert!(!should_attach_diffusion_set(
            true,
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
        ));
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__reuse_on_disk__bare_dest_miss_and_part_sweep() {
        let tmp = tempfile::tempdir().unwrap();
        let models = tmp.path().join("models");
        std::fs::create_dir_all(&models).unwrap();
        let body = b"row-less-reuse-bytes".to_vec();
        let sha = payload(&body);
        let plan = |bytes: u64, sha: Option<&str>| FilePlan {
            filename: "m-q4_k_m.gguf".into(),
            bytes,
            sha256: sha.map(str::to_string),
        };
        let p = plan(body.len() as u64, Some(&sha));

        // Miss: nothing on disk, no hub cache.
        crate::test_env::set_env("HF_HUB_CACHE", tmp.path().join("absent-hub"));
        let dest = models.join("m-q4_k_m.gguf");
        assert_eq!(reuse_on_disk("m", "o/r", &p, &dest, None), None);

        // Bare-leaf hit: byte-exact file under the bare leaf wins, and a
        // stale `dest.part` from an interrupted attempt is swept.
        let bare = models.join("m-q4_k_m.gguf");
        std::fs::write(&bare, &body).unwrap();
        let slug_dest = models.join("o--r--m-q4_k_m.gguf");
        std::fs::write(models.join("o--r--m-q4_k_m.gguf.part"), b"junk").unwrap();
        assert_eq!(
            reuse_on_disk("m", "o/r", &p, &slug_dest, Some(&bare)),
            Some(bare.clone())
        );
        assert!(!models.join("o--r--m-q4_k_m.gguf.part").exists());

        // Collision-named hit: the disambiguated dest is byte-exact.
        std::fs::remove_file(&bare).unwrap();
        std::fs::write(&slug_dest, &body).unwrap();
        assert_eq!(
            reuse_on_disk("m", "o/r", &p, &slug_dest, Some(&bare)),
            Some(slug_dest.clone())
        );

        // Hub hit: hardlinked into dest, row never points at the cache.
        std::fs::remove_file(&slug_dest).unwrap();
        let hub = tmp.path().join("hub");
        let snap = hub.join("models--o--r").join("snapshots").join("rev1");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("m-q4_k_m.gguf"), &body).unwrap();
        crate::test_env::set_env("HF_HUB_CACHE", &hub);
        assert_eq!(
            reuse_on_disk("m", "o/r", &p, &dest, Some(&bare)),
            Some(dest.clone())
        );
        assert!(dest.is_file());
    }

    #[test]
    fn unit__hf_hub_candidates_at__mirrors_repo_layout_across_revisions() {
        let tmp = tempfile::tempdir().unwrap();
        // Two revisions of black-forest-labs/FLUX.1-schnell, one carrying
        // the VAE at its repo-relative path.
        let snap_a = tmp
            .path()
            .join("models--black-forest-labs--FLUX.1-schnell")
            .join("snapshots")
            .join("aaaa1111");
        let snap_b = snap_a.parent().unwrap().join("bbbb2222");
        std::fs::create_dir_all(snap_a.join("vae")).unwrap();
        std::fs::create_dir_all(&snap_b).unwrap();
        std::fs::write(snap_a.join("vae").join("ae.safetensors"), b"ae").unwrap();
        let got = hf_hub_candidates_at(
            tmp.path(),
            "black-forest-labs/FLUX.1-schnell",
            "vae/ae.safetensors",
        );
        // Both revision paths are candidates - content gating is
        // reuse_byte_exact's job; a missing file in one revision must not
        // hide the copy another revision holds.
        assert_eq!(got.len(), 2);
        assert!(got.contains(&snap_a.join("vae").join("ae.safetensors")));
        assert!(got.contains(&snap_b.join("vae").join("ae.safetensors")));
        // Unknown repo -> no candidates, no error.
        assert_eq!(
            hf_hub_candidates_at(tmp.path(), "org/never-pulled", "x.bin").len(),
            0
        );
        // Backslashes in a Windows-style repo slug normalize to the same
        // hub dir naming as forward slashes.
        assert_eq!(
            hf_hub_candidates_at(
                tmp.path(),
                "black-forest-labs\\FLUX.1-schnell",
                "vae/ae.safetensors"
            )
            .len(),
            2
        );
    }

    #[test]
    fn unit__materialize_hub_hit__hardlink_keeps_cache_blob_and_row_file_independent() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_blob = tmp.path().join("blob");
        std::fs::write(&cache_blob, b"weights").unwrap();
        let dest = tmp.path().join("models").join("ae.safetensors");
        materialize_hub_hit(&cache_blob, &dest).unwrap();
        // The materialized file carries the content...
        assert_eq!(std::fs::read(&dest).unwrap(), b"weights");
        // ...and removing blazar's copy never touches the cache blob
        // (the rm-safety contract that forces materialization instead of
        // registering the cache path directly).
        std::fs::remove_file(&dest).unwrap();
        assert_eq!(std::fs::read(&cache_blob).unwrap(), b"weights");
        // Re-materializing after a delete works (fresh link or copy -
        // either way the row file comes back with the right bytes).
        let src2 = tmp.path().join("blob2");
        std::fs::write(&src2, b"weights2").unwrap();
        materialize_hub_hit(&src2, &dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"weights2");
    }

    #[test]
    fn unit__safetensors_byte_estimate__dtype_math_and_unknown_refusal() {
        use std::collections::BTreeMap;
        let hist = |pairs: &[(&str, u64)]| HfSafetensorsInfo {
            parameters: Some(
                pairs
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), *v))
                    .collect::<BTreeMap<_, _>>(),
            ),
            total: None,
        };
        // Plain BF16 (MiniCPM5-2B shape): 2 bytes/element.
        assert_eq!(
            hist(&[("BF16", 2_516_756_480)]).byte_estimate(),
            Some(5_033_512_960)
        );
        // MLX 4-bit packing: histogram counts are wide-int CELLS (a
        // 1B-param repo live-shows {BF16: 33.8M, U32: 135M} because each
        // U32 cell packs 8 params), so on-disk bytes stay width x count:
        // 2x33.8M + 4x135M.
        assert_eq!(
            hist(&[("BF16", 33_842_688), ("U32", 135_069_696)]).byte_estimate(),
            Some(607_964_160)
        );
        // GPTQ shape: F16 embeddings kept + I32-packed weights.
        assert_eq!(
            hist(&[("F16", 803_402_992), ("I32", 497_025_024)]).byte_estimate(),
            Some(3_594_906_080)
        );
        // Unknown dtype: never guess - refuse the whole estimate.
        assert_eq!(hist(&[("BF16", 10), ("WEIRD_Q", 10)]).byte_estimate(), None);
        // Empty histogram / absent histogram: no estimate.
        assert_eq!(hist(&[]).byte_estimate(), None);
        assert_eq!(
            HfSafetensorsInfo {
                parameters: None,
                total: Some(1)
            }
            .byte_estimate(),
            None
        );
    }

    #[test]
    fn unit__search_path__format_filter_sentinels_and_browse() {
        // gguf lane keeps the historical filter.
        let gguf = search_path("minicpm", "gguf", 20);
        assert!(gguf.contains("filter=gguf"), "{gguf}");
        assert!(gguf.contains("search=minicpm"), "{gguf}");
        // any/all (case- and whitespace-tolerant) drop the filter entirely.
        for sentinel in ["any", "all", "ANY", " All "] {
            let p = search_path("q", sentinel, 5);
            assert!(!p.contains("filter="), "{sentinel}: {p}");
        }
        // Free-form tags pass through verbatim (trimmed + lowercased).
        assert!(search_path("q", " AWQ ", 5).contains("filter=awq"));
        assert!(search_path("q", "gptq", 5).contains("filter=gptq"));
        assert!(search_path("q", "mlx", 5).contains("filter=mlx"));
        // Empty query = browse mode: no search= param at all.
        assert!(!search_path("", "gguf", 5).contains("search="));
        // Every lane requests the metadata the table renders from.
        for fmt in ["gguf", "any", "awq"] {
            let p = search_path("x", fmt, 5);
            for need in [
                "expand[]=gguf",
                "expand[]=safetensors",
                "expand[]=config",
                "expand[]=siblings",
                "expand[]=tags",
            ] {
                assert!(p.contains(need), "{fmt} missing {need}: {p}");
            }
        }
    }

    #[test]
    fn unit__search_path__query_and_tag_percent_encoded() {
        // The encoder must be query-component safe: space, +, &, = all
        // percent-encoded, else a crafted query/format could splice extra
        // params into the Hub request.
        let p = search_path("mini cpm+", "a&b=c", 5);
        assert!(p.contains("search=mini%20cpm%2B"), "{p}");
        assert!(p.contains("filter=a%26b%3Dc"), "{p}");
    }

    #[tokio::test]
    async fn integration__search__transient_5xx_recovers_within_bounded_retries() {
        // Pinned 2026-10-04: a live Hub search outage served 500 on every
        // query for minutes; short blips of the same shape were already
        // killing one-shot CLI calls. The contract: two 500s then a 200
        // must surface the results, having made exactly 3 requests.
        let api = MockServer::start().await;
        // First-mounted mock has precedence while its budget lasts.
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .respond_with(
                ResponseTemplate::new(500)
                    .set_body_json(serde_json::json!({"error": "Internal Error"})),
            )
            .up_to_n_times(2)
            .mount(&api)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"id": "o/r", "downloads": 10, "likes": 2}
            ])))
            .mount(&api)
            .await;
        let client =
            HfClient::with_bases(&api.uri(), &api.uri(), None, vec![host_of(&api.uri())]).unwrap();
        let results = client.search("r", "gguf", 5).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "o/r");
        assert_eq!(
            api.received_requests().await.unwrap().len(),
            3,
            "two failures then success = exactly three requests"
        );
    }

    #[tokio::test]
    async fn integration__search__persistent_5xx_teaches_upstream_after_bound() {
        // Cold-down shape of the same outage: every attempt 500s. The
        // contract: stop at the bound (3 requests) and name the Hub as
        // the failing side so a user cannot mistake it for their query.
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&api)
            .await;
        let client =
            HfClient::with_bases(&api.uri(), &api.uri(), None, vec![host_of(&api.uri())]).unwrap();
        let err = client
            .search("wan", "gguf", 5)
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(api.received_requests().await.unwrap().len(), 3);
        for needle in ["upstream", "3 attempts", "status.huggingface.co"] {
            assert!(err.contains(needle), "error must teach {needle:?}: {err}");
        }
    }

    #[test]
    fn unit__search_entry__decodes_live_hub_expand_shapes() {
        // Byte-for-byte shapes from a live `api/models?expand[]=...`
        // response (Qwen-Image-2.1 search, trimmed to the fields under
        // test): `totalFileSize` beside the parameter-count `total`, the
        // diffusers pipeline class, and repos where the Hub simply lacks
        // a field (leejet/* gguf carries no architecture).
        let decode = |body: &str| serde_json::from_str::<SearchEntry>(body).unwrap();
        let gguf_row = decode(
            r#"{"id":"Abiray/Qwen-Image-2.1-GGUF","gguf":{"total":7115124736,
                "architecture":"qwen_image","totalFileSize":3185944736}}"#,
        );
        assert_eq!(gguf_row.gguf.as_ref().unwrap().total, Some(7_115_124_736));
        assert_eq!(
            gguf_row.gguf.as_ref().unwrap().total_file_size,
            Some(3_185_944_736)
        );
        let no_arch_row = decode(
            r#"{"id":"leejet/Qwen-Image-2.1-GGUF","gguf":{"total":7115124736,
                "totalFileSize":2561716256}}"#,
        );
        assert_eq!(no_arch_row.gguf.as_ref().unwrap().architecture, None);
        let diffusers_row = decode(
            r#"{"id":"Qwen/Qwen-Image-2.1","config":{"diffusers":
                {"_class_name":"QwenImage21Pipeline"}}}"#,
        );
        assert_eq!(
            diffusers_row.config.as_ref().unwrap().arch_hint(),
            Some("qwen_image21".to_string())
        );
    }

    #[test]
    fn unit__pipeline_class_to_arch__camel_split_and_edge_cases() {
        // Pipeline classes -> snake-case arch tokens; digits glue to the
        // preceding word.
        assert_eq!(
            pipeline_class_to_arch("QwenImage21Pipeline"),
            Some("qwen_image21".to_string())
        );
        assert_eq!(
            pipeline_class_to_arch("FluxPipeline"),
            Some("flux".to_string())
        );
        assert_eq!(
            pipeline_class_to_arch("StableDiffusion3Pipeline"),
            Some("stable_diffusion3".to_string())
        );
        // Degenerate inputs: nothing to show, no panic.
        assert_eq!(pipeline_class_to_arch("Pipeline"), None);
        assert_eq!(pipeline_class_to_arch(""), None);
    }

    /// Minimal `SearchEntry` - only the re-rank inputs matter.
    fn se(id: &str, downloads: u64, likes: u64) -> SearchEntry {
        SearchEntry {
            id: id.to_string(),
            downloads: Some(downloads),
            likes: Some(likes),
            siblings: Vec::new(),
            gguf: None,
            safetensors: None,
            config: None,
            tags: Vec::new(),
        }
    }

    #[test]
    fn unit__relevance_rank__bot_farmed_derivative_sinks_below_clean_mirrors() {
        // Live incident, distilled: the derivative sat at the exact same
        // 1.5M downloads as the official mirror (farmed 30-day count).
        let entries = vec![
            se("unsloth/Qwen3.5-9B-GGUF", 1_500_000, 925),
            se(
                "DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMAX-GGUF",
                1_500_000,
                729,
            ),
            se("Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF", 411_200, 321),
        ];
        let ranked = relevance_rank(&entries, "qwen 3.5 9b gguf");
        assert_eq!(ranked[0].id, "unsloth/Qwen3.5-9B-GGUF");
        assert_eq!(ranked[1].id, "Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF");
        assert!(ranked[2].id.starts_with("DavidAU/"), "derivative last");
    }

    #[test]
    fn unit__relevance_rank__mtp_variant_outranks_junk_despite_fewer_downloads() {
        let entries = vec![
            se(
                "Jackrong/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF",
                24_900,
                395,
            ),
            se(
                "mradermacher/Qwen3.5-text-9B-NSFW-RP-RolePlay-i1-GGUF",
                29_100,
                7,
            ),
            se("unsloth/Qwen3.5-9B-MTP-GGUF", 70_300, 193),
        ];
        let ranked = relevance_rank(&entries, "qwen 3.5 9b gguf");
        assert_eq!(ranked[0].id, "unsloth/Qwen3.5-9B-MTP-GGUF");
    }

    #[test]
    fn unit__relevance_rank__exact_token_coverage_wins_over_likes() {
        // Full coverage beats partial even when the partial entry is
        // better liked: the user asked for THIS model, not a sibling.
        let entries = vec![
            se("someone/Qwen3.5-14B-GGUF", 900_000, 2_000), // misses "9b"
            se("other/Qwen3.5-9B-GGUF", 5_000, 10),         // 5/5 tokens
        ];
        let ranked = relevance_rank(&entries, "qwen 3.5 9b gguf");
        assert_eq!(ranked[0].id, "other/Qwen3.5-9B-GGUF");
    }

    #[test]
    fn unit__relevance_rank__deterministic_on_identical_keys() {
        let entries = vec![
            se("a/Qwen3.5-9B-GGUF", 1_000, 5),
            se("b/Qwen3.5-9B-GGUF", 1_000, 5),
        ];
        let ranked = relevance_rank(&entries, "qwen 3.5 9b gguf");
        assert_eq!(ranked[0].id, "a/Qwen3.5-9B-GGUF"); // input order kept
    }

    #[test]
    fn unit__relevance_rank__empty_query_is_identity() {
        // Browse mode: search() keeps Hub order, but the fn must also
        // degrade to input order if ever called without tokens.
        let entries = vec![se("z/One-GGUF", 1, 1), se("a/Two-GGUF", 2, 2)];
        let ranked = relevance_rank(&entries, "");
        assert_eq!(ranked[0].id, "z/One-GGUF"); // all-zero keys keep order
    }

    #[test]
    fn unit__fit_rows__safetensors_aggregate_when_no_gguf() {
        let sib = |name: &str, size: u64| HfSibling {
            rfilename: name.to_string(),
            size: None,
            lfs: Some(HfLfs {
                sha256: "x".to_string(),
                size: Some(size),
            }),
        };
        // Shards are parts of ONE quantization state: one aggregate row,
        // bytes summed, same KV ladder as the GGUF lane.
        let rows = fit_rows(
            &[
                sib("config.json", 512),
                sib("model-00001-of-00002.safetensors", 4_000_000_000),
                sib("model-00002-of-00002.safetensors", 2_000_000_000),
            ],
            24_000_000_000,
            32_768,
        );
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].quant, "safetensors");
        assert_eq!(rows[0].bytes, 6_000_000_000);
        assert_eq!(rows[0].file, "2 safetensors shard(s)");
        assert!(rows[0].fits_vram);
    }

    #[test]
    fn unit__fit_rows__gguf_shards_aggregate_and_sidecars_drop() {
        let sib = |name: &str, size: u64| HfSibling {
            rfilename: name.to_string(),
            size: None,
            lfs: Some(HfLfs {
                sha256: "x".to_string(),
                size: Some(size),
            }),
        };
        // unsloth/gemma-3-27b shape: BF16 split in a subdir + quants as
        // singles. The split set must appear ONCE with summed bytes and
        // its base quant (BF16), never as per-part rows.
        let rows = fit_rows(
            &[
                sib(
                    "BF16/gemma-3-27b-it-BF16-00001-of-00002.gguf",
                    27_000_000_000,
                ),
                sib(
                    "BF16/gemma-3-27b-it-BF16-00002-of-00002.gguf",
                    27_000_000_000,
                ),
                sib("gemma-3-27b-it-Q4_K_M.gguf", 16_000_000_000),
                // Sidecar heads must not show up as tiny "variants".
                sib("eagle3-gpt-oss-20b-BF16.gguf", 1_600_000_000),
                sib("mmproj-F16.gguf", 800_000_000),
            ],
            60_000_000_000,
            32_768,
        );
        let bf16 = rows.iter().find(|r| r.quant == "BF16");
        assert!(bf16.is_some(), "split set aggregates: {rows:?}");
        let bf16 = bf16.expect("checked above");
        assert_eq!(bf16.bytes, 54_000_000_000);
        assert!(bf16.file.ends_with("-00001-of-00002.gguf"));
        assert!(bf16.fits_vram);
        let q4 = rows
            .iter()
            .find(|r| r.quant == "Q4_K_M")
            .expect("single quant row");
        assert_eq!(q4.bytes, 16_000_000_000);
        assert!(
            !rows
                .iter()
                .any(|r| r.bytes == 1_600_000_000 || r.bytes == 800_000_000),
            "sidecars dropped: {rows:?}"
        );
        // Incomplete set (one of two parts listed) is not pullable - no row.
        let rows = fit_rows(
            &[sib("model-Q5_K_M-00001-of-00002.gguf", 5_000_000_000)],
            60_000_000_000,
            32_768,
        );
        assert!(
            rows.iter().all(|r| r.bytes != 5_000_000_000),
            "incomplete shard set dropped: {rows:?}"
        );
    }

    #[test]
    fn unit__fit_rows__gguf_present_beats_safetensors_lane() {
        let sib = |name: &str, size: u64| HfSibling {
            rfilename: name.to_string(),
            size: None,
            lfs: Some(HfLfs {
                sha256: "x".to_string(),
                size: Some(size),
            }),
        };
        // A repo with GGUF files is a GGUF repo: per-file rows only.
        let rows = fit_rows(
            &[
                sib("model-Q4_K_M.gguf", 1_000_000_000),
                sib("model.safetensors", 5_000_000_000),
            ],
            24_000_000_000,
            32_768,
        );
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].quant, "Q4_K_M");
    }

    #[test]
    fn unit__fit_rows__unsized_safetensors_stays_empty() {
        // No sizes from the Hub -> nothing honest to preview.
        let rows = fit_rows(
            &[HfSibling {
                rfilename: "model.safetensors".to_string(),
                size: None,
                lfs: None,
            }],
            24_000_000_000,
            32_768,
        );
        assert_eq!(rows.len(), 0);
    }

    #[test]
    fn unit__search_entry__tags_and_siblings_default_when_hub_omits() {
        let e: SearchEntry = serde_json::from_str(r#"{"id":"o/m"}"#).unwrap();
        assert_eq!(e.id, "o/m");
        assert_eq!(e.tags.len(), 0);
        assert_eq!(e.siblings.len(), 0);
        assert!(e.gguf.is_none());
    }

    #[test]
    fn unit__unique_dest__flat_collision_disambiguates_by_repo() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("m.gguf"), b"x").unwrap();
        // No collision: leaf name kept verbatim.
        assert_eq!(
            unique_dest(dir, "fresh.gguf", "unsloth/Base-GGUF"),
            dir.join("fresh.gguf")
        );
        // Flat collision: repo slug prefix - two repos shipping the same
        // leaf never clobber each other (live case: unsloth base vs MTP
        // repos both ship Qwen3.5-9B-Q4_K_M.gguf).
        assert_eq!(
            unique_dest(dir, "m.gguf", "unsloth/Qwen3.5-9B-MTP-GGUF"),
            dir.join("unsloth--Qwen3.5-9B-MTP-GGUF--m.gguf")
        );
        // Subdir filename collision: internal path slug wins (unchanged).
        assert_eq!(
            unique_dest(dir, "org/repo/m.gguf", "unsloth/Other"),
            dir.join("org--repo--m.gguf")
        );
    }

    #[test]
    fn unit__quant_tokens__real_filename_shapes() {
        // Shapes harvested live from HF nanbeige search results.
        let files = [
            "Nanbeige4.2-3B-Q4_K_M.gguf",      // dash separator
            "nanbeige4.1-3b-q8_0.gguf",        // lowercase repo style
            "nanbeige-16b-base-32k.Q2_K.gguf", // dot separator
            "Nanbeige4.2-3B-BF16.gguf",
            "Parable-Nanbeige4.2-3B-Claude-Fable-5-heretic.i1-IQ1_M.gguf",
            "model-00001-of-00002.gguf",       // shard tail: digits only
            "mmproj-model-F16.gguf",           // projector: excluded
            "README.md",                       // not gguf
            "Nanbeige4-3B-Thinking-2511.gguf", // tag tails: not quants
        ];
        assert_eq!(
            quant_tokens(files),
            ["BF16", "IQ1_M", "Q2_K", "Q4_K_M", "Q8_0"]
        );
    }

    #[test]
    fn unit__quant_tokens__version_glued_quant_after_underscore() {
        // Live shape (Abiray/AlperKTS Qwen-Image GGUFs): the version dot
        // ends the `.`/`-`-segment at `1_Q5_K_M`, so the quant only
        // parses as a `_`-suffix tail. Before this grammar extension the
        // QUANTS column showed `-` and `pull :Q5_K_M` fell back to the
        // smallest file.
        assert_eq!(
            quant_tokens([
                "qwen_image_2.1_Q3_K_M.gguf",
                "qwen_image_2.1_Q5_K_M.gguf",
                "qwen_image_2.1_Q8_0.gguf",
            ]),
            ["Q3_K_M", "Q5_K_M", "Q8_0"]
        );
        // Release-glued fp16 also parses; dates still don't.
        assert_eq!(
            quant_tokens(["model_2.1_fp16.gguf", "Nanbeige4-3B-2511.gguf"]),
            ["FP16"]
        );
    }

    #[test]
    fn unit__select_files__version_glued_quant_matches_request() {
        // Same repo shape as above, through the real pull path: the
        // requested quant must select its file, not the smallest
        // fallback.
        let sib = |name: &str| HfSibling {
            rfilename: name.to_string(),
            size: Some(1_000_000),
            lfs: None,
        };
        let siblings = [
            sib("qwen_image_2.1_Q5_K_M.gguf"),
            sib("qwen_image_2.1_Q8_0.gguf"),
            sib("README.md"),
        ];
        let picked = select_files(&siblings, "q5_k_m").unwrap();
        assert_eq!(picked.shards.len(), 1);
        assert_eq!(picked.shards[0].filename, "qwen_image_2.1_Q5_K_M.gguf");
        assert_eq!(picked.quant, "q5_k_m");
        assert!(!picked.quant_fallback);
    }

    #[test]
    fn unit__select_files__sidecar_heads_never_selected_as_main() {
        // gpt-oss repo shape (verified against ggml-org/gpt-oss-20b-GGUF):
        // eagle3 speculator heads share the BF16/Q8_0 quant tokens with
        // nothing - the ONLY main model is MXFP4. A quant request that
        // only a sidecar carries must fall through, and the smallest-file
        // fallback must also skip sidecars instead of shipping a 1.5 GiB
        // draft head as "the model".
        let sib = |name: &str, bytes: u64| HfSibling {
            rfilename: name.to_string(),
            size: Some(bytes),
            lfs: None,
        };
        let siblings = [
            sib("eagle3-gpt-oss-20b-BF16.gguf", 1_600_000_000),
            sib("eagle3-gpt-oss-20b-Q8_0.gguf", 900_000_000),
            sib("gpt-oss-20b-MXFP4.gguf", 12_000_000_000),
        ];
        // Sidecar-only quant: falls back to the main file, flagged.
        let picked = select_files(&siblings, "bf16").unwrap();
        assert_eq!(picked.shards[0].filename, "gpt-oss-20b-MXFP4.gguf");
        assert!(picked.quant_fallback);
        assert_eq!(picked.quant.to_lowercase(), "mxfp4");
        // No-quant-here fallback: smallest NON-sidecar still wins over
        // the (smaller) Q8_0 eagle3 head.
        let picked = select_files(&siblings, "q4_k_m").unwrap();
        assert_eq!(picked.shards[0].filename, "gpt-oss-20b-MXFP4.gguf");
        // Exact-filename requests are the sanctioned sidecar path (spec
        // pairs pull drafter artifacts this way) - untouched by the filter.
        let picked = select_files(&siblings, "eagle3-gpt-oss-20b-Q8_0.gguf").unwrap();
        assert_eq!(picked.shards[0].filename, "eagle3-gpt-oss-20b-Q8_0.gguf");
        // dflash/dspark draft artifacts + mmproj are sidecars too.
        assert!(is_sidecar_gguf("dflash-Qwen3-8B-Q8_0.gguf"));
        assert!(is_sidecar_gguf("dspark-Qwen3-8B-Q8_0.gguf"));
        assert!(is_sidecar_gguf("mmproj-F16.gguf"));
        assert!(is_sidecar_gguf("sub/dir/eagle3-model-Q8_0.gguf"));
        assert!(!is_sidecar_gguf("gpt-oss-20b-MXFP4.gguf"));
        assert!(!is_sidecar_gguf(
            "BF16/gemma-3-27b-it-BF16-00001-of-00002.gguf"
        ));
    }

    #[test]
    fn unit__quant_tokens__dedups_case_insensitively() {
        let files = ["m.Q8_0.gguf", "m-q8_0.gguf"];
        assert_eq!(quant_tokens(files), ["Q8_0"]);
    }

    #[test]
    fn unit__quant_tokens__double_extension_and_folder_layouts() {
        // Double extension (live: ~200/4346 scanned GGUFs, e.g. Q3_K_S.GGUF.gguf
        // mirror shapes): the trailing `gguf` segment is noise, the segment
        // before it names the quant.
        assert_eq!(
            quant_tokens(["Q4_K_M.GGUF.gguf", "Q3_K_S.GGUF.gguf"]),
            ["Q3_K_S", "Q4_K_M"]
        );
        // Quant named in the parent folder, plain leaf (live: 5/4346 files).
        assert_eq!(quant_tokens(["Q4_K_M/model.gguf"]), ["Q4_K_M"]);
        assert_eq!(quant_tokens(["Q8_0/ggml-model.gguf"]), ["Q8_0"]);
        // Projector folders stay excluded exactly like mmproj leaves.
        assert_eq!(
            quant_tokens(["mmproj/model.gguf", "mmproj-f16.gguf"]),
            Vec::<String>::new()
        );
        // Non-quant folders and tag-tail leaves stay empty.
        assert_eq!(
            quant_tokens([
                "docs/qwen2.5.gguf",
                "model.gguf",
                "Nanbeige4-3B-Thinking.gguf"
            ]),
            Vec::<String>::new()
        );
        // Right-to-left order keeps the trailing segment authoritative.
        assert_eq!(quant_tokens(["model.q4.gguf"]), ["Q4"]);
    }

    #[test]
    fn unit__is_quant_token__grammar_exact_bare_tokens_only() {
        for yes in [
            "q4", "Q4_K_M", "iq4_xs", "f16", "BF16", "fp16", "q8_0_v2", "q4_0_4_4", "tq1_0",
        ] {
            assert!(is_quant_token(yes), "{yes}");
        }
        for no in [
            "qwen",
            "gguf",
            "awq",
            "gptq",
            "int4",
            "8bit",
            "q4.5",
            "qwen_image_2.1",
            "",
        ] {
            assert!(!is_quant_token(no), "{no}");
        }
    }

    #[test]
    fn unit__quant_tokens__no_gguf_files_is_empty() {
        assert_eq!(quant_tokens(["README.md", "config.json"]).len(), 0);
    }

    #[test]
    fn unit__extra_host_matches__exact_and_wildcard_semantics() {
        // Exact pattern: only itself.
        assert!(extra_host_matches(
            "registry.ollama.ai",
            "registry.ollama.ai"
        ));
        assert!(!extra_host_matches(
            "x.registry.ollama.ai",
            "registry.ollama.ai"
        ));
        // Wildcard: any subdomain, apex EXCLUDED (presigned CDN families
        // live on subdomains - the apex is a different, untrusted site).
        assert!(extra_host_matches(
            "blob-store.r2.cloudflarestorage.com",
            "*.r2.cloudflarestorage.com"
        ));
        assert!(!extra_host_matches(
            "r2.cloudflarestorage.com",
            "*.r2.cloudflarestorage.com"
        ));
        assert!(!extra_host_matches(
            "evil.r2.cloudflarestorage.com.attacker.io",
            "*.r2.cloudflarestorage.com"
        ));
        // Suffix without dot boundary must not match.
        assert!(!extra_host_matches(
            "xr2.cloudflarestorage.com",
            "*.r2.cloudflarestorage.com"
        ));
    }

    #[test]
    fn unit__gguf_health_warning__bad_header_names_alternatives() {
        let tmp = tempfile::tempdir().unwrap();
        let bad = tmp.path().join("bad.gguf");
        std::fs::write(&bad, b"not a gguf at all").unwrap();
        let sibs = vec![
            sib("m-Q4_K_M.gguf", 1, None),
            sib("m-Q8_0.gguf", 1, None),
            sib("m-00001-of-00002.gguf", 1, None), // shard: excluded
            sib("README.md", 1, None),             // not gguf: excluded
        ];
        let w = gguf_health_warning(&bad, "o/m", &sibs).expect("warning");
        assert!(w.contains("refuse to load"), "{w}");
        assert!(w.contains("o/m"), "{w}");
        assert!(w.contains("Q4_K_M") && w.contains("Q8_0"), "{w}");
        assert!(!w.contains("README"), "{w}");
    }

    #[test]
    fn unit__gguf_health_warning__valid_header_is_none() {
        // Minimal valid GGUF v3 header with one kv (architecture string).
        let tmp = tempfile::tempdir().unwrap();
        let good = tmp.path().join("good.gguf");
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        let k = "general.architecture";
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        let v = "qwen3";
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
        std::fs::write(&good, b).unwrap();
        assert_eq!(gguf_health_warning(&good, "o/m", &[]), None);
    }

    fn sib(name: &str, size: u64, sha: Option<&str>) -> HfSibling {
        HfSibling {
            rfilename: name.to_string(),
            size: Some(size),
            lfs: sha.map(|s| HfLfs {
                sha256: s.to_string(),
                size: Some(size),
            }),
        }
    }

    fn sibling_json(name: &str, size: u64, sha: &str) -> serde_json::Value {
        serde_json::json!({
            "rfilename": name,
            "size": size,
            "lfs": {"sha256": sha, "size": size, "pointerSize": 135}
        })
    }

    #[test]
    fn unit__quant_token_of__dotted_and_dashed_segments_agree() {
        // Live regression: DevQuasar-style filenames carry the quant in
        // a '.'-separated tail; the old select_files grammar split on
        // '-' only and mis-pulled these as UNKNOWN.
        assert_eq!(
            quant_token_of("amd.instella-moe-16b-a3b-think.f16.gguf.Q2_K.gguf"),
            Some("q2_k".to_string())
        );
        assert_eq!(quant_token_of("m-q4_k_m.gguf"), Some("q4_k_m".to_string()));
        // Shard bases carry no .gguf suffix.
        assert_eq!(quant_token_of("m-q4_k_m"), Some("q4_k_m".to_string()));
        assert_eq!(
            quant_token_of("Model-IQ4_XS.gguf"),
            Some("iq4_xs".to_string())
        );
        assert_eq!(quant_token_of("m-fp16.gguf"), Some("fp16".to_string()));
        assert_eq!(quant_token_of("m-f16.gguf"), Some("f16".to_string()));
        assert_eq!(quant_token_of("m-f32.gguf"), Some("f32".to_string()));
        // Non-quants stay non-quants in both spellings.
        assert_eq!(quant_token_of("nanbeige-16b-base-32k.gguf"), None);
        assert_eq!(quant_token_of("model-heretic.gguf"), None);
        assert_eq!(quant_token_of("model-2025-11.gguf"), None);
        assert_eq!(quant_token_of("mmproj-f16.gguf"), None);
        // `q`-prefixed finetune words need the digit to qualify.
        assert_eq!(quant_token_of("model-quiet.gguf"), None);
    }

    #[test]
    fn unit__quant_token_of__strips_shard_tails() {
        assert_eq!(
            quant_token_of("m-q4_k_m-00001-of-00005.gguf"),
            Some("q4_k_m".to_string())
        );
        // Shard markers only: a real `-of-` word mid-name is not one.
        assert_eq!(strip_shard_tail("m-q4_k_m"), "m-q4_k_m");
        assert_eq!(strip_shard_tail("b-00001-of-00002"), "b");
    }

    #[test]
    fn unit__select_files__dotted_quant_tail__matches_requested_quant() {
        // The exact live shape that regressed: without '.'-splitting the
        // request fell through to the smallest-file fallback with quant
        // UNKNOWN.
        let sibs = vec![
            sib(
                "amd.instella-moe-16b-a3b-think.f16.gguf.Q2_K.gguf",
                6000,
                None,
            ),
            sib(
                "amd.instella-moe-16b-a3b-think.f16.gguf.Q4_K.gguf",
                9000,
                None,
            ),
        ];
        let sel = select_files(&sibs, "q2_k").unwrap();
        assert_eq!(
            sel.shards[0].filename,
            "amd.instella-moe-16b-a3b-think.f16.gguf.Q2_K.gguf"
        );
        assert_eq!(sel.quant, "q2_k");
        assert!(!sel.quant_fallback);
    }

    #[test]
    fn unit__registry_name__strips_gguf_and_lowercases() {
        assert_eq!(
            registry_name("Qwen/Qwen2.5-0.5B-Instruct-GGUF"),
            "qwen2.5-0.5b-instruct"
        );
        assert_eq!(registry_name("ggml-org/Qwen3-0.6B-GGUF"), "qwen3-0.6b");
        assert_eq!(registry_name("a/b"), "b");
    }

    #[test]
    fn unit__parse_target__explicit_repo_with_quant() {
        let t = parse_pull_target("Qwen/Qwen2.5-0.5B-Instruct-GGUF:q8_0").unwrap();
        assert_eq!(t.repo, "Qwen/Qwen2.5-0.5B-Instruct-GGUF");
        assert_eq!(t.quant.as_deref(), Some("Q8_0"));
    }

    #[test]
    fn unit__parse_target__catalog_short_name() {
        let t = parse_pull_target("qwen3-0.6b").unwrap();
        assert_eq!(t.repo, "ggml-org/Qwen3-0.6B-GGUF");
        // The catalog pins the repo, not a quant slot: the GGUF lane
        // applies its default where a slot is actually needed.
        assert_eq!(t.quant, None);
    }

    #[test]
    fn unit__parse_target__untagged_repo_carries_no_slot_and_gates_on_it() {
        // The bypass this pins shut: an explicit `:Q4_K_M` ask on a
        // safetensors repo is a wrong-lane request and must teach, while
        // a plain pull (no slot by parse contract) always passes.
        let plain = parse_pull_target("Qwen/Qwen3-8B-AWQ").unwrap();
        assert_eq!(plain.quant, None);
        safetensors_quant_gate(&plain.repo, plain.quant.as_deref()).unwrap();
        let tagged = parse_pull_target("Qwen/Qwen3-8B-AWQ:q4_k_m").unwrap();
        assert_eq!(tagged.quant.as_deref(), Some("Q4_K_M"));
        let err = safetensors_quant_gate(&tagged.repo, tagged.quant.as_deref()).unwrap_err();
        assert!(err.to_string().contains("ships safetensors as-is"), "{err}");
    }

    #[test]
    fn unit__parse_target__catalog_prefix_resolves() {
        let t = parse_pull_target("qwen3-coder").unwrap();
        assert!(t.repo.starts_with("unsloth/Qwen3-Coder"));
    }

    #[test]
    fn unit__select_files__quant_match_case_insensitive() {
        let sibs = vec![
            sib("model-fp16.gguf", 1000, None),
            sib("model-Q4_K_M.gguf", 400, None),
        ];
        let sel = select_files(&sibs, "q4_k_m").unwrap();
        assert_eq!(sel.shards.len(), 1);
        assert_eq!(sel.shards[0].filename, "model-Q4_K_M.gguf");
        assert!(!sel.quant_fallback);
    }

    #[test]
    fn unit__select_files__same_quant_multiple_singles__largest_wins() {
        // ggml-org layout: dflash/dspark drafters share the quant token
        // with the target. The MODEL is the largest same-quant file.
        let sibs = vec![
            sib("dflash-Qwen3-8B-Q8_0.gguf", 1120, None),
            sib("Qwen3-8B-Q8_0.gguf", 8710, None),
            sib("dspark-Qwen3-8B-Q8_0.gguf", 1200, None),
        ];
        let sel = select_files(&sibs, "Q8_0").unwrap();
        assert_eq!(sel.shards[0].filename, "Qwen3-8B-Q8_0.gguf");
        assert!(!sel.quant_fallback);
    }

    #[test]
    fn unit__select_files__exact_filename_slot__selects_drafter() {
        let sibs = vec![
            sib("dflash-Qwen3-8B-Q8_0.gguf", 1120, None),
            sib("Qwen3-8B-Q8_0.gguf", 8710, None),
        ];
        // The quant slot carrying a .gguf leaf = exact-file request; case
        // and repo-path insensitive.
        let sel = select_files(&sibs, "dflash-qwen3-8b-q8_0.gguf").unwrap();
        assert_eq!(sel.shards[0].filename, "dflash-Qwen3-8B-Q8_0.gguf");
        assert!(!sel.quant_fallback);
        // Display quant = trailing token of the filename, NOT the whole slot.
        assert_eq!(sel.quant, "Q8_0");
        // No such file: named error, no silent fallback.
        let err = select_files(&sibs, "nope.gguf").unwrap_err();
        assert!(err.to_string().contains("no file matching"), "{err}");
    }

    #[test]
    fn unit__draft_aware_name__filename_slot_names_row_by_stem() {
        assert_eq!(
            draft_aware_name("ggml-org/Qwen3-8B-GGUF", Some("dflash-Qwen3-8B-Q8_0.gguf")),
            "dflash-qwen3-8b-q8_0"
        );
        // Quant-style slots keep the repo-tail name.
        assert_eq!(
            draft_aware_name("ggml-org/Qwen3-0.6B-GGUF", Some("Q4_0")),
            "qwen3-0.6b"
        );
        // An untagged target is the plain repo-tail name.
        assert_eq!(
            draft_aware_name("ggml-org/Qwen3-0.6B-GGUF", None),
            "qwen3-0.6b"
        );
        // .litertlm slots name the row by bundle stem: the litert
        // registry alias must equal the store name for request routing.
        assert_eq!(
            draft_aware_name(
                "litert-community/SmolLM2_360M_instruct",
                Some("SmolLM2_360M_instruct.litertlm")
            ),
            "smollm2_360m_instruct"
        );
        assert_eq!(
            draft_aware_name(
                "litert-community/SmolLM2_360M_instruct",
                Some("SmolLM2_360M_instruct.litertlm")
            ),
            draft_aware_name("litert-community/SmolLM2_360M_instruct", Some("IGNORED")),
            "quant slot is ignored for litertlm bundles (one bundle per row)"
        );
    }

    #[test]
    fn unit__select_files__shard_set_enumerated_in_order() {
        let sibs = vec![
            sib("big-q4_k_m-00002-of-00002.gguf", 700, None),
            sib("big-q4_k_m-00001-of-00002.gguf", 700, None),
            sib("big-q8_0.gguf", 1200, None),
        ];
        let sel = select_files(&sibs, "Q4_K_M").unwrap();
        assert_eq!(sel.shards.len(), 2, "both shards queued");
        assert_eq!(sel.shards[0].filename, "big-q4_k_m-00001-of-00002.gguf");
        assert_eq!(sel.shards[1].filename, "big-q4_k_m-00002-of-00002.gguf");
    }

    #[test]
    fn unit__select_files__mmproj_detected() {
        let sibs = vec![
            sib("model-q4_k_m.gguf", 400, None),
            sib("mmproj-model-f16.gguf", 50, None),
            sib("mmproj-model-q8_0.gguf", 30, None),
        ];
        let sel = select_files(&sibs, "Q4_K_M").unwrap();
        assert_eq!(
            sel.mmproj.as_ref().unwrap().filename,
            "mmproj-model-q8_0.gguf"
        );
    }

    #[test]
    fn unit__select_files__default_quant_fallback_smallest() {
        let sibs = vec![
            sib("model-q8_0.gguf", 900, None),
            sib("model-q3_k_m.gguf", 300, None),
        ];
        let sel = select_files(&sibs, "Q4_K_M").unwrap();
        assert!(sel.quant_fallback);
        assert_eq!(sel.quant, "Q3_K_M");
        assert_eq!(sel.shards[0].filename, "model-q3_k_m.gguf");
    }

    #[test]
    fn unit__select_files__no_gguf__named_error() {
        let sibs = vec![sib("README.md", 10, None)];
        let err = select_files(&sibs, "Q4_K_M").unwrap_err();
        assert!(err.to_string().contains("no .gguf"));
    }

    #[test]
    fn unit__est_params__sane_order_of_magnitude() {
        // 0.5B-class Q4_K_M file ~ 400 MiB
        let p = est_params(400 * 1024 * 1024, "Q4_K_M");
        assert!(p > 0.3 && p < 1.2, "got {p}B");
    }

    #[test]
    fn unit__allowlist__known_hosts_only() {
        assert!(is_allowed_download_host("huggingface.co"));
        assert!(is_allowed_download_host("cdn-lfs.huggingface.co"));
        assert!(is_allowed_download_host("cas-bridge.xethub.hf.co"));
        assert!(is_allowed_download_host("transfer.xethub.hf.co"));
        assert!(!is_allowed_download_host("evil.example.com"));
        assert!(!is_allowed_download_host("huggingface.co.evil.com"));
    }

    // ------------------------------------------------------------------
    // wiremock integration
    // ------------------------------------------------------------------

    fn payload(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    /// Minimal valid GGUF v3 file (header + one string kv) - passes
    /// `gguf::read_metadata_file`.
    fn gguf_bytes() -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        b.extend_from_slice(&1u64.to_le_bytes()); // kv count
        let k = "general.architecture";
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&8u32.to_le_bytes()); // string type
        let v = "qwen3";
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
        b
    }

    #[test]
    fn unit__safetensors_index_files__resolves_refs_relative_to_the_index() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let index = root.join("diffusion_pytorch_model.safetensors.index.json");
        let body = r#"{"metadata": {"total_size": 1}, "weight_map": {
            "dit.0": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "dit.1": "nested/diffusion_pytorch_model-00002-of-00002.safetensors"}}"#;
        std::fs::write(&index, body).unwrap();
        let files = safetensors_index_files(&index).expect("index parses");
        assert_eq!(files.len(), 3);
        assert!(files.contains(&index));
        assert!(
            files.contains(&root.join("nested/diffusion_pytorch_model-00002-of-00002.safetensors"))
        );
        assert!(files.contains(&root.join("diffusion_pytorch_model-00001-of-00002.safetensors")));
        // An absolute reference is untrusted input: refuse to act on
        // the set at all (sd.cpp would honor it; the gateway only
        // installs repo-relative shards).
        std::fs::write(&index, r#"{"weight_map": {"dit.0": "/etc/passwd"}}"#).unwrap();
        assert!(safetensors_index_files(&index).is_none());
        // Garbage stays None.
        std::fs::write(&index, b"not json").unwrap();
        assert!(safetensors_index_files(&index).is_none());
    }

    #[test]
    fn unit__model_file_intact__index_rows_verify_the_whole_set() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let index = root.join("set.index.json");
        let body = r#"{"weight_map": {"a": "shard-1.safetensors", "b": "shard-2.safetensors"}}"#;
        std::fs::write(&index, body).unwrap();
        std::fs::write(root.join("shard-1.safetensors"), vec![0u8; 1000]).unwrap();
        std::fs::write(root.join("shard-2.safetensors"), vec![0u8; 2000]).unwrap();
        let total = body.len() as u64 + 1000 + 2000;
        let row = |bytes: u64| {
            seed_row(
                "s2v",
                "Wan-AI/Wan2.2-S2V-14B",
                "-",
                index.to_str().unwrap(),
                bytes,
                2,
            )
        };
        assert!(model_file_intact(&row(total)));
        // Recorded total disagrees (truncated shard / stale row).
        assert!(!model_file_intact(&row(total - 1)));
        // A missing referenced shard breaks the set.
        std::fs::remove_file(root.join("shard-2.safetensors")).unwrap();
        assert!(!model_file_intact(&row(total)));
    }

    #[test]
    fn unit__prune_replaced__index_rows_remove_the_whole_set() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let index = root.join("set.index.json");
        let body = r#"{"weight_map": {"a": "shard-1.safetensors", "b": "shard-2.safetensors"}}"#;
        std::fs::write(&index, body).unwrap();
        let shard1 = root.join("shard-1.safetensors");
        let shard2 = root.join("shard-2.safetensors");
        std::fs::write(&shard1, vec![0u8; 10]).unwrap();
        std::fs::write(&shard2, vec![0u8; 20]).unwrap();
        let row = seed_row(
            "s2v",
            "Wan-AI/Wan2.2-S2V-14B",
            "-",
            index.to_str().unwrap(),
            (body.len() + 30) as u64,
            2,
        );
        prune_replaced("s2v", &row, &[], "replaced by a newer release");
        assert!(!index.exists());
        assert!(!shard1.exists());
        assert!(!shard2.exists());
    }

    fn seed_row(
        name: &str,
        repo: &str,
        quant: &str,
        path: &str,
        bytes: u64,
        shards: i64,
    ) -> ModelRow {
        ModelRow {
            name: name.to_string(),
            repo: repo.to_string(),
            quant: quant.to_string(),
            path: path.to_string(),
            bytes: i64::try_from(bytes).unwrap_or(i64::MAX),
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    #[test]
    fn unit__flip_guard__format_flip_refused_until_forced() {
        let tmp = tempfile::tempdir().unwrap();
        let dir_row = seed_row("m", "r", "BF16", tmp.path().to_str().unwrap(), 1, 1);
        let gguf = tmp.path().join("m.gguf");
        std::fs::write(&gguf, b"x").unwrap();
        let gguf_row = seed_row("m", "r", "Q4_K_M", gguf.to_str().unwrap(), 1, 1);

        // GGUF pull over a safetensors dir: refused, names both
        // formats, teaches --force (the 2026-09-17 short-name incident).
        let err = flip_guard("m", Some(&dir_row), false, false).expect_err("flip refused");
        let msg = format!("{err:#}");
        assert!(msg.contains("safetensors directory"), "{msg}");
        assert!(msg.contains("--force"), "{msg}");

        // Reverse direction: safetensors pull over a GGUF row.
        let err = flip_guard("m", Some(&gguf_row), true, false).expect_err("flip refused");
        assert!(format!("{err:#}").contains("a GGUF"), "{err:#}");

        // Same format, forced flip, and a fresh name all pass.
        assert!(flip_guard("m", Some(&dir_row), true, false).is_ok());
        assert!(flip_guard("m", Some(&dir_row), false, true).is_ok());
        assert!(flip_guard("m", None, false, false).is_ok());
    }

    #[test]
    fn unit__repull_gate__diffusion_family_row_without_set_is_a_component_repair() {
        let tmp = tempfile::tempdir().unwrap();
        // Valid kvless component GGUF at the recorded size (the intact
        // container shape from the truth-table pin).
        let mut kvless = b"GGUF".to_vec();
        kvless.extend_from_slice(&3u32.to_le_bytes());
        kvless.extend_from_slice(&297u64.to_le_bytes());
        kvless.extend_from_slice(&0u64.to_le_bytes());
        let dit = tmp.path().join("dit.gguf");
        std::fs::write(&dit, &kvless).unwrap();
        let dit = dit.to_str().unwrap();

        // Known family, set NEVER attached (row predates the
        // component pull): Present would strand a 4.6 GiB DiT that can
        // never boot - the gate must escalate to component repair.
        let row = seed_row(
            "qwen-image-2.1",
            "abenzerps/Qwen-Image-2.1-GGUF",
            "Q4_K_M",
            dit,
            kvless.len() as u64,
            1,
        );
        assert!(matches!(
            repull_gate(
                Some(&row),
                "qwen-image-2.1",
                &row.repo,
                "Q4_K_M",
                None,
                false
            ),
            Repull::DeltaComponents
        ));

        // Unknown-family GGUF with no set is a plain present model -
        // no repair exists to run.
        let text = seed_row("m", "some/repo", "Q4_K_M", dit, kvless.len() as u64, 1);
        assert!(matches!(
            repull_gate(Some(&text), "m", &text.repo, "Q4_K_M", None, false),
            Repull::Present(_)
        ));
    }

    #[test]
    fn unit__model_file_intact__truth_table() {
        let tmp = tempfile::tempdir().unwrap();
        let good = tmp.path().join("good.gguf");
        let content = gguf_bytes();
        std::fs::write(&good, &content).unwrap();
        let row = |path: &str, bytes: u64, shards: i64| {
            seed_row("m", "o/r", "Q4_K_M", path, bytes, shards)
        };

        // Exact length + parseable header.
        assert!(model_file_intact(&row(
            good.to_str().unwrap(),
            content.len() as u64,
            1
        )));
        // Recorded length disagrees (truncation/corruption).
        assert!(!model_file_intact(&row(good.to_str().unwrap(), 5, 1)));
        // Missing file.
        assert!(!model_file_intact(&row(
            tmp.path().join("nope.gguf").to_str().unwrap(),
            0,
            1
        )));
        // Garbage header at the "right" length.
        let bad = tmp.path().join("bad.gguf");
        std::fs::write(&bad, vec![0u8; content.len()]).unwrap();
        assert!(!model_file_intact(&row(
            bad.to_str().unwrap(),
            content.len() as u64,
            1
        )));
        // Diffusion component GGUF (0 KVs, valid container): the
        // "missing general.architecture" parse still proves the
        // container walked clean - intact, or every re-pull would
        // prune + redownload a sound 4.6 GiB DiT forever.
        let mut kvless = b"GGUF".to_vec();
        kvless.extend_from_slice(&3u32.to_le_bytes());
        kvless.extend_from_slice(&297u64.to_le_bytes());
        kvless.extend_from_slice(&0u64.to_le_bytes());
        let dit = tmp.path().join("dit.gguf");
        std::fs::write(&dit, &kvless).unwrap();
        assert!(model_file_intact(&row(
            dit.to_str().unwrap(),
            kvless.len() as u64,
            1
        )));
        // Sharded: header-only check on the launch shard (bytes is a SUM
        // across files, never any single file's length).
        assert!(model_file_intact(&row(good.to_str().unwrap(), 999_999, 2)));
        assert!(!model_file_intact(&row(bad.to_str().unwrap(), 8, 2)));
    }

    #[tokio::test]
    async fn integration__repull__already_present_skips_download() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        // Intact on-disk state: valid GGUF at the canonical leaf + a store
        // row whose repo/quant match what select_files would choose.
        let content = gguf_bytes();
        let sha = payload(&content);
        let leaf = dirs.models_dir().join("r-q4_k_m.gguf");
        std::fs::write(&leaf, &content).unwrap();
        let row = seed_row(
            "r",
            "o/r",
            "Q4_K_M",
            &leaf.display().to_string(),
            content.len() as u64,
            1,
        );
        Store::open(&dirs).unwrap().upsert_model(&row).unwrap();
        // Stale partials from an interrupted attempt are garbage once the
        // final leaf verifies - the fast path sweeps them.
        std::fs::write(dirs.models_dir().join("r-q4_k_m.gguf.part"), b"junk").unwrap();
        std::fs::write(dirs.models_dir().join("r-q4_k_m.gguf.part.progress"), b"{}").unwrap();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r-q4_k_m.gguf", content.len() as u64, &sha) ]
            })))
            .mount(&api)
            .await;
        // Download server with ZERO mocks: any download attempt would 404
        // and fail the pull - the fast path must not touch it at all.
        let dl = MockServer::start().await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let outcome = puller.pull("o/r").await.unwrap();

        assert!(outcome.already_present, "gate must short-circuit");
        assert_eq!(outcome.row.path, leaf.display().to_string());
        assert!(
            dl.received_requests().await.unwrap_or_default().is_empty(),
            "fast path must not fetch a single download byte"
        );
        assert!(!dirs.models_dir().join("r-q4_k_m.gguf.part").exists());
        assert!(
            !dirs
                .models_dir()
                .join("r-q4_k_m.gguf.part.progress")
                .exists()
        );
        // Store row NOT clobbered by a re-derived slug twin.
        assert_eq!(
            Store::open(&dirs)
                .unwrap()
                .get_model("r")
                .unwrap()
                .unwrap()
                .path,
            leaf.display().to_string()
        );
    }

    #[tokio::test]
    async fn integration__repull__self_heal_replaces_corrupt_leaf() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        // Store row points at a truncated file: integrity fails, so the
        // pull must clear the dead leaf and land the fresh download on
        // the CANONICAL filename - not the owner--repo--leaf slug.
        let content = b"fresh-bytes-here".to_vec();
        let sha = payload(&content);
        let leaf = dirs.models_dir().join("r-q4_k_m.gguf");
        std::fs::write(&leaf, b"junk").unwrap();
        let row = seed_row(
            "r",
            "o/r",
            "Q4_K_M",
            &leaf.display().to_string(),
            content.len() as u64,
            1,
        );
        Store::open(&dirs).unwrap().upsert_model(&row).unwrap();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r-q4_k_m.gguf", content.len() as u64, &sha) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r-q4_k_m.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(content.clone()))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let outcome = puller.pull("o/r").await.unwrap();

        assert!(!outcome.already_present);
        assert_eq!(
            outcome.row.path,
            leaf.display().to_string(),
            "fresh download must land on the canonical leaf"
        );
        assert_eq!(std::fs::read(&leaf).unwrap(), content);
        assert!(
            !dirs.models_dir().join("o--r--r-q4_k_m.gguf").exists(),
            "no collision-slug twin"
        );
        // Row healed: byte count matches the fresh file.
        assert_eq!(
            Store::open(&dirs)
                .unwrap()
                .get_model("r")
                .unwrap()
                .unwrap()
                .bytes,
            i64::try_from(content.len()).unwrap()
        );
    }

    #[test]
    fn unit__shard_set__derives_all_leaves_and_rejects_non_shard() {
        let set = shard_set("/m/big-q4_k_m-00001-of-00003.gguf", 3).unwrap();
        assert_eq!(
            set,
            vec![
                std::path::PathBuf::from("/m/big-q4_k_m-00001-of-00003.gguf"),
                std::path::PathBuf::from("/m/big-q4_k_m-00002-of-00003.gguf"),
                std::path::PathBuf::from("/m/big-q4_k_m-00003-of-00003.gguf"),
            ]
        );
        // A single-file name does not follow the shard pattern.
        assert!(shard_set("/m/big-q4_k_m.gguf", 2).is_none());
    }

    #[tokio::test]
    async fn integration__requant__downloads_new_and_prunes_old() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        let q4 = b"q4-bytes".to_vec();
        let q8 = gguf_bytes();
        let q4_leaf = dirs.models_dir().join("r-q4_k_m.gguf");
        std::fs::write(&q4_leaf, &q4).unwrap();
        let row = seed_row(
            "r",
            "o/r",
            "Q4_K_M",
            &q4_leaf.display().to_string(),
            q4.len() as u64,
            1,
        );
        Store::open(&dirs).unwrap().upsert_model(&row).unwrap();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [
                    sibling_json("r-q4_k_m.gguf", q4.len() as u64, &payload(&q4)),
                    sibling_json("r-q8_0.gguf", q8.len() as u64, &payload(&q8)),
                ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r-q8_0.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(q8.clone()))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let outcome = puller.pull("o/r:Q8_0").await.unwrap();

        assert!(!outcome.already_present);
        assert_eq!(outcome.row.quant, "Q8_0");
        assert!(dirs.models_dir().join("r-q8_0.gguf").is_file());
        assert!(
            !q4_leaf.exists(),
            "superseded quant file must be pruned, not orphaned"
        );
    }

    #[tokio::test]
    async fn integration__repull__upstream_sha_change_replaces_canonically() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        // Recorded sha is the OLD revision; the API now lists a different
        // sha under the same filename - the pull must replace the leaf in
        // place (canonical landing), not slug-disambiguate.
        let old_content = gguf_bytes();
        let new_content = b"new-revision-bytes".to_vec();
        let old_sha = payload(&old_content);
        let new_sha = payload(&new_content);
        let leaf = dirs.models_dir().join("r-q4_k_m.gguf");
        std::fs::write(&leaf, &old_content).unwrap();
        let row = seed_row(
            "r",
            "o/r",
            "Q4_K_M",
            &leaf.display().to_string(),
            old_content.len() as u64,
            1,
        );
        let mut row = row;
        row.sha256 = Some(old_sha);
        Store::open(&dirs).unwrap().upsert_model(&row).unwrap();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r-q4_k_m.gguf", new_content.len() as u64, &new_sha) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r-q4_k_m.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(new_content.clone()))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let outcome = puller.pull("o/r").await.unwrap();

        assert!(!outcome.already_present);
        assert_eq!(
            outcome.row.path,
            leaf.display().to_string(),
            "replacement must land on the canonical leaf"
        );
        assert_eq!(std::fs::read(&leaf).unwrap(), new_content);
        assert!(
            !dirs.models_dir().join("o--r--r-q4_k_m.gguf").exists(),
            "no collision-slug twin"
        );
        assert_eq!(
            Store::open(&dirs)
                .unwrap()
                .get_model("r")
                .unwrap()
                .unwrap()
                .sha256
                .as_deref(),
            Some(new_sha.as_str()),
            "row records the new revision"
        );
    }

    #[tokio::test]
    async fn integration__repull__delta_mmproj_downloads_only_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        // Intact model on disk (sha matches the API); the repo now also
        // ships a projector. Only the sidecar may move.
        let model = gguf_bytes();
        let model_sha = payload(&model);
        let mm = b"mmproj-bytes".to_vec();
        let mm_sha = payload(&mm);
        let leaf = dirs.models_dir().join("r-q4_k_m.gguf");
        std::fs::write(&leaf, &model).unwrap();
        let row = seed_row(
            "r",
            "o/r",
            "Q4_K_M",
            &leaf.display().to_string(),
            model.len() as u64,
            1,
        );
        let mut row = row;
        row.sha256 = Some(model_sha.clone());
        Store::open(&dirs).unwrap().upsert_model(&row).unwrap();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [
                    sibling_json("r-q4_k_m.gguf", model.len() as u64, &model_sha),
                    sibling_json("mmproj-r-f16.gguf", mm.len() as u64, &mm_sha),
                ]
            })))
            .mount(&api)
            .await;
        // ONLY the sidecar endpoint is mounted: a model re-fetch would
        // 404 and fail the pull.
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/mmproj-r-f16.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(mm.clone()))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let outcome = puller.pull("o/r").await.unwrap();

        assert!(!outcome.already_present, "sidecar bytes did move");
        assert_eq!(
            outcome.row.mmproj_path.as_deref(),
            Some(
                dirs.models_dir()
                    .join("mmproj-r-f16.gguf")
                    .display()
                    .to_string()
                    .as_str()
            ),
            "row gains the sidecar"
        );
        assert_eq!(std::fs::read(&leaf).unwrap(), model, "model file untouched");
        assert_eq!(
            std::fs::read(dirs.models_dir().join("mmproj-r-f16.gguf")).unwrap(),
            mm
        );
        let model_hits = dl
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|rq| rq.url.path().ends_with("r-q4_k_m.gguf"))
            .count();
        assert_eq!(model_hits, 0, "model must not be re-downloaded");
    }

    #[tokio::test]
    async fn integration__pull_single_file__downloads_verifies_stores() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        let content = b"gguf-bytes-here".to_vec();
        let sha = payload(&content);
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/owner/m-repo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "owner/m-repo",
                "siblings": [ sibling_json("m-repo-q4_k_m.gguf", content.len() as u64, &sha) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/owner/m-repo/resolve/main/m-repo-q4_k_m.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(content.clone()))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![
                api.uri().trim_start_matches("http://").to_string(),
                dl.uri().trim_start_matches("http://").to_string(),
            ],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let row = puller.pull("owner/m-repo:Q4_K_M").await.unwrap().row;

        assert_eq!(row.name, "m-repo");
        assert_eq!(row.quant, "Q4_K_M");
        assert_eq!(
            row.license, None,
            "no cardData upstream means no licence on record"
        );
        let path = Path::new(&row.path);
        assert!(path.exists(), "file must land at stable path");
        assert_eq!(std::fs::read(path).unwrap(), content);
        assert!(!Path::new(&format!("{}.part", row.path)).exists());

        let store = Store::open(&dirs).unwrap();
        assert_eq!(store.get_model("m-repo").unwrap().unwrap().quant, "Q4_K_M");
    }

    #[test]
    fn unit__hf_model_info__card_data_license_decoded_and_unknown_fields_tolerated() {
        let json =
            r#"{"id":"o/m","siblings":[],"cardData":{"license":"apache-2.0","tags":["gguf"]}}"#;
        let info: HfModelInfo = serde_json::from_str(json).unwrap();
        assert_eq!(
            info.card_data.as_ref().and_then(|c| c.license.clone()),
            Some("apache-2.0".to_string()),
            "cardData.license must decode alongside unrelated card fields"
        );
        let bare: HfModelInfo = serde_json::from_str(r#"{"id":"o/m"}"#).unwrap();
        assert!(bare.card_data.is_none(), "absent cardData stays absent");
    }

    /// Ladder default for the search SIZE drill: `Q4_K_M` first among
    /// all candidates; a filter family restricts inside itself; a
    /// ladder miss falls back to the alphabetically-first candidate
    /// (never None while candidates exist); the candidate's own casing
    /// is what comes back.
    #[test]
    fn unit__default_quant_token__ladder_family_alpha_fallback_and_case() {
        let toks = |s: &[&str]| s.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(
            default_quant_token(&toks(&["Q8_0", "Q4_K_M", "Q3_K_S"])),
            Some("Q4_K_M".to_string())
        );
        assert_eq!(
            default_quant_token(&toks(&["Q3_K_S", "Q3_K_M", "IQ3_XS"])),
            Some("Q3_K_M".to_string())
        );
        assert_eq!(
            default_quant_token(&toks(&["IQ3_XS", "Q3_K_L"])),
            Some("Q3_K_L".to_string())
        );
        assert_eq!(
            default_quant_token(&toks(&["TQ1_0", "IQ2_XXS"])),
            Some("IQ2_XXS".to_string())
        );
        assert_eq!(
            default_quant_token(&toks(&["q4_k_m"])),
            Some("q4_k_m".to_string())
        );
        assert_eq!(default_quant_token(&Vec::<String>::new()), None);
    }

    /// The depth fields `search --repo` reads off the single-repo
    /// endpoint must decode alongside cardData - and stay optional so
    /// the pull path keeps tolerating payloads without them.
    #[test]
    fn unit__hf_model_info__depth_fields_decode_and_default_when_absent() {
        let json = r#"{
            "id": "o/m",
            "siblings": [{"rfilename": "m-q4_k_m.gguf"}],
            "cardData": {"license": "apache-2.0"},
            "downloads": 3621301,
            "likes": 1630,
            "tags": ["gguf", "moe"],
            "lastModified": "2026-11-23T12:00:00Z",
            "usedStorage": 268435456000,
            "safetensors": {"parameters": {"F16": 1000}, "total": 1000},
            "config": {"architectures": ["Inkling2ForCausalLM"], "model_type": "inkling2_loop"}
        }"#;
        let info: HfModelInfo = serde_json::from_str(json).unwrap();
        assert_eq!(info.downloads, Some(3_621_301));
        assert_eq!(info.likes, Some(1_630));
        assert_eq!(info.tags, vec!["gguf".to_string(), "moe".to_string()]);
        assert_eq!(
            info.last_modified.as_deref(),
            Some("2026-11-23T12:00:00Z"),
            "lastModified decodes into last_modified"
        );
        assert_eq!(
            info.used_storage,
            Some(268_435_456_000),
            "usedStorage decodes into used_storage"
        );
        assert_eq!(
            info.safetensors.as_ref().and_then(|s| s.total),
            Some(1000),
            "safetensors parameter count rides along for safetensors repos"
        );
        assert_eq!(
            info.config
                .as_ref()
                .and_then(super::HfConfigSummary::arch_hint),
            Some("inkling2_loop".to_string()),
            "model_type outranks architectures in the arch ladder"
        );

        // Pre-depth payloads (the shape pull has always consumed) must
        // keep decoding with the new fields at their defaults.
        let bare: HfModelInfo = serde_json::from_str(r#"{"id":"o/m"}"#).unwrap();
        assert!(bare.downloads.is_none() && bare.likes.is_none());
        assert_eq!(bare.tags, Vec::<String>::new());
        assert!(bare.last_modified.is_none() && bare.used_storage.is_none());
        assert!(bare.safetensors.is_none() && bare.config.is_none());
    }

    #[tokio::test]
    async fn integration__pull_single_file__captures_card_license() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        let content = b"gguf-bytes-here".to_vec();
        let sha = payload(&content);
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/owner/licensed"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "owner/licensed",
                "siblings": [ sibling_json("licensed-q4_k_m.gguf", content.len() as u64, &sha) ],
                "cardData": { "license": "apache-2.0" }
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/owner/licensed/resolve/main/licensed-q4_k_m.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(content.clone()))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![
                api.uri().trim_start_matches("http://").to_string(),
                dl.uri().trim_start_matches("http://").to_string(),
            ],
        )
        .unwrap();
        let puller = Puller {
            dirs,
            client,
            bus: EventBus::default(),
            force: false,
        };
        let row = puller.pull("owner/licensed:Q4_K_M").await.unwrap().row;
        assert_eq!(
            row.license.as_deref(),
            Some("apache-2.0"),
            "the model card licence must land in the stored row"
        );
    }

    #[tokio::test]
    async fn integration__pull_rowless_repull__reuses_byte_exact_leaf_without_download() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        let content = b"gguf-bytes-here".to_vec();
        let sha = payload(&content);
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/owner/m-repo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "owner/m-repo",
                "siblings": [ sibling_json("m-repo-q4_k_m.gguf", content.len() as u64, &sha) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        // Exactly ONE blob transfer serves both pulls: the row-less
        // re-pull must reuse the byte-exact leaf, not re-download it
        // (the 4.6 GiB incident class).
        let dl_guard = Mock::given(method("GET"))
            .and(path("/owner/m-repo/resolve/main/m-repo-q4_k_m.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(content.clone()))
            .expect(1)
            .mount_as_scoped(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![
                api.uri().trim_start_matches("http://").to_string(),
                dl.uri().trim_start_matches("http://").to_string(),
            ],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let first = puller.pull("owner/m-repo:Q4_K_M").await.unwrap().row;
        let leaf = PathBuf::from(&first.path);

        // Row-less re-pull: the store forgets the model (the gate's
        // Present-branch is unreachable) but the file stays byte-exact
        // on disk - the main download path must adopt it.
        Store::open(&dirs).unwrap().delete_model("m-repo").unwrap();
        let stale_part = dirs
            .models_dir()
            .join(leaf.file_name().unwrap().to_string_lossy().as_ref());
        let stale_part = stale_part.with_extension("gguf.part");
        std::fs::write(&stale_part, b"stale-interrupted-attempt").unwrap();
        let second = puller.pull("owner/m-repo:Q4_K_M").await.unwrap().row;

        assert_eq!(second.path, first.path, "row re-records the same leaf");
        assert_eq!(std::fs::read(&leaf).unwrap(), content);
        assert!(
            !Path::new(&format!("{}.part", leaf.display())).exists(),
            "stale partial swept on reuse"
        );
        // The scoped guard asserts `expect(1)` when dropped - exactly one
        // blob transfer across BOTH pulls.
        drop(dl_guard);
    }

    #[tokio::test]
    async fn integration__pull_sha_mismatch__partial_deleted_and_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let content = b"corrupt-me".to_vec();
        let wrong_sha = payload(b"something-else");
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r-q4_k_m.gguf", content.len() as u64, &wrong_sha) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r-q4_k_m.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(content))
            .mount(&dl)
            .await;
        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let err = puller.pull("o/r").await.unwrap_err();
        assert!(err.to_string().contains("sha256 mismatch"), "{err}");
        assert!(
            dirs.models_dir().read_dir().unwrap().count() == 0,
            "no partial left behind"
        );
        assert_eq!(Store::open(&dirs).unwrap().list_models().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn integration__resume_from_part_file__range_and_append() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let full = b"0123456789abcdef".to_vec();
        let sha = payload(&full);
        let prefix = &full[..8];

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r-q4_k_m.gguf", full.len() as u64, &sha) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r-q4_k_m.gguf"))
            .and(wiremock::matchers::header("Range", "bytes=8-"))
            .respond_with(
                ResponseTemplate::new(206)
                    .insert_header("Content-Range", "bytes 8-15/16")
                    .set_body_bytes(full[8..].to_vec()),
            )
            .mount(&dl)
            .await;

        // Pre-existing partial.
        std::fs::write(dirs.models_dir().join("r-q4_k_m.gguf.part"), prefix).unwrap();

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs,
            client,
            bus: EventBus::default(),
            force: false,
        };
        let row = puller.pull("o/r").await.unwrap().row;
        let got = std::fs::read(&row.path).unwrap();
        assert_eq!(got, full, "resumed file must equal full content");
    }

    #[tokio::test]
    async fn integration__resume_full_length_part__restarts_from_zero() {
        // A `.part` already at the expected size is a sparse parallel-lane
        // artifact (or a stale size): `bytes=have-` would 416. The classic
        // lane must restart from zero instead of Range-requesting at EOF.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let full = b"0123456789abcdef".to_vec();
        let sha = payload(&full);

        let dl = MockServer::start().await;
        // Any Range request answers 416 (what a real server does at EOF);
        // the plain GET serves the whole body.
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r.gguf"))
            .and(wiremock::matchers::header_exists("Range"))
            .respond_with(ResponseTemplate::new(416))
            .mount(&dl)
            .await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(full.clone()))
            .mount(&dl)
            .await;

        let dest = dirs.models_dir().join("r.gguf");
        std::fs::write(dirs.models_dir().join("r.gguf.part"), [0xAA; 16]).unwrap();

        let client =
            HfClient::with_bases(&dl.uri(), &dl.uri(), None, vec![host_of(&dl.uri())]).unwrap();
        let url: reqwest::Url = format!("{}/o/r/resolve/main/r.gguf", dl.uri())
            .parse()
            .unwrap();
        let plan = FilePlan {
            filename: "r.gguf".into(),
            bytes: 16,
            sha256: Some(sha),
        };
        let n = client
            .download_to(url, &plan, &dest, &mut |_, _| {})
            .await
            .unwrap();
        assert_eq!(n, 16);
        assert_eq!(std::fs::read(&dest).unwrap(), full);
        assert!(
            !dirs.models_dir().join("r.gguf.part").exists(),
            "no partial left"
        );
    }

    #[tokio::test]
    async fn integration__download_speed_limit__paces_the_classic_lane() {
        // A 3.5 KiB body at a 1000 B/s cap: the 1 s burst absorbs the
        // first 1000 bytes, the remaining 2500 owe 2.5 s. The capped
        // download must take at least ~2.2 s (CI jitter margin) while
        // the identical uncapped download finishes fast and the file
        // lands byte-identical either way.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let full = vec![0x5Au8; 3500];
        let sha = payload(&full);

        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(full.clone()))
            .mount(&dl)
            .await;

        let make_client = |limit: f64| {
            HfClient::with_bases(&dl.uri(), &dl.uri(), None, vec![host_of(&dl.uri())])
                .unwrap()
                .with_download_speed_limit(limit)
        };
        let url = |server: &MockServer| -> reqwest::Url {
            format!("{}/o/r/resolve/main/r.gguf", server.uri())
                .parse()
                .unwrap()
        };
        let plan = FilePlan {
            filename: "r.gguf".into(),
            bytes: full.len() as u64,
            sha256: Some(sha),
        };

        // Control: uncapped finishes well inside the paced floor.
        let control_dest = dirs.models_dir().join("control.gguf");
        let control_plan = FilePlan {
            filename: "control.gguf".into(),
            ..plan.clone()
        };
        let t0 = std::time::Instant::now();
        let n = make_client(0.0)
            .download_to(url(&dl), &control_plan, &control_dest, &mut |_, _| {})
            .await
            .unwrap();
        let control_elapsed = t0.elapsed();
        assert_eq!(n, full.len() as u64);
        assert_eq!(std::fs::read(&control_dest).unwrap(), full);

        // Capped at 0.001 MB/s = 1000 B/s.
        let dest = dirs.models_dir().join("r.gguf");
        let t0 = std::time::Instant::now();
        let n = make_client(0.001)
            .download_to(url(&dl), &plan, &dest, &mut |_, _| {})
            .await
            .unwrap();
        let paced_elapsed = t0.elapsed();
        assert_eq!(n, full.len() as u64, "cap paces, never truncates");
        assert_eq!(std::fs::read(&dest).unwrap(), full);

        assert!(
            paced_elapsed.as_millis() >= 2_200,
            "capped pull must sleep the deficit, took {paced_elapsed:?}"
        );
        assert!(
            control_elapsed.as_millis() < 2_200,
            "uncapped control must stay fast, took {control_elapsed:?}"
        );
    }

    #[tokio::test]
    async fn integration__redirect_to_non_allowlisted_host__blocked() {
        let api = MockServer::start().await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r.gguf", 4, &payload(b"abcd")) ]
            })))
            .mount(&api)
            .await;
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r.gguf"))
            .respond_with(
                ResponseTemplate::new(302)
                    .insert_header("Location", "http://evil.example.com/exfil"),
            )
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let plan = FilePlan {
            filename: "r.gguf".into(),
            bytes: 4,
            sha256: None,
        };
        let err = client
            .download_file("o/r", &plan, Path::new("/tmp/never-r.gguf"), |_, _| {})
            .await
            .unwrap_err();
        let chain = format!("{err:#}");
        assert!(chain.contains("evil.example.com"), "{chain}");
    }

    #[tokio::test]
    async fn integration__token_only_on_first_party_host() {
        // huggingface-mock redirects to cdn-mock; assert token arrives at
        // neither the CDN nor leaks via any second hop.
        let first = MockServer::start().await;
        let cdn = MockServer::start().await;
        let body = b"tok".to_vec();
        Mock::given(method("GET"))
            .and(path("/api/models/o/r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("r.gguf", 3, &payload(&body)) ]
            })))
            .mount(&first)
            .await;
        // First-party download hop redirects to CDN.
        Mock::given(method("GET"))
            .and(path("/o/r/resolve/main/r.gguf"))
            .respond_with(
                ResponseTemplate::new(302)
                    .insert_header("Location", format!("{}/lfs/r.gguf", cdn.uri())),
            )
            .expect(1)
            .mount(&first)
            .await;
        Mock::given(method("GET"))
            .and(path("/lfs/r.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(body.clone()))
            .expect(1)
            .mount(&cdn)
            .await;

        let client = HfClient::with_bases(
            &first.uri(),
            &first.uri(),
            Some("SECRET-TOKEN".into()),
            vec![host_of(&first.uri()), host_of(&cdn.uri())],
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("r.gguf");
        let plan = FilePlan {
            filename: "r.gguf".into(),
            bytes: 3,
            sha256: Some(payload(&body.clone())),
        };
        client
            .download_file("o/r", &plan, &dest, |_, _| {})
            .await
            .unwrap();

        // Inspect what the CDN actually received.
        let requests = cdn.received_requests().await.unwrap();
        let cdn_req = requests
            .iter()
            .find(|r| r.url.path() == "/lfs/r.gguf")
            .expect("cdn hit");
        assert!(
            cdn_req.headers.get("authorization").is_none(),
            "token must NEVER reach a CDN host"
        );
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn integration__gated_download__teaches_the_license_wall() {
        // A 403 on the resolve URL must name the license + HF_TOKEN step,
        // not a bare Forbidden (BFL FLUX VAE class).
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .respond_with(wiremock::ResponseTemplate::new(403))
            .mount(&server)
            .await;
        let tmp = tempfile::tempdir().unwrap();
        let dirs = blazar_core::BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let client = super::HfClient::with_bases(
            &server.uri(),
            &server.uri(),
            None,
            vec![super::tests::host_of(&server.uri())],
        )
        .unwrap();
        let plan = super::FilePlan {
            filename: "ae.safetensors".into(),
            bytes: 8,
            sha256: Some("deadbeef".into()),
        };
        let err = client
            .download_file(
                "o/gated",
                &plan,
                &dirs.models_dir().join("probe.bin"),
                |_, _| {},
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("gated or private") && msg.contains("HF_TOKEN"),
            "gated download must teach the license wall, got: {msg}"
        );
    }

    #[tokio::test]
    async fn integration__gated_repo__clear_error() {
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/gated"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&api)
            .await;
        let client =
            HfClient::with_bases(&api.uri(), &api.uri(), None, vec![host_of(&api.uri())]).unwrap();
        let err = client.model_info("o/gated").await.unwrap_err();
        assert!(
            err.to_string().contains("gated") && err.to_string().contains("HF_TOKEN"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn integration__lock_contention__second_pull_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let held = PullLock::acquire(&dirs, "m").unwrap();
        let err = PullLock::acquire(&dirs, "m").unwrap_err();
        assert!(err.to_string().contains("already in progress"), "{err}");
        drop(held);
        assert!(
            PullLock::acquire(&dirs, "m").is_ok(),
            "lock released on drop"
        );
    }

    #[tokio::test]
    async fn integration__lock_stale__dead_owner_pid_stolen_immediately() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        // A real, now-exited process: its pid is genuinely dead, no race.
        let mut child =
            std::process::Command::new(std::env::var("EXE_TRUE").unwrap_or_else(|_| {
                if cfg!(windows) {
                    "cmd".into()
                } else {
                    "true".into()
                }
            }))
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let dead_pid = child.id();
        let _ = child.wait();
        let lock = dirs.run_dir().join("pull-m.lock");
        std::fs::write(&lock, format!("{dead_pid}\n")).unwrap();
        // Fresh file, well under 6h: must STILL be stolen because the
        // owner is provably dead.
        let got = PullLock::acquire(&dirs, "m");
        assert!(got.is_ok(), "dead-owner lock stolen: {}", got.unwrap_err());
    }

    #[tokio::test]
    async fn integration__lock_live__owner_pid_named_in_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let lock = dirs.run_dir().join("pull-m.lock");
        std::fs::write(&lock, format!("{}\n", std::process::id())).unwrap();
        let err = PullLock::acquire(&dirs, "m").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("already in progress"), "{msg}");
        assert!(msg.contains(&std::process::id().to_string()), "{msg}");
        std::fs::remove_file(&lock).unwrap();
    }

    #[tokio::test]
    async fn integration__pull_shard_set__both_parts_and_count_recorded() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let p1 = b"part-one--".to_vec();
        let p2 = b"part-two".to_vec();
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/big"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [
                    sibling_json("big-q4_k_m-00001-of-00002.gguf", p1.len() as u64, &payload(&p1)),
                    sibling_json("big-q4_k_m-00002-of-00002.gguf", p2.len() as u64, &payload(&p2)),
                ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/big/resolve/main/big-q4_k_m-00001-of-00002.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(p1))
            .mount(&dl)
            .await;
        Mock::given(method("GET"))
            .and(path("/o/big/resolve/main/big-q4_k_m-00002-of-00002.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(p2))
            .mount(&dl)
            .await;

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let row = puller.pull("o/big:Q4_K_M").await.unwrap().row;
        assert_eq!(row.shards, 2);
        assert!(
            row.path.ends_with("-00001-of-00002.gguf"),
            "first shard is the launch path"
        );
        assert!(Path::new(&row.path).exists());
        let second = dirs.models_dir().join("big-q4_k_m-00002-of-00002.gguf");
        assert!(second.exists(), "second shard stored alongside");
    }

    #[tokio::test]
    async fn integration__pull_cancel__lock_released_partial_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        let body = vec![7u8; 4096];
        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/slow"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": [ sibling_json("slow-q4_k_m.gguf", body.len() as u64, &payload(&body)) ]
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/o/slow/resolve/main/slow-q4_k_m.gguf"))
            // Slow enough for the cancel to land mid-download.
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_bytes(body.clone()),
            )
            .mount(&dl)
            .await;
        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };

        // Cancellation semantics: the select! drop of the pull future is
        // exactly what an interrupt does in the CLI. Timeout fires first
        // -> future dropped mid-download.
        let fut = puller.pull("o/slow:Q4_K_M");
        let cancelled = tokio::time::timeout(std::time::Duration::from_millis(400), fut).await;
        assert!(cancelled.is_err(), "pull should still be mid-download");

        // `.part`-kept-on-cancel has no deterministic window with
        // wiremock (its delay is pre-response, before the file is even
        // created); persistence on error/cancel is pinned by the resume
        // tests. Here the contract is the LOCK: released on cancel and
        // immediately re-acquirable.
        let lock = dirs.run_dir().join("pull-slow-q4_k_m.lock");
        assert!(!lock.exists(), "lock must release on cancel, got {lock:?}");
        assert!(PullLock::acquire(&dirs, "slow-q4_k_m").is_ok());
    }

    fn sib_st(name: &str, size: u64, sha: &str) -> HfSibling {
        // Non-LFS small files carry no lfs object (config/tokenizer shape).
        let v = if sha.is_empty() || sha == "-" {
            serde_json::json!({"rfilename": name, "size": size})
        } else {
            serde_json::json!({"rfilename": name, "size": size,
                "lfs": {"sha256": sha, "size": size}})
        };
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn unit__select_safetensors_files__shards_aux_skip_nested_and_foreign() {
        let sibs = vec![
            sib_st("config.json", 10, "-"),
            sib_st("generation_config.json", 5, "-"),
            sib_st("tokenizer.json", 7, "-"),
            sib_st("model.safetensors.index.json", 9, "-"),
            sib_st("model-00002-of-00002.safetensors", 200, "bb"),
            sib_st("model-00001-of-00002.safetensors", 100, "aa"),
            sib_st("chat_template.jinja", 3, "-"),
            sib_st("original/model-00001-of-00002.safetensors", 999, "zz"), // nested
            sib_st("pytorch_model.bin", 500, "-"),                          // foreign
            sib_st("README.md", 2, "-"),                                    // doc
        ];
        let sel = select_safetensors_files(&sibs).unwrap();
        assert_eq!(sel.shard_count, 2);
        let names: Vec<&str> = sel.files.iter().map(|f| f.filename.as_str()).collect();
        // Aux sorted first, shards sorted after; nested/bin/README absent.
        assert_eq!(
            names,
            [
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ]
        );
    }

    #[test]
    fn unit__select_safetensors_files__missing_config_is_teaching_error() {
        let sibs = vec![sib_st("model.safetensors", 10, "a")];
        let err = select_safetensors_files(&sibs).unwrap_err();
        assert!(err.to_string().contains("config.json"), "{err}");
    }

    #[test]
    fn unit__select_safetensors_files__no_shards_is_error() {
        let sibs = vec![sib_st("config.json", 10, "-")];
        assert!(select_safetensors_files(&sibs).is_err());
    }

    #[test]
    fn unit__hf_quant_label__bits_dtype_default() {
        let m = |quant_bits: Option<u8>, dtype: Option<&str>| blazar_core::hfmeta::HfMeta {
            quant_bits,
            dtype: dtype.map(str::to_string),
            ..Default::default()
        };
        assert_eq!(hf_quant_label(&m(Some(4), None)), "4BIT");
        assert_eq!(hf_quant_label(&m(Some(8), Some("bfloat16"))), "8BIT");
        assert_eq!(hf_quant_label(&m(None, Some("bfloat16"))), "BF16");
        assert_eq!(hf_quant_label(&m(None, Some("float16"))), "FP16");
        assert_eq!(hf_quant_label(&m(None, Some("float32"))), "F32");
        assert_eq!(hf_quant_label(&m(None, Some("float8_e4m3fn"))), "FP8");
        assert_eq!(hf_quant_label(&m(None, Some("custom"))), "CUSTOM");
        assert_eq!(hf_quant_label(&m(None, None)), "SAFETENSORS");
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__hf_quant_label__method_names_format_when_bits_unreadable() {
        let m = |quant_method: Option<&str>| blazar_core::hfmeta::HfMeta {
            quant_method: quant_method.map(str::to_string),
            dtype: Some("bfloat16".to_string()),
            ..Default::default()
        };
        // torchao nests `bits` out of `quant_bits_of`'s reach - the
        // method is the truth; the dtype ("BF16") was the lie this
        // replaces.
        assert_eq!(hf_quant_label(&m(Some("torchao"))), "TORCHAO");
        assert_eq!(hf_quant_label(&m(Some("awq"))), "AWQ");
        // Bits still win when the config is honest about them.
        let bits = blazar_core::hfmeta::HfMeta {
            quant_bits: Some(4),
            quant_method: Some("awq".to_string()),
            dtype: Some("bfloat16".to_string()),
            ..Default::default()
        };
        assert_eq!(hf_quant_label(&bits), "4BIT");
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__safetensors_model_row__params_honest_for_every_label() {
        let tmp = torchao_model_dir();
        let sel = SafetensorsSelection {
            files: vec![FilePlan {
                filename: "model.safetensors".into(),
                bytes: 1_000_000_000,
                sha256: None,
            }],
            shard_count: 1,
        };
        let row = safetensors_model_row(
            "q",
            "o/q",
            tmp.path(),
            &sel,
            "digest".into(),
            Some("mit".into()),
        )
        .unwrap();
        assert_eq!(
            row.license.as_deref(),
            Some("mit"),
            "licence flows into the row"
        );
        assert_eq!(row.quant, "TORCHAO");
        let params = row
            .params
            .expect("a rough estimate accompanies every label");
        assert!(params > 0.0, "got {params}");
    }

    #[test]
    fn unit__revision_digest__order_independent_content_sensitive() {
        let a = FilePlan {
            filename: "a".into(),
            bytes: 1,
            sha256: Some("x".into()),
        };
        let b = FilePlan {
            filename: "b".into(),
            bytes: 2,
            sha256: None,
        };
        assert_eq!(
            revision_digest(&[a.clone(), b.clone()]),
            revision_digest(&[b.clone(), a.clone()])
        );
        let c = FilePlan {
            filename: "a".into(),
            bytes: 3,
            sha256: Some("x".into()),
        };
        assert_ne!(revision_digest(&[a, b.clone()]), revision_digest(&[c, b]));
    }

    #[tokio::test]
    async fn integration__safetensors_pull__dir_row_then_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        let config = br#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2",
            "max_position_embeddings":32768,"torch_dtype":"bfloat16","num_hidden_layers":28,
            "num_attention_heads":14,"num_key_value_heads":2,"head_dim":128}"#
            .to_vec();
        let index = br#"{"metadata":{"total_size":300},"weight_map":{
            "a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
            .to_vec();
        let shard1 = b"SHARD1-BYTES".to_vec();
        let shard2 = b"SHARD2-BYTES-LONGER".to_vec();
        let files: Vec<(&str, Vec<u8>, bool)> = vec![
            ("config.json", config.clone(), false),
            ("generation_config.json", b"{}".to_vec(), false),
            ("tokenizer.json", b"{}".to_vec(), false),
            ("model.safetensors.index.json", index.clone(), false),
            ("model-00001-of-00002.safetensors", shard1.clone(), true),
            ("model-00002-of-00002.safetensors", shard2.clone(), true),
        ];
        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(n, b, lfs)| {
                let sha = payload(b);
                sibling_json_cond(n, b.len() as u64, &sha, *lfs)
            })
            .chain([serde_json::json!({"rfilename": "original/model.bin", "size": 500})])
            .collect();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/Qwen/Qwen2.5-0.5B-Instruct"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": siblings
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        for (name, body, _) in &files {
            Mock::given(method("GET"))
                .and(path(format!(
                    "/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/{name}"
                )))
                .respond_with(ResponseTemplate::new(200).set_body_bytes(body.clone()))
                .mount(&dl)
                .await;
        }

        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs: dirs.clone(),
            client,
            bus: EventBus::default(),
            force: false,
        };
        let outcome = puller.pull("Qwen/Qwen2.5-0.5B-Instruct").await.unwrap();
        let dir = dirs.models_dir().join("qwen2.5-0.5b-instruct.d");
        assert_eq!(outcome.row.path, dir.display().to_string());
        assert_eq!(outcome.row.shards, 2);
        assert_eq!(outcome.row.quant, "BF16");
        assert_eq!(outcome.row.arch.as_deref(), Some("Qwen2ForCausalLM"));
        assert_eq!(outcome.row.ctx_train, Some(32768));
        let bytes = files.iter().map(|(_, b, _)| b.len() as u64).sum::<u64>();
        assert_eq!(u64::try_from(outcome.row.bytes).unwrap(), bytes);
        for (name, body, _) in &files {
            assert_eq!(
                std::fs::read(dir.join(name)).unwrap(),
                *body,
                "{name} must be on disk"
            );
        }
        assert!(!dir.join("original").exists(), "nested files never pulled");

        // Second pull of the same revision: no-op, zero download bytes.
        let before = dl.received_requests().await.unwrap_or_default().len();
        let again = puller.pull("Qwen/Qwen2.5-0.5B-Instruct").await.unwrap();
        assert!(again.already_present, "same revision must short-circuit");
        let after = dl.received_requests().await.unwrap_or_default().len();
        assert_eq!(before, after, "no download requests on re-pull");
    }

    #[tokio::test]
    async fn integration__safetensors_pull__index_names_missing_shard_fails() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();

        let config = br#"{"architectures":["Qwen2ForCausalLM"]}"#.to_vec();
        // Index names a shard the repo listing never had: the download
        // completes, the coverage gate must refuse (H1).
        let index =
            br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
                .to_vec();
        let files: Vec<(&str, Vec<u8>, bool)> = vec![
            ("config.json", config, false),
            ("model.safetensors.index.json", index, false),
            ("model-00001-of-00002.safetensors", b"ONE".to_vec(), true),
        ];
        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(n, b, lfs)| sibling_json_cond(n, b.len() as u64, &payload(b), *lfs))
            .collect();

        let api = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/models/o/m"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "siblings": siblings
            })))
            .mount(&api)
            .await;
        let dl = MockServer::start().await;
        for (name, body, _) in &files {
            Mock::given(method("GET"))
                .and(path(format!("/o/m/resolve/main/{name}")))
                .respond_with(ResponseTemplate::new(200).set_body_bytes(body.clone()))
                .mount(&dl)
                .await;
        }
        let client = HfClient::with_bases(
            &api.uri(),
            &dl.uri(),
            None,
            vec![host_of(&api.uri()), host_of(&dl.uri())],
        )
        .unwrap();
        let puller = Puller {
            dirs,
            client,
            bus: EventBus::default(),
            force: false,
        };
        let err = puller.pull("o/m").await.unwrap_err();
        assert!(
            err.to_string().contains("missing from the download"),
            "{err}"
        );
    }

    fn sibling_json_cond(name: &str, size: u64, sha: &str, lfs: bool) -> serde_json::Value {
        serde_json::json!({
            "rfilename": name,
            "size": size,
            "lfs": lfs.then(|| serde_json::json!({"sha256": sha, "size": size}))
        })
    }

    fn host_of(uri: &str) -> String {
        uri.rsplit_once("://")
            .map_or(uri, |(_, h)| h)
            .rsplit_once(':')
            .map_or(uri, |(h, _)| h)
            .to_string()
    }
}
