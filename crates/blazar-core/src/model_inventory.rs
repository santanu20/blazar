//! Store-row inventory analysis: hardlink aliases minted by
//! `blazar cp`, genuine duplicate pulls, variant families, stale
//! (long-unused) rows, and the real deduplicated disk footprint.
//!
//! One `blazar list` row per store row is honest about *identity*
//! but silent about *cost*: an alias row carries the full size of the
//! weights it points at (hardlink = zero extra bytes), and two rows of
//! the same base model in different lanes/formats each carry their own
//! full size. This module turns the row set into the facts a user
//! needs before reclaiming disk: what is an alias, what was genuinely
//! pulled twice, what families exist, and what the store really
//! occupies once hardlinks collapse.

use std::collections::{BTreeMap, BTreeSet};

use crate::store::ModelRow;

const ALIAS_MARKER: &str = "__alias__";

/// Inventory facts derived from the row set alone (no filesystem
/// access - deterministic and unit-testable on any platform).
#[derive(Debug, Default)]
pub struct ModelInventory {
    /// Alias row name -> owning row name. `blazar cp` mints a hardlink
    /// named `<alias>__alias__<owner-leaf>`; the owner is the row whose
    /// path ends with that leaf. Zero extra bytes on disk.
    pub aliases: BTreeMap<String, String>,
    /// Groups of rows with the same (repo, quant, bytes) where at least
    /// two members are NOT aliases of one owner - genuine re-pulls
    /// under different names, each byte counted twice on disk.
    pub duplicate_pulls: Vec<Vec<String>>,
    /// Normalized base name -> row names (families with >= 2 members
    /// only). Family members share a model lineage but not bytes;
    /// see [`family_base`] for the normalization contract.
    pub families: BTreeMap<String, Vec<String>>,
    /// Sum of `ModelRow::bytes` - what a naive size column implies.
    pub listed_bytes: i64,
}

/// Hardlink-aware disk truth for the row set: every real file the
/// store references (weights, projector, diffusion components),
/// each physical blob counted once.
#[derive(Debug, Default)]
pub struct DiskTruth {
    /// Unique bytes actually occupied (inode-deduplicated on unix,
    /// path-deduplicated elsewhere).
    pub unique_bytes: u64,
    /// Distinct physical blobs counted (weights + projector +
    /// components).
    pub blobs: u64,
    /// Referenced paths that no longer exist on disk (stale rows).
    pub missing: Vec<String>,
}

/// Strip the lane/quant/variant tail from a model name so rows of the
/// same base model land in one family: `qwen2.5-0.5b-instruct-4bit`
/// and `qwen2.5-0.5b-instruct` both normalize to the latter. Ollama's
/// `:` tag separator folds to `-`. Strips only *known* trailing
/// markers (quants, engine-lane suffixes, provenance variants like
/// `-mtp`/`-2507`); meaningful words like `instruct`, `coder`, `vl`
/// stay, so distinct lineages never merge.
#[must_use]
pub fn family_base(name: &str) -> String {
    // Longest-first so `-dflash-b16` strips as one unit before the
    // bare quant token behind it could pair up.
    const SUFFIXES: &[&str] = &[
        "dflash-b16",
        "dspine-b16",
        "eoq-v3",
        "safetensors",
        "litert",
        "uncensored",
        "2507",
        "q4_k_m",
        "q4_k_s",
        "q5_k_m",
        "q5_k_s",
        "q3_k_m",
        "q3_k_l",
        "q6_k",
        "q8_0",
        "q4_0",
        "q4_1",
        "q5_0",
        "q5_1",
        "q2_k",
        "iq4_xs",
        "iq2_xx",
        "bf16",
        "fp16",
        "f16",
        "f32",
        "fp8",
        "awq",
        "gptq",
        "4bit",
        "8bit",
        "mtp",
    ];
    let mut s = name.replace(':', "-").to_lowercase();
    while let Some(tail) = SUFFIXES
        .iter()
        .find(|sfx| s.ends_with(&format!("-{sfx}")) && s.len() > sfx.len() + 1)
    {
        let cut = s.len() - tail.len() - 1;
        s.truncate(cut);
    }
    s
}

/// Path leaf (file name) of a row path, `/`-separated for portability
/// with the store's POSIX-style stored paths on any host OS.
fn leaf_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Build the row-set facts: aliases, duplicate pulls, families.
#[must_use]
pub fn inventory(models: &[ModelRow]) -> ModelInventory {
    let mut inv = ModelInventory::default();

    // Owner resolution: the alias hardlink name embeds the owner's
    // leaf; the owner row is the one whose path ends with it.
    let leaf_to_name: BTreeMap<&str, &str> = models
        .iter()
        .filter(|m| !m.path.contains(ALIAS_MARKER))
        .map(|m| (leaf_of(&m.path), m.name.as_str()))
        .collect();
    for m in models {
        if let Some(marker) = m.path.find(ALIAS_MARKER) {
            let owner_leaf = &m.path[marker + ALIAS_MARKER.len()..];
            if let Some(owner) = leaf_to_name.get(owner_leaf) {
                inv.aliases.insert(m.name.clone(), (*owner).to_string());
            }
        }
    }

    inv.listed_bytes = models.iter().map(|m| m.bytes).sum();

    // Duplicate pulls: same repo+quant+bytes, minus alias links (an
    // alias shares the triple by construction but costs nothing).
    let mut groups: BTreeMap<(String, String, i64), Vec<&ModelRow>> = BTreeMap::new();
    for m in models {
        if m.repo.is_empty() || m.bytes <= 0 {
            continue;
        }
        groups
            .entry((m.repo.clone(), m.quant.clone(), m.bytes))
            .or_default()
            .push(m);
    }
    for members in groups.values() {
        let real: Vec<String> = members
            .iter()
            .filter(|m| !inv.aliases.contains_key(&m.name))
            .map(|m| m.name.clone())
            .collect();
        if real.len() >= 2 {
            inv.duplicate_pulls.push(real);
        }
    }

    let mut families: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for m in models {
        families
            .entry(family_base(&m.name))
            .or_default()
            .push(m.name.clone());
    }
    families.retain(|_, members| members.len() >= 2);
    inv.families = families;

    inv
}

/// Walk every file the rows reference (weights, projector, diffusion
/// components) and count each physical blob once. Safetensors rows
/// store a *directory* path - the walk descends and counts the shard
/// files inside. Missing paths surface in [`DiskTruth::missing`] - a
/// stale row's bytes belong to nothing on disk and must not inflate
/// either number.
#[must_use]
pub fn disk_footprint(models: &[ModelRow]) -> DiskTruth {
    let mut truth = DiskTruth::default();
    let mut seen_paths: BTreeSet<String> = BTreeSet::new();
    // Unix dedups hardlinked blobs by (dev, ino); Windows has no stable
    // pair in std, so the set stays empty there and the path-level
    // `seen_paths` walk above carries the dedup alone.
    let mut seen_inodes: BTreeSet<(u64, u64)> = BTreeSet::new();

    let mut roots: Vec<String> = Vec::new();
    for m in models {
        roots.push(m.path.clone());
        if let Some(mm) = &m.mmproj_path {
            roots.push(mm.clone());
        }
        for c in &m.components {
            roots.push(c.path.clone());
        }
    }
    // Explicit stack: a wide model dir must not recurse the walker.
    let mut stack: Vec<String> = Vec::new();
    for root in roots {
        if !seen_paths.insert(root.clone()) {
            continue;
        }
        match std::fs::metadata(&root) {
            Ok(md) if md.is_dir() => {
                if let Ok(entries) = std::fs::read_dir(&root) {
                    for e in entries.flatten() {
                        stack.push(e.path().display().to_string());
                    }
                }
            }
            Ok(_) => count_blob(&root, &mut truth, &mut seen_inodes),
            Err(_) => truth.missing.push(root),
        }
        while let Some(p) = stack.pop() {
            if !seen_paths.insert(p.clone()) {
                continue;
            }
            match std::fs::metadata(&p) {
                Ok(md) if md.is_dir() => {
                    if let Ok(entries) = std::fs::read_dir(&p) {
                        for e in entries.flatten() {
                            stack.push(e.path().display().to_string());
                        }
                    }
                }
                Ok(_) => count_blob(&p, &mut truth, &mut seen_inodes),
                Err(_) => truth.missing.push(p),
            }
        }
    }
    truth
}

/// Count one regular file once per physical blob (inode on unix,
/// canonical path elsewhere).
fn count_blob(
    path: &str,
    truth: &mut DiskTruth,
    #[cfg(unix)] seen_inodes: &mut BTreeSet<(u64, u64)>,
    #[cfg(not(unix))] _seen_inodes: &mut BTreeSet<(u64, u64)>,
) {
    let Ok(md) = std::fs::metadata(path) else {
        return;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let ino = (md.dev(), md.ino());
        if !seen_inodes.insert(ino) {
            return;
        }
    }
    truth.unique_bytes += md.len();
    truth.blobs += 1;
}

/// Rows idle for at least `min_idle_secs` (never re-spawned since) -
/// candidates for `blazar rm` reclamation, reported by the list
/// footer as an advisory, never auto-removed.
#[must_use]
pub fn idle_rows(models: &[ModelRow], now_secs: i64, min_idle_secs: i64) -> Vec<&ModelRow> {
    models
        .iter()
        .filter(|m| m.last_used_at > 0 && now_secs - m.last_used_at >= min_idle_secs)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ModelRow;

    fn row(name: &str, repo: &str, quant: &str, path: &str, bytes: i64) -> ModelRow {
        ModelRow {
            name: name.to_string(),
            repo: repo.to_string(),
            quant: quant.to_string(),
            path: path.to_string(),
            bytes,
            sha256: None,
            mmproj_path: None,
            components: Vec::new(),
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,
            license: None,
        }
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__inventory__alias_row_resolves_to_owner() {
        let models = vec![
            row(
                "qwen3.5-9b",
                "org/Qwen3.5-9B-GGUF",
                "Q4_K_M",
                "/m/Qwen3.5-9B-Q4_K_M.gguf",
                5627,
            ),
            row(
                "qwen3.5:9b",
                "org/Qwen3.5-9B-GGUF",
                "Q4_K_M",
                "/m/qwen3.5:9b__alias__Qwen3.5-9B-Q4_K_M.gguf",
                5627,
            ),
        ];
        let inv = inventory(&models);
        assert_eq!(
            inv.aliases.get("qwen3.5:9b").map(String::as_str),
            Some("qwen3.5-9b")
        );
        // The alias shares repo+quant+bytes but is NOT a re-pull.
        assert_eq!(inv.duplicate_pulls, Vec::<Vec<String>>::new());
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__inventory__same_triple_without_alias_is_a_duplicate_pull() {
        let models = vec![
            row("a", "org/repo", "Q4", "/m/a.gguf", 100),
            row("b", "org/repo", "Q4", "/m/b.gguf", 100),
        ];
        let inv = inventory(&models);
        assert_eq!(inv.duplicate_pulls.len(), 1);
        assert!(inv.duplicate_pulls[0].contains(&"a".to_string()));
        assert!(inv.duplicate_pulls[0].contains(&"b".to_string()));
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__inventory__families_merge_lanes_and_split_lineages() {
        let models = vec![
            row("qwen2.5-0.5b-instruct", "o/r", "Q4_K_M", "/m/a.gguf", 1),
            row("qwen2.5-0.5b-instruct-4bit", "o/r2", "4BIT", "/m/b", 1),
            row("qwen2.5-coder-0.5b-instruct", "o/r3", "BF16", "/m/c", 1),
        ];
        let inv = inventory(&models);
        assert_eq!(
            inv.families.get("qwen2.5-0.5b-instruct").map(Vec::as_slice),
            Some(
                &[
                    "qwen2.5-0.5b-instruct".to_string(),
                    "qwen2.5-0.5b-instruct-4bit".to_string()
                ][..]
            )
        );
        // coder lineage stays its own family (1 member -> not reported)
        assert!(!inv.families.contains_key("qwen2.5-coder-0.5b-instruct"));
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__family_base__strips_known_tails_only() {
        assert_eq!(family_base("qwen3-4b-dflash-b16"), "qwen3-4b");
        assert_eq!(family_base("qwen3-4b-instruct-2507"), "qwen3-4b-instruct");
        assert_eq!(family_base("qwen3.5:9b-mtp"), "qwen3.5-9b");
        assert_eq!(
            family_base("smollm2-360m-instruct-litert"),
            "smollm2-360m-instruct"
        );
        // Quant token that is the whole meaningful name is not stripped.
        assert_eq!(family_base("q8_0"), "q8_0");
    }

    /// Hardlink dedup is a unix capability: `std` on Windows has no
    /// stable file-id API (`windows_by_handle`, unstable issue 63010),
    /// so `count_blob` dedups by canonical path there and this
    /// assertion has no windows counterpart to check.
    #[cfg(unix)]
    #[test]
    #[allow(non_snake_case)]
    fn unit__disk_footprint__hardlink_blobs_count_once() {
        let tmp = tempfile::tempdir().unwrap();
        let blob = tmp.path().join("w.gguf");
        std::fs::write(&blob, vec![7_u8; 4096]).unwrap();
        let alias = tmp.path().join("x__alias__w.gguf");
        std::fs::hard_link(&blob, &alias).unwrap();
        let mut a = row("a", "o/r", "Q4", blob.to_str().unwrap(), 4096);
        let b = row("b", "o/r", "Q4", alias.to_str().unwrap(), 4096);
        a.mmproj_path = Some(tmp.path().join("mm.gguf").to_str().unwrap().to_string());
        std::fs::write(tmp.path().join("mm.gguf"), vec![1_u8; 512]).unwrap();
        let truth = disk_footprint(&[a, b]);
        assert_eq!(truth.unique_bytes, 4096 + 512);
        assert_eq!(truth.blobs, 2);
        assert_eq!(truth.missing, Vec::<String>::new());
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__disk_footprint__dir_rows_count_their_shards() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("model.d");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("shard-0.safetensors"), vec![1_u8; 2048]).unwrap();
        std::fs::write(dir.join("shard-1.safetensors"), vec![1_u8; 1024]).unwrap();
        let models = vec![row("mlx-lane", "o/r", "4BIT", dir.to_str().unwrap(), 3072)];
        let truth = disk_footprint(&models);
        assert_eq!(truth.unique_bytes, 2048 + 1024);
        assert_eq!(truth.blobs, 2);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__disk_footprint__missing_paths_do_not_count() {
        let models = vec![row("ghost", "o/r", "Q4", "/nonexistent/ghost.gguf", 100)];
        let truth = disk_footprint(&models);
        assert_eq!(truth.unique_bytes, 0);
        assert_eq!(truth.missing, vec!["/nonexistent/ghost.gguf".to_string()]);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__idle_rows__threshold_boundary() {
        let mut m = row("m", "o/r", "Q4", "/m/m.gguf", 1);
        m.last_used_at = 1000;
        let now = 1000 + 30 * 86_400;
        assert_eq!(idle_rows(&[m.clone()], now, 30 * 86_400).len(), 1);
        assert_eq!(idle_rows(&[m], now - 1, 30 * 86_400).len(), 0);
    }
}
