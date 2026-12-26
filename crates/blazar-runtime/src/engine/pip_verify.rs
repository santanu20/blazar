//! Post-install verification for the pip-venv engine lanes.
//!
//! GH-asset lanes carry a publisher digest and verify their downloads
//! in flight; the pip lanes historically stamped `unverified` on their
//! store rows. PEP 376 gives them a better source of truth: every venv
//! ships `*.dist-info/RECORD` manifests listing each installed file
//! with the sha256 pip itself computed at write time. Re-hashing those
//! files proves the venv on disk is byte-for-byte the one the
//! installer produced - a truncated or corrupted install becomes a
//! hard failure at install time instead of a latent crash at serve
//! time. The lane digest `pip:<hex>` (sha256 over the venv's full
//! normalized RECORD set) lands on the store row so `engine verify`
//! can re-check it later.
//!
//! Two distributions can ship the same path (both wheel their in-tree
//! build backend to a top-level `build_backend.py`). One path holds one
//! copy, so one of the two RECORDs can never match. Such a path passes
//! when the bytes on disk equal a digest any of its shippers published;
//! the overlap is logged, not treated as a corrupt install.
//!
//! A publisher's RECORD is not always right about its own wheel: some
//! builds touch a file after hashing it, and the installer copies the
//! wheel RECORD verbatim, so a venv that is byte-faithful to that wheel
//! still fails here. At install time [`correct_stale_publisher_digests`]
//! compares each drifted file with the wheel's own unpacked copy in the
//! installer cache and corrects the RECORD line when both carry the same
//! bytes. Verification itself stays strict.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use sha2::{Digest, Sha256};

/// Row-digest prefix for lanes verified through their venv RECORD set
/// (the `sha256:<hex>` form stays reserved for GH publisher digests).
pub(crate) const PIP_DIGEST_PREFIX: &str = "pip:";

/// One `*.dist-info/RECORD` of the venv, parsed.
struct Manifest {
    /// dist-info directory name (`flashinfer_python-0.7.7.dist-info`) -
    /// how errors and warnings name the distribution that ships a file.
    dist: String,
    record: PathBuf,
    /// Directory the RECORD paths are relative to (site-packages).
    base: PathBuf,
    entries: Vec<Entry>,
}

/// One line of a RECORD.
struct Entry {
    path: String,
    /// Raw hash field, empty for a hashless entry; also the
    /// fingerprint's spelling of the entry.
    hash: String,
}

/// The digest one distribution's RECORD claims for a path that several
/// of them ship.
struct Claim<'a> {
    /// Index of the claiming manifest in the walk.
    manifest: usize,
    dist: &'a str,
    expected: Vec<u8>,
}

/// A listed file whose bytes equal no digest its RECORD claims.
struct Drift {
    dist: String,
    record: PathBuf,
    path: String,
    /// Raw hash field of the offending line, to find it again.
    hash: String,
    actual: sha2::digest::Output<Sha256>,
    len: u64,
    /// The failure text verification reports for it.
    detail: String,
}

/// Verify every RECORD-listed file of the venv under `engine_dir` and
/// return the lane digest `pip:<hex>`: sha256 over the venv's full
/// normalized RECORD set (sorted `path,hash` lines, hashless entries
/// included). A listed file that is missing, unreachable or re-hashes
/// differently is a hard error naming the file and both digests -
/// callers roll the install back.
pub(crate) fn verify_venv_record(engine_dir: &Path) -> Result<String> {
    let venv = engine_dir.join("venv");
    if !venv.is_dir() {
        bail!("engine dir {} has no venv/ to verify", engine_dir.display());
    }
    let mut lines: Vec<String> = Vec::new();
    let mut drifts = Vec::new();
    walk_records(&venv, false, &mut lines, &mut drifts)?;
    if let Some(drift) = drifts.first() {
        bail!("{}", drift.detail);
    }
    lines.sort_unstable();
    let mut hasher = Sha256::new();
    for line in &lines {
        hasher.update(line.as_bytes());
        hasher.update(b"\n");
    }
    Ok(format!(
        "{PIP_DIGEST_PREFIX}{}",
        hex::encode(hasher.finalize())
    ))
}

/// Depth-first walk collecting every `<pkg>.dist-info/RECORD` under
/// the venv. Symlinked directories are not followed - the venv pip
/// builds contains none, and a hostile one must not steer the walk
/// outside the engine dir.
fn collect_record_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let entries =
        std::fs::read_dir(dir).with_context(|| format!("walk venv dir {}", dir.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("walk venv dir {}", dir.display()))?;
        let is_dir = entry
            .file_type()
            .with_context(|| format!("stat venv entry {}", entry.path().display()))?
            .is_dir();
        if is_dir {
            collect_record_files(&entry.path(), out)?;
        } else if entry.file_name() == "RECORD" {
            // Only distributions installed directly into a site-packages
            // root own their RECORD. Nested ones - setuptools vendors
            // wheels under `<pkg>/_vendor/*.dist-info` and drops their
            // scripts - describe a wheel this venv never installed, so
            // their file lists lie about the venv on purpose.
            let record_path = entry.path();
            let dist_info = record_path.parent();
            let parent_is_dist_info = dist_info
                .and_then(|p| p.file_name())
                .is_some_and(|n| n.to_string_lossy().ends_with(".dist-info"));
            let sits_in_site_packages = dist_info
                .and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .is_some_and(|n| n == "site-packages");
            if parent_is_dist_info && sits_in_site_packages {
                out.push(entry.path());
            }
        }
    }
    Ok(())
}

/// Every RECORD of the venv, parsed, in an order directory layout does
/// not decide.
fn manifests_of(venv: &Path) -> Result<Vec<Manifest>> {
    let mut records = Vec::new();
    collect_record_files(venv, &mut records)?;
    if records.is_empty() {
        bail!(
            "venv {} contains no RECORD manifest - cannot verify",
            venv.display()
        );
    }
    // Directory order must not decide which of two faults is reported.
    records.sort_unstable();
    records
        .iter()
        .map(PathBuf::as_path)
        .map(parse_manifest)
        .collect()
}

/// One pass over the venv's RECORDs: `lines` takes the fingerprint, the
/// first drift stops the pass - verification reports exactly that one,
/// as it always did.
fn walk_records(
    venv: &Path,
    all_drifts: bool,
    lines: &mut Vec<String>,
    drifts: &mut Vec<Drift>,
) -> Result<()> {
    let manifests = manifests_of(venv)?;
    let contested = contested_claims(&manifests);
    for (index, manifest) in manifests.iter().enumerate() {
        verify_one_record(venv, index, manifest, &contested, lines, drifts, all_drifts)?;
        if !drifts.is_empty() && !all_drifts {
            return Ok(());
        }
    }
    Ok(())
}

/// Read one RECORD into its entries. A line that is not a well-formed
/// record is a hard error before any file is hashed.
fn parse_manifest(record: &Path) -> Result<Manifest> {
    let dist_info = record
        .parent()
        .ok_or_else(|| anyhow!("RECORD {} has no dist-info directory", record.display()))?;
    let dist = dist_info
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| anyhow!("RECORD {} has no dist-info directory", record.display()))?;
    // RECORD paths are relative to the dist-info's parent (the
    // site-packages root); script entries legitimately carry `../..`
    // segments to reach venv/bin.
    let base = dist_info
        .parent()
        .ok_or_else(|| anyhow!("RECORD {} has no site-packages base", record.display()))?
        .to_path_buf();
    let text = std::fs::read_to_string(record)
        .with_context(|| format!("read RECORD {}", record.display()))?;
    let mut entries = Vec::with_capacity(text.lines().count());
    for (idx, raw) in text.lines().enumerate() {
        let raw = raw.trim_end_matches('\r');
        if raw.is_empty() {
            continue;
        }
        let (path, hash) = parse_record_line(raw).ok_or_else(|| {
            anyhow!(
                "malformed RECORD line {} in {}: {raw:?}",
                idx + 1,
                record.display()
            )
        })?;
        entries.push(Entry { path, hash });
    }
    Ok(Manifest {
        dist,
        record: record.to_path_buf(),
        base,
        entries,
    })
}

/// The digests claimed for every path that two or more RECORDs list
/// with a hash, keyed by the file they name (two site-packages roots
/// naming the same relative path are two different files).
fn contested_claims(manifests: &[Manifest]) -> HashMap<(&Path, &str), Vec<Claim<'_>>> {
    let mut listed: HashMap<(&Path, &str), usize> = HashMap::new();
    for manifest in manifests {
        for entry in &manifest.entries {
            if !entry.hash.is_empty() {
                *listed
                    .entry((manifest.base.as_path(), entry.path.as_str()))
                    .or_default() += 1;
            }
        }
    }
    let mut contested: HashMap<(&Path, &str), Vec<Claim<'_>>> = HashMap::new();
    for (index, manifest) in manifests.iter().enumerate() {
        for entry in &manifest.entries {
            let key = (manifest.base.as_path(), entry.path.as_str());
            if listed.get(&key).is_some_and(|count| *count > 1) {
                // A digest that does not decode stays out of the index;
                // its own entry still fails loud in the walk below.
                if let Ok(expected) = decode_record_hash(&entry.hash) {
                    contested.entry(key).or_default().push(Claim {
                        manifest: index,
                        dist: &manifest.dist,
                        expected,
                    });
                }
            }
        }
    }
    // One RECORD naming a file twice is not two shippers.
    contested.retain(|_, claims| claims.iter().any(|c| c.manifest != claims[0].manifest));
    contested
}

/// Re-hash every entry of one RECORD and append the normalized
/// `path,hash` lines (hashless entries as `path,`) to `lines`; with
/// `all_drifts` the pass keeps going past a drift so the correction can
/// collect every one.
fn verify_one_record(
    venv: &Path,
    index: usize,
    manifest: &Manifest,
    contested: &HashMap<(&Path, &str), Vec<Claim<'_>>>,
    lines: &mut Vec<String>,
    drifts: &mut Vec<Drift>,
    all_drifts: bool,
) -> Result<()> {
    let record = manifest.record.as_path();
    for entry in &manifest.entries {
        let path = entry.path.as_str();
        if entry.hash.is_empty() {
            // Hashless entries (the RECORD itself, occasionally a .pyc
            // post-compiled) still fingerprint the manifest.
            lines.push(format!("{path},"));
            continue;
        }
        let expected = decode_record_hash(&entry.hash).with_context(|| {
            format!(
                "bad digest field for {path} in {}: {:?}",
                record.display(),
                entry.hash
            )
        })?;
        let file = manifest.base.join(path);
        // Read before the containment guard so a missing in-venv file
        // reports "lacks it" (path_is_within canonicalizes, which needs
        // the file to exist); a file that exists but resolves outside
        // the venv is then refused without being hashed.
        let bytes = std::fs::read(&file).with_context(|| {
            format!(
                "RECORD {} lists {path} but the venv lacks it",
                record.display()
            )
        })?;
        if !blazar_core::fs_safety::path_is_within(venv, &file) {
            bail!(
                "RECORD {} lists {path} outside the venv - refusing to hash it",
                record.display()
            );
        }
        let actual = Sha256::digest(&bytes);
        if actual.as_slice() != expected.as_slice() {
            let claims = contested
                .get(&(manifest.base.as_path(), path))
                .map(Vec::as_slice);
            // The one copy a shared path holds is whichever shipper the
            // installer wrote last; the bytes still have to equal a
            // digest one of them published.
            let installed = claims.and_then(|claims| {
                claims
                    .iter()
                    .find(|claim| claim.manifest != index && claim.expected == actual.as_slice())
            });
            let Some(installed) = installed else {
                drifts.push(Drift {
                    dist: manifest.dist.clone(),
                    record: manifest.record.clone(),
                    path: path.to_string(),
                    hash: entry.hash.clone(),
                    actual,
                    len: bytes.len() as u64,
                    detail: drift_detail(path, claims, &expected, &actual),
                });
                if !all_drifts {
                    return Ok(());
                }
                continue;
            };
            let shippers = claims
                .map(|claims| {
                    claims
                        .iter()
                        .map(|claim| claim.dist)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            tracing::warn!(
                "venv file {path} ships in {} distributions ({shippers}); one path holds one \
                 copy - {}'s, so the RECORD of {} cannot match. Accepted: an upstream \
                 packaging overlap, not a corrupt install",
                claims.map_or(0, <[_]>::len),
                installed.dist,
                manifest.dist
            );
        }
        lines.push(format!("{path},{}", entry.hash));
    }
    Ok(())
}

/// The failure text for a file whose bytes equal no RECORD claim: the
/// plain drift for a path one distribution ships, every claim for a
/// path several of them ship.
fn drift_detail(
    path: &str,
    claims: Option<&[Claim<'_>]>,
    expected: &[u8],
    actual: &sha2::digest::Output<Sha256>,
) -> String {
    let got = hex::encode(actual);
    match claims {
        Some(claims) => {
            let wanted = claims
                .iter()
                .map(|claim| format!("sha256 {} ({})", hex::encode(&claim.expected), claim.dist))
                .collect::<Vec<_>>()
                .join(" or ");
            format!(
                "venv file {path} drifted from every RECORD that lists it: expected {wanted}, got {got}"
            )
        }
        None => format!(
            "venv file {path} drifted from its RECORD: expected sha256 {}, got {got}",
            hex::encode(expected)
        ),
    }
}

/// Correct the RECORD lines a publisher got wrong about its own wheel.
///
/// For each drifted file this looks up the wheel's unpacked copy under
/// the installer's cache (`<cache>/archive-*/`). When that copy's RECORD
/// claims the same digest for the path (so it is the same wheel build)
/// and its copy of the file carries exactly the bytes that landed in the
/// venv, the venv is proven faithful to the wheel and its RECORD line is
/// rewritten to the true digest and size. Anything else is left alone
/// for verification to reject. Returns the corrected (distribution,
/// path) pairs.
pub(crate) fn correct_stale_publisher_digests(
    engine_dir: &Path,
    cache_dir: &Path,
) -> Result<Vec<(String, String)>> {
    let venv = engine_dir.join("venv");
    if !venv.is_dir() {
        bail!("engine dir {} has no venv/ to verify", engine_dir.display());
    }
    let mut lines = Vec::new();
    let mut drifts = Vec::new();
    walk_records(&venv, true, &mut lines, &mut drifts)?;
    if drifts.is_empty() {
        return Ok(Vec::new());
    }
    let archives = archive_dirs(cache_dir);
    let mut corrected = Vec::new();
    for chunk in drifts.chunk_by(|a, b| a.record == b.record) {
        let fixes = chunk
            .iter()
            .filter(|drift| installer_copy_matches(&archives, drift))
            .collect::<Vec<_>>();
        if fixes.is_empty() {
            continue;
        }
        rewrite_record(&chunk[0].record, &fixes)?;
        for drift in fixes {
            tracing::warn!(
                "RECORD of {} claims a digest its own wheel does not have for {}; corrected \
                 against the installer's cached copy of that wheel",
                drift.dist,
                drift.path
            );
            corrected.push((drift.dist.clone(), drift.path.clone()));
        }
    }
    Ok(corrected)
}

/// The installer's unpacked-wheel roots: `<cache>/archive-*/<id>/`.
fn archive_dirs(cache_dir: &Path) -> Vec<PathBuf> {
    let Ok(versioned) = std::fs::read_dir(cache_dir) else {
        return Vec::new();
    };
    let mut archives = Vec::new();
    for versioned in versioned.flatten() {
        if !versioned
            .file_name()
            .to_string_lossy()
            .starts_with("archive-")
        {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(versioned.path()) else {
            continue;
        };
        archives.extend(entries.flatten().map(|entry| entry.path()));
    }
    archives
}

/// Whether the cached wheel this RECORD came from carries exactly the
/// drifted file's bytes.
fn installer_copy_matches(archives: &[PathBuf], drift: &Drift) -> bool {
    archives.iter().any(|archive| {
        let wheel_record = archive.join(&drift.dist).join("RECORD");
        let Ok(text) = std::fs::read_to_string(&wheel_record) else {
            return false;
        };
        let same_wheel = text
            .lines()
            .filter_map(parse_record_line)
            .any(|(path, hash)| path == drift.path && hash == drift.hash);
        if !same_wheel {
            return false;
        }
        let copy = archive.join(&drift.path);
        if !blazar_core::fs_safety::path_is_within(archive, &copy) {
            return false;
        }
        std::fs::read(&copy).is_ok_and(|bytes| Sha256::digest(&bytes) == drift.actual)
    })
}

/// Replace the corrected lines of one RECORD, leaving every other byte
/// as the installer wrote it. Written to a sibling temp file and renamed
/// over, so a crash midway leaves the original in place.
fn rewrite_record(record: &Path, fixes: &[&Drift]) -> Result<()> {
    let text = std::fs::read_to_string(record)
        .with_context(|| format!("read RECORD {}", record.display()))?;
    let mut out = String::with_capacity(text.len() + 64 * fixes.len());
    for line in text.split_inclusive('\n') {
        let fix =
            parse_record_line(line.trim_end_matches(['\r', '\n'])).and_then(|(path, hash)| {
                fixes
                    .iter()
                    .find(|fix| fix.path == path && fix.hash == hash)
            });
        let Some(fix) = fix else {
            out.push_str(line);
            continue;
        };
        out.push_str(&csv_field(&fix.path));
        out.push(',');
        out.push_str(&encode_record_hash(&fix.actual));
        let _ = writeln!(out, ",{}", fix.len);
    }
    let tmp = record.with_file_name(format!("RECORD.{}.tmp", std::process::id()));
    std::fs::write(&tmp, out).with_context(|| format!("write {}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, record) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("replace {}", record.display()));
    }
    Ok(())
}

/// `path` as a RECORD CSV field: quoted, quotes doubled, only when it
/// holds a comma or a quote.
fn csv_field(path: &str) -> String {
    if path.contains([',', '"']) {
        format!("\"{}\"", path.replace('"', "\"\""))
    } else {
        path.to_string()
    }
}

/// The RECORD spelling of a digest: `sha256=<urlsafe base64, no pad>`.
fn encode_record_hash(digest: &[u8]) -> String {
    format!(
        "sha256={}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest)
    )
}

/// One RECORD line: `path,hash[,size]` with RFC 4180 quoting - paths
/// may contain commas and doubled quotes; the hash field is empty for
/// hashless entries. The trailing size field is not part of the
/// fingerprint, so it is dropped here. Returns `None` for lines that
/// are not a well-formed two-field record.
fn parse_record_line(raw: &str) -> Option<(String, String)> {
    let mut path = String::new();
    let mut hash = String::new();
    let mut field = String::new();
    // 0 = the path field, 1 = the hash field, 2+ = size and any tail
    // (kept out of the fingerprint).
    let mut field_idx = 0usize;
    let mut in_quotes = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes => {
                // Doubled quote = a literal quote inside the quoted
                // field; a lone one closes it.
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' => {
                // Opening quotes only start a field (RFC 4180).
                if !field.is_empty() {
                    return None;
                }
                in_quotes = true;
            }
            ',' if !in_quotes => match field_idx {
                0 => {
                    path = std::mem::take(&mut field);
                    field_idx = 1;
                }
                1 => {
                    hash = std::mem::take(&mut field);
                    field_idx = 2;
                }
                _ => {}
            },
            _ => field.push(c),
        }
    }
    if in_quotes {
        return None; // unterminated quoted field
    }
    if field_idx == 0 {
        return None; // no hash field at all
    }
    if field_idx == 1 {
        hash = field;
    }
    Some((path, hash))
}

/// RECORD hash fields are `sha256=<urlsafe base64, no padding>` (pip's
/// only digest algorithm; anything else is a format change upstream
/// and fails loudly rather than being skipped silently).
fn decode_record_hash(hash: &str) -> Result<Vec<u8>> {
    let encoded = hash
        .strip_prefix("sha256=")
        .ok_or_else(|| anyhow!("unsupported RECORD digest {hash:?}"))?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded)
        .with_context(|| format!("decode RECORD digest {hash:?}"))?;
    if bytes.len() != 32 {
        bail!("RECORD digest {hash:?} is not a sha256");
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected
    use super::*;

    fn b64(bytes: &[u8]) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(bytes))
    }

    /// An engine dir with an empty `venv/lib/python3.12/site-packages`;
    /// the `TempDir` handle keeps the tree alive for the caller's
    /// assertions.
    fn empty_venv() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("eng");
        let site = dir.join("venv/lib/python3.12/site-packages");
        std::fs::create_dir_all(&site).unwrap();
        (tmp, dir, site)
    }

    /// A venv with `entries` = (RECORD path, on-disk bytes or None for
    /// hashless-only) under one dist-info.
    fn venv_with(entries: &[(&str, Option<&[u8]>)]) -> (tempfile::TempDir, PathBuf) {
        let (tmp, dir, site) = empty_venv();
        add_dist(&site, "stub-1.0.dist-info", entries);
        (tmp, dir)
    }

    /// One `<name>.dist-info/RECORD` under `site` listing `entries`:
    /// `Some(bytes)` writes the file and its true digest, `None` only
    /// lists the path. When two distributions write the same path the
    /// later call leaves its copy on disk, as an installer does.
    fn add_dist(site: &Path, dist: &str, entries: &[(&str, Option<&[u8]>)]) {
        let mut record = String::new();
        for (path, bytes) in entries {
            if let Some(bytes) = bytes {
                let file = site.join(path);
                std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                std::fs::write(&file, bytes).unwrap();
                let _ = writeln!(record, "{path},sha256={},{}", b64(bytes), bytes.len());
            } else {
                let _ = writeln!(record, "{path},,");
            }
        }
        let _ = writeln!(record, "{dist}/RECORD,,");
        let dist_dir = site.join(dist);
        std::fs::create_dir_all(&dist_dir).unwrap();
        std::fs::write(dist_dir.join("RECORD"), record).unwrap();
    }

    const ALPHA_INIT: &[u8] = b"# alpha\n";
    const BETA_INIT: &[u8] = b"# beta\n";
    const ALPHA_COPY: &[u8] = b"print('alpha build backend')\n";
    const BETA_COPY: &[u8] = b"print('beta build backend')\n";

    /// A venv where `alpha-1.0.dist-info` and `beta-2.0.dist-info` both
    /// ship `shared/mod.py` with different bytes - the shape two wheels
    /// leave when each leaks a same-named module into site-packages.
    /// `beta_wins` picks whose copy the installer wrote last.
    fn overlapping_venv(beta_wins: bool) -> (tempfile::TempDir, PathBuf) {
        let (tmp, dir, site) = empty_venv();
        add_dist(
            &site,
            "alpha-1.0.dist-info",
            &[
                ("alpha/__init__.py", Some(ALPHA_INIT)),
                ("shared/mod.py", Some(ALPHA_COPY)),
            ],
        );
        add_dist(
            &site,
            "beta-2.0.dist-info",
            &[
                ("beta/__init__.py", Some(BETA_INIT)),
                ("shared/mod.py", Some(BETA_COPY)),
            ],
        );
        if !beta_wins {
            std::fs::write(site.join("shared/mod.py"), ALPHA_COPY).unwrap();
        }
        (tmp, dir)
    }

    #[test]
    fn unit__verify_venv_record__path_two_distributions_ship_passes_with_either_copy() {
        // A path holds one copy, so whichever distribution wrote last is
        // on disk and the other's RECORD can never match. Both outcomes
        // are the installer's own work, not a corrupt venv.
        let (_tmp_alpha, alpha_wins) = overlapping_venv(false);
        let (_tmp_beta, beta_wins) = overlapping_venv(true);
        let digest = verify_venv_record(&alpha_wins).unwrap();
        assert_eq!(
            verify_venv_record(&beta_wins).unwrap(),
            digest,
            "the fingerprint reads the RECORDs, not the winning copy"
        );
    }

    #[test]
    fn unit__verify_venv_record__shared_path_matching_no_claimant_names_every_distribution() {
        let (_tmp, dir) = overlapping_venv(true);
        std::fs::write(
            dir.join("venv/lib/python3.12/site-packages/shared/mod.py"),
            b"tampered\n",
        )
        .unwrap();
        let err = verify_venv_record(&dir).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("shared/mod.py"), "names the file: {msg}");
        assert!(msg.contains("drifted"), "names the drift: {msg}");
        assert!(
            msg.contains("alpha-1.0.dist-info") && msg.contains("beta-2.0.dist-info"),
            "names every distribution that ships it: {msg}"
        );
    }

    #[test]
    fn unit__verify_venv_record__fingerprint_keeps_every_claim_on_a_shared_path() {
        let (_tmp, dir) = overlapping_venv(true);
        let mut lines: Vec<String> = vec![
            "alpha-1.0.dist-info/RECORD,".to_string(),
            format!("alpha/__init__.py,sha256={}", b64(ALPHA_INIT)),
            "beta-2.0.dist-info/RECORD,".to_string(),
            format!("beta/__init__.py,sha256={}", b64(BETA_INIT)),
            // Both claims stay in: the losing one is a fact of the venv.
            format!("shared/mod.py,sha256={}", b64(ALPHA_COPY)),
            format!("shared/mod.py,sha256={}", b64(BETA_COPY)),
        ];
        lines.sort_unstable();
        let mut hasher = Sha256::new();
        for line in &lines {
            hasher.update(line.as_bytes());
            hasher.update(b"\n");
        }
        let expected = format!("{}{}", PIP_DIGEST_PREFIX, hex::encode(hasher.finalize()));
        assert_eq!(verify_venv_record(&dir).unwrap(), expected);
    }

    #[test]
    fn unit__parse_record_line__plain_two_fields() {
        let (path, hash) = parse_record_line("pkg/a.py,sha256=abc,12").unwrap();
        assert_eq!(path, "pkg/a.py");
        assert_eq!(hash, "sha256=abc");
    }

    #[test]
    fn unit__parse_record_line__quoted_path_with_comma_and_quote() {
        let raw = "\"weird, \"\"quoted\"\".py\",sha256=abc,12";
        let (path, hash) = parse_record_line(raw).unwrap();
        assert_eq!(path, "weird, \"quoted\".py");
        assert_eq!(hash, "sha256=abc");
    }

    #[test]
    fn unit__parse_record_line__hashless_and_malformed() {
        let (path, hash) = parse_record_line("stub/RECORD,,").unwrap();
        assert_eq!(path, "stub/RECORD");
        assert_eq!(hash, "");
        assert!(parse_record_line("no-second-field").is_none());
        assert!(parse_record_line("\"unterminated,sha256=abc").is_none());
    }

    #[test]
    fn unit__verify_venv_record__happy_path_stable_digest() {
        let (_tmp, dir) = venv_with(&[
            ("pkg/a.py", Some(b"alpha\n".as_slice())),
            ("pkg/sub/b.py", Some(b"beta\n".as_slice())),
        ]);
        let digest = verify_venv_record(&dir).unwrap();
        assert!(digest.starts_with("pip:"));
        assert_eq!(digest.len(), "pip:".len() + 64);
        // Re-verify yields the identical digest.
        assert_eq!(verify_venv_record(&dir).unwrap(), digest);
    }

    #[test]
    fn unit__verify_venv_record__digest_independent_of_walk_order() {
        // Two venvs with the same (path, hash) set must agree no matter
        // which RECORD or file the walk reaches first.
        let (_tmp_a, dir_a) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        let (_tmp_b, dir_b) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        assert_eq!(
            verify_venv_record(&dir_a).unwrap(),
            verify_venv_record(&dir_b).unwrap()
        );
    }

    #[test]
    fn unit__verify_venv_record__hashless_lines_fingerprint_the_manifest() {
        let (_tmp_a, dir_a) = venv_with(&[
            ("pkg/a.py", Some(b"alpha\n".as_slice())),
            ("pkg/extra.txt", None),
        ]);
        let (_tmp_b, dir_b) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        // The hashless entry exists on disk in neither case, but only
        // one manifest lists it - the digests must differ.
        assert_ne!(
            verify_venv_record(&dir_a).unwrap(),
            verify_venv_record(&dir_b).unwrap()
        );
    }

    #[test]
    fn unit__verify_venv_record__tampered_file_names_path_and_digests() {
        let (_tmp, dir) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        std::fs::write(
            dir.join("venv/lib/python3.12/site-packages/pkg/a.py"),
            b"tampered\n",
        )
        .unwrap();
        let err = verify_venv_record(&dir).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("pkg/a.py"), "names the file: {msg}");
        assert!(msg.contains("drifted"), "names the drift: {msg}");
    }

    #[test]
    fn unit__verify_venv_record__missing_recorded_file_fails() {
        let (_tmp, dir) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        std::fs::remove_file(dir.join("venv/lib/python3.12/site-packages/pkg/a.py")).unwrap();
        let err = verify_venv_record(&dir).unwrap_err();
        assert!(
            format!("{err:#}").contains("pkg/a.py"),
            "names the missing file: {err:#}"
        );
    }

    #[test]
    fn unit__verify_venv_record__nested_vendor_record_is_ignored() {
        // setuptools vendors wheels under `<pkg>/_vendor/*.dist-info`;
        // vendoring copies the Python files but drops the wheel's scripts,
        // so those nested RECORDs list files this venv never had. Only
        // distributions installed directly into site-packages own their
        // RECORD - the nested ones must not fail the walk.
        let (_tmp, dir) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        let vendor_dist = dir
            .join("venv/lib/python3.12/site-packages/setuptools/_vendor")
            .join("vendored-1.0.dist-info");
        std::fs::create_dir_all(&vendor_dist).unwrap();
        std::fs::write(
            vendor_dist.join("RECORD"),
            format!("bin/tool,sha256={},5\n", b64(b"dropped-script")),
        )
        .unwrap();
        let digest = verify_venv_record(&dir).unwrap();
        // And the nested RECORD's phantom file stayed out of the fingerprint.
        let (_tmp2, dir2) = venv_with(&[("pkg/a.py", Some(b"alpha\n".as_slice()))]);
        assert_eq!(digest, verify_venv_record(&dir2).unwrap());
    }

    #[test]
    fn unit__verify_venv_record__engine_dir_without_venv_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let err = verify_venv_record(tmp.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("no venv"),
            "honest error, not a silent pass: {err:#}"
        );
    }

    #[test]
    fn unit__verify_venv_record__empty_venv_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("eng");
        std::fs::create_dir_all(dir.join("venv")).unwrap();
        let err = verify_venv_record(&dir).unwrap_err();
        assert!(
            format!("{err:#}").contains("no RECORD"),
            "a venv without manifests cannot be verified: {err:#}"
        );
    }

    #[test]
    fn unit__verify_venv_record__path_escaping_the_venv_is_refused() {
        let (_tmp, dir) = venv_with(&[]);
        let dist = dir.join("venv/lib/python3.12/site-packages/stub-1.0.dist-info");
        // Four `..` from site-packages lands OUTSIDE the venv (three is
        // the legitimate venv/bin hop); the target exists and matches
        // its digest so the failure is the containment guard alone.
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("bin/python"), b"xxxxxxx").unwrap();
        let escaping = format!(
            "../../../../bin/python,sha256={},7\nstub-1.0.dist-info/RECORD,,\n",
            b64(b"xxxxxxx")
        );
        std::fs::write(dist.join("RECORD"), escaping).unwrap();
        let err = verify_venv_record(&dir).unwrap_err();
        assert!(
            format!("{err:#}").contains("outside the venv"),
            "containment guard fires: {err:#}"
        );
    }

    const SHIPPED: &[u8] = b"# shipped bytes\n";
    /// What the publisher hashed before its build touched the file.
    const CLAIMED: &[u8] = b"# bytes hashed before the build touched the file\n";
    const WEIRD: &[u8] = b"# comma path\n";
    const OTHER: &[u8] = b"# other\n";

    /// The `stub-1.0.dist-info` files, all carrying the bytes their
    /// wheel shipped.
    fn stub_files(site: &Path) {
        std::fs::create_dir_all(site.join("stub-1.0.dist-info")).unwrap();
        std::fs::create_dir_all(site.join("stub")).unwrap();
        for (path, bytes) in [
            ("stub/__init__.py", &b"# stub\n"[..]),
            ("stub/mod.py", SHIPPED),
            ("stub/weird, name.py", WEIRD),
            ("stub/other.py", OTHER),
        ] {
            std::fs::write(site.join(path), bytes).unwrap();
        }
    }

    /// The RECORD of `stub-1.0.dist-info`; `mod_hash` and `weird_hash`
    /// are the digests it claims for the two files under test.
    fn stub_record(mod_hash: &str, weird_hash: &str) -> String {
        format!(
            "stub/__init__.py,sha256={},{}\nstub/mod.py,sha256={mod_hash},{}\n\
             \"stub/weird, name.py\",sha256={weird_hash},{}\n\
             stub/other.py,sha256={},{}\nstub-1.0.dist-info/RECORD,,\n",
            b64(b"# stub\n"),
            "# stub\n".len(),
            SHIPPED.len(),
            WEIRD.len(),
            b64(OTHER),
            OTHER.len(),
        )
    }

    /// A venv faithful to its wheel whose RECORD mis-states two files.
    /// Returns (eng dir, site-packages, the RECORD as written).
    fn stale_wheel_venv() -> (tempfile::TempDir, PathBuf, PathBuf, String) {
        let (tmp, dir, site) = empty_venv();
        stub_files(&site);
        let record = stub_record(&b64(CLAIMED), &b64(CLAIMED));
        std::fs::write(site.join("stub-1.0.dist-info/RECORD"), &record).unwrap();
        (tmp, dir, site, record)
    }

    /// The same wheel as the installer leaves it unpacked: one archive
    /// root holding the RECORD and the files; `mod_bytes` and
    /// `weird_bytes` are what this copy of the two files under test
    /// carries. Returns the cache dir.
    fn unpack_wheel_in_cache(
        tmp: &Path,
        record: &str,
        mod_bytes: &[u8],
        weird_bytes: &[u8],
    ) -> PathBuf {
        let archive = tmp.join("cache/archive-v0/wheel-id");
        stub_files(&archive);
        std::fs::write(archive.join("stub/mod.py"), mod_bytes).unwrap();
        std::fs::write(archive.join("stub/weird, name.py"), weird_bytes).unwrap();
        std::fs::write(archive.join("stub-1.0.dist-info/RECORD"), record).unwrap();
        tmp.join("cache")
    }

    #[test]
    fn unit__correct_stale_publisher_digests__rewrites_only_wheel_backed_lines() {
        let (tmp, dir, site, record) = stale_wheel_venv();
        let record_path = site.join("stub-1.0.dist-info/RECORD");
        // A genuine fault rides along: bytes neither the RECORD nor the
        // wheel knows.
        std::fs::write(site.join("stub/other.py"), b"# tampered\n").unwrap();
        let cache = unpack_wheel_in_cache(tmp.path(), &record, SHIPPED, WEIRD);

        let corrected = correct_stale_publisher_digests(&dir, &cache).unwrap();
        assert_eq!(
            corrected,
            vec![
                ("stub-1.0.dist-info".to_string(), "stub/mod.py".to_string()),
                (
                    "stub-1.0.dist-info".to_string(),
                    "stub/weird, name.py".to_string()
                ),
            ],
            "exactly the two lines the cached wheel backs are corrected"
        );

        let after = std::fs::read_to_string(&record_path).unwrap();
        assert_eq!(
            after,
            stub_record(&b64(SHIPPED), &b64(WEIRD)),
            "only the two stale lines change; path spelling kept, size true"
        );
        assert!(!after.contains("RECORD."), "no temp file left behind");
        let mut entries: Vec<String> = std::fs::read_dir(site.join("stub-1.0.dist-info"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(
            entries,
            ["RECORD"],
            "the rewrite leaves no temp file behind"
        );

        // The genuine fault still fails the strict check, naming its file.
        let err = verify_venv_record(&dir).unwrap_err();
        let text = format!("{err:#}");
        assert!(
            text.contains("stub/other.py") && text.contains("drifted from its RECORD"),
            "{text}"
        );

        // With the file itself right again, the digest equals that of a
        // venv whose RECORD was correct from the start.
        std::fs::write(site.join("stub/other.py"), OTHER).unwrap();
        let honest = tempfile::tempdir().unwrap();
        let honest_site = honest.path().join("venv/lib/python3.12/site-packages");
        stub_files(&honest_site);
        std::fs::write(
            honest_site.join("stub-1.0.dist-info/RECORD"),
            stub_record(&b64(SHIPPED), &b64(WEIRD)),
        )
        .unwrap();
        assert_eq!(
            verify_venv_record(&dir).unwrap(),
            verify_venv_record(honest.path()).unwrap(),
            "a corrected venv fingerprints exactly like an honest one"
        );
    }

    #[test]
    fn unit__correct_stale_publisher_digests__without_a_cached_wheel_nothing_changes() {
        let (tmp, dir, site, record) = stale_wheel_venv();
        let record_path = site.join("stub-1.0.dist-info/RECORD");
        let before = verify_venv_record(&dir).unwrap_err();
        assert!(
            format!("{before:#}").contains("stub/mod.py"),
            "the stale RECORD fails the strict check: {before:#}"
        );

        // No unpacked wheel of that distribution anywhere.
        let bare_cache = tmp.path().join("bare-cache");
        std::fs::create_dir_all(bare_cache.join("archive-v0/some-other-wheel")).unwrap();
        assert_eq!(
            correct_stale_publisher_digests(&dir, &bare_cache).unwrap(),
            vec![]
        );
        assert_eq!(std::fs::read_to_string(&record_path).unwrap(), record);

        // A cached wheel whose copies carry the CLAIMED bytes instead:
        // the install is at fault, the RECORD is right to disagree.
        let cache = unpack_wheel_in_cache(tmp.path(), &record, CLAIMED, CLAIMED);
        assert_eq!(
            correct_stale_publisher_digests(&dir, &cache).unwrap(),
            vec![]
        );
        assert_eq!(
            std::fs::read_to_string(&record_path).unwrap(),
            record,
            "RECORD untouched"
        );

        // A cache dir that does not exist is not an error either.
        assert_eq!(
            correct_stale_publisher_digests(&dir, &tmp.path().join("nowhere")).unwrap(),
            vec![]
        );
    }
}
