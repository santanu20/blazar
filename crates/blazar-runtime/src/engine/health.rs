//! Lane health: can this lane's server start on the host as it is now?
//!
//! A lane links shared libraries that live outside its directory - most
//! often a CUDA runtime from a toolkit that was present when the lane
//! was built. When the host drops or upgrades one, the lane dies with
//! exit 127 and used to say nothing: `engine list` showed it installed,
//! every daemon boot logged a reprobe failure, and the rescue path could
//! still route a model onto it.
//!
//! [`sweep_lane_health`] asks the system loader what it cannot resolve
//! (`ldd` on Linux, the binaries' own load commands and import tables on
//! macOS and Windows: [`super::loader`]) and records the answer in the
//! lane manifest (`broken`); routing skips such lanes. [`restore_runtime`]
//! then puts the official CUDA runtime redistributions (NVIDIA's `PyPI`
//! wheels, Linux lanes) back into the lane directory, where the lane's
//! `$ORIGIN` runpath finds them ahead of any system copy.

use std::collections::BTreeSet;
#[cfg(unix)]
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use blazar_core::dirs::BlazarDirs;
use blazar_core::store::BrokenLane;
use sha2::{Digest, Sha256};

use super::gh::{GhAsset, GhClient};
use super::manifest::{CudaWheel, Manifest};

/// Passes of "restore, then ask the loader again": a restored library
/// can depend on another one (`libcublas` needs `libnvJitLink`), and
/// that dependency only shows once its dependent resolves.
const RESTORE_PASSES: usize = 4;
/// Upper bound on one wheel; the largest CUDA runtime wheel is ~1 GiB.
const WHEEL_BYTES_CAP: u64 = 4 * 1024 * 1024 * 1024;
/// One stalled transfer must not hold an update open forever.
const WHEEL_DOWNLOAD_TIMEOUT: Duration = Duration::from_hours(1);
/// Project index URL of the package store the CUDA wheels come from
/// (NVIDIA publishes its redistributable CUDA runtime wheels on `PyPI`).
pub const PYPI_PROJECT_JSON: &str = "https://pypi.org/pypi";
/// The project index is a few KB; anything larger is not an index.
const PYPI_JSON_CAP: usize = 4 * 1024 * 1024;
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

/// The Linux half of [`super::loader::missing_shared_libs`], with the
/// question answered: `Err` when the host offers no way to ask. A
/// `search` directory goes in front of the loader's path, so the answer
/// reflects a lane that carries its own libraries.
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
        let Ok(mut manifest) = Manifest::from_row(&row) else {
            continue;
        };
        let server = PathBuf::from(manifest.anchored_clone(&dirs.data_dir).server_path);
        let missing = super::loader::missing_shared_libs(&server);
        match (&manifest.broken, missing.is_empty()) {
            (None, false) => {
                tracing::warn!(
                    tag = %row.tag,
                    "lane cannot start: the system loader cannot find {libs} - `blazar engine repair` repairs what it can",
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
                    "lane still cannot start (needs {libs}) - `blazar engine repair` repairs it",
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

/// The `PyPI` project that redistributes a CUDA runtime library, and the
/// directory its wheel keeps the libraries in, from the soname
/// (`libcublas.so.12`). `None` = not a library the CUDA wheels carry
/// (the driver's `libcuda.so.1`, system libraries): those cannot be
/// restored by Blazar.
pub(crate) fn cuda_package_for(soname: &str) -> Option<(String, &'static str)> {
    let (stem, version) = soname.rsplit_once(".so.")?;
    let major = version.split('.').next()?;
    if major.is_empty() || !major.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (family, subdir) = match stem {
        "libcudart" => ("cuda-runtime", "cuda_runtime"),
        "libcublas" | "libcublasLt" => ("cublas", "cublas"),
        "libnvJitLink" => ("nvjitlink", "nvjitlink"),
        _ => return None,
    };
    Some((format!("nvidia-{family}-cu{major}"), subdir))
}

/// A runtime a lane may link that no lane install carries, so a repair
/// cannot put it back. Each comes with something installed on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SystemRuntime {
    /// The Microsoft Visual C++ 2015-2022 Redistributable, which the
    /// Windows lane binaries link (`MSVCP140.dll`, `VCRUNTIME140_1.dll`).
    VisualCpp,
    /// The Vulkan loader, which comes with the graphics driver.
    VulkanLoader,
    /// The library of the installed NVIDIA driver.
    NvidiaDriver,
    /// The library of the installed AMD `ROCm` driver.
    AmdDriver,
}

impl SystemRuntime {
    /// The runtime's plain name, for the statement of where a library is.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::VisualCpp => "the Microsoft Visual C++ 2015-2022 Redistributable",
            Self::VulkanLoader => "the Vulkan loader",
            Self::NvidiaDriver => "the NVIDIA driver",
            Self::AmdDriver => "the AMD ROCm driver",
        }
    }

    /// What to install, in one line.
    pub(crate) fn how_to_install(self) -> String {
        match self {
            Self::VisualCpp => {
                // The x64 download link is official; no official short link
                // exists for ARM64, so that host is told the edition by name.
                if std::env::consts::ARCH == "x86_64" {
                    "install the Microsoft Visual C++ 2015-2022 Redistributable \
                     (https://aka.ms/vc_redist.x64.exe)"
                } else {
                    "install the Microsoft Visual C++ 2015-2022 Redistributable for ARM64"
                }
            }
            Self::VulkanLoader => {
                "install the graphics driver for the GPU, which brings the Vulkan \
                 loader (vulkan-1.dll on Windows, libvulkan.so.1 on Linux)"
            }
            Self::NvidiaDriver => {
                "install the NVIDIA driver for the GPU, which brings its library \
                 (libcuda.so.1, nvcuda.dll on Windows)"
            }
            Self::AmdDriver => {
                "install the AMD ROCm driver for the GPU, which brings its library \
                 (libamdhip64.so, amdhip64.dll on Windows)"
            }
        }
        .to_string()
    }
}

/// The runtime a missing library belongs to, when it is one no lane
/// install carries. Only the last path component counts: Windows names a
/// plain file, Linux a soname, macOS an install name with directories.
pub(crate) fn system_runtime_of(soname: &str) -> Option<SystemRuntime> {
    let leaf = soname.rsplit(['/', '\\']).next().unwrap_or(soname);
    let leaf = leaf.to_ascii_lowercase();
    if let Some(stem) = leaf.strip_suffix(".dll") {
        // The debug variants (`msvcp140d.dll`) ship with Visual Studio
        // only, so no redistributable installs them: not counted.
        let visual_cpp = ["msvcp140", "vcruntime140", "concrt140", "vcomp140"]
            .iter()
            .any(|family| stem.starts_with(family) && !stem.ends_with('d'));
        if visual_cpp {
            return Some(SystemRuntime::VisualCpp);
        }
    }
    let starts = |prefix: &str| leaf.starts_with(prefix);
    match leaf.as_str() {
        "vulkan-1.dll" => Some(SystemRuntime::VulkanLoader),
        "nvcuda.dll" => Some(SystemRuntime::NvidiaDriver),
        "amdhip64.dll" | "amdhip64_.dll" => Some(SystemRuntime::AmdDriver),
        _ if starts("libvulkan.so") => Some(SystemRuntime::VulkanLoader),
        _ if starts("libcuda.so") => Some(SystemRuntime::NvidiaDriver),
        _ if starts("libamdhip64.so") => Some(SystemRuntime::AmdDriver),
        _ => None,
    }
}

/// The runtimes behind a lane's missing libraries, when every one of them
/// comes from a runtime no lane install carries; each runtime once.
pub(crate) fn system_runtimes(missing: &[String]) -> Option<Vec<SystemRuntime>> {
    let mut runtimes = missing
        .iter()
        .map(|library| system_runtime_of(library))
        .collect::<Option<Vec<_>>>()?;
    runtimes.sort_unstable();
    runtimes.dedup();
    (!runtimes.is_empty()).then_some(runtimes)
}

/// One wheel of the package store: where to fetch it, the digest the
/// index states for it, and its file name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PypiWheel {
    pub url: String,
    pub sha256: String,
    pub filename: String,
}

/// Keyword `PyPI` wheel file names carry for this CPU architecture.
fn wheel_arch_keyword() -> Option<&'static str> {
    match std::env::consts::ARCH {
        "x86_64" => Some("x86_64"),
        "aarch64" => Some("aarch64"),
        _ => None,
    }
}

/// The wheel the project index lists for the latest release that runs
/// on `arch` (`x86_64`, `aarch64`): a `manylinux` wheel with a sha256.
/// Source archives and wheels for other architectures are passed over.
pub(crate) fn pick_pypi_wheel(json: &str, arch: &str) -> Option<PypiWheel> {
    let index: serde_json::Value = serde_json::from_str(json).ok()?;
    index.get("urls")?.as_array()?.iter().find_map(|file| {
        let field = |name: &str| file.get(name)?.as_str();
        let packagetype = field("packagetype")?;
        let filename = field("filename")?;
        let is_wheel = packagetype == "bdist_wheel"
            && filename.contains("manylinux")
            && filename.contains(arch);
        if !is_wheel {
            return None;
        }
        let sha256 = file.get("digests")?.get("sha256")?.as_str()?;
        let url = field("url")?;
        (!sha256.is_empty() && !url.is_empty()).then(|| PypiWheel {
            url: url.to_string(),
            sha256: sha256.to_string(),
            filename: filename.to_string(),
        })
    })
}

/// The listed file that is exactly the wheel an earlier repair
/// recorded: same file name and same digest. Anything else (the file
/// re-uploaded, renamed, or gone from the index) is not the recorded
/// build and returns `None`, so the caller takes the newest wheel.
fn recorded_pypi_wheel(json: &str, recorded: &CudaWheel) -> Option<PypiWheel> {
    let index: serde_json::Value = serde_json::from_str(json).ok()?;
    index.get("urls")?.as_array()?.iter().find_map(|file| {
        let field = |name: &str| file.get(name)?.as_str();
        let sha256 = file.get("digests")?.get("sha256")?.as_str()?;
        let url = field("url")?;
        (field("filename")? == recorded.filename && sha256 == recorded.sha256 && !url.is_empty())
            .then(|| PypiWheel {
                url: url.to_string(),
                sha256: sha256.to_string(),
                filename: recorded.filename.clone(),
            })
    })
}

async fn fetch_project_index(index_root: &str, project: &str) -> Result<String> {
    let url = format!("{index_root}/{project}/json");
    let client = super::capability_registry::http();
    let mut resp = client
        .get(&url)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .with_context(|| format!("fetch the package index of {project}"))?;
    if !resp.status().is_success() {
        bail!(
            "the package index answered HTTP {} for {project}",
            resp.status()
        );
    }
    super::capability_registry::read_body_bounded_shared(
        &mut resp,
        &url,
        PYPI_JSON_CAP,
        "package index",
    )
    .await
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("read {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Where a wheel is kept once fetched: `<cache root>/cuda-runtime/<sha256>/`.
/// The cache holds the wheel archive only; the one extracted copy of its
/// libraries is kept on the data dir (`shared_root`), where the lanes are,
/// so a lane can hard-link it. Without a cache root the wheel lives in a
/// scratch directory for the length of the repair.
struct WheelStore {
    dir: PathBuf,
    _scratch: Option<tempfile::TempDir>,
}

impl WheelStore {
    /// Where wheel archives live under a download cache root.
    fn archived_dir(cache_root: &Path) -> PathBuf {
        cache_root.join("cuda-runtime")
    }

    fn open(cache_root: Option<&Path>) -> Result<Self> {
        if let Some(root) = cache_root {
            let dir = Self::archived_dir(root);
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("create the CUDA runtime cache {}", dir.display()))?;
            Ok(Self {
                dir,
                _scratch: None,
            })
        } else {
            let scratch =
                tempfile::tempdir().context("create a scratch directory for a CUDA wheel")?;
            Ok(Self {
                dir: scratch.path().to_path_buf(),
                _scratch: Some(scratch),
            })
        }
    }

    /// Fetch the wheel, or take the cached copy when it still hashes to
    /// the digest the index states. A copy that hashes differently is
    /// replaced, never trusted.
    async fn fetch(&self, wheel: &PypiWheel) -> Result<PathBuf> {
        let dir = self.dir.join(&wheel.sha256);
        std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
        let dest = dir.join(&wheel.filename);
        if dest.is_file() {
            match file_sha256(&dest) {
                Ok(digest) if digest == wheel.sha256 => return Ok(dest),
                Ok(digest) => {
                    tracing::warn!(
                        "cached CUDA wheel {} hashes to {digest}, not {} - fetching it again",
                        wheel.filename,
                        wheel.sha256
                    );
                    let _ = std::fs::remove_file(&dest);
                }
                Err(e) => {
                    tracing::warn!(
                        "cached CUDA wheel {} is unreadable ({e:#}) - fetching it again",
                        wheel.filename
                    );
                    let _ = std::fs::remove_file(&dest);
                }
            }
        }
        let part = dir.join(format!("{}.part", wheel.filename));
        let client = super::capability_registry::http();
        let mut resp = client
            .get(&wheel.url)
            .timeout(WHEEL_DOWNLOAD_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("download the CUDA wheel {}", wheel.filename))?;
        if !resp.status().is_success() {
            bail!(
                "the CUDA wheel {} answered HTTP {}",
                wheel.filename,
                resp.status()
            );
        }
        // The partial file is replaced only after the digest checks
        // out, so a transfer cut short leaves no half library behind.
        let mut file =
            std::fs::File::create(&part).with_context(|| format!("create {}", part.display()))?;
        let mut hasher = Sha256::new();
        let mut written = 0_u64;
        loop {
            let Some(chunk) = resp
                .chunk()
                .await
                .with_context(|| format!("read the CUDA wheel {}", wheel.filename))?
            else {
                break;
            };
            written += u64::try_from(chunk.len()).unwrap_or(u64::MAX);
            if written > WHEEL_BYTES_CAP {
                let _ = std::fs::remove_file(&part);
                bail!(
                    "the CUDA wheel {} is over the 4 GiB cap - refusing it",
                    wheel.filename
                );
            }
            file.write_all(&chunk)
                .with_context(|| format!("write {}", part.display()))?;
            hasher.update(&chunk);
        }
        drop(file);
        let digest = hex::encode(hasher.finalize());
        if digest != wheel.sha256 {
            let _ = std::fs::remove_file(&part);
            bail!(
                "the CUDA wheel {} failed its sha256 check: the index states {}, the download hashed to {digest}",
                wheel.filename,
                wheel.sha256
            );
        }
        std::fs::rename(&part, &dest)
            .with_context(|| format!("move {} to {}", part.display(), dest.display()))?;
        Ok(dest)
    }
}

/// Install the shared libraries a wheel carries under
/// `nvidia/<subdir>/lib/` into `dest`, streaming each entry (the
/// libraries run to hundreds of MiB). Everything else in the wheel -
/// Python shims, headers - is left out. Returns the installed file
/// names. Each library lands through a temp file and a rename, so the
/// loader never meets a half-written one.
pub(crate) fn extract_wheel_libs(wheel: &Path, subdir: &str, dest: &Path) -> Result<Vec<String>> {
    let file = std::fs::File::open(wheel)
        .with_context(|| format!("open the CUDA wheel {}", wheel.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("read the CUDA wheel {}", wheel.display()))?;
    let prefix = format!("nvidia/{subdir}/lib/");
    let mut installed = Vec::new();
    for index in 0..archive.len() {
        let mut entry = archive
            .by_index(index)
            .with_context(|| format!("read entry {index} of {}", wheel.display()))?;
        let name = entry
            .name()
            .with_context(|| format!("read the name of entry {index} in {}", wheel.display()))?
            .into_owned();
        let Some(relative) = name.strip_prefix(&prefix) else {
            continue;
        };
        // Built from the entry's file name alone: a wheel entry can
        // never name a path outside the lane directory.
        if relative.is_empty() || relative.contains('/') {
            continue;
        }
        let target = dest.join(relative);
        #[cfg(unix)]
        if entry.is_symlink() {
            use std::os::unix::ffi::OsStrExt;
            let mut link_to = Vec::new();
            entry.read_to_end(&mut link_to)?;
            let _ = std::fs::remove_file(&target);
            std::os::unix::fs::symlink(std::ffi::OsStr::from_bytes(&link_to), &target)
                .with_context(|| format!("link {}", target.display()))?;
            installed.push(relative.to_string());
            continue;
        }
        if entry.is_dir() {
            continue;
        }
        let part = dest.join(format!(".{relative}.part"));
        let mut out =
            std::fs::File::create(&part).with_context(|| format!("create {}", part.display()))?;
        std::io::copy(&mut entry, &mut out)
            .with_context(|| format!("extract {relative} from the CUDA wheel"))?;
        drop(out);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = entry.unix_mode().unwrap_or(0o644) | 0o444;
            let _ = std::fs::set_permissions(&part, std::fs::Permissions::from_mode(mode));
        }
        std::fs::rename(&part, &target)
            .with_context(|| format!("move {} to {}", part.display(), target.display()))?;
        installed.push(relative.to_string());
    }
    installed.sort();
    Ok(installed)
}

/// The one extracted copy of a wheel's libraries:
/// `<shared root>/<sha256>/lib-<subdir>/`. The first repair extracts the
/// wheel into a staging directory and publishes it under a single rename,
/// so a lane never links against a half-extracted copy; a repair that lost
/// the race to another one adopts the winner's copy.
fn extracted_libs_dir(
    wheel: &Path,
    sha256: &str,
    subdir: &str,
    store_root: &Path,
) -> Result<PathBuf> {
    let wheel_dir = store_root.join(sha256);
    let extracted = wheel_dir.join(format!("lib-{subdir}"));
    if extracted.is_dir() {
        return Ok(extracted);
    }
    std::fs::create_dir_all(&wheel_dir)
        .with_context(|| format!("create {}", wheel_dir.display()))?;
    let staging = tempfile::Builder::new()
        .prefix(".extract-")
        .tempdir_in(&wheel_dir)
        .with_context(|| format!("stage the extracted runtime under {}", wheel_dir.display()))?;
    extract_wheel_libs(wheel, subdir, staging.path())?;
    match std::fs::rename(staging.path(), &extracted) {
        Ok(()) => {
            // The staging directory is the published copy now: it must
            // outlive this call instead of being removed on drop.
            let _published = staging.keep();
        }
        Err(_) if extracted.is_dir() => {}
        Err(e) => {
            return Err(e)
                .with_context(|| format!("publish the extracted runtime {}", extracted.display()));
        }
    }
    Ok(extracted)
}

/// How a library reached the lane: a hard link to the shared copy, or a
/// copy because the file system refused the link.
#[derive(Debug)]
enum Placement {
    Linked,
    Copied(std::io::Error),
}

/// Put one shared library into the lane as a hard link. A file system
/// that refuses the link gets a copy, and the refusal comes back with it.
/// A file already at the destination is replaced.
fn place_file(
    src: &Path,
    dest: &Path,
    link: impl Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<Placement> {
    if dest.symlink_metadata().is_ok() {
        std::fs::remove_file(dest).with_context(|| format!("replace {}", dest.display()))?;
    }
    match link(src, dest) {
        Ok(()) => Ok(Placement::Linked),
        Err(refusal) => {
            std::fs::copy(src, dest)
                .with_context(|| format!("copy {} into the lane", dest.display()))?;
            Ok(Placement::Copied(refusal))
        }
    }
}

/// Link every library of the shared copy into the lane: regular files as
/// hard links, a symlinked soname recreated. `on_fallback` hears of every
/// file that had to be copied instead. Returns the names placed.
fn link_dir_libs(
    src: &Path,
    dest: &Path,
    on_fallback: &mut dyn FnMut(&str, &std::io::Error),
) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(src).with_context(|| format!("read {}", src.display()))? {
        let entry = entry.with_context(|| format!("read {}", src.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let target = dest.join(&name);
        let kind = entry
            .file_type()
            .with_context(|| format!("inspect {}", entry.path().display()))?;
        #[cfg(unix)]
        if kind.is_symlink() {
            let link_to = std::fs::read_link(entry.path())
                .with_context(|| format!("read the link {}", entry.path().display()))?;
            let _ = std::fs::remove_file(&target);
            std::os::unix::fs::symlink(&link_to, &target)
                .with_context(|| format!("link {}", target.display()))?;
            names.push(name);
            continue;
        }
        if !kind.is_file() {
            continue;
        }
        let placed = place_file(&entry.path(), &target, |source, target| {
            std::fs::hard_link(source, target)
        })?;
        if let Placement::Copied(refusal) = placed {
            on_fallback(&name, &refusal);
        }
        names.push(name);
    }
    names.sort();
    Ok(names)
}

/// What a relink pass did: one line per event, for the caller to print.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RelinkReport {
    pub lines: Vec<String>,
    pub linked: usize,
    pub freed_bytes: u64,
}

#[cfg(unix)]
struct SharedLib {
    path: PathBuf,
    len: u64,
    dev: u64,
    ino: u64,
}

/// Every regular file under `<shared_root>/<digest>/lib-*/`, by name.
#[cfg(unix)]
fn index_shared_libs(shared_root: &Path) -> Result<BTreeMap<String, SharedLib>> {
    use std::os::unix::fs::MetadataExt as _;

    let mut index = BTreeMap::new();
    let digest_dirs = match std::fs::read_dir(shared_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(index),
        Err(error) => {
            return Err(error).with_context(|| {
                format!("read the shared runtime copy {}", shared_root.display())
            });
        }
    };
    for digest_dir in digest_dirs {
        let digest_dir = digest_dir.with_context(|| format!("read {}", shared_root.display()))?;
        if !digest_dir.file_type()?.is_dir() {
            continue;
        }
        for lib_dir in std::fs::read_dir(digest_dir.path())
            .with_context(|| format!("read {}", digest_dir.path().display()))?
        {
            let lib_dir =
                lib_dir.with_context(|| format!("read {}", digest_dir.path().display()))?;
            if !lib_dir.file_name().to_string_lossy().starts_with("lib-") {
                continue;
            }
            for file in std::fs::read_dir(lib_dir.path())
                .with_context(|| format!("read {}", lib_dir.path().display()))?
            {
                let file = file.with_context(|| format!("read {}", lib_dir.path().display()))?;
                let meta = std::fs::symlink_metadata(file.path())
                    .with_context(|| format!("read {}", file.path().display()))?;
                if !meta.is_file() {
                    continue;
                }
                index.insert(
                    file.file_name().to_string_lossy().into_owned(),
                    SharedLib {
                        path: file.path(),
                        len: meta.len(),
                        dev: meta.dev(),
                        ino: meta.ino(),
                    },
                );
            }
        }
    }
    Ok(index)
}

/// The `nvidia/<name>/lib/` directories a CUDA wheel carries.
#[cfg(unix)]
fn wheel_subdirs(wheel: &Path) -> Result<BTreeSet<String>> {
    let mut subdirs = BTreeSet::new();
    let mut archive = zip::ZipArchive::new(
        std::fs::File::open(wheel).with_context(|| format!("open {}", wheel.display()))?,
    )
    .with_context(|| format!("read the wheel {}", wheel.display()))?;
    for index in 0..archive.len() {
        let entry = archive
            .by_index(index)
            .with_context(|| format!("read entry {index} of {}", wheel.display()))?;
        let name = entry
            .name()
            .with_context(|| format!("read the name of entry {index} in {}", wheel.display()))?
            .into_owned();
        let Some((subdir, _)) = name
            .strip_prefix("nvidia/")
            .and_then(|rest| rest.split_once("/lib/"))
        else {
            continue;
        };
        subdirs.insert(subdir.to_string());
    }
    Ok(subdirs)
}

/// Extract every cached wheel archive into the shared copy when its
/// libraries are not there yet, so a shared copy that was lost (or a lane
/// repaired before shared copies existed) is rebuilt without the network.
#[cfg(unix)]
fn extract_archived_wheels(
    cache_root: &Path,
    shared_root: &Path,
    report: &mut RelinkReport,
) -> Result<()> {
    let archived = WheelStore::archived_dir(cache_root);
    let digest_dirs = match std::fs::read_dir(&archived) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("read the wheel cache {}", archived.display()));
        }
    };
    for digest_dir in digest_dirs {
        let digest_dir = digest_dir.with_context(|| format!("read {}", archived.display()))?;
        let digest = digest_dir.file_name().to_string_lossy().into_owned();
        for wheel in std::fs::read_dir(digest_dir.path())
            .with_context(|| format!("read {}", digest_dir.path().display()))?
        {
            let wheel = wheel.with_context(|| format!("read {}", digest_dir.path().display()))?;
            let path = wheel.path();
            if path.extension().is_none_or(|ext| ext != "whl") {
                continue;
            }
            let subdirs = wheel_subdirs(&path)?;
            let missing: Vec<&String> = subdirs
                .iter()
                .filter(|subdir| {
                    !shared_root
                        .join(&digest)
                        .join(format!("lib-{subdir}"))
                        .is_dir()
                })
                .collect();
            if missing.is_empty() {
                continue;
            }
            let filename = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            if file_sha256(&path)? != digest {
                report.lines.push(format!(
                    "cached wheel {filename} does not hash to its digest - not extracted into the shared copy"
                ));
                continue;
            }
            for subdir in missing {
                extracted_libs_dir(&path, &digest, subdir, shared_root)?;
            }
            report
                .lines
                .push(format!("extracted {filename} into the shared runtime copy"));
        }
    }
    Ok(())
}

/// `path`'s content digest, each path hashed once per pass.
#[cfg(unix)]
fn content_digest(path: &Path, digests: &mut HashMap<PathBuf, String>) -> Result<String> {
    if let Some(digest) = digests.get(path) {
        return Ok(digest.clone());
    }
    let digest = file_sha256(path)?;
    digests.insert(path.to_path_buf(), digest.clone());
    Ok(digest)
}

/// Replace each lane's own copies of the CUDA runtime libraries with hard
/// links to the shared copy. A lane file is replaced only when a shared
/// file has the same name, size and content, and it already is the shared
/// file nothing happens, so an unchanged installation hashes nothing.
/// Cached wheel archives whose libraries are missing from the shared copy
/// are extracted there first. Nothing is downloaded.
#[cfg(unix)]
pub fn relink_shared_runtime(
    lanes: &[(String, PathBuf)],
    cache_root: &Path,
    shared_root: &Path,
) -> Result<RelinkReport> {
    use std::os::unix::fs::MetadataExt as _;

    let mut report = RelinkReport::default();
    extract_archived_wheels(cache_root, shared_root, &mut report)?;
    let shared = index_shared_libs(shared_root)?;
    if shared.is_empty() {
        return Ok(report);
    }

    let mut digests: HashMap<PathBuf, String> = HashMap::new();

    for (tag, lane_dir) in lanes {
        let entries = match std::fs::read_dir(lane_dir) {
            Ok(entries) => entries,
            Err(error) => {
                report.lines.push(format!(
                    "could not read lane {tag} ({error}) - its files were left alone"
                ));
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    report.lines.push(format!(
                        "could not read lane {tag} ({error}) - its files were left alone"
                    ));
                    break;
                }
            };
            let meta = match entry.metadata() {
                Ok(meta) => meta,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    report.lines.push(format!(
                        "could not read {} ({error})",
                        entry.path().display()
                    ));
                    continue;
                }
            };
            if !meta.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(shared) = shared.get(&name) else {
                continue;
            };
            if meta.dev() == shared.dev && meta.ino() == shared.ino {
                continue;
            }
            if meta.len() != shared.len {
                continue;
            }
            let lane_digest = content_digest(&entry.path(), &mut digests)?;
            let shared_digest = content_digest(&shared.path, &mut digests)?;
            if lane_digest != shared_digest {
                continue;
            }
            let staging = lane_dir.join(format!(".{name}.relink"));
            match std::fs::hard_link(&shared.path, &staging)
                .and_then(|()| std::fs::rename(&staging, entry.path()))
            {
                Ok(()) => {
                    report.linked += 1;
                    report.freed_bytes += shared.len;
                    report.lines.push(format!(
                        "linked {name} in lane {tag} to the shared copy ({} bytes freed)",
                        shared.len
                    ));
                }
                Err(error) => {
                    let mut line = format!(
                        "could not link {name} in lane {tag} ({error}) - its own copy stays"
                    );
                    if staging.exists()
                        && let Err(cleanup) = std::fs::remove_file(&staging)
                    {
                        line = format!(
                            "{line}; the staging file {} stays ({cleanup})",
                            staging.display()
                        );
                    }
                    report.lines.push(line);
                }
            }
        }
    }
    Ok(report)
}

/// What a repair puts back into a lane, and where it looks for it.
pub struct RuntimeRestore<'a> {
    /// The lane's server binary; the libraries land in its directory.
    pub server: &'a Path,
    /// Sonames the loader could not resolve.
    pub missing: &'a [String],
    /// Root of the wheel archive cache (`None` = a scratch directory
    /// that lives as long as the call).
    pub cache_root: Option<&'a Path>,
    /// Where the one extracted copy of each wheel lives, `<data
    /// dir>/cuda-runtime`: the data dir's file system, the lanes' own, so
    /// a lane can hard-link it.
    pub shared_root: &'a Path,
    /// Root of the package index the wheels are looked up in.
    pub index_root: &'a str,
    /// Wheels an earlier repair recorded for this lane. A project with a
    /// recorded wheel takes that wheel while the index still lists it;
    /// every other project takes the newest wheel.
    pub preferred: &'a [CudaWheel],
    /// The lane's own install archive. A library no CUDA wheel carries is
    /// looked up there first: the archive was unpacked into the lane, so
    /// it carries every file the lane shipped with. The download cache is
    /// searched for it; when the cache no longer holds it and the lane
    /// recorded its release archives, they are fetched again.
    pub archive: Option<LaneArchive<'a>>,
    /// The client the lane's archives come from, for fetching them again.
    pub client: Option<&'a GhClient>,
}

/// What a lane's row records about its install archive, and where the
/// archive was unpacked to.
#[derive(Debug, Clone, Copy)]
pub struct LaneArchive<'a> {
    /// The archive's digest, as the lane's row records it.
    pub digest: &'a str,
    /// The directory the archive was unpacked into (the lane's).
    pub root: &'a Path,
    /// The release archives the lane recorded at install (its own first),
    /// for fetching them again; empty for a lane installed before this
    /// was recorded.
    pub assets: &'a [GhAsset],
}

/// The lookup of the lane's own install archive: not run yet, or run and
/// answering with the archive files at hand (none when the cache holds
/// nothing to ask).
#[derive(Debug, Default)]
enum ArchiveLookup {
    #[default]
    NotRun,
    Found(Vec<PathBuf>),
}

/// What a repair did: the libraries it put into the lane, the wheels they
/// came from (one per project), and the libraries it put back from the
/// lane's own install archive.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RestoredRuntime {
    /// Libraries that came from CUDA wheels.
    pub libs: Vec<String>,
    pub wheels: Vec<CudaWheel>,
    /// Libraries that came from the lane's own install archive.
    pub archived: Vec<String>,
}

/// One project's share of a repair: fetch its wheel (the one an earlier
/// repair recorded, else the newest for this architecture), link its
/// libraries into the lane, and report both.
async fn restore_project(
    store: &WheelStore,
    project: &str,
    subdir: &'static str,
    lane_dir: &Path,
    request: &RuntimeRestore<'_>,
    on_line: &mut dyn FnMut(&str),
) -> Result<(Vec<String>, CudaWheel)> {
    let index = fetch_project_index(request.index_root, project).await?;
    let recorded = request
        .preferred
        .iter()
        .find(|wheel| wheel.project == project)
        .and_then(|recorded| recorded_pypi_wheel(&index, recorded));
    let (wheel, reused) = if let Some(wheel) = recorded {
        (wheel, true)
    } else {
        let arch = wheel_arch_keyword()
            .context("no CUDA wheels are published for this CPU architecture")?;
        (
            pick_pypi_wheel(&index, arch).with_context(|| {
                format!("the package index lists no {arch} wheel for {project}")
            })?,
            false,
        )
    };
    let path = store.fetch(&wheel).await?;
    let lane_dir = lane_dir.to_path_buf();
    let shared_root = request.shared_root.to_path_buf();
    let sha256 = wheel.sha256.clone();
    let (names, copied) = tokio::task::spawn_blocking(move || {
        let extracted = extracted_libs_dir(&path, &sha256, subdir, &shared_root)?;
        let mut copied = Vec::new();
        let names = link_dir_libs(&extracted, &lane_dir, &mut |name, refusal| {
            copied.push((name.to_string(), refusal.to_string()));
        })?;
        Ok::<_, anyhow::Error>((names, copied))
    })
    .await
    .context("the CUDA runtime linking task did not finish")??;
    for (name, refusal) in &copied {
        on_line(&format!(
            "copied {name} into the lane instead of linking it ({refusal})"
        ));
    }
    on_line(&format!(
        "restored {} from {} (sha256 {}){}",
        names.join(", "),
        wheel.filename,
        short_digest(&wheel.sha256),
        if reused {
            " - the wheel an earlier repair recorded"
        } else {
            ""
        }
    ));
    Ok((
        names,
        CudaWheel {
            project: project.to_string(),
            filename: wheel.filename,
            sha256: wheel.sha256,
        },
    ))
}

/// Put what a lane is missing back into its directory, then ask the loader
/// again until everything resolves. A library no CUDA wheel carries comes
/// from the lane's own install archive when the download cache still holds
/// it (`RuntimeRestore::archive`); the CUDA runtime comes from the
/// official redistributions on `PyPI`. Each lane receives hard links to
/// the one extracted copy of the wheel's libraries kept on the data dir
/// beside the lanes; a file system that refuses the link gets a copy, and
/// the report says so. A library neither source carries stops the repair
/// with an error naming it. A reused recorded wheel says so in its report
/// line, so an older version in the lane is never mistaken for a mistake.
/// The errors state what is missing and why no source has it; the way out
/// is the caller's to name. A lane that lacks only the Visual C++ runtime
/// fails at once: nothing a repair fetches carries it.
pub async fn restore_runtime(
    request: &RuntimeRestore<'_>,
    on_line: &mut dyn FnMut(&str),
) -> Result<RestoredRuntime> {
    let server = request.server;
    let lane_dir = server
        .parent()
        .context("the lane's server has no directory to restore libraries into")?
        .to_path_buf();
    let store = WheelStore::open(request.cache_root)?;
    let mut need: Vec<String> = request.missing.to_vec();
    if let Some(runtimes) = system_runtimes(&need) {
        // Nothing a repair can fetch carries these, and searching the
        // download cache for them would only cost time.
        let names = need.join(", ");
        let sources = runtimes
            .iter()
            .map(|runtime| runtime.name())
            .collect::<Vec<_>>()
            .join(" and ");
        let verb = if need.len() == 1 { "comes" } else { "come" };
        bail!("{names} {verb} from {sources}, not from any lane install");
    }
    let mut installed: BTreeSet<String> = BTreeSet::new();
    let mut wheels = BTreeSet::new();
    let mut fetched: BTreeSet<String> = BTreeSet::new();
    let mut archived: BTreeSet<String> = BTreeSet::new();
    let mut archive_asked: BTreeSet<String> = BTreeSet::new();
    // The search of the download cache for the lane's own archive runs
    // once per repair at most.
    let mut archive_file = ArchiveLookup::default();
    let mut passes_left = RESTORE_PASSES;
    loop {
        if need.is_empty() {
            break;
        }
        let before = need.clone();
        // One wheel per project and pass: both cublas libraries live in
        // the same wheel and must not be fetched twice.
        let mut projects: BTreeSet<(String, &'static str)> = BTreeSet::new();
        let mut unshipped = Vec::new();
        for soname in &need {
            match cuda_package_for(soname) {
                Some(package) => {
                    projects.insert(package);
                }
                None => unshipped.push(soname.clone()),
            }
        }
        if !unshipped.is_empty() {
            restore_from_archive(
                request,
                unshipped,
                &mut archive_asked,
                &mut archive_file,
                &mut archived,
                on_line,
            )
            .await?;
            // The archive step fetches nothing, so it costs no pass.
            need = super::loader::missing_shared_libs(server);
            continue;
        }
        for (project, subdir) in projects {
            let (names, wheel) =
                restore_project(&store, &project, subdir, &lane_dir, request, on_line).await?;
            fetched.insert(format!("{} ({})", wheel.filename, wheel.sha256));
            wheels.insert(wheel);
            installed.extend(names);
        }
        need = super::loader::missing_shared_libs(server);
        passes_left -= 1;
        if need == before || passes_left == 0 {
            // Nothing new resolved: another pass would fetch the same
            // wheels again.
            break;
        }
    }
    if need.is_empty() {
        Ok(RestoredRuntime {
            libs: installed.into_iter().collect(),
            archived: archived.into_iter().collect(),
            wheels: wheels.into_iter().collect(),
        })
    } else {
        bail!(
            "the lane still cannot start after restoring {} - the loader still misses {}",
            fetched.iter().cloned().collect::<Vec<_>>().join(", "),
            need.join(", ")
        )
    }
}

/// Take the libraries no CUDA wheel carries from the lane's own install
/// archive. `asked` names the libraries already looked for there, so the
/// archive is asked once per library; `found` memoizes the search of the
/// download cache. Reports every file put back. Fails when the archive is
/// not at hand, carries none of them, or has already been asked for all
/// of them; the error states the fact, the way out is the caller's to
/// name.
async fn restore_from_archive(
    request: &RuntimeRestore<'_>,
    unshipped: Vec<String>,
    asked: &mut BTreeSet<String>,
    found: &mut ArchiveLookup,
    archived: &mut BTreeSet<String>,
    on_line: &mut dyn FnMut(&str),
) -> Result<()> {
    let names = unshipped.join(", ");
    let unasked: Vec<String> = unshipped
        .into_iter()
        .filter(|soname| !asked.contains(soname))
        .collect();
    if unasked.is_empty() {
        bail!("the lane still needs {names} after asking its own archive");
    }
    let Some(archive) = request.archive else {
        bail!(
            "the lane needs {names}, which no CUDA redistribution ships, and its \
             install archive is not in the download cache"
        );
    };
    let files = match lane_archive_files(request, archive, found, &mut *on_line).await {
        Ok(files) => files,
        Err(e) => bail!(
            "the lane needs {names}, which no CUDA redistribution ships, and fetching \
             its install archive again failed - {e:#}"
        ),
    };
    if files.is_empty() {
        bail!(
            "the lane needs {names}, which no CUDA redistribution ships, and its \
             install archive is not in the download cache"
        );
    }
    asked.extend(unasked.iter().cloned());
    let root = archive.root.to_path_buf();
    let mut remaining = unasked;
    let mut restored: Vec<(String, u64)> = Vec::new();
    for file in files {
        let (root, left) = (root.clone(), remaining.clone());
        let back =
            tokio::task::spawn_blocking(move || restore_archived_libraries(&file, &root, &left))
                .await
                .context("the archive restore task did not finish")??;
        for (library, bytes) in back {
            remaining.retain(|name| *name != library);
            restored.push((library, bytes));
        }
    }
    if restored.is_empty() {
        bail!(
            "the lane needs {names}, which neither its own archive nor a CUDA \
             redistribution carries"
        );
    }
    for (library, bytes) in restored {
        on_line(&format!(
            "restored {library} from the lane's own archive ({bytes} bytes)"
        ));
        archived.insert(library);
    }
    Ok(())
}

/// Bring the lane's own install archive to hand and say where its files
/// are. The archives the lane recorded at install come first: the
/// download cache names its blobs after them, so no search is needed and
/// a missing one is fetched again. When the lane recorded none, or no
/// download cache is configured, the cache is searched by the digest the
/// row records. `found` remembers the answer for the rest of the repair.
/// An error means a recorded archive could not be fetched; an empty
/// answer means no archive is at hand.
async fn lane_archive_files(
    request: &RuntimeRestore<'_>,
    archive: LaneArchive<'_>,
    found: &mut ArchiveLookup,
    on_line: &mut dyn FnMut(&str),
) -> Result<Vec<PathBuf>> {
    if let ArchiveLookup::Found(files) = found {
        return Ok(files.clone());
    }
    let mut files = Vec::new();
    if let Some(client) = request.client.filter(|_| !archive.assets.is_empty()) {
        let digest = super::archive_digest(archive.digest)
            .unwrap_or_default()
            .to_string();
        for (position, recorded) in archive.assets.iter().enumerate() {
            let mut asset = recorded.clone();
            // The lane's own archive must hash to the digest its row
            // records; the stream verifier then rejects anything else.
            if position == 0 && !digest.is_empty() {
                asset.digest = Some(format!("sha256:{digest}"));
            }
            if client.cached_asset(&asset).is_none() {
                on_line(&format!(
                    "downloading {} again - the download cache no longer holds the lane's archive",
                    asset.name
                ));
            }
            // `None` here: no usable download cache, so the digest search
            // below has nothing to search either.
            if let Some((blob, _len)) = client.ensure_asset_cached(&asset).await? {
                files.push(blob);
            }
        }
    }
    if files.is_empty() {
        files = match (request.cache_root, super::archive_digest(archive.digest)) {
            (Some(root), Some(hex)) => {
                let root = root.to_path_buf();
                let hex = hex.to_string();
                tokio::task::spawn_blocking(move || super::find_cached_blob_by_digest(&root, &hex))
                    .await
                    .context("the archive lookup task did not finish")
                    .and_then(|found| found)
                    .map_or_else(
                        |e| {
                            tracing::warn!(
                                "search the download cache for the lane's install archive: {e:#}"
                            );
                            Vec::new()
                        },
                        |found| found.map(|(file, _bytes)| file).into_iter().collect(),
                    )
            }
            _ => Vec::new(),
        };
    }
    *found = ArchiveLookup::Found(files.clone());
    Ok(files)
}

/// Put the files a lane lost back from its own install archive. Only
/// entries whose file name equals a missing name's are taken (the loader
/// names a library the way its users do: `@rpath/libllama.dylib` is the
/// file `libllama.dylib`), each to the path it has in the archive, so the
/// lane directory comes back as it was unpacked. Every entry is checked
/// before the first byte is written; one that would land outside the lane
/// stops the restore naming it. The answer names each missing library the
/// archive carries, with the bytes written for it.
pub(crate) fn restore_archived_libraries(
    archive: &Path,
    lane_root: &Path,
    missing: &[String],
) -> Result<Vec<(String, u64)>> {
    let leaves: BTreeSet<&str> = missing.iter().map(|name| leaf_of(name)).collect();
    let mut wanted: Vec<String> = Vec::new();
    EntrySource::open(archive)?.for_each_file(|name, _mode, _bytes| {
        if leaves.contains(leaf_of(name)) {
            entry_target(lane_root, name)?;
            wanted.push(name.to_string());
        }
        Ok(())
    })?;
    if wanted.is_empty() {
        return Ok(Vec::new());
    }
    let mut written: Vec<(String, u64)> = Vec::new();
    EntrySource::open(archive)?.for_each_file(|name, mode, bytes| {
        if !wanted.iter().any(|wanted| wanted == name) {
            return Ok(());
        }
        let target = entry_target(lane_root, name)?;
        let count = write_entry(bytes, &target, mode)?;
        for library in missing
            .iter()
            .filter(|library| leaf_of(library) == leaf_of(name))
        {
            match written.iter_mut().find(|(done, _)| done == library) {
                Some((_, total)) => *total += count,
                None => written.push((library.clone(), count)),
            }
        }
        Ok(())
    })?;
    Ok(missing
        .iter()
        .filter_map(|name| {
            written
                .iter()
                .find(|(done, _)| done == name)
                .map(|(_, total)| (name.clone(), *total))
        })
        .collect())
}

/// The file name inside a name that may carry directories: what the
/// loader calls a library, without the directories that lead to it.
fn leaf_of(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or(name)
}

/// Where an archive entry lands in the lane, or an error when it would
/// land outside it: an absolute path, a drive prefix or a parent step.
fn entry_target(lane_root: &Path, name: &str) -> Result<PathBuf> {
    let mut components = name.split(['/', '\\']);
    let first = components.next().unwrap_or("");
    let leaves = first.is_empty()
        || std::iter::once(first)
            .chain(components)
            .any(|component| component == ".." || component.contains(':'));
    if leaves {
        bail!("the archive entry {name} leaves the lane directory - not restoring it");
    }
    Ok(lane_root.join(name))
}

/// Write one archive entry to its place in the lane, through a temporary
/// file beside it, so a failed write leaves the lane as it was.
fn write_entry(reader: &mut dyn Read, target: &Path, mode: Option<u32>) -> Result<u64> {
    let directory = target
        .parent()
        .context("the archive entry has no directory")?;
    let name = target
        .file_name()
        .and_then(|name| name.to_str())
        .context("the archive entry has no file name")?;
    std::fs::create_dir_all(directory)?;
    let temporary = directory.join(format!(".{name}.restore"));
    let result = write_entry_into(reader, &temporary, target, mode);
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

fn write_entry_into(
    reader: &mut dyn Read,
    temporary: &Path,
    target: &Path,
    mode: Option<u32>,
) -> Result<u64> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(temporary)?);
    let bytes = std::io::copy(reader, &mut out)?;
    out.flush()?;
    drop(out);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if let Some(mode) = mode {
            std::fs::set_permissions(temporary, std::fs::Permissions::from_mode(mode & 0o777))?;
        }
    }
    #[cfg(not(unix))]
    let _ = mode;
    std::fs::rename(temporary, target)?;
    Ok(bytes)
}

/// A lane's install archive, open for reading: a zip, or a tar inside a
/// gzip stream.
enum EntrySource {
    Zip(Box<zip::ZipArchive<std::fs::File>>),
    Tar(Box<tar::Archive<flate2::read::GzDecoder<std::fs::File>>>),
}

impl EntrySource {
    /// Open the archive and tell the two formats apart by their first
    /// bytes.
    fn open(archive: &Path) -> Result<Self> {
        let mut file = std::fs::File::open(archive)
            .with_context(|| format!("open the lane's install archive {}", archive.display()))?;
        let mut magic = [0_u8; 4];
        file.read_exact(&mut magic)
            .context("read the header of the lane's install archive")?;
        file.seek(SeekFrom::Start(0))
            .context("seek back to the start of the lane's install archive")?;
        if magic == *b"PK\x03\x04" {
            Ok(Self::Zip(Box::new(zip::ZipArchive::new(file).context(
                "the lane's install archive is not a readable zip",
            )?)))
        } else if magic[..2] == *b"\x1f\x8b" {
            Ok(Self::Tar(Box::new(tar::Archive::new(
                flate2::read::GzDecoder::new(file),
            ))))
        } else {
            bail!("the lane's install archive is not a zip or tar.gz archive")
        }
    }

    /// Hand every regular file to `visit`: its name in the archive, its
    /// Unix permissions when the archive records them, and its bytes.
    fn for_each_file(
        self,
        mut visit: impl FnMut(&str, Option<u32>, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Zip(mut zip) => {
                for index in 0..zip.len() {
                    let mut entry = zip.by_index(index)?;
                    let name = match entry.name() {
                        Ok(name) => name.into_owned(),
                        Err(_) => continue,
                    };
                    if !entry.is_file() {
                        continue;
                    }
                    visit(&name, entry.unix_mode(), &mut entry)?;
                }
            }
            Self::Tar(mut tar) => {
                for entry in tar.entries()? {
                    let mut entry = entry?;
                    if !entry.header().entry_type().is_file() {
                        continue;
                    }
                    let name = entry.path()?.to_string_lossy().into_owned();
                    let mode = Some(entry.header().mode()?);
                    visit(&name, mode, &mut entry)?;
                }
            }
        }
        Ok(())
    }
}

fn short_digest(digest: &str) -> &str {
    digest.get(..12).unwrap_or(digest)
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

    /// Each CUDA runtime library maps to the wheel that carries it and
    /// the directory inside; the driver stub and system libraries do not.
    #[test]
    fn unit__cuda_package_for__maps_each_cuda_library_to_its_wheel() {
        let cases = [
            (
                "libcudart.so.12",
                "nvidia-cuda-runtime-cu12",
                "cuda_runtime",
            ),
            (
                "libcudart.so.13",
                "nvidia-cuda-runtime-cu13",
                "cuda_runtime",
            ),
            ("libcublas.so.12", "nvidia-cublas-cu12", "cublas"),
            ("libcublasLt.so.12", "nvidia-cublas-cu12", "cublas"),
            ("libnvJitLink.so.12", "nvidia-nvjitlink-cu12", "nvjitlink"),
        ];
        for (soname, project, subdir) in cases {
            assert_eq!(
                cuda_package_for(soname),
                Some((project.to_string(), subdir)),
                "{soname}"
            );
        }
        for other in [
            "libcuda.so.1",
            "libc.so.6",
            "libcudart.so",
            "libcudart.so.twelve",
            "libstdc++.so.6",
            "plain-file",
        ] {
            assert_eq!(
                cuda_package_for(other),
                None,
                "{other} must not map to a wheel"
            );
        }
    }

    /// The index lists a source archive, wheels for two architectures
    /// and a musl wheel: only the manylinux wheel of the asked-for
    /// architecture is taken, with its digest and url.
    #[test]
    fn unit__pick_pypi_wheel__takes_the_manylinux_wheel_of_the_architecture() {
        let index = serde_json::json!({
            "urls": [
                {"packagetype": "sdist", "filename": "nvidia_cublas_cu12-12.9.1.tar.gz",
                 "url": "https://files.example/sdist", "digests": {"sha256": "aa"}},
                {"packagetype": "bdist_wheel",
                 "filename": "nvidia_cublas_cu12-12.9.1-py3-none-manylinux2014_aarch64.whl",
                 "url": "https://files.example/arm", "digests": {"sha256": "bb"}},
                {"packagetype": "bdist_wheel",
                 "filename": "nvidia_cublas_cu12-12.9.1-py3-none-manylinux2014_x86_64.whl",
                 "url": "https://files.example/x86", "digests": {"sha256": "cc"}}
            ]
        });
        let wheel = pick_pypi_wheel(&index.to_string(), "x86_64").expect("an x86_64 wheel");
        assert_eq!(
            wheel,
            PypiWheel {
                url: "https://files.example/x86".to_string(),
                sha256: "cc".to_string(),
                filename: "nvidia_cublas_cu12-12.9.1-py3-none-manylinux2014_x86_64.whl".to_string(),
            }
        );
        let arm = pick_pypi_wheel(&index.to_string(), "aarch64").expect("an arm wheel");
        assert_eq!(arm.sha256, "bb");
        assert!(pick_pypi_wheel(&index.to_string(), "riscv64").is_none());
        assert!(pick_pypi_wheel("not json", "x86_64").is_none());
        let digestless = serde_json::json!({"urls": [{"packagetype": "bdist_wheel",
            "filename": "x-manylinux_x86_64.whl", "url": "https://f/x.whl", "digests": {}}]});
        assert!(pick_pypi_wheel(&digestless.to_string(), "x86_64").is_none());
    }

    /// A recorded wheel is taken only as the exact build the record
    /// names: same file name, same digest. The newest release listed
    /// first never stands in for it, a same-named file with another
    /// digest is another build, and a file the index dropped is gone.
    #[test]
    fn unit__recorded_pypi_wheel__only_the_listed_file_with_the_recorded_digest() {
        let index = serde_json::json!({
            "urls": [
                {"packagetype": "bdist_wheel",
                 "filename": "nvidia_cublas_cu12-12.9.1-py3-none-manylinux2014_x86_64.whl",
                 "url": "https://files.example/new", "digests": {"sha256": "cc"}},
                {"packagetype": "bdist_wheel",
                 "filename": "nvidia_cublas_cu12-12.6.4-py3-none-manylinux2014_x86_64.whl",
                 "url": "https://files.example/old", "digests": {"sha256": "bb"}}
            ]
        });
        let recorded = |sha256: &str| CudaWheel {
            project: "nvidia-cublas-cu12".to_string(),
            filename: "nvidia_cublas_cu12-12.6.4-py3-none-manylinux2014_x86_64.whl".to_string(),
            sha256: sha256.to_string(),
        };
        let wheel = recorded_pypi_wheel(&index.to_string(), &recorded("bb"))
            .expect("the recorded build is listed");
        assert_eq!(
            wheel,
            PypiWheel {
                url: "https://files.example/old".to_string(),
                sha256: "bb".to_string(),
                filename: "nvidia_cublas_cu12-12.6.4-py3-none-manylinux2014_x86_64.whl".to_string(),
            }
        );
        assert!(
            recorded_pypi_wheel(&index.to_string(), &recorded("aa")).is_none(),
            "the same file name with another digest is another build"
        );
        let mut unlisted = recorded("bb");
        unlisted.filename = "nvidia_cublas_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl".into();
        assert!(recorded_pypi_wheel(&index.to_string(), &unlisted).is_none());
        assert!(recorded_pypi_wheel("not json", &recorded("bb")).is_none());
    }

    /// Only the runtime libraries of the asked-for directory land in the
    /// lane: the Python shim one level up and other wheels' directories
    /// stay out, and each file carries its bytes.
    #[test]
    fn unit__extract_wheel_libs__installs_only_the_runtime_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let wheel_path = tmp.path().join("runtime.whl");
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&wheel_path).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zip.start_file("nvidia/cublas/__init__.py", stored).unwrap();
        zip.write_all(b"# shim\n").unwrap();
        zip.add_directory("nvidia/cublas/lib/", stored).unwrap();
        zip.start_file("nvidia/cublas/lib/libcublas.so.12", stored)
            .unwrap();
        zip.write_all(b"blas-bytes").unwrap();
        zip.start_file("nvidia/cublas/lib/libcublasLt.so.12", stored)
            .unwrap();
        zip.write_all(b"lt-bytes").unwrap();
        zip.start_file("nvidia/cublas/lib/nested/extra.so.1", stored)
            .unwrap();
        zip.write_all(b"nested").unwrap();
        zip.start_file("nvidia/cuda_runtime/lib/libcudart.so.12", stored)
            .unwrap();
        zip.write_all(b"runtime-bytes").unwrap();
        zip.finish().unwrap();
        let lane = tmp.path().join("lane");
        std::fs::create_dir(&lane).unwrap();

        let installed = extract_wheel_libs(&wheel_path, "cublas", &lane).unwrap();

        assert_eq!(installed, ["libcublas.so.12", "libcublasLt.so.12"]);
        assert_eq!(
            std::fs::read(lane.join("libcublas.so.12")).unwrap(),
            b"blas-bytes"
        );
        assert_eq!(
            std::fs::read(lane.join("libcublasLt.so.12")).unwrap(),
            b"lt-bytes"
        );
        let leftovers: Vec<String> = std::fs::read_dir(&lane)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            sorted_names(&leftovers),
            ["libcublas.so.12", "libcublasLt.so.12"]
        );
    }

    fn sorted_names(names: &[String]) -> Vec<&str> {
        let mut sorted: Vec<&str> = names.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        sorted
    }

    fn write_runtime_wheel(path: &Path) {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zip.start_file("nvidia/cuda_runtime/include/cuda_runtime.h", stored)
            .unwrap();
        zip.write_all(b"#define FAKE 1\n").unwrap();
        zip.add_directory("nvidia/cuda_runtime/lib/", stored)
            .unwrap();
        zip.start_file("nvidia/cuda_runtime/lib/libcudart.so.12", stored)
            .unwrap();
        zip.write_all(b"runtime-bytes").unwrap();
        zip.finish().unwrap();
    }

    fn dir_names(path: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(path)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort_unstable();
        names
    }

    #[cfg(unix)]
    fn inode(path: &Path) -> u64 {
        use std::os::unix::fs::MetadataExt as _;
        std::fs::symlink_metadata(path).unwrap().ino()
    }

    /// One extracted copy per wheel, published under a single rename: a
    /// second lane finds it in place and nothing half-extracted is left.
    #[test]
    fn unit__extracted_libs_dir__publishes_once_and_is_reused() {
        let tmp = tempfile::tempdir().unwrap();
        let wheel = tmp.path().join("runtime.whl");
        write_runtime_wheel(&wheel);
        let store_root = tmp.path().join("store");

        let first = extracted_libs_dir(&wheel, "ab12", "cuda_runtime", &store_root).unwrap();
        let second = extracted_libs_dir(&wheel, "ab12", "cuda_runtime", &store_root).unwrap();

        assert_eq!(first, store_root.join("ab12").join("lib-cuda_runtime"));
        assert_eq!(first, second);
        assert_eq!(
            std::fs::read(first.join("libcudart.so.12")).unwrap(),
            b"runtime-bytes"
        );
        assert!(!first.join("include").exists());
        assert_eq!(dir_names(&store_root.join("ab12")), ["lib-cuda_runtime"]);
    }

    /// A lane gets hard links to the shared libraries, so the lane's file
    /// and the shared copy are one file; a symlinked soname is recreated.
    #[cfg(unix)]
    #[test]
    fn unit__link_dir_libs__links_files_and_recreates_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let shared = tmp.path().join("lib-cuda_runtime");
        let lane = tmp.path().join("lane");
        std::fs::create_dir(&shared).unwrap();
        std::fs::create_dir(&lane).unwrap();
        std::fs::write(shared.join("libcudart.so.12"), b"runtime-bytes").unwrap();
        std::os::unix::fs::symlink("libcudart.so.12", shared.join("libcudart.so")).unwrap();
        std::fs::write(lane.join("libcudart.so.12"), b"stale-copy").unwrap();

        let mut fallbacks = 0;
        let names = link_dir_libs(&shared, &lane, &mut |_, _| fallbacks += 1).unwrap();

        assert_eq!(sorted_names(&names), ["libcudart.so", "libcudart.so.12"]);
        assert_eq!(fallbacks, 0);
        assert_eq!(
            inode(&lane.join("libcudart.so.12")),
            inode(&shared.join("libcudart.so.12"))
        );
        assert_eq!(
            std::fs::read(lane.join("libcudart.so.12")).unwrap(),
            b"runtime-bytes"
        );
        assert_eq!(
            std::fs::read_link(lane.join("libcudart.so")).unwrap(),
            Path::new("libcudart.so.12")
        );
    }

    /// A file system that refuses the hard link still gets the library,
    /// as a copy, and the caller is told why.
    #[cfg(unix)]
    #[test]
    fn unit__place_file__links_or_copies_and_says_which() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src.so");
        let dest = tmp.path().join("lane").join("dest.so");
        std::fs::write(&src, b"runtime-bytes").unwrap();
        std::fs::create_dir(dest.parent().unwrap()).unwrap();
        std::fs::write(&dest, b"stale-copy").unwrap();

        let linked = place_file(&src, &dest, |source, target| {
            std::fs::hard_link(source, target)
        })
        .unwrap();
        assert!(matches!(linked, Placement::Linked));
        assert_eq!(inode(&dest), inode(&src));

        let copied = place_file(&src, &dest, |_, _| {
            Err(std::io::Error::new(
                std::io::ErrorKind::CrossesDevices,
                "cross-device link",
            ))
        })
        .unwrap();
        let Placement::Copied(error) = copied else {
            panic!("a refused link is reported as a copy");
        };
        assert_eq!(error.kind(), std::io::ErrorKind::CrossesDevices);
        assert_eq!(std::fs::read(&dest).unwrap(), b"runtime-bytes");
        assert_ne!(inode(&dest), inode(&src));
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
    fn archive_zip(entries: &[(&str, u32, &[u8])]) -> Vec<u8> {
        use std::io::Write as _;
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, mode, bytes) in entries {
            let options = zip::write::SimpleFileOptions::default().unix_permissions(*mode);
            zip.start_file(*name, options).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    fn archive_tar_gz(entries: &[(&str, u32, &[u8])]) -> Vec<u8> {
        use std::io::Write as _;
        let mut builder = tar::Builder::new(Vec::new());
        for (name, mode, bytes) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_mode(*mode);
            header.set_size(u64::try_from(bytes.len()).unwrap());
            header.set_cksum();
            builder.append_data(&mut header, *name, *bytes).unwrap();
        }
        let tar = builder.into_inner().unwrap();
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(&tar).unwrap();
        gzip.finish().unwrap()
    }

    #[test]
    fn unit__restore_archived_libraries__puts_the_missing_files_back_from_a_zip_with_their_paths_and_permissions()
     {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("lane.zip");
        std::fs::write(
            &archive,
            archive_zip(&[
                ("build/bin/llama-server", 0o755, b"\x7fELFserver"),
                ("build/bin/libggml-cpu.so", 0o755, b"library-bytes"),
                ("README.md", 0o644, b"read me"),
            ]),
        )
        .unwrap();
        let lane = tmp.path().join("lane");
        std::fs::create_dir_all(lane.join("build/bin")).unwrap();

        let restored =
            restore_archived_libraries(&archive, &lane, &["libggml-cpu.so".to_string()]).unwrap();

        assert_eq!(restored, vec![("libggml-cpu.so".to_string(), 13)]);
        assert_eq!(
            std::fs::read(lane.join("build/bin/libggml-cpu.so")).unwrap(),
            b"library-bytes"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(lane.join("build/bin/libggml-cpu.so"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o755, "the file keeps the archive's mode");
        }
        assert!(
            !lane.join("build/bin/llama-server").exists() && !lane.join("README.md").exists(),
            "the archive's other files stay unpacked"
        );
        let mut names: Vec<String> = std::fs::read_dir(lane.join("build/bin"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            ["libggml-cpu.so"],
            "no temporary file is left behind"
        );
    }

    #[test]
    fn unit__restore_archived_libraries__a_tar_gz_answers_by_file_name_including_an_at_rpath_name()
    {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("lane.tar.gz");
        std::fs::write(
            &archive,
            archive_tar_gz(&[
                ("llama-b1/llama-server", 0o755, b"\x7fELFserver"),
                ("llama-b1/libllama.dylib", 0o755, b"dylib-bytes"),
            ]),
        )
        .unwrap();
        let lane = tmp.path().join("lane");

        let restored = restore_archived_libraries(
            &archive,
            &lane,
            &[
                "@rpath/libllama.dylib".to_string(),
                "libgone.dylib".to_string(),
            ],
        )
        .unwrap();

        assert_eq!(
            restored,
            vec![("@rpath/libllama.dylib".to_string(), 11)],
            "the answer names the missing name as the loader gave it; a file the archive lacks is left alone"
        );
        assert_eq!(
            std::fs::read(lane.join("llama-b1/libllama.dylib")).unwrap(),
            b"dylib-bytes"
        );
        assert!(
            !lane.join("llama-b1/llama-server").exists(),
            "the archive's other files stay unpacked"
        );
    }

    #[test]
    fn unit__restore_archived_libraries__an_entry_that_leaves_the_lane_is_an_error_naming_it() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("lane.zip");
        std::fs::write(
            &archive,
            archive_zip(&[
                ("llama-server", 0o755, b"\x7fELFserver"),
                ("../outside.so", 0o755, b"outside"),
            ]),
        )
        .unwrap();
        let lane = tmp.path().join("lane");

        let error = restore_archived_libraries(
            &archive,
            &lane,
            &["llama-server".to_string(), "outside.so".to_string()],
        )
        .expect_err("an entry that leaves the lane directory is not restored");

        assert!(
            error.to_string().contains("../outside.so"),
            "the error names the entry: {error:#}"
        );
        assert!(
            !tmp.path().join("outside.so").exists(),
            "nothing was written outside the lane"
        );
        assert!(
            !lane.join("llama-server").exists(),
            "nothing is written when one matching entry is bad"
        );
    }

    #[test]
    fn unit__restore_archived_libraries__a_file_the_archive_does_not_carry_is_left_to_the_cuda_pass()
     {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("lane.zip");
        std::fs::write(
            &archive,
            archive_zip(&[("llama-server", 0o755, b"\x7fELFserver")]),
        )
        .unwrap();
        let lane = tmp.path().join("lane");

        let restored =
            restore_archived_libraries(&archive, &lane, &["libcudart.so.12".to_string()]).unwrap();

        assert!(
            restored.is_empty(),
            "a file the archive does not carry is not answered: {restored:?}"
        );
        let entries = std::fs::read_dir(&lane).map_or(0, |entries| entries.flatten().count());
        assert_eq!(entries, 0, "nothing is written");
    }

    #[test]
    fn unit__restore_archived_libraries__a_file_that_is_no_archive_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("lane.bin");
        std::fs::write(&archive, b"not an archive").unwrap();
        let lane = tmp.path().join("lane");

        let error = restore_archived_libraries(&archive, &lane, &["libggml-cpu.so".to_string()])
            .expect_err("a file that is no archive is an error");

        assert!(
            error.to_string().contains("not a zip or tar.gz archive"),
            "the error says what the file is not: {error:#}"
        );
    }
    #[test]
    fn unit__system_runtimes__names_the_runtime_no_lane_install_carries() {
        use SystemRuntime::{AmdDriver, NvidiaDriver, VisualCpp, VulkanLoader};
        for (name, runtime) in [
            ("MSVCP140.dll", VisualCpp),
            ("msvcp140_2.dll", VisualCpp),
            ("VCRUNTIME140.dll", VisualCpp),
            ("vcruntime140_1.dll", VisualCpp),
            ("concrt140.dll", VisualCpp),
            ("vcomp140.dll", VisualCpp),
            (r"C:\Windows\System32\MSVCP140.dll", VisualCpp),
            ("vulkan-1.dll", VulkanLoader),
            ("libvulkan.so.1", VulkanLoader),
            ("nvcuda.dll", NvidiaDriver),
            ("libcuda.so.1", NvidiaDriver),
            ("amdhip64.dll", AmdDriver),
            ("amdhip64_.dll", AmdDriver),
            ("libamdhip64.so.7", AmdDriver),
        ] {
            assert_eq!(system_runtime_of(name), Some(runtime), "{name}");
        }
        for name in [
            "msvcp140d.dll",
            "vcruntime140d.dll",
            "vcruntime140_1d.dll",
            "msvcp140",
            "libcudart.so.12",
            "libcublas.so.12",
            "ggml.dll",
            "libomp.dll",
        ] {
            assert_eq!(
                system_runtime_of(name),
                None,
                "{name} comes with a lane or a wheel"
            );
        }
        assert_eq!(
            system_runtimes(&[
                "VCRUNTIME140_1.dll".to_string(),
                "MSVCP140.dll".to_string(),
                "msvcp140_2.dll".to_string(),
            ]),
            Some(vec![VisualCpp]),
            "the distinct runtimes, once each"
        );
        assert_eq!(
            system_runtimes(&["libcuda.so.1".to_string(), "libvulkan.so.1".to_string()]),
            Some(vec![VulkanLoader, NvidiaDriver]),
            "in a stable order"
        );
        assert_eq!(
            system_runtimes(&["MSVCP140.dll".to_string(), "ggml.dll".to_string()]),
            None,
            "a lane's own library among them keeps the whole list on the repair path"
        );
        assert_eq!(system_runtimes(&[]), None, "nothing missing, no runtime");
        for (runtime, named) in [
            (VisualCpp, "Visual C++ 2015-2022 Redistributable"),
            (VulkanLoader, "graphics driver"),
            (NvidiaDriver, "NVIDIA driver"),
            (AmdDriver, "AMD ROCm driver"),
        ] {
            let advice = runtime.how_to_install();
            assert!(advice.starts_with("install "), "{advice}");
            assert!(advice.contains(named), "{advice}");
        }
    }
}
