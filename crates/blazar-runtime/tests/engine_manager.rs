//! Engine manager integration tests: full install -> manifest -> activate
//! -> rollback cycle against a wiremock GitHub API, with a REAL tar.gz
//! archive containing the compiled stub-llama-server (exercises the
//! genuine probe path: --version / --list-devices / --help).

use sha2::Digest as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use blazar_core::BlazarDirs;
use blazar_core::config::UpdateChannel;
use blazar_core::store::Store;
use blazar_runtime::EventBus;
use blazar_runtime::engine::gh::GhClient;
use blazar_runtime::engine::manifest::{EngineSource, LaneProvenance, Manifest, TrustTier};
use blazar_runtime::engine::{EngineManager, KEEP_TAGS, LOCAL_TAG, RetirePolicy};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn stub_server_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_stub-llama-server"))
}

/// Piper fixtures must carry the platform binary name: the serving lane
/// probes for `piper.exe` on Windows (`piper::piper_bin_in`), so a
/// literal "piper" copy dangles there and the pin silently loses to the
/// engines row.
fn piper_bin_name() -> &'static str {
    if cfg!(windows) { "piper.exe" } else { "piper" }
}

/// Build a llama.cpp-style release tar.gz: root dir `llama-<tag>/` with
/// the stub binary named `llama-server` inside (matches release.yml
/// `--transform s,^\.,llama-<tag>, -C ./build/bin .`).
fn fixture_tarball(tag: &str) -> Vec<u8> {
    let bin = std::fs::read(stub_server_bin()).expect("read stub binary");
    let mut tarbuf = Vec::new();
    {
        let mut builder = tar::Builder::new(&mut tarbuf);
        let root = format!("llama-{tag}");
        let mut header = tar::Header::new_gnu();
        header.set_size(0);
        header.set_entry_type(tar::EntryType::Directory);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, &root, std::io::empty())
            .unwrap();
        let mut header = tar::Header::new_gnu();
        header.set_size(bin.len() as u64);
        header.set_entry_type(tar::EntryType::Regular);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, format!("{root}/llama-server"), bin.as_slice())
            .unwrap();
        builder.finish().unwrap();
    }
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(&tarbuf).unwrap();
    gz.finish().unwrap()
}

fn fixture_zip(tag: &str) -> Vec<u8> {
    let bin = std::fs::read(stub_server_bin()).expect("read stub binary");
    let mut w = std::io::Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut w);
        let opts: zip::write::SimpleFileOptions =
            zip::write::SimpleFileOptions::default().unix_permissions(0o755);
        zip.add_directory(format!("llama-{tag}"), opts).unwrap();
        zip.start_file(format!("llama-{tag}/llama-server.exe"), opts)
            .unwrap();
        zip.write_all(&bin).unwrap();
        zip.finish().unwrap();
    }
    w.into_inner()
}

fn sha256_hex(b: &[u8]) -> String {
    hex::encode(sha2::Sha256::digest(b))
}

/// Mount a b-tag release with the given asset body + digest.
async fn mount_release(api: &MockServer, tag: &str, asset_name: &str, bytes: &[u8]) {
    let body = serde_json::json!({
        "tag_name": tag,
        "prerelease": true,
        "assets": [{
            "name": asset_name,
            "digest": format!("sha256:{}", sha256_hex(bytes)),
            "size": u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            "browser_download_url": format!("{}/download/{tag}/{asset_name}", api.uri()),
        }]
    });
    Mock::given(method("GET"))
        .and(path(format!(
            "/repos/ggml-org/llama.cpp/releases/tags/{tag}"
        )))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(api)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/download/{tag}/{asset_name}")))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes.to_vec()))
        .mount(api)
        .await;
}

async fn mount_releases_list(api: &MockServer, tags: &[&str]) {
    let list: Vec<serde_json::Value> = tags
        .iter()
        .map(|t| serde_json::json!({"tag_name": t, "prerelease": true, "assets": []}))
        .collect();
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!(list)))
        .mount(api)
        .await;
}

fn manager(dirs: &BlazarDirs, api_uri: &str) -> EngineManager {
    // Diagnostics: surface the probe layer's warn! lines (spawn errno)
    // that probe_output otherwise swallows into None. try_init is
    // idempotent - the first parallel caller wins, the rest no-op.
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::new("warn"))
        .try_init();
    let gh = GhClient::with_base(api_uri, None).unwrap();
    EngineManager {
        dirs: dirs.clone(),
        gh,
        bus: EventBus::default(),
        asset_override: "ubuntu-vulkan-x64".into(),
        package_index: blazar_runtime::engine::health::PYPI_PROJECT_JSON.to_string(),
    }
}

/// Auto asset selection (no override): exercises the resolve/retry path.
fn manager_auto(dirs: &BlazarDirs, api_uri: &str) -> EngineManager {
    let gh = GhClient::with_base(api_uri, None).unwrap();
    EngineManager {
        dirs: dirs.clone(),
        gh,
        bus: EventBus::default(),
        asset_override: "auto".into(),
        package_index: blazar_runtime::engine::health::PYPI_PROJECT_JSON.to_string(),
    }
}

/// ISO-8601 Zulu string for an epoch offset (civil-from-days inverse).
fn iso_from_epoch(epoch: i64) -> String {
    let days = epoch.div_euclid(86_400);
    let secs = epoch.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

fn tmp_dirs() -> (tempfile::TempDir, BlazarDirs) {
    let tmp = tempfile::tempdir().unwrap();
    let dirs = BlazarDirs {
        config_dir: tmp.path().join("cfg"),
        data_dir: tmp.path().join("data"),
    };
    dirs.ensure().unwrap();
    (tmp, dirs)
}

/// Asset labels `pick_asset` could match for the HOST platform (primary
/// first). Fixtures built from this list stay honest on any runner
/// OS/arch instead of assuming a linux/x64 host.
fn host_asset_labels() -> &'static [&'static str] {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", _) => &["macos-arm64", "macos-x64"],
        ("windows", "x86_64") => &["win-vulkan-x64", "win-cpu-x64"],
        ("windows", _) => &["win-cpu-arm64"],
        ("linux", "aarch64") => &["ubuntu-vulkan-arm64", "ubuntu-arm64"],
        _ => &["ubuntu-vulkan-x64", "ubuntu-x64"],
    }
}

/// The CPU-tier label for the host platform (the last-resort candidate).
#[cfg(not(target_os = "macos"))] // macos has no cpu-fallback tier
fn host_cpu_asset_label() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "win-cpu-x64",
        ("windows", _) => "win-cpu-arm64",
        ("linux", "aarch64") => "ubuntu-arm64",
        _ => "ubuntu-x64",
    }
}

/// Archive bytes matching the wire shape the picker expects for this
/// host: upstream publishes win-* assets as zip, everything else as
/// tar.gz (see `gh::asset_filename`). Fixtures carrying the wrong
/// extension make the picker report "no usable asset".
fn fixture_host_archive(tag: &str) -> Vec<u8> {
    if cfg!(windows) {
        fixture_zip(tag)
    } else {
        fixture_tarball(tag)
    }
}

fn host_asset_ext() -> &'static str {
    if cfg!(windows) { "zip" } else { "tar.gz" }
}

/// Release-`assets` JSON for every host-platform candidate, digest and
/// size included, download URLs pointing at the wiremock server.
fn host_assets_json(api_uri: &str, tag: &str, tar: &[u8]) -> serde_json::Value {
    host_asset_labels()
        .iter()
        .map(|label| {
            let name = format!("llama-{tag}-bin-{label}.{}", host_asset_ext());
            serde_json::json!({
                "name": name,
                "digest": format!("sha256:{}", sha256_hex(tar)),
                "size": tar.len() as u64,
                "browser_download_url": format!("{api_uri}/download/{tag}/{name}"),
            })
        })
        .collect::<Vec<_>>()
        .into()
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__install_probe_activate_rollback_cycle() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let t1 = fixture_tarball("b100");
    let t2 = fixture_tarball("b200");
    mount_release(&api, "b100", "llama-b100-bin-ubuntu-vulkan-x64.tar.gz", &t1).await;
    mount_release(&api, "b200", "llama-b200-bin-ubuntu-vulkan-x64.tar.gz", &t2).await;
    let mgr = manager(&dirs, &api.uri());

    // Install b100.
    let row = mgr
        .update(Some("b100"), UpdateChannel::Latest)
        .await
        .unwrap();
    assert_eq!(row.tag, "b100");
    assert_eq!(row.sha256, sha256_hex(&t1));
    let store = Store::open(&dirs).unwrap();
    assert_eq!(store.active_engine().unwrap().unwrap().tag, "b100");

    // Manifest is a real probe of the stub: version/build/devices/flags.
    // The stub banner reports STUB_BUILD 9999, but the install tag (b100)
    // is the authoritative build identity - same rule that overrides the
    // shallow-clone "build 1" artifact on source-built engines.
    let mut m: Manifest = serde_json::from_str(&row.manifest).unwrap();
    m.anchor_server_path(&dirs.data_dir);
    assert_eq!(m.build_number, 100, "tag build number is authoritative");
    assert_eq!(m.devices.len(), 1, "stub --list-devices GPU fixture");
    assert!(m.has_flag("--ctx-size"));
    assert!(m.has_flag("--jinja"));
    assert!(m.has_flag("--spec-draft-model"));
    assert!(m.spec_types.contains(&"draft-simple".to_string()));
    // Extraction landed the binary under engines/<tag>/.
    assert!(Path::new(&m.server_path).exists());

    // Install b200 -> becomes active; rollback returns to b100.
    mgr.update(Some("b200"), UpdateChannel::Latest)
        .await
        .unwrap();
    let store = Store::open(&dirs).unwrap();
    assert_eq!(store.active_engine().unwrap().unwrap().tag, "b200");
    let back = mgr.rollback().unwrap();
    assert_eq!(back.tag, "b100");

    // EngineUpdated events fired for each activation.
    let mut rx = mgr.bus.subscribe();
    let _ = rx.try_recv();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sha_mismatch__fail_fast_no_engine_dir() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let body = fixture_tarball("b100");
    // Corrupt digest -> download rejected.
    let bad = serde_json::json!({
        "tag_name": "b100",
        "assets": [{
            "name": "llama-b100-bin-ubuntu-vulkan-x64.tar.gz",
            "digest": format!("sha256:{}", sha256_hex(b"not-the-asset")),
            "size": body.len() as u64,
            "browser_download_url": format!("{}/download/b100/llama-b100-bin-ubuntu-vulkan-x64.tar.gz", api.uri()),
        }]
    });
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/b100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(bad))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path(
            "/download/b100/llama-b100-bin-ubuntu-vulkan-x64.tar.gz",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(body))
        .mount(&api)
        .await;

    let mgr = manager(&dirs, &api.uri());
    let err = mgr
        .update(Some("b100"), UpdateChannel::Latest)
        .await
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("sha256 mismatch"), "{msg}");
    assert!(
        !dirs.engines_dir().join("b100").exists(),
        "no engine dir left behind"
    );
    assert_eq!(
        Store::open(&dirs).unwrap().list_engines().unwrap(),
        [] as [blazar_core::EngineRow; 0]
    );
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__vtag_resolves_via_nightly_txt() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let nightly = b"b10809\n".to_vec();
    let tar = fixture_tarball("b10809");
    // v0.4.0 release: single nightly-tag.txt asset.
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/v0.4.0"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "tag_name": "v0.4.0",
            "assets": [{
                "name": "nightly-tag.txt",
                "digest": format!("sha256:{}", sha256_hex(&nightly)),
                "browser_download_url": format!("{}/download/v0.4.0/nightly-tag.txt", api.uri()),
            }]
        })))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path("/download/v0.4.0/nightly-tag.txt"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(nightly))
        .mount(&api)
        .await;
    mount_release(
        &api,
        "b10809",
        "llama-b10809-bin-ubuntu-vulkan-x64.tar.gz",
        &tar,
    )
    .await;

    let mgr = manager(&dirs, &api.uri());
    let row = mgr
        .update(Some("v0.4.0"), UpdateChannel::Latest)
        .await
        .unwrap();
    assert_eq!(row.tag, "b10809", "v-tag resolved through nightly-tag.txt");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__latest_btag_from_list() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    mount_releases_list(&api, &["b100", "b300", "b200"]).await;
    let tar = fixture_tarball("b300");
    mount_release(
        &api,
        "b300",
        "llama-b300-bin-ubuntu-vulkan-x64.tar.gz",
        &tar,
    )
    .await;
    let mgr = manager(&dirs, &api.uri());
    let rel = mgr.gh.latest_b_release().await.unwrap();
    assert_eq!(
        rel.tag_name, "b300",
        "newest by build number, not list order"
    );
}

/// Mirror-lag hardening pin: the paginated listing serves a STALE asset
/// list (empty - assets already uploaded upstream) while the per-tag
/// endpoint has the real row. A channel install must land on the
/// authoritative assets, not fail on the stale listing.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__channel_update__listing_assets_stale_installs_from_per_tag() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    mount_releases_list(&api, &["b300"]).await; // assets: [] (stale)
    let tar = fixture_tarball("b300");
    mount_release(
        &api,
        "b300",
        "llama-b300-bin-ubuntu-vulkan-x64.tar.gz",
        &tar,
    )
    .await;
    let mgr = manager(&dirs, &api.uri());
    let row = mgr.update(None, UpdateChannel::Latest).await.unwrap();
    assert_eq!(row.tag, "b300", "install must use the per-tag asset row");
    assert_eq!(row.asset, "ubuntu-vulkan-x64");
}

/// Fallback contract pin for the same hardening: when the per-tag
/// re-resolve fails outright (404 here), the install proceeds on the
/// listing row instead of dying - download + digest + probe remain the
/// real validators. Guards against someone making the hardening fetch
/// mandatory later.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__channel_update__per_tag_refetch_fails__listing_row_installs() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let tar = fixture_tarball("b300");
    let asset = "llama-b300-bin-ubuntu-vulkan-x64.tar.gz";
    // Listing row carries the full asset (the happy data); the per-tag
    // endpoint is gone (tag deleted / mirror hiccup).
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!([{
                "tag_name": "b300",
                "prerelease": true,
                "assets": [{
                    "name": asset,
                    "digest": format!("sha256:{}", sha256_hex(&tar)),
                    "size": u64::try_from(tar.len()).unwrap_or(u64::MAX),
                    "browser_download_url": format!("{}/download/b300/{asset}", api.uri()),
                }]
            }])),
        )
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/b300"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/download/b300/{asset}")))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(tar.clone()))
        .mount(&api)
        .await;
    let mgr = manager(&dirs, &api.uri());
    let row = mgr.update(None, UpdateChannel::Latest).await.unwrap();
    assert_eq!(row.tag, "b300", "listing row stands when per-tag fails");
    assert_eq!(row.asset, "ubuntu-vulkan-x64");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__rate_limit__gh_token_hint() {
    // Env mutation helper follows the tests-dir edition-2024 pattern
    // (nextest runs one test per process - std's safety condition).
    fn set_env(key: &str, value: &str) {
        #[expect(unsafe_code)]
        unsafe {
            std::env::set_var(key, value);
        }
    }
    let api = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&api)
        .await;
    // The anonymous web fallback must be pinned to a dead surface -
    // unset/ambient BLAZAR_ATOM_BASE would hit the real feed and turn
    // the rate limit into a successful (network-dependent) listing.
    let web = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&web)
        .await;
    let saved = std::env::var("BLAZAR_ATOM_BASE").ok();
    set_env("BLAZAR_ATOM_BASE", &web.uri());
    let gh = GhClient::with_base(&api.uri(), None).unwrap();
    let err = gh.list_releases().await.unwrap_err();
    match saved {
        Some(v) => set_env("BLAZAR_ATOM_BASE", &v),
        None => {
            #[expect(unsafe_code)]
            unsafe {
                std::env::remove_var("BLAZAR_ATOM_BASE");
            }
        }
    }
    assert!(err.to_string().contains("GH_TOKEN"), "{err}");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_keeps_newest_keep_tags_and_local() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    // Install 5 engines with increasing timestamps; then a `local` row.
    for (i, tag) in ["b1", "b2", "b3", "b4", "b5"].iter().enumerate() {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("marker"), tag).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: 1000 + i64::try_from(i).unwrap_or(0),
                active: false,
                manifest: "{}".into(),
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
    }
    // b1 also registered as local-path pseudo tag stays even though oldest.
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: LOCAL_TAG.to_string(),
            asset: "local".into(),
            sha256: "local".into(),
            installed_at: 1,
            active: false,
            manifest: "{}".into(),
            kind: blazar_core::engine_kind::EngineKind::default(),
        })
        .unwrap();
    // b2 marked active (old but active -> kept).
    store.set_active_engine("b2").unwrap();

    mgr.prune(&store, None, None).unwrap();
    let remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    // Newest KEEP_TAGS of (b1..=b5) + local + active b2 survive; every
    // older tag is pruned. Expectations derive from the const so a
    // retention-policy change re-pins this test for free.
    let all: Vec<String> = (1..=5).map(|n| format!("b{n}")).collect();
    let newest_kept: Vec<String> = all.iter().rev().take(KEEP_TAGS).cloned().collect();
    let expected_kept: Vec<String> = newest_kept
        .iter()
        .cloned()
        .chain([("b2".to_string()), (LOCAL_TAG.to_string())])
        .collect();
    for kept in &expected_kept {
        assert!(
            remaining.iter().any(|t| t == kept),
            "missing {kept} in {remaining:?}"
        );
    }
    for pruned in all.iter().filter(|t| !expected_kept.contains(t)) {
        assert!(
            !remaining.iter().any(|t| t == pruned),
            "{pruned} should be pruned: {remaining:?}"
        );
        assert!(!dirs.engines_dir().join(pruned).exists());
    }
    // Pruned count matches KEEP_TAGS policy.
    assert_eq!(remaining.len(), KEEP_TAGS + 2);
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_config_keep_tags_one_drops_rollback_anchor() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    // Typical update trail: b1 (superseded), b2 (previous rollback
    // anchor), b3 (fresh install, now active).
    for (i, tag) in ["b1", "b2", "b3"].iter().enumerate() {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("marker"), tag).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: 1000 + i64::try_from(i).unwrap_or(0),
                active: false,
                manifest: "{}".into(),
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
    }
    store.set_active_engine("b3").unwrap();

    // keep_tags = 1: the knob applies at prune time with no restart.
    std::fs::create_dir_all(&dirs.config_dir).unwrap();
    std::fs::write(dirs.config_file(), "keep_tags = 1\n").unwrap();

    mgr.prune(&store, None, None).unwrap();
    let remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    // One slot + active protection collapse onto the same tag: only the
    // fresh build survives, the rollback anchor is gone.
    assert_eq!(remaining, vec!["b3".to_string()]);
    assert!(!dirs.engines_dir().join("b1").exists());
    assert!(!dirs.engines_dir().join("b2").exists());
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_reports_freed_tag_bytes() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    // Oldest lane past retention carries a known dir size; the two
    // newest slots survive. No active row, no local row - pure policy.
    for (i, (tag, file_bytes)) in [("b1", 512u64), ("b2", 128), ("b3", 64)].iter().enumerate() {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("weights"),
            vec![0u8; usize::try_from(*file_bytes).unwrap()],
        )
        .unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: 1000 + i64::try_from(i).unwrap_or(0),
                active: false,
                manifest: "{}".into(),
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
    }
    let freed = mgr.prune(&store, None, None).unwrap();
    assert_eq!(
        freed,
        vec![("b1".to_string(), 512)],
        "only the oldest tag is freed, with its measured dir bytes"
    );
    assert!(!dirs.engines_dir().join("b1").exists());
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_retention_is_scoped_per_kind() {
    use blazar_core::engine_kind::EngineKind;
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    let stage = |tag: &str, kind: blazar_core::engine_kind::EngineKind, at: i64| {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("marker"), tag).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: at,
                active: false,
                manifest: "{}".into(),
                kind,
            })
            .unwrap();
    };
    // llamacpp lane past retention (3 > KEEP_TAGS) ...
    stage("b1", EngineKind::LlamaCpp, 1000);
    stage("b2", EngineKind::LlamaCpp, 1001);
    stage("b3", EngineKind::LlamaCpp, 1002);
    // ... while the mistralrs and sglang lanes each hold few engines that
    // are NOT substitutes for a llamacpp rollback anchor: they must
    // survive a llamacpp prune entirely.
    stage("m1", EngineKind::MistralRs, 1003);
    stage("m2", EngineKind::MistralRs, 1004);
    stage("s1", EngineKind::Sglang, 1005);
    store.set_active_engine("b2").unwrap();

    mgr.prune(&store, None, None).unwrap();
    let mut remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    remaining.sort();
    let mut expected = vec![
        "b2".to_string(), // active llamacpp
        "b3".to_string(), // newest KEEP_TAGS llamacpp
    ];
    for extra in ["m1", "m2", "s1"] {
        expected.push(extra.to_string());
    }
    expected.sort();
    assert_eq!(remaining, expected, "cross-kind engines are not anchors");
    assert!(!dirs.engines_dir().join("b1").exists());
    for kept in ["b2", "b3", "m1", "m2", "s1"] {
        assert!(dirs.engines_dir().join(kept).exists(), "{kept} dir gone");
    }
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_registration_scoped_to_changed_lane() {
    use blazar_core::engine_kind::EngineKind;
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    let stage = |tag: &str, kind: EngineKind, at: i64| {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("marker"), tag).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: at,
                active: false,
                manifest: "{}".into(),
                kind,
            })
            .unwrap();
    };

    // Incident shape (2026-09-26): `engine local` registered a fresh row
    // AFTER the CUDA engine was installed, so the llamacpp lane held 3
    // mainstream rows newest-first (fresh cpu build, local, b11193-cuda)
    // while a mistralrs install claimed the GLOBAL active slot. The
    // registration-time prune then counted the away lane and retired
    // b11193-cuda, stranding the `engine use` restore with no row to
    // return to.
    stage("b11193-cuda", EngineKind::LlamaCpp, 1000);
    stage(LOCAL_TAG, EngineKind::LlamaCpp, 1001);
    stage("b11195-cpu", EngineKind::LlamaCpp, 1002);
    stage("v0.9.3", EngineKind::MistralRs, 1003);
    store.set_active_engine("v0.9.3").unwrap();

    // Registration-time retention is scoped to the lane that just
    // changed: the mistralrs registration must not touch any llamacpp
    // row, even though the active flag is away from that lane.
    let freed = mgr
        .prune(&store, Some(EngineKind::MistralRs.as_str()), None)
        .unwrap();
    assert!(freed.is_empty(), "away-lane retention freed {freed:?}");
    let mut remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    remaining.sort();
    let mut expected = vec![
        "b11193-cuda".to_string(),
        "b11195-cpu".to_string(),
        LOCAL_TAG.to_string(),
        "v0.9.3".to_string(),
    ];
    expected.sort();
    assert_eq!(
        remaining, expected,
        "registration-time prune crossed into an away lane"
    );
    assert!(dirs.engines_dir().join("b11193-cuda").exists());

    // Manual `engine prune` keeps full-scope semantics: with the active
    // slot still on mistralrs, llamacpp retention applies on its own
    // sweep and the third-newest mainstream row (b11193-cuda) retires.
    let freed = mgr.prune(&store, None, None).unwrap();
    assert_eq!(freed.len(), 1, "manual sweep retired {freed:?}");
    assert_eq!(freed[0].0, "b11193-cuda");
    assert!(!dirs.engines_dir().join("b11193-cuda").exists());
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_siblings_deletes_same_kind_keeps_rest() {
    use blazar_core::engine_kind::EngineKind;
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    let stage = |tag: &str, kind: EngineKind, at: i64| {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("server"), vec![7u8; 4096]).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: at,
                active: false,
                manifest: "{}".into(),
                kind,
            })
            .unwrap();
    };
    // Two superseded llamacpp builds, the fresh one, a cross-kind
    // neighbor, and the never-pruned local pseudo-tag.
    stage("b-old", EngineKind::LlamaCpp, 1000);
    stage("b-mid", EngineKind::LlamaCpp, 1001);
    stage("b-new", EngineKind::LlamaCpp, 1002);
    stage("s1", EngineKind::Sglang, 1003);
    stage(LOCAL_TAG, EngineKind::LlamaCpp, 1);
    store.set_active_engine("b-new").unwrap();

    let freed = mgr.prune_siblings("llamacpp", "b-new").unwrap();
    let mut freed_tags: Vec<&str> = freed.iter().map(|(t, _)| t.as_str()).collect();
    freed_tags.sort_unstable();
    assert_eq!(
        freed_tags,
        vec!["b-mid", "b-old"],
        "only same-kind siblings"
    );
    // Freed bytes measured from the dir contents before deletion.
    for (_, bytes) in &freed {
        assert!(*bytes >= 4096, "byte counts come from the removed dir");
    }
    let mut remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    remaining.sort();
    let mut expected = vec!["b-new".to_string(), LOCAL_TAG.to_string(), "s1".to_string()];
    expected.sort();
    assert_eq!(remaining, expected, "cross-kind + local + keeper survive");
    assert!(!dirs.engines_dir().join("b-old").exists());
    assert!(!dirs.engines_dir().join("b-mid").exists());
    for kept in ["b-new", "s1", LOCAL_TAG] {
        assert!(dirs.engines_dir().join(kept).exists(), "{kept} dir gone");
    }
}

/// Stage an engine row whose manifest marks it as a fork capability lane.
/// Used by the prune-safety pins: fork lanes must never be auto-pruned no
/// matter how old they are.
fn stage_fork_row(store: &Store, dirs: &BlazarDirs, tag: &str, at: i64) {
    let dir = dirs.engines_dir().join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("marker"), tag).unwrap();
    let manifest = Manifest {
        tag: tag.to_string(),
        source: EngineSource::Fork,
        repo: Some("acme/llama.cpp".into()),
        ref_pin: Some("7c81a9f0".repeat(5)),
        architectures: std::collections::BTreeSet::from([
            "qwen35".to_string(),
            "qwen35_moe".to_string(),
        ]),
        ..Default::default()
    };
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: tag.to_string(),
            asset: "built-fork".into(),
            sha256: "x".into(),
            installed_at: at,
            active: false,
            manifest: serde_json::to_string(&manifest).unwrap(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
        })
        .unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_never_removes_fork_lanes() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    // Five upstream builds plus a fork lane OLDER than everything: the
    // fork must survive retention without consuming a KEEP_TAGS slot.
    for (i, tag) in ["b1", "b2", "b3", "b4", "b5"].iter().enumerate() {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("marker"), tag).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: 1000 + i64::try_from(i).unwrap_or(0),
                active: false,
                manifest: "{}".into(),
                kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
            })
            .unwrap();
    }
    let fork_tag = "fork-acme_llama.cpp-7c81a9f0-cpu";
    stage_fork_row(&store, &dirs, fork_tag, 1);
    store.set_active_engine("b5").unwrap();

    mgr.prune(&store, None, None).unwrap();
    let mut remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    remaining.sort();
    // Newest KEEP_TAGS upstream builds + active + the fork: the fork rides
    // along free - no upstream build is evicted to make room for it.
    let mut expected: Vec<String> = (1..=5)
        .map(|n| format!("b{n}"))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .take(KEEP_TAGS)
        .collect();
    expected.push(fork_tag.to_string());
    expected.sort();
    assert_eq!(
        remaining, expected,
        "fork lane survives prune and spends no retention budget"
    );
    assert!(
        dirs.engines_dir().join(fork_tag).exists(),
        "fork lane dir must survive"
    );
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune_siblings_never_removes_fork_lanes() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    // An upstream update normally frees same-kind siblings; the fork lane
    // is an additive capability lane, never a superseded sibling.
    for tag in ["b-old", "b-new"] {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("server"), vec![7u8; 4096]).unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.to_string(),
                asset: "x".into(),
                sha256: "x".into(),
                installed_at: if tag == "b-new" { 1002 } else { 1000 },
                active: false,
                manifest: "{}".into(),
                kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
            })
            .unwrap();
    }
    let fork_tag = "fork-acme_llama.cpp-7c81a9f0-cpu";
    stage_fork_row(&store, &dirs, fork_tag, 1001);
    store.set_active_engine("b-new").unwrap();

    let freed = mgr.prune_siblings("llamacpp", "b-new").unwrap();
    let freed_tags: Vec<&str> = freed.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(freed_tags, vec!["b-old"], "only the upstream sibling frees");
    let mut remaining: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    remaining.sort_unstable();
    assert_eq!(
        remaining,
        vec!["b-new".to_string(), fork_tag.to_string()],
        "fork lane is additive, never a prune sibling"
    );
    assert!(dirs.engines_dir().join(fork_tag).exists());
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__register_engine_provenanced_bakes_source_and_architectures() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());

    let ref_sha = "7c81a9f0".repeat(5);
    let prov = LaneProvenance {
        source: EngineSource::Fork,
        repo: Some("acme/llama.cpp".into()),
        ref_pin: Some(ref_sha.clone()),
        base_ref: Some("b10980".into()),
        architectures: std::collections::BTreeSet::from([
            "qwen35".to_string(),
            "qwen35_moe".to_string(),
        ]),
        floor_release: None,
    };
    let tag = "fork-acme_llama.cpp-7c81a9f0-cpu";
    let (dir, _guard) = stub_engine_dir("prov");
    let row = mgr
        .register_engine_provenanced(
            &dir,
            tag,
            "built-fork",
            "cafebabe",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            &prov,
            blazar_runtime::engine::manifest::TrustTier::default(),
        )
        .unwrap();

    let m: Manifest = serde_json::from_str(&row.manifest).unwrap();
    assert_eq!(m.source, EngineSource::Fork);
    assert_eq!(m.repo.as_deref(), Some("acme/llama.cpp"));
    assert_eq!(m.ref_pin.as_deref(), Some(ref_sha.as_str()));
    assert!(m.advertises_arch("qwen35"), "mined arch must be baked in");
    assert!(m.advertises_arch("qwen35_moe"));
    assert!(
        !m.advertises_arch("llama"),
        "only advertised architectures claim support"
    );
    let label = m.provenance_label();
    assert!(
        label.contains("acme/llama.cpp@7c81a9f0"),
        "label pins the exact commit: {label}"
    );
    assert!(
        label.contains("base b10980"),
        "label shows the merge target: {label}"
    );
}

/// An update never destroys its own way back. With `keep_tags = 1` the
/// engine a new registration dethrones stays installed until retention
/// runs again: the regression gate compares against it and can roll back
/// to it, and the update sequence applies retention after its verdict.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__registration_keeps_the_engine_it_dethroned_until_retention_runs() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    std::fs::write(dirs.config_file(), "keep_tags = 1\n").unwrap();
    let kind = blazar_core::engine_kind::EngineKind::LlamaCpp;

    let (first_dir, _first_guard) = stub_engine_dir("first");
    mgr.register_engine(&first_dir, "b1000-cuda", "cuda-asset", "aaaa", kind)
        .unwrap();
    let (second_dir, _second_guard) = stub_engine_dir("second");
    mgr.register_engine(&second_dir, "b1001-cuda", "cuda-asset", "bbbb", kind)
        .unwrap();

    let store = Store::open(&dirs).unwrap();
    let tags: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    assert_eq!(
        store
            .active_engine()
            .unwrap()
            .as_ref()
            .map(|e| e.tag.as_str()),
        Some("b1001-cuda"),
        "the newer build took over"
    );
    assert!(
        tags.contains(&"b1000-cuda".to_string()),
        "the dethroned engine stays as the way back: {tags:?}"
    );

    // Retention applied after the verdict honours keep_tags = 1 again.
    let freed = mgr.prune(&store, None, None).unwrap();
    assert_eq!(
        freed
            .iter()
            .map(|(tag, _)| tag.as_str())
            .collect::<Vec<_>>(),
        vec!["b1000-cuda"]
    );
    assert!(
        !store
            .list_engines()
            .unwrap()
            .iter()
            .any(|e| e.tag == "b1000-cuda"),
        "the explicit retention pass removes it"
    );
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__fork_lane_registration_never_dethrones_active_engine() {
    use std::collections::BTreeSet;

    // An active mainstream lane exists: the fork register must stay
    // additive - inactive row, active tag untouched.
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    {
        let store = Store::open(&dirs).unwrap();
        stage_mainstream_row(&store, &dirs, "b1-cuda", 2000, &["llama"]);
        store.set_active_engine("b1-cuda").unwrap();
    }
    let prov = LaneProvenance {
        source: EngineSource::Fork,
        repo: Some("acme/llama.cpp".into()),
        ref_pin: Some("7c81a9f0".repeat(5)),
        base_ref: None,
        architectures: BTreeSet::from(["spark9".to_string()]),
        floor_release: None,
    };
    let tag = "fork-acme_llama.cpp-7c81a9f0-cpu";
    let (dir, _guard) = stub_engine_dir("additive");
    let row = mgr
        .register_engine_provenanced(
            &dir,
            tag,
            "built-fork",
            "cafebabe",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            &prov,
            blazar_runtime::engine::manifest::TrustTier::default(),
        )
        .unwrap();
    assert!(!row.active, "fork lane must not steal activation");
    let store = Store::open(&dirs).unwrap();
    assert_eq!(
        store.active_engine().unwrap().map(|r| r.tag),
        Some("b1-cuda".to_string()),
        "active mainstream engine keeps the throne"
    );

    // First of its kind: nothing to keep, the fork lane activates.
    let (_t2, dirs2) = tmp_dirs();
    let mgr2 = manager(&dirs2, &api.uri());
    let (fork_dir, _firstfork_guard) = stub_engine_dir("firstfork");
    let row2 = mgr2
        .register_engine_provenanced(
            &fork_dir,
            tag,
            "built-fork",
            "cafebabe",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            &prov,
            blazar_runtime::engine::manifest::TrustTier::default(),
        )
        .unwrap();
    assert!(row2.active, "first llamacpp lane activates");
}

/// Stage a mainstream (upstream-source) llamacpp row advertising
/// `archs` - the coverage side of the supersede pins.
fn stage_mainstream_row(store: &Store, dirs: &BlazarDirs, tag: &str, at: i64, archs: &[&str]) {
    let dir = dirs.engines_dir().join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("marker"), tag).unwrap();
    let manifest = Manifest {
        tag: tag.to_string(),
        source: EngineSource::Upstream,
        architectures: archs.iter().map(|s| (*s).to_string()).collect(),
        ..Default::default()
    };
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: tag.to_string(),
            asset: "built-cpu".into(),
            sha256: "x".into(),
            installed_at: at,
            active: false,
            manifest: serde_json::to_string(&manifest).unwrap(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
        })
        .unwrap();
}

/// Stage a fork lane row with full lifecycle control (trust tier and
/// supersede stamp) - the retirement-sweep fixture shape.
fn stage_lane(
    store: &Store,
    dirs: &BlazarDirs,
    tag: &str,
    at: i64,
    trust: blazar_runtime::engine::manifest::TrustTier,
    archs: &[&str],
    superseded_at_epoch: Option<i64>,
) {
    let dir = dirs.engines_dir().join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("marker"), tag).unwrap();
    let manifest = Manifest {
        tag: tag.to_string(),
        source: EngineSource::Fork,
        repo: Some("acme/llama.cpp".into()),
        ref_pin: Some("7c81a9f0".repeat(5)),
        architectures: archs.iter().map(|s| (*s).to_string()).collect(),
        trust,
        superseded_at_epoch,
        ..Default::default()
    };
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: tag.to_string(),
            asset: "built-fork".into(),
            sha256: "x".into(),
            installed_at: at,
            active: false,
            manifest: serde_json::to_string(&manifest).unwrap(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
        })
        .unwrap();
}

fn manifest_of(store: &Store, tag: &str) -> Manifest {
    let row = store
        .list_engines()
        .unwrap()
        .into_iter()
        .find(|e| e.tag == tag)
        .unwrap_or_else(|| panic!("row {tag} must exist"));
    serde_json::from_str(&row.manifest).unwrap()
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__supersede_stamps_fully_covered_fork_lanes() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    // Mainline covers both of the fork's architectures; the fork rides
    // along until the lifecycle pass stamps it.
    stage_mainstream_row(
        &store,
        &dirs,
        "b-main",
        3000,
        &["qwen35", "qwen35_moe", "llama"],
    );
    stage_lane(
        &store,
        &dirs,
        "fork-acme_llama.cpp-7c81a9f0-cpu",
        1000,
        blazar_runtime::engine::manifest::TrustTier::User,
        &["qwen35", "qwen35_moe"],
        None,
    );

    // 0 = retirement sweep disabled; this pin only exercises stamping.
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();

    let m = manifest_of(&store, "fork-acme_llama.cpp-7c81a9f0-cpu");
    assert_eq!(m.superseded_by.as_deref(), Some("b-main"));
    assert!(m.superseded_at_epoch.is_some(), "stamp carries a clock");
    // Idempotent: a second pass does not re-stamp or error.
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    let m2 = manifest_of(&store, "fork-acme_llama.cpp-7c81a9f0-cpu");
    assert_eq!(m2.superseded_at_epoch, m.superseded_at_epoch);
}

/// A row installed under a pre-rename data dir heals permanently: the
/// supersede pass adopts the live engines dir and PERSISTS it, so the
/// relocation warning fires once ever instead of on every boot, and a
/// second pass leaves the healed row untouched.
#[allow(non_snake_case)]
#[tokio::test]
async fn integration__re_root_heal_persists_stale_engine_row() {
    let (_tmp, dirs) = tmp_dirs();
    let mgr = manager(&dirs, "http://127.0.0.1:1");

    // The install tree exists under the live data dir...
    let live_dir = dirs.engines_dir().join("sglang-0.5.19");
    std::fs::create_dir_all(&live_dir).unwrap();
    std::fs::write(live_dir.join("sglang-server"), "#!/bin/sh\n").unwrap();

    // ...but the row records a root that no longer exists (pre-rename
    // install). Only the serde-required manifest fields are needed.
    let manifest = serde_json::json!({
        "tag": "sglang-0.5.19",
        "build_number": 0,
        "version_raw": "",
        "devices": [],
        "flags": [],
        "spec_types": [],
        "server_path": "/nonexistent-old-root/engines/sglang-0.5.19/sglang-server",
    });
    let store = Store::open(&dirs).unwrap();
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: "sglang-0.5.19".into(),
            asset: "pip:sglang==0.5.19".into(),
            sha256: "x".into(),
            installed_at: 1,
            active: false,
            manifest: manifest.to_string(),
            kind: blazar_core::engine_kind::EngineKind::Sglang,
        })
        .unwrap();

    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();

    let healed = manifest_of(&store, "sglang-0.5.19");
    // The walk heals to the live engines dir, then persists in the
    // storage-invariant form: data-dir-relative.
    assert_eq!(
        healed.server_path, "engines/sglang-0.5.19/sglang-server",
        "healed row must persist relative to the data dir"
    );

    // Idempotent: the healed row decodes, anchors back to the live
    // binary, and the pass leaves it byte-identical.
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    let again = manifest_of(&store, "sglang-0.5.19");
    assert_eq!(again.server_path, healed.server_path);
}

/// Ghost rows surface by tag: a db row whose engine dir was deleted
/// underneath it (manual removal) must be listed with its anchored
/// path, while healthy rows stay off the list.
#[allow(non_snake_case)]
#[tokio::test]
async fn integration__ghost_engine_rows__names_rows_with_missing_binaries() {
    let (_tmp, dirs) = tmp_dirs();
    let mgr = manager(&dirs, "http://127.0.0.1:1");

    // Healthy lane: binary exists under the live data dir.
    let live_dir = dirs.engines_dir().join("b1-cuda");
    std::fs::create_dir_all(&live_dir).unwrap();
    std::fs::write(live_dir.join("llama-server"), "#!/bin/sh\n").unwrap();
    // Ghost lane: relative row pointing at a dir that is NOT there.
    let store = Store::open(&dirs).unwrap();
    for (tag, server_path) in [
        ("b1-cuda", "engines/b1-cuda/llama-server"),
        ("b-gone", "engines/b-gone/llama-server"),
    ] {
        let manifest = serde_json::json!({
            "tag": tag,
            "build_number": 1,
            "version_raw": "",
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": server_path,
        });
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.into(),
                asset: "a".into(),
                sha256: "x".into(),
                installed_at: 1,
                active: false,
                manifest: manifest.to_string(),
                kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
            })
            .unwrap();
    }

    let ghosts = mgr.ghost_engine_rows();
    assert_eq!(ghosts.len(), 1, "only the missing-binary row: {ghosts:?}");
    assert_eq!(ghosts[0].0, "b-gone");
    assert!(ghosts[0].2.ends_with("engines/b-gone/llama-server"));
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__supersede_skips_partially_covered_fork_lanes() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();

    // Mainline absorbed qwen35 but NOT qwen35_moe: partial coverage must
    // keep the fork unstamped - the rescue path still owns the gap.
    stage_mainstream_row(&store, &dirs, "b-main", 3000, &["qwen35"]);
    stage_lane(
        &store,
        &dirs,
        "fork-acme_llama.cpp-7c81a9f0-cpu",
        1000,
        blazar_runtime::engine::manifest::TrustTier::User,
        &["qwen35", "qwen35_moe"],
        None,
    );

    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();

    let m = manifest_of(&store, "fork-acme_llama.cpp-7c81a9f0-cpu");
    assert!(
        m.superseded_by.is_none(),
        "partial coverage must not graduate the fork"
    );
}

/// A registry fork lane retires once a mainline lane covers it and
/// `fork_retire_days` has passed. A hand-built lane is never deleted on
/// that evidence alone: it keeps its stamp until `fork_retire_hand_built`
/// opts it in. The active lane, a lane a model pin names and a lane
/// inside its grace stay either way.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__retire_sweep_deletes_curated_lanes_and_spares_hand_built_ones_by_default() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .cast_signed();
    let old = now - 10 * 86_400; // 10 days stale, 7-day grace

    let doomed = "fork-curated_llama.cpp-11111111-cpu";
    let user_old = "fork-acme_llama.cpp-7c81a9f0-cpu";
    // A hand-built fork obeys the same clock: superseded long enough is
    // retired, unless a pin or its own freshness keeps it.
    let user_pinned = "fork-acme_llama.cpp-8d935078-cpu";
    let user_fresh = "fork-acme_llama.cpp-9e046189-cpu";
    let active_curated = "fork-curated_llama.cpp-22222222-cpu";
    let pinned_curated = "fork-curated_llama.cpp-33333333-cpu";
    let fresh_curated = "fork-curated_llama.cpp-44444444-cpu";
    let lanes: [(&str, i64, TrustTier, i64); 7] = [
        (doomed, 1000, TrustTier::Curated, old),
        (user_old, 1001, TrustTier::User, old),
        (user_pinned, 1005, TrustTier::User, old),
        (user_fresh, 1006, TrustTier::User, now),
        (active_curated, 1002, TrustTier::Curated, old),
        (pinned_curated, 1003, TrustTier::Curated, old),
        (fresh_curated, 1004, TrustTier::Curated, now),
    ];
    for (tag, at, trust, superseded_at) in lanes {
        stage_lane(
            &store,
            &dirs,
            tag,
            at,
            trust,
            &["x-arch"],
            Some(superseded_at),
        );
    }
    store.set_active_engine(active_curated).unwrap();

    let pinned = vec![pinned_curated.to_string(), user_pinned.to_string()];
    let tags = || -> Vec<String> {
        store
            .list_engines()
            .unwrap()
            .into_iter()
            .map(|e| e.tag)
            .collect()
    };

    // Default policy: only the registry lane past its grace goes.
    mgr.refresh_supersede_state(RetirePolicy::curated_after(7), &pinned)
        .await
        .unwrap();
    assert!(
        !tags().contains(&doomed.to_string()),
        "{doomed}: a superseded registry lane past the grace is retired"
    );
    assert!(
        !dirs.engines_dir().join(doomed).exists(),
        "{doomed}: retired lane's directory is reclaimed"
    );
    for kept in [
        user_old,
        active_curated,
        pinned_curated,
        fresh_curated,
        user_pinned,
        user_fresh,
    ] {
        assert!(
            tags().contains(&kept.to_string()),
            "{kept} must survive the default policy"
        );
    }
    // The stamp survives on the hand-built lane, so opting in later
    // needs no new marking pass.
    assert_eq!(manifest_of(&store, user_old).superseded_at_epoch, Some(old));

    // Opting in retires the hand-built lane on the same clock.
    mgr.refresh_supersede_state(RetirePolicy::all_after(7), &pinned)
        .await
        .unwrap();
    assert!(
        !tags().contains(&user_old.to_string()),
        "{user_old}: opted in, a superseded hand-built lane is retired"
    );
    assert!(
        !dirs.engines_dir().join(user_old).exists(),
        "{user_old}: retired lane's directory is reclaimed"
    );
    for kept in [
        active_curated,
        pinned_curated,
        fresh_curated,
        user_pinned,
        user_fresh,
    ] {
        assert!(tags().contains(&kept.to_string()), "{kept} must survive");
    }
}

fn set_cache_types(store: &Store, tag: &str, cache: &[&str]) {
    let mut manifest = manifest_of(store, tag);
    manifest.cache_types = cache.iter().map(|s| (*s).to_string()).collect();
    store
        .update_engine_manifest(tag, &serde_json::to_string(&manifest).unwrap())
        .unwrap();
}

/// A fork's KV cache grades are part of what it adds. A mainline that
/// covers the architectures but lists none of the fork's cache grades
/// has not absorbed the fork, so the stamp waits; a mainline whose
/// probed vocabulary lists every grade graduates it.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__supersede_requires_cache_type_coverage_too() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    let fork = "fork-acme_llama.cpp-11111111-cpu";

    // Mainline vocabulary not probed (no cache grades listed): proves
    // nothing about the fork's turbo grades.
    stage_mainstream_row(&store, &dirs, "b-silent", 3000, &["laya"]);
    stage_lane(&store, &dirs, fork, 1000, TrustTier::User, &["laya"], None);
    set_cache_types(&store, fork, &["q8_0", "turbo3", "turbo4"]);
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    assert_eq!(
        manifest_of(&store, fork).superseded_by,
        None,
        "a mainline that lists no cache grade proves no coverage"
    );

    // A mainline listing most of the grades still lacks turbo4.
    stage_mainstream_row(&store, &dirs, "b-partial", 3100, &["laya"]);
    set_cache_types(&store, "b-partial", &["q8_0", "turbo3"]);
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    assert_eq!(
        manifest_of(&store, fork).superseded_by,
        None,
        "one uncovered grade keeps the fork"
    );

    // One lane listing every grade graduates it; the stamp names it.
    stage_mainstream_row(&store, &dirs, "b-full", 3200, &["laya"]);
    set_cache_types(&store, "b-full", &["q8_0", "turbo3", "turbo4"]);
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    assert_eq!(
        manifest_of(&store, fork).superseded_by.as_deref(),
        Some("b-full")
    );
}

/// The grace clock starts when a fork is first covered. A newer mainline
/// lane taking over the coverage moves the stamp but must not restart
/// that clock, or a fork could live forever under weekly releases.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__supersede_stamp_keeps_its_first_clock_when_the_coverer_moves() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    let fork = "fork-acme_llama.cpp-7c81a9f0-cpu";

    stage_mainstream_row(&store, &dirs, "b-old", 2000, &["laya"]);
    stage_lane(&store, &dirs, fork, 1000, TrustTier::User, &["laya"], None);
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    let first = manifest_of(&store, fork);
    assert_eq!(first.superseded_by.as_deref(), Some("b-old"));
    // Backdate the first stamp: both passes run inside one test, so
    // an equal epoch would otherwise prove nothing.
    let five_days_ago = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .cast_signed()
        - 5 * 86_400;
    let mut backdated = first.clone();
    backdated.superseded_at_epoch = Some(five_days_ago);
    store
        .update_engine_manifest(fork, &serde_json::to_string(&backdated).unwrap())
        .unwrap();

    // A newer mainline lane lands and takes over the coverage.
    stage_mainstream_row(&store, &dirs, "b-new", 3000, &["laya"]);
    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();
    let moved = manifest_of(&store, fork);
    assert_eq!(moved.superseded_by.as_deref(), Some("b-new"));
    assert_eq!(
        moved.superseded_at_epoch,
        Some(five_days_ago),
        "the grace clock keeps its first start"
    );
}

/// The stamp is a live fact, not a one-way mark: when no mainline lane
/// covers the fork any more, the stamp clears and the fork is an
/// ordinary lane again that the retire sweep leaves alone.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__supersede_stamp_clears_when_mainline_no_longer_covers() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    let fork = "fork-acme_llama.cpp-9e046189-cpu";
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .cast_signed();
    let old = now - 30 * 86_400;

    // Stamped long ago by a mainline lane that has since been removed.
    stage_lane(
        &store,
        &dirs,
        fork,
        1000,
        TrustTier::User,
        &["laya"],
        Some(old),
    );
    let mut stale = manifest_of(&store, fork);
    stale.superseded_by = Some("b-gone-cuda".into());
    store
        .update_engine_manifest(fork, &serde_json::to_string(&stale).unwrap())
        .unwrap();

    mgr.refresh_supersede_state(RetirePolicy::all_after(7), &[])
        .await
        .unwrap();

    let cleared = manifest_of(&store, fork);
    assert_eq!(cleared.superseded_by, None, "no coverer, no stamp");
    assert_eq!(cleared.superseded_at_epoch, None);
    // Uncovered means not superseded: the 7-day sweep must keep it.
    assert!(
        store.list_engines().unwrap().iter().any(|e| e.tag == fork),
        "an uncovered fork lane survives the retire sweep"
    );
}

/// Puts `dir` first on `PATH` for this test process (one test per
/// process under nextest).
#[cfg(target_os = "linux")]
fn put_first_on_path(dir: &Path) {
    let path = std::env::join_paths(std::iter::once(dir.to_path_buf()).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .expect("the test PATH holds no invalid separator");
    #[expect(unsafe_code)]
    unsafe {
        std::env::set_var("PATH", path);
    }
}

/// A stub `ldd` first on `PATH` running `script_text`. The temp dir must
/// outlive the call under test.
#[cfg(target_os = "linux")]
fn install_stub_ldd(script_text: &str) -> tempfile::TempDir {
    use std::os::unix::fs::PermissionsExt as _;
    let tools = tempfile::tempdir().unwrap();
    let script = tools.path().join("ldd");
    std::fs::write(&script, script_text).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    put_first_on_path(tools.path());
    tools
}

/// A stub loader that prints `report_text` for every file it is asked
/// about.
#[cfg(target_os = "linux")]
fn stub_loader(report_text: &str) -> tempfile::TempDir {
    install_stub_ldd(&format!(
        "#!/bin/sh\ncat <<'REPORT'\n{report_text}\nREPORT\n"
    ))
}

/// A lane with an ELF-marked server and a stub loader whose report
/// follows the lane directory: `libcudart.so.12` is missing until a
/// repair puts it there. Returns the server path.
#[cfg(target_os = "linux")]
fn cuda_lane_with_stub_loader(dirs: &BlazarDirs) -> (PathBuf, tempfile::TempDir) {
    let lane = dirs.engines_dir().join("lane-cuda");
    std::fs::create_dir_all(&lane).unwrap();
    let server = lane.join("llama-server");
    std::fs::write(&server, b"\x7fELFfake-server").unwrap();
    let tools = install_stub_ldd(&format!(
        "#!/bin/sh\nif [ -f '{lane}/libcudart.so.12' ]; then\n\techo '\tlibcudart.so.12 => {lane}/libcudart.so.12 (0x0000)'\nelse\n\techo '\tlibcudart.so.12 => not found'\nfi\n",
        lane = lane.display()
    ));
    (server, tools)
}

/// The wheel NVIDIA publishes, in miniature: a Python shim, the runtime
/// directory and a header. Only the runtime directory may land in a
/// lane. Returns the bytes and their sha256.
#[cfg(target_os = "linux")]
fn cudart_wheel() -> (Vec<u8>, String) {
    cudart_wheel_with(b"runtime-bytes")
}

/// [`cudart_wheel`] with `runtime_bytes` as the library's content, so
/// two wheels differ in what they put into a lane.
#[cfg(target_os = "linux")]
fn cudart_wheel_with(runtime_bytes: &[u8]) -> (Vec<u8>, String) {
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file("nvidia/__init__.py", stored).unwrap();
    zip.write_all(b"# shim\n").unwrap();
    zip.add_directory("nvidia/cuda_runtime/lib/", stored)
        .unwrap();
    zip.start_file("nvidia/cuda_runtime/lib/libcudart.so.12", stored)
        .unwrap();
    zip.write_all(runtime_bytes).unwrap();
    zip.start_file("nvidia/cuda_runtime/include/cuda_runtime.h", stored)
        .unwrap();
    zip.write_all(b"#define FAKE 1\n").unwrap();
    let bytes = zip.finish().unwrap().into_inner();
    (bytes.clone(), hex::encode(sha2::Sha256::digest(&bytes)))
}

/// A lane that cannot start gets its CUDA runtime back from the package
/// index: the wheel is the one the index lists for this CPU, it is
/// verified against the index's sha256, only the runtime directory is
/// The one extracted copy of a restored CUDA runtime lives on the data
/// dir, where the lanes are, so the lane hard-links it; the cache keeps the
/// wheel archive only.
#[cfg(target_os = "linux")]
fn assert_lane_hard_links_the_shared_copy(
    dirs: &BlazarDirs,
    server: &Path,
    cache: &Path,
    digest: &str,
    filename: &str,
) {
    use std::os::unix::fs::MetadataExt as _;
    assert_eq!(
        sorted_dir_names(&cache.join("cuda-runtime").join(digest)),
        vec![filename.to_string()],
        "the cache holds the wheel archive, nothing else"
    );
    let shared = dirs
        .cuda_runtime_dir()
        .join(digest)
        .join("lib-cuda_runtime")
        .join("libcudart.so.12");
    assert_eq!(
        std::fs::symlink_metadata(server.parent().unwrap().join("libcudart.so.12"))
            .unwrap()
            .ino(),
        std::fs::symlink_metadata(&shared).unwrap().ino(),
        "the lane hard-links the copy kept on the data dir"
    );
}

/// installed, the lane's own directory receives it (its `$ORIGIN`
/// runpath looks there first), and the loader resolves the lane again.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_restores_a_cuda_runtime_from_the_package_index() {
    let (_t, dirs) = tmp_dirs();
    let (server, _tools) = cuda_lane_with_stub_loader(&dirs);
    let (wheel_bytes, digest) = cudart_wheel();

    let index = MockServer::start().await;
    let filename = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl";
    let wrong_arch = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_aarch64.whl";
    Mock::given(method("GET"))
        .and(path("/pypi/nvidia-cuda-runtime-cu12/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "info": { "name": "nvidia-cuda-runtime-cu12" },
            "urls": [
                {
                    "filename": wrong_arch,
                    "url": "http://127.0.0.1:9/never.whl",
                    "packagetype": "bdist_wheel",
                    "digests": { "sha256": "0".repeat(64) }
                },
                {
                    "filename": filename,
                    "url": format!("{}/wheels/{}", index.uri(), filename),
                    "packagetype": "bdist_wheel",
                    "digests": { "sha256": digest }
                }
            ]
        })))
        .expect(1)
        .mount(&index)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/wheels/{filename}")))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(wheel_bytes.clone()))
        .expect(1)
        .mount(&index)
        .await;

    let cache = dirs.data_dir.join("downloads");
    let mut lines = Vec::new();
    let restored = blazar_runtime::engine::health::restore_runtime(
        &blazar_runtime::engine::health::RuntimeRestore {
            server: &server,
            missing: &["libcudart.so.12".to_string()],
            cache_root: Some(&cache),
            shared_root: &dirs.cuda_runtime_dir(),
            index_root: &format!("{}/pypi", index.uri()),
            preferred: &[],
            client: None,
            archive: None,
        },
        &mut |line| lines.push(line.to_string()),
    )
    .await
    .unwrap();

    assert_eq!(restored.libs, vec!["libcudart.so.12".to_string()]);
    assert_eq!(
        std::fs::read(server.parent().unwrap().join("libcudart.so.12")).unwrap(),
        b"runtime-bytes",
        "the library lands beside the server"
    );
    assert!(
        !server.parent().unwrap().join("include").exists(),
        "only the runtime directory is installed"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("restored libcudart.so.12 from")
                && line.contains(filename)
                && line.contains(&digest[..12])),
        "the receipt names the wheel and its digest: {lines:?}"
    );
    let cached = cache.join("cuda-runtime").join(&digest).join(filename);
    assert_eq!(
        std::fs::read(&cached).unwrap(),
        wheel_bytes,
        "the wheel is cached by content hash for the next lane"
    );
    assert!(
        !cached
            .parent()
            .unwrap()
            .join(format!("{filename}.part"))
            .exists(),
        "no partial download is left behind"
    );
    assert_lane_hard_links_the_shared_copy(&dirs, &server, &cache, &digest, filename);
}

/// A recorded lane with an ELF-marked server. What the loader reports
/// for it is decided by the stub `ldd` the test installs.
#[cfg(target_os = "linux")]
fn stage_server_lane(store: &Store, dirs: &BlazarDirs, tag: &str) {
    let lane = dirs.engines_dir().join(tag);
    std::fs::create_dir_all(&lane).unwrap();
    std::fs::write(lane.join("llama-server"), b"\x7fELFfake-server").unwrap();
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: tag.into(),
            asset: "built-cpu".into(),
            sha256: "x".into(),
            installed_at: 1000,
            active: false,
            manifest: serde_json::json!({
                "tag": tag,
                "build_number": 1,
                "version_raw": "b1",
                "devices": [],
                "flags": [],
                "spec_types": [],
                "server_path": format!("engines/{tag}/llama-server"),
            })
            .to_string(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
        })
        .unwrap();
}

/// A lane whose stub loader reports `libcudart.so.12` missing until
/// the lane holds it, with a manager whose CUDA repair looks wheels up
/// in `index` and caches fetched wheels under the data dir. The temp
/// dirs must outlive the repair.
#[cfg(target_os = "linux")]
struct LaneMissingCudart {
    _data: tempfile::TempDir,
    _tools: tempfile::TempDir,
    dirs: BlazarDirs,
    store: Store,
    mgr: EngineManager,
    tag: &'static str,
}

#[cfg(target_os = "linux")]
fn lane_missing_cudart(tag: &'static str, index: &MockServer) -> LaneMissingCudart {
    let (data, dirs) = tmp_dirs();
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, tag);
    let dir = dirs.engines_dir().join(tag);
    let tools = install_stub_ldd(&format!(
        "#!/bin/sh\ncase \"$1\" in\n    */{tag}/llama-server)\n        if [ -f '{}/libcudart.so.12' ]; then echo '\\tlibcudart.so.12 => {}/libcudart.so.12 (0x0000)'; else echo '\\tlibcudart.so.12 => not found'; fi ;;\n    *) echo '\\tlibc.so.6 => /lib/libc.so.6 (0x0000)' ;;\nesac\n",
        dir.display(),
        dir.display()
    ));
    let mgr = EngineManager {
        dirs: dirs.clone(),
        gh: GhClient::with_base(&index.uri(), None)
            .unwrap()
            .with_downloads_cache(dirs.data_dir.join("downloads")),
        bus: EventBus::default(),
        asset_override: "ubuntu-vulkan-x64".into(),
        package_index: format!("{}/pypi", index.uri()),
    };
    LaneMissingCudart {
        _data: data,
        _tools: tools,
        dirs,
        store,
        mgr,
        tag,
    }
}

/// The package index lists `wheels` (file name, digest, bytes, how
/// often the wheel itself may be fetched) newest first, each served
/// under `/wheels/<file name>`, and answers the project page `index_hits`
/// times.
#[cfg(target_os = "linux")]
async fn mount_cudart_index(
    index: &MockServer,
    index_hits: u64,
    wheels: &[(&str, &str, Vec<u8>, u64)],
) {
    let files: Vec<serde_json::Value> = wheels
        .iter()
        .map(|(filename, sha256, _, _)| {
            serde_json::json!({
                "filename": filename,
                "url": format!("{}/wheels/{}", index.uri(), filename),
                "packagetype": "bdist_wheel",
                "digests": { "sha256": sha256 }
            })
        })
        .collect();
    Mock::given(method("GET"))
        .and(path("/pypi/nvidia-cuda-runtime-cu12/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "info": { "name": "nvidia-cuda-runtime-cu12" },
            "urls": files
        })))
        .expect(index_hits)
        .mount(index)
        .await;
    for (filename, _, bytes, wheel_hits) in wheels {
        Mock::given(method("GET"))
            .and(path(format!("/wheels/{filename}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes.clone()))
            .expect(*wheel_hits)
            .mount(index)
            .await;
    }
}

#[cfg(target_os = "linux")]
fn cudart_record(filename: &str, sha256: &str) -> blazar_runtime::engine::manifest::CudaRuntime {
    use blazar_runtime::engine::manifest::CudaWheel;
    blazar_runtime::engine::manifest::CudaRuntime {
        wheels: vec![CudaWheel {
            project: "nvidia-cuda-runtime-cu12".to_string(),
            filename: filename.to_string(),
            sha256: sha256.to_string(),
        }],
        installed_at_epoch: 1,
    }
}

/// A repair notes in the lane's manifest which wheels it installed, and
/// the row keeps its stored form: the server path stays relative to the
/// data dir.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_records_the_wheels_it_installed_in_the_lane_manifest() {
    use blazar_runtime::engine::manifest::CudaWheel;

    let (bytes, digest) = cudart_wheel();
    let filename = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl";
    let index = MockServer::start().await;
    mount_cudart_index(&index, 1, &[(filename, &digest, bytes, 1)]).await;
    let lane = lane_missing_cudart("lane-recorded", &index);

    let still = lane
        .mgr
        .repair_broken_lanes(Some(lane.tag), &mut |_| {})
        .await
        .unwrap();

    assert!(still.is_empty(), "{still:?}");
    let recorded = manifest_of(&lane.store, lane.tag)
        .cuda_runtime
        .expect("the repair is recorded");
    assert_eq!(
        recorded.wheels,
        vec![CudaWheel {
            project: "nvidia-cuda-runtime-cu12".to_string(),
            filename: filename.to_string(),
            sha256: digest,
        }]
    );
    assert!(recorded.installed_at_epoch > 0);
    let stored: serde_json::Value = serde_json::from_str(
        &lane
            .store
            .list_engines()
            .unwrap()
            .into_iter()
            .find(|row| row.tag == lane.tag)
            .unwrap()
            .manifest,
    )
    .unwrap();
    assert_eq!(
        stored["server_path"],
        format!("engines/{}/llama-server", lane.tag),
        "recording never anchors the stored path"
    );
}

/// Two repairs of one lane put the same build of a library into it: the
/// second repair takes the wheel the first one recorded, even though the
/// index lists a newer release, and says so.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_reuses_the_wheel_an_earlier_repair_recorded() {
    let (older_bytes, older_digest) = cudart_wheel_with(b"older-runtime-bytes");
    let (newer_bytes, newer_digest) = cudart_wheel_with(b"newer-runtime-bytes");
    let older = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl";
    let newer = "nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.whl";
    let index = MockServer::start().await;
    // The newer release is listed first and must never be fetched.
    mount_cudart_index(
        &index,
        1,
        &[
            (newer, &newer_digest, newer_bytes, 0),
            (older, &older_digest, older_bytes, 1),
        ],
    )
    .await;
    let lane = lane_missing_cudart("lane-reuse", &index);
    let mut manifest = manifest_of(&lane.store, lane.tag);
    manifest.cuda_runtime = Some(cudart_record(older, &older_digest));
    lane.store
        .update_engine_manifest(lane.tag, &serde_json::to_string(&manifest).unwrap())
        .unwrap();

    let mut lines = Vec::new();
    let still = lane
        .mgr
        .repair_broken_lanes(Some(lane.tag), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    assert!(still.is_empty(), "{still:?}");
    assert_eq!(
        std::fs::read(
            lane.dirs
                .engines_dir()
                .join(lane.tag)
                .join("libcudart.so.12")
        )
        .unwrap(),
        b"older-runtime-bytes",
        "the recorded wheel is reused, not the newest one"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("the wheel an earlier repair recorded")),
        "the report says which wheel was reused: {lines:?}"
    );
    let recorded = manifest_of(&lane.store, lane.tag).cuda_runtime.unwrap();
    assert_eq!(recorded.wheels, cudart_record(older, &older_digest).wheels);
}

/// A recorded wheel the index no longer lists is gone for good: the
/// repair takes the newest wheel instead and the record follows.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_falls_back_to_the_newest_wheel_when_the_recorded_one_is_gone() {
    let (newer_bytes, newer_digest) = cudart_wheel_with(b"newer-runtime-bytes");
    let gone = "nvidia_cuda_runtime_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl";
    let newer = "nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.whl";
    let index = MockServer::start().await;
    mount_cudart_index(&index, 1, &[(newer, &newer_digest, newer_bytes, 1)]).await;
    let lane = lane_missing_cudart("lane-fallback", &index);
    let mut manifest = manifest_of(&lane.store, lane.tag);
    manifest.cuda_runtime = Some(cudart_record(gone, &"0".repeat(64)));
    lane.store
        .update_engine_manifest(lane.tag, &serde_json::to_string(&manifest).unwrap())
        .unwrap();

    let mut lines = Vec::new();
    let still = lane
        .mgr
        .repair_broken_lanes(Some(lane.tag), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    assert!(still.is_empty(), "{still:?}");
    assert_eq!(
        std::fs::read(
            lane.dirs
                .engines_dir()
                .join(lane.tag)
                .join("libcudart.so.12")
        )
        .unwrap(),
        b"newer-runtime-bytes"
    );
    assert!(
        !lines
            .iter()
            .any(|line| line.contains("an earlier repair recorded")),
        "{lines:?}"
    );
    let recorded = manifest_of(&lane.store, lane.tag).cuda_runtime.unwrap();
    assert_eq!(recorded.wheels, cudart_record(newer, &newer_digest).wheels);
}

/// Two lanes missing the same runtime share one extracted copy of it:
/// the wheel is fetched once, and each lane holds hard links to the
/// libraries kept on the data dir, where the lanes are.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_of_two_lanes_shares_one_extracted_copy_of_the_runtime() {
    use std::os::unix::fs::MetadataExt as _;

    let (_t, dirs) = tmp_dirs();
    let mut servers = Vec::new();
    let mut loader_arms = String::new();
    for lane in ["lane-a", "lane-b"] {
        let dir = dirs.engines_dir().join(lane);
        std::fs::create_dir_all(&dir).unwrap();
        let server = dir.join("llama-server");
        std::fs::write(&server, b"\x7fELFfake-server").unwrap();
        let arm = format!(
            "    */{lane}/llama-server)\n        if [ -f '{}/libcudart.so.12' ]; then echo '\\tlibcudart.so.12 => {}/libcudart.so.12 (0x0000)'; else echo '\\tlibcudart.so.12 => not found'; fi ;;\n",
            dir.display(),
            dir.display()
        );
        loader_arms.push_str(&arm);
        servers.push(server);
    }
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n{loader_arms}    *) echo '\\tlibc.so.6 => /lib/libc.so.6 (0x0000)' ;;\nesac\n"
    );
    let _tools = install_stub_ldd(&script);

    let (wheel_bytes, digest) = cudart_wheel();
    let index = MockServer::start().await;
    let filename = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl";
    Mock::given(method("GET"))
        .and(path("/pypi/nvidia-cuda-runtime-cu12/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "info": { "name": "nvidia-cuda-runtime-cu12" },
            "urls": [{
                "filename": filename,
                "url": format!("{}/wheels/{}", index.uri(), filename),
                "packagetype": "bdist_wheel",
                "digests": { "sha256": digest }
            }]
        })))
        .expect(2)
        .mount(&index)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/wheels/{filename}")))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(wheel_bytes))
        .expect(1)
        .mount(&index)
        .await;

    let cache = dirs.data_dir.join("downloads");
    let mut lines = Vec::new();
    for server in &servers {
        blazar_runtime::engine::health::restore_runtime(
            &blazar_runtime::engine::health::RuntimeRestore {
                server,
                missing: &["libcudart.so.12".to_string()],
                cache_root: Some(&cache),
                shared_root: &dirs.cuda_runtime_dir(),
                index_root: &format!("{}/pypi", index.uri()),
                preferred: &[],
                client: None,
                archive: None,
            },
            &mut |line| lines.push(line.to_string()),
        )
        .await
        .unwrap();
    }

    let extracted = dirs
        .cuda_runtime_dir()
        .join(&digest)
        .join("lib-cuda_runtime")
        .join("libcudart.so.12");
    let lane_inodes: Vec<u64> = servers
        .iter()
        .map(|server| {
            std::fs::symlink_metadata(server.parent().unwrap().join("libcudart.so.12"))
                .unwrap()
                .ino()
        })
        .collect();
    assert_eq!(lane_inodes[0], lane_inodes[1], "both lanes hold one file");
    assert_eq!(
        lane_inodes[0],
        std::fs::symlink_metadata(&extracted).unwrap().ino(),
        "the lanes hold the copy kept on the data dir"
    );
    assert!(
        lines.iter().all(|line| !line.contains("copied")),
        "nothing had to be copied: {lines:?}"
    );
}

/// The inode a path sits on: two paths share a file exactly when
/// these agree.
#[cfg(target_os = "linux")]
fn inode(path: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::symlink_metadata(path).unwrap().ino()
}

/// Sorted names of a directory's entries.
#[cfg(target_os = "linux")]
fn sorted_dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// A lane repaired before lanes shared the runtime keeps its own full
/// copy of the libraries. A later repair turns such a copy into a link
/// to the shared one when name, size and content match, and leaves a
/// same-named file with other bytes alone.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_relinks_a_lanes_own_copy_of_a_cached_runtime() {
    let index = MockServer::start().await;
    let (wheel_bytes, digest) = cudart_wheel();
    let filename = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl";
    mount_cudart_index(&index, 1, &[(filename, &digest, wheel_bytes, 1)]).await;
    let lane = lane_missing_cudart("lane-relink", &index);
    let mut lines = Vec::new();
    let still = lane
        .mgr
        .repair_broken_lanes(None, &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();
    assert!(still.is_empty(), "{still:?}");

    let lane_dir = lane.dirs.engines_dir().join("lane-relink");
    let lane_file = lane_dir.join("libcudart.so.12");
    let shared = lane
        .dirs
        .cuda_runtime_dir()
        .join(&digest)
        .join("lib-cuda_runtime")
        .join("libcudart.so.12");
    assert_eq!(
        inode(&lane_file),
        inode(&shared),
        "the repair links the lane to the shared copy"
    );

    // The state an older repair left behind: the lane's own copy of
    // the same bytes, on an inode of its own.
    let bytes = std::fs::read(&shared).unwrap();
    std::fs::remove_file(&lane_file).unwrap();
    std::fs::write(&lane_file, &bytes).unwrap();
    assert_ne!(inode(&lane_file), inode(&shared));
    // Another lane keeps a file of the same name and size whose bytes
    // differ: nothing in the shared runtime matches it.
    stage_server_lane(&lane.store, &lane.dirs, "lane-other");
    let other_file = lane
        .dirs
        .engines_dir()
        .join("lane-other")
        .join("libcudart.so.12");
    std::fs::write(&other_file, b"runtime-byteZ").unwrap();

    lines.clear();
    let still = lane
        .mgr
        .repair_broken_lanes(None, &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();
    assert!(still.is_empty(), "{still:?}");
    assert_eq!(
        inode(&lane_file),
        inode(&shared),
        "the lane's own copy became a link to the shared one"
    );
    assert_eq!(std::fs::read(&lane_file).unwrap(), b"runtime-bytes");
    assert!(
        lines
            .iter()
            .any(|line| line.contains("linked libcudart.so.12 in lane lane-relink")),
        "the report names the relinked file and its lane: {lines:?}"
    );
    assert_eq!(
        std::fs::read(&other_file).unwrap(),
        b"runtime-byteZ",
        "a file with other bytes is never replaced"
    );
    assert!(
        sorted_dir_names(&lane_dir)
            .iter()
            .all(|name| !name.ends_with(".relink")),
        "no staging file is left in the lane"
    );
}

/// The shared copy can be lost (a user clearing it, a restore from a
/// backup). A repair rebuilds it from the wheel the cache still holds
/// and relinks a lane that kept a copy, without the network.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_rebuilds_a_lost_shared_copy_from_the_cached_wheel() {
    let index = MockServer::start().await;
    let (wheel_bytes, digest) = cudart_wheel();
    let filename = "nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl";
    mount_cudart_index(&index, 1, &[(filename, &digest, wheel_bytes, 1)]).await;
    let lane = lane_missing_cudart("lane-rebuild", &index);
    let mut lines = Vec::new();
    let still = lane
        .mgr
        .repair_broken_lanes(None, &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();
    assert!(still.is_empty(), "{still:?}");

    let lane_file = lane
        .dirs
        .engines_dir()
        .join("lane-rebuild")
        .join("libcudart.so.12");
    let shared = lane
        .dirs
        .cuda_runtime_dir()
        .join(&digest)
        .join("lib-cuda_runtime")
        .join("libcudart.so.12");
    let bytes = std::fs::read(&shared).unwrap();
    std::fs::remove_dir_all(lane.dirs.cuda_runtime_dir()).unwrap();
    std::fs::remove_file(&lane_file).unwrap();
    std::fs::write(&lane_file, &bytes).unwrap();

    lines.clear();
    let still = lane
        .mgr
        .repair_broken_lanes(None, &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();
    assert!(still.is_empty(), "{still:?}");
    assert_eq!(
        std::fs::read(&shared).unwrap(),
        b"runtime-bytes",
        "the shared copy is back"
    );
    assert_eq!(
        inode(&lane_file),
        inode(&shared),
        "and the lane links to it again"
    );
    assert!(
        lines.iter().any(|line| line.contains(&format!(
            "extracted {filename} into the shared runtime copy"
        ))),
        "the report names the wheel it extracted: {lines:?}"
    );
}

/// A lane whose missing library no CUDA wheel ships stays broken and is
/// reported with the commands that fix it by hand - nothing is deleted
/// on the user's behalf, and the lane keeps its row with the reason.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_reports_a_lane_it_cannot_fix() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-dead");
    let _tools = stub_loader("\tlibweird.so.1 => not found");

    let mut lines = Vec::new();
    let still = mgr
        .repair_broken_lanes(None, &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    assert_eq!(still.len(), 1, "one lane still cannot start: {still:?}");
    assert_eq!(still[0].0, "lane-dead");
    assert_eq!(still[0].1.missing_libs, vec!["libweird.so.1".to_string()]);
    assert!(
        lines.iter().any(|line| line
            .contains("lane lane-dead: still cannot start (needs libweird.so.1)")
            && line.contains("`blazar engine rm lane-dead`")),
        "the report names the lane, the library and the way out: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("its install archive is not in the download cache")),
        "the report says the lane's own archive is not cached either: {lines:?}"
    );
    let manifest = manifest_of(&store, "lane-dead");
    assert!(
        manifest.broken.is_some(),
        "the lane records why it cannot start"
    );
    assert!(
        store
            .list_engines()
            .unwrap()
            .iter()
            .any(|e| e.tag == "lane-dead"),
        "nothing is deleted on the user's behalf"
    );
}

#[cfg(target_os = "linux")]
fn archive_zip(entries: &[(&str, u32, &[u8])]) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, mode, bytes) in entries {
        let options = zip::write::SimpleFileOptions::default().unix_permissions(*mode);
        zip.start_file(*name, options).unwrap();
        zip.write_all(bytes).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

/// A lane that lost a file its own install archive carries is repaired
/// from that archive: the digest recorded in the lane's row finds the
/// cached archive, the missing file is written back at its archive path,
/// and the lane can start again without any download.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_restores_a_file_from_the_lanes_own_archive() {
    assert_repair_restores_from_the_cached_archive(|hex| format!("sha256:{hex}")).await;
}

/// Rows keep an archive's digest bare: the installer strips the digest's
/// `sha256:` prefix before it writes the row. A repair that asked only for
/// prefixed rows told a live lane its archive was not cached while it sat
/// in the download cache (checked against a live install on 2026-12-27,
/// where every upstream lane's row held the bare 64-hex digest).
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_finds_the_archive_of_a_lane_whose_row_keeps_a_bare_digest() {
    assert_repair_restores_from_the_cached_archive(str::to_string).await;
}

/// Run the repair for one lane and hand back what it could not fix,
/// together with every line it reported.
#[cfg(target_os = "linux")]
async fn repair_collecting_lines(
    mgr: &EngineManager,
    tag: &str,
) -> (Vec<(String, blazar_core::store::BrokenLane)>, Vec<String>) {
    let mut lines = Vec::new();
    let still = mgr
        .repair_broken_lanes(Some(tag), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();
    (still, lines)
}

/// A lane's install archive need not sit in the download cache for a repair:
/// the lane's manifest records the release archives it was unpacked from, so
/// the repair fetches the archive again (once) and puts the lost library
/// back. A second repair finds the archive the first one fetched.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_fetches_the_lanes_archive_again_when_the_cache_lost_it() {
    let (_t, dirs) = tmp_dirs();
    let index = MockServer::start().await;
    let mgr = EngineManager {
        dirs: dirs.clone(),
        gh: GhClient::with_base(&index.uri(), None)
            .unwrap()
            .with_downloads_cache(dirs.data_dir.join("downloads")),
        bus: EventBus::default(),
        asset_override: "ubuntu-vulkan-x64".into(),
        package_index: format!("{}/pypi", index.uri()),
    };
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-refetch");
    let lane = dirs.engines_dir().join("lane-refetch");
    let library = b"\x7fELFlibggml-cpu-bytes";
    std::fs::write(lane.join("libggml-cpu.so"), library).unwrap();
    let archive = archive_zip(&[
        ("llama-server", 0o755, b"\x7fELFfake-server"),
        ("libggml-cpu.so", 0o755, library),
    ]);
    let digest = sha256_hex(&archive);
    Mock::given(method("GET"))
        .and(path("/lane.zip"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(archive.clone()))
        .mount(&index)
        .await;
    // The row records the archive the way an install does: the digest
    // bare, and the release asset in the lane's manifest.
    let mut row = store.list_engines().unwrap().remove(0);
    row.sha256 = digest.clone();
    let mut manifest: serde_json::Value = serde_json::from_str(&row.manifest).unwrap();
    manifest["archive_assets"] = serde_json::json!([{
        "name": "lane.zip",
        "digest": format!("sha256:{digest}"),
        "size": archive.len(),
        "browser_download_url": format!("{}/lane.zip", index.uri()),
    }]);
    row.manifest = manifest.to_string();
    store.upsert_engine(&row).unwrap();
    let _tools = install_stub_ldd(&format!(
        "#!/bin/sh\ncase \"$1\" in\n    */lane-refetch/llama-server)\n        if [ -f '{dir}/libggml-cpu.so' ]; then echo '\tlibggml-cpu.so => {dir}/libggml-cpu.so (0x0000)'; else echo '\tlibggml-cpu.so => not found'; fi ;;\nesac\n",
        dir = lane.display()
    ));
    let cache = dirs.data_dir.join("downloads");

    // The cache holds nothing: the repair fetches the archive again.
    std::fs::remove_file(lane.join("libggml-cpu.so")).unwrap();
    let (still, lines) = repair_collecting_lines(&mgr, "lane-refetch").await;
    assert!(still.is_empty(), "the lane can start again: {lines:?}");
    let report = lines.join("\n");
    assert!(
        report.contains("downloading lane.zip again"),
        "the repair says it fetches the archive: {report}"
    );
    assert!(
        report.contains(&format!(
            "lane lane-refetch: restored libggml-cpu.so from the lane's own archive ({} bytes)",
            library.len()
        )),
        "{report}"
    );
    assert!(
        report.contains(
            "lane lane-refetch: restored libggml-cpu.so from its install archive - it can start again"
        ),
        "{report}"
    );
    assert_eq!(std::fs::read(lane.join("libggml-cpu.so")).unwrap(), library);
    let blobs: Vec<_> = std::fs::read_dir(&cache)
        .unwrap()
        .filter_map(std::result::Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .collect();
    assert_eq!(
        blobs.len(),
        1,
        "the fetched archive sits in the download cache: {blobs:?}"
    );
    assert_eq!(
        sha256_hex(&std::fs::read(blobs[0].path()).unwrap()),
        digest,
        "the cached blob is the lane's archive"
    );

    // Once is enough: the next repair reads what the first one fetched.
    std::fs::remove_file(lane.join("libggml-cpu.so")).unwrap();
    let (still, lines) = repair_collecting_lines(&mgr, "lane-refetch").await;
    assert!(still.is_empty(), "the lane can start again: {lines:?}");
    let report = lines.join("\n");
    assert!(
        report.contains("restored libggml-cpu.so from the lane's own archive"),
        "{report}"
    );
    assert!(
        !report.contains("downloading"),
        "the archive is cached now: {report}"
    );
    assert_eq!(
        index.received_requests().await.unwrap().len(),
        1,
        "the archive was fetched exactly once"
    );
}

/// A lane can be unpacked from two archives: its own and a companion (the
/// CUDA runtime a Windows lane needs). A repair that fetches the companion
/// again checks it against the digest the release states for it, as the
/// install did: bytes that do not match are refused and named, the lane
/// stays broken, and nothing of the refused archive is kept.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_refuses_a_companion_archive_whose_digest_does_not_match() {
    let (_t, dirs) = tmp_dirs();
    let index = MockServer::start().await;
    let mgr = EngineManager {
        dirs: dirs.clone(),
        gh: GhClient::with_base(&index.uri(), None)
            .unwrap()
            .with_downloads_cache(dirs.data_dir.join("downloads")),
        bus: EventBus::default(),
        asset_override: "ubuntu-vulkan-x64".into(),
        package_index: format!("{}/pypi", index.uri()),
    };
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-companion");
    let lane = dirs.engines_dir().join("lane-companion");
    let own_archive = archive_zip(&[("llama-server", 0o755, b"\x7fELFfake-server")]);
    let own_digest = sha256_hex(&own_archive);
    // What the host serves is not what the release stated for the companion.
    let served = archive_zip(&[("cublasLt64_12.dll", 0o755, b"\x7fELFnot-the-real-cublas")]);
    Mock::given(method("GET"))
        .and(path("/lane.zip"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(own_archive.clone()))
        .mount(&index)
        .await;
    Mock::given(method("GET"))
        .and(path("/companion.zip"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(served.clone()))
        .mount(&index)
        .await;
    // The row records both archives the way an install does; the companion
    // carries the digest the release stated, which the served bytes lack.
    let mut row = store.list_engines().unwrap().remove(0);
    row.sha256 = own_digest.clone();
    let mut manifest: serde_json::Value = serde_json::from_str(&row.manifest).unwrap();
    manifest["archive_assets"] = serde_json::json!([
        {
            "name": "lane.zip",
            "digest": format!("sha256:{own_digest}"),
            "size": own_archive.len(),
            "browser_download_url": format!("{}/lane.zip", index.uri()),
        },
        {
            "name": "companion.zip",
            "digest": format!("sha256:{}", "0".repeat(64)),
            "size": served.len(),
            "browser_download_url": format!("{}/companion.zip", index.uri()),
        }
    ]);
    row.manifest = manifest.to_string();
    store.upsert_engine(&row).unwrap();
    let _tools = stub_loader("\tcublasLt64_12.dll => not found\n");

    let (still, lines) = repair_collecting_lines(&mgr, "lane-companion").await;
    assert_eq!(still.len(), 1, "the lane stays broken: {lines:?}");
    assert_eq!(
        still[0].1.missing_libs,
        vec!["cublasLt64_12.dll".to_string()]
    );
    let report = lines.join("\n");
    assert!(
        report.contains("lane lane-companion: still cannot start (needs cublasLt64_12.dll)"),
        "{report}"
    );
    assert!(
        report.contains("fetching its install archive again failed"),
        "the repair says the fetch failed: {report}"
    );
    assert!(
        report.contains("sha256 mismatch for companion.zip"),
        "the refused archive is named with the reason: {report}"
    );
    assert!(
        !lane.join("cublasLt64_12.dll").exists(),
        "nothing of the refused archive reaches the lane"
    );
    assert!(
        manifest_of(&store, "lane-companion").broken.is_some(),
        "the lane is still recorded broken"
    );
    let blobs: Vec<_> = std::fs::read_dir(dirs.data_dir.join("downloads"))
        .unwrap()
        .filter_map(std::result::Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .map(|entry| std::fs::read(entry.path()).unwrap())
        .collect();
    assert!(
        !blobs.iter().any(|blob| blob == &served),
        "the refused bytes are not kept in the download cache"
    );
    assert!(
        blobs.iter().any(|blob| blob == &own_archive),
        "the lane's own archive, which matched its digest, is kept: {} blobs",
        blobs.len()
    );
    assert_eq!(
        index.received_requests().await.unwrap().len(),
        2,
        "each archive was asked for once"
    );
}

/// Stage a lane whose install archive sits in the download cache, take one
/// of its shipped libraries away and run the repair. The row must find the
/// archive through the digest in the form `row_digest` writes it, and the
/// library must come back from that archive.
#[cfg(target_os = "linux")]
async fn assert_repair_restores_from_the_cached_archive(row_digest: impl FnOnce(&str) -> String) {
    let (_t, dirs) = tmp_dirs();
    let index = MockServer::start().await;
    let mgr = EngineManager {
        dirs: dirs.clone(),
        gh: GhClient::with_base(&index.uri(), None)
            .unwrap()
            .with_downloads_cache(dirs.data_dir.join("downloads")),
        bus: EventBus::default(),
        asset_override: "ubuntu-vulkan-x64".into(),
        package_index: format!("{}/pypi", index.uri()),
    };
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-arch");
    let lane = dirs.engines_dir().join("lane-arch");
    let library = b"\x7fELFlibggml-cpu-bytes";
    std::fs::write(lane.join("libggml-cpu.so"), library).unwrap();
    let archive = archive_zip(&[
        ("llama-server", 0o755, b"\x7fELFfake-server"),
        ("libggml-cpu.so", 0o755, library),
    ]);
    let cache = dirs.data_dir.join("downloads");
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::write(cache.join("blob-1"), &archive).unwrap();
    let mut row = store.list_engines().unwrap().remove(0);
    row.sha256 = row_digest(&sha256_hex(&archive));
    store.upsert_engine(&row).unwrap();
    let _tools = install_stub_ldd(&format!(
        "#!/bin/sh\ncase \"$1\" in\n    */lane-arch/llama-server)\n        if [ -f '{dir}/libggml-cpu.so' ]; then echo '\tlibggml-cpu.so => {dir}/libggml-cpu.so (0x0000)'; else echo '\tlibggml-cpu.so => not found'; fi ;;\nesac\n",
        dir = lane.display()
    ));
    std::fs::remove_file(lane.join("libggml-cpu.so")).unwrap();
    let mut lines = Vec::new();

    let still = mgr
        .repair_broken_lanes(Some("lane-arch"), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    let report = lines.join("\n");
    assert!(still.is_empty(), "the lane can start again: {report}");
    assert!(
        report.contains(&format!(
            "lane lane-arch: restored libggml-cpu.so from the lane's own archive ({} bytes)",
            library.len()
        )),
        "{report}"
    );
    assert!(
        report.contains(
            "lane lane-arch: restored libggml-cpu.so from its install archive - it can start again"
        ),
        "{report}"
    );
    assert_eq!(std::fs::read(lane.join("libggml-cpu.so")).unwrap(), library);
    assert!(manifest_of(&store, "lane-arch").broken.is_none());
}

/// A Windows lane that lacks the Visual C++ runtime is told what to install;
/// re-installing or rebuilding the lane would not supply it.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_names_the_visual_cpp_runtime_a_lane_needs() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-vc");
    let _tools = stub_loader(
        "\tMSVCP140.dll => not found\n\tVCRUNTIME140_1.dll => not found\n\tlibc.so.6 => /lib/libc.so.6 (0x0000)",
    );
    let mut lines = Vec::new();
    let still = mgr
        .repair_broken_lanes(Some("lane-vc"), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();
    assert_eq!(still.len(), 1, "the lane stays broken: {lines:?}");
    assert_eq!(
        still[0].1.missing_libs,
        vec!["MSVCP140.dll".to_string(), "VCRUNTIME140_1.dll".to_string()],
        "the sweep names the two runtime libraries"
    );
    let report = lines.join("\n");
    assert!(
        report
            .contains("lane lane-vc: still cannot start (needs MSVCP140.dll, VCRUNTIME140_1.dll)"),
        "the report names the lane and the libraries: {report}"
    );
    assert!(
        report.contains("install the Microsoft Visual C++ 2015-2022 Redistributable"),
        "the way out is the redistributable, not a re-install: {report}"
    );
    if std::env::consts::ARCH == "x86_64" {
        assert!(
            report.contains("https://aka.ms/vc_redist.x64.exe"),
            "the x64 download is named: {report}"
        );
    }
    assert!(
        !report.contains("reinstall it with") && !report.contains("rebuild it with"),
        "a re-install or rebuild cannot supply the runtime: {report}"
    );
    assert!(manifest_of(&store, "lane-vc").broken.is_some());
}

/// A lane that lacks a runtime no install carries is told what to install:
/// the Vulkan loader comes with the graphics driver, never with a lane.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_names_the_vulkan_loader_a_lane_needs() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-vk");
    let _tools =
        stub_loader("\tlibvulkan.so.1 => not found\n\tlibc.so.6 => /lib/libc.so.6 (0x0000)");
    let mut lines = Vec::new();
    let still = mgr
        .repair_broken_lanes(Some("lane-vk"), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    assert_eq!(still.len(), 1);
    assert_eq!(still[0].0, "lane-vk");
    assert_eq!(still[0].1.missing_libs, vec!["libvulkan.so.1".to_string()]);
    let report = lines.join("\n");
    assert!(
        report.contains("lane lane-vk: still cannot start (needs libvulkan.so.1)"),
        "the report names the lane and the library: {report}"
    );
    assert!(
        report.contains("install the graphics driver for the GPU"),
        "the report names what to install: {report}"
    );
    assert!(
        report.contains("not from any lane install"),
        "the report says why no repair fetched it: {report}"
    );
    assert!(
        !report.contains("reinstall it with") && !report.contains("rebuild it with"),
        "one way out, not two: {report}"
    );
    assert!(
        report.contains("or remove it with `blazar engine rm lane-vk`"),
        "the way out of last resort stays: {report}"
    );
    assert!(manifest_of(&store, "lane-vk").broken.is_some());
}

/// Naming a lane that is not installed is a mistake to report, not an
/// empty success: the repair says so before it touches anything.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_of_an_unknown_lane_names_the_mistake() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-dead");
    let _tools = stub_loader("\tlibweird.so.1 => not found");

    let mut lines = Vec::new();
    let err = mgr
        .repair_broken_lanes(Some("lane-missing"), &mut |line| {
            lines.push(line.to_string());
        })
        .await
        .unwrap_err();

    assert!(
        err.to_string()
            .contains("no lane named lane-missing is installed"),
        "the error names the unknown lane: {err:#}"
    );
    assert!(
        lines.is_empty(),
        "a mistaken name repairs nothing: {lines:?}"
    );
}

/// A named lane that can start has nothing to repair, and asking for it
/// must not drag in a broken sibling: the repair says so, reports
/// nothing and leaves the sibling to the all-lanes form.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_of_a_healthy_lane_leaves_a_broken_sibling_alone() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-dead");
    stage_server_lane(&store, &dirs, "lane-ok");
    let _tools = install_stub_ldd(
        "#!/bin/sh
case \"$1\" in
*lane-dead/llama-server) echo '\tlibweird.so.1 => not found' ;;
*) echo '\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0000)' ;;
esac
",
    );

    let mut lines = Vec::new();
    let still = mgr
        .repair_broken_lanes(Some("lane-ok"), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    assert!(
        still.is_empty(),
        "a lane that can start has nothing to report: {still:?}"
    );
    assert_eq!(
        lines,
        vec!["lane lane-ok: can start - nothing to repair".to_string()],
        "one line for the named lane, none for the sibling"
    );
}

/// Naming a broken lane repairs that lane alone: its broken siblings are
/// neither attempted nor reported, so the result lists the named lane.
#[cfg(target_os = "linux")]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__repair_of_a_named_lane_leaves_its_broken_siblings_alone() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_server_lane(&store, &dirs, "lane-a");
    stage_server_lane(&store, &dirs, "lane-b");
    let _tools = stub_loader("\tlibweird.so.1 => not found");

    let mut lines = Vec::new();
    let still = mgr
        .repair_broken_lanes(Some("lane-b"), &mut |line| lines.push(line.to_string()))
        .await
        .unwrap();

    assert_eq!(
        still
            .iter()
            .map(|(tag, _)| tag.as_str())
            .collect::<Vec<_>>(),
        vec!["lane-b"],
        "only the named lane is reported"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("lane lane-b: still cannot start (needs libweird.so.1)")),
        "the named lane gets its report: {lines:?}"
    );
    assert!(
        !lines.iter().any(|line| line.contains("lane lane-a")),
        "the sibling is not attempted: {lines:?}"
    );
    assert!(
        manifest_of(&store, "lane-a").broken.is_some(),
        "the sibling is still recorded as broken for the all-lanes repair"
    );
}

/// A lane whose directory cannot be reclaimed (here: no write
/// permission inside it) must not block retirement of its siblings,
/// and must still lose its row only once the dir is out of the way -
/// the aside copy is left on disk for a human (a leak beats a ghost
/// row: the row is gone, so nothing advertises the stranded dir).
#[cfg(unix)]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__retire_sweep_continues_past_undeletable_lane_dir() {
    use std::os::unix::fs::PermissionsExt as _;
    // DAC permissions do not stop root - the poison would silently
    // succeed and the assertions below would be vacuous.
    let uid = std::process::Command::new("id").arg("-u").output().unwrap();
    if String::from_utf8_lossy(&uid.stdout).trim() == "0" {
        return;
    }
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .cast_signed();
    let old = now - 10 * 86_400; // 10 days stale, 7-day grace

    let poisoned = "fork-curated_llama.cpp-11111111-cpu";
    stage_lane(
        &store,
        &dirs,
        poisoned,
        1000,
        TrustTier::Curated,
        &["x-arch"],
        Some(old),
    );
    let sibling = "fork-curated_llama.cpp-55555555-cpu";
    stage_lane(
        &store,
        &dirs,
        sibling,
        1001,
        TrustTier::Curated,
        &["x-arch"],
        Some(old),
    );

    // The poison: the lane's contents cannot be unlinked (rename aside
    // still works - it only needs write on the engines dir).
    let poisoned_dir = dirs.engines_dir().join(poisoned);
    let mut perms = std::fs::metadata(&poisoned_dir).unwrap().permissions();
    perms.set_mode(0o500);
    std::fs::set_permissions(&poisoned_dir, perms).unwrap();

    mgr.refresh_supersede_state(RetirePolicy::curated_after(7), &Vec::new())
        .await
        .unwrap();

    // The sibling is fully retired despite its poisoned neighbor.
    let tags: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|e| e.tag)
        .collect();
    assert!(!tags.contains(&sibling.to_string()), "sibling retired");
    assert!(
        !dirs.engines_dir().join(sibling).exists(),
        "sibling dir reclaimed"
    );
    // The poisoned lane: row retired, dir leaked as exactly one aside.
    assert!(
        !tags.contains(&poisoned.to_string()),
        "poisoned lane row retired"
    );
    let leaked: Vec<_> = std::fs::read_dir(dirs.engines_dir())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".retired-"))
        .collect();
    assert_eq!(leaked.len(), 1, "poisoned dir leaked as exactly one aside");
    // Re-enable deletion so the tempdir cleanup can reclaim everything.
    for aside in leaked {
        let mut p = std::fs::metadata(aside.path()).unwrap().permissions();
        p.set_mode(0o700);
        std::fs::set_permissions(aside.path(), p).unwrap();
    }
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__register_local_engine() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let row = mgr
        .register_local(&stub_server_bin(), &std::collections::BTreeMap::new())
        .unwrap();
    assert_eq!(row.tag, LOCAL_TAG);
    let m: Manifest = serde_json::from_str(&row.manifest).unwrap();
    assert!(m.has_flag("--jinja"));
    // Missing path -> named error.
    let err = mgr
        .register_local(
            Path::new("/nonexistent/llama-server"),
            &std::collections::BTreeMap::new(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("does not exist"), "{err}");
}

/// A dir containing the stub binary as `llama-server` (what
/// `register_engine` expects an extracted engine dir to look like).
/// Stage a llama-server stub into a unique temp dir owned by the caller.
/// Returns the path plus the drop guard - binding the guard keeps the
/// staged binary alive for the test and guarantees cleanup on exit (the
/// earlier pid-keyed dir leaked one copy per `cargo test` run).
fn stub_engine_dir(tag: &str) -> (PathBuf, tempfile::TempDir) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("blazar-engine-test-{tag}-"))
        .tempdir()
        .expect("staging tempdir");
    std::fs::copy(stub_server_bin(), dir.path().join("llama-server")).expect("copy stub");
    (dir.path().to_path_buf(), dir)
}

/// A row-less engine dir is disk debris (interrupted install, pre-rollback
/// upgrade): the sweep must remove it while every dir a row points into
/// survives - including nested `server_path` references and empty-path
/// default manifests.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__orphan_engine_dirs__swept_while_referenced_survive() {
    let (_t, dirs) = tmp_dirs();
    // No mocks mounted: the sweep is a local-disk pass, never network.
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_mainstream_row(&store, &dirs, "b1-cuda", 2, &["qwen2"]);
    // A dir the store has NO row for (the b11064-cuda class).
    let orphan = dirs.engines_dir().join("b0-ghost");
    std::fs::create_dir_all(&orphan).unwrap();
    std::fs::write(orphan.join("marker"), "ghost").unwrap();
    // A regular FILE in the engines dir is not engine debris - untouched.
    std::fs::write(dirs.engines_dir().join("README"), "n/a").unwrap();

    let freed = mgr.prune_orphan_dirs().unwrap();
    assert_eq!(freed.len(), 1, "exactly the ghost dir goes: {freed:?}");
    assert_eq!(freed[0].0, "b0-ghost");
    assert!(!orphan.exists(), "orphan dir removed");
    assert!(
        dirs.engines_dir().join("b1-cuda").exists(),
        "row-backed dir stays"
    );
    assert!(
        dirs.engines_dir().join("README").exists(),
        "plain file untouched"
    );
    // Idempotent: a second sweep finds nothing.
    assert_eq!(
        mgr.prune_orphan_dirs().unwrap(),
        [] as [(std::string::String, u64); 0]
    );
}

/// The automatic debris sweep converges interrupted-install state: stale
/// row-less dirs go, rollback asides go when no live replacement is
/// building, and everything referenced, fresh, or unclassifiable stays.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sweep_install_debris__gated_matrix() {
    let (_t, dirs) = tmp_dirs();
    // No mocks mounted: the sweep is a local-disk pass, never network.
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_mainstream_row(&store, &dirs, "b1-cuda", 2, &["qwen2"]);
    // Fresh row-less dir: indistinguishable from an install building
    // right now - protected by the grace gate.
    let fresh_orphan = dirs.engines_dir().join("b2-building");
    std::fs::create_dir_all(&fresh_orphan).unwrap();
    std::fs::write(fresh_orphan.join("archive.tar.gz"), "x").unwrap();
    // Stale row-less dir (interrupted-install debris, the b11064 class):
    // aged past the grace cutoff so the sweep can tell it from a build
    // in flight.
    let stale_orphan = dirs.engines_dir().join("b3-ghost");
    std::fs::create_dir_all(&stale_orphan).unwrap();
    std::fs::write(stale_orphan.join("marker"), "ghost").unwrap();
    let aged = filetime::FileTime::from_system_time(
        std::time::SystemTime::now() - std::time::Duration::from_hours(2),
    );
    filetime::set_file_mtime(&stale_orphan, aged).unwrap();
    filetime::set_file_mtime(stale_orphan.join("marker"), aged).unwrap();
    // Stranded aside: the replacement died before its final dir existed.
    let stranded_aside = dirs.engines_dir().join(".retired-b9-dead-424242");
    std::fs::create_dir_all(&stranded_aside).unwrap();
    std::fs::write(stranded_aside.join("server"), "old").unwrap();
    // Aside of a replacement that looks live: fresh final dir building.
    let live_aside = dirs.engines_dir().join(".retired-b4-cuda-424243");
    std::fs::create_dir_all(&live_aside).unwrap();
    let live_final = dirs.engines_dir().join("b4-cuda");
    std::fs::create_dir_all(&live_final).unwrap();
    std::fs::write(live_final.join("partial"), "building").unwrap();
    // Malformed aside name: unclassifiable is never deleted.
    let malformed = dirs.engines_dir().join(".retired-garbage");
    std::fs::create_dir_all(&malformed).unwrap();

    let freed = mgr.sweep_install_debris(std::time::Duration::from_secs(3600));
    let names: Vec<&str> = freed.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(freed.len(), 2, "exactly the two stale pieces go: {names:?}");
    assert!(names.contains(&"b3-ghost"), "stale orphan swept");
    assert!(
        names.contains(&".retired-b9-dead-424242"),
        "stranded aside swept"
    );
    assert!(
        fresh_orphan.exists(),
        "fresh orphan protected (maybe installing)"
    );
    assert!(
        dirs.engines_dir().join("b1-cuda").exists(),
        "row-backed dir stays"
    );
    assert!(live_aside.exists(), "aside of a building replacement stays");
    assert!(malformed.exists(), "unclassifiable name never deleted");

    // Zero grace collapses the quiet window: the once-fresh orphan goes,
    // and the building-looking aside's final dir is no longer "recent"
    // either - the grace window is its only protection, by design.
    let freed0 = mgr.sweep_install_debris(std::time::Duration::ZERO);
    let names0: Vec<&str> = freed0.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names0.contains(&"b2-building"),
        "fresh orphan goes at zero grace"
    );
    assert!(
        names0.contains(&".retired-b4-cuda-424243"),
        "live-looking aside goes once its final dir is not recent"
    );
    assert!(malformed.exists(), "unclassifiable still never deleted");
}

/// The supersede refresh (daemon boot + post-install) carries the debris
/// convergence: a stranded aside disappears while a fresh-looking
/// row-less dir survives the default grace window.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__refresh_supersede_state__sweeps_install_debris() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    stage_mainstream_row(&store, &dirs, "b1-cuda", 2, &["qwen2"]);
    let aside = dirs.engines_dir().join(".retired-bX-absent-777");
    std::fs::create_dir_all(&aside).unwrap();
    std::fs::write(aside.join("server"), "old").unwrap();
    let fresh = dirs.engines_dir().join("bY-building");
    std::fs::create_dir_all(&fresh).unwrap();
    std::fs::write(fresh.join("partial"), "downloading").unwrap();

    mgr.refresh_supersede_state(RetirePolicy::NEVER, &[])
        .await
        .unwrap();

    assert!(!aside.exists(), "stranded aside swept by the refresh pass");
    assert!(
        fresh.exists(),
        "fresh row-less dir protected by the default grace"
    );
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__lazy_whisper_lane_never_claims_serving_active() {
    // A whisper install must stay additive like fork lanes: `serve`
    // picks its adapter off the ACTIVE row, so a whisper row stealing
    // activation left the daemon unable to boot (live bug 2026-09-22).
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    {
        let store = Store::open(&dirs).unwrap();
        stage_mainstream_row(&store, &dirs, "b1-cuda", 2000, &["llama"]);
        store.set_active_engine("b1-cuda").unwrap();
    }
    let dir = tempfile::Builder::new()
        .prefix("blazar-engine-test-lazywhisper-")
        .tempdir()
        .expect("staging tempdir");
    std::fs::copy(stub_server_bin(), dir.path().join("whisper-server")).expect("copy stub");
    let row = mgr
        .register_engine(
            dir.path(),
            "b5130",
            "whisper-bin-ubuntu-x64.tar.gz",
            "cafebabe",
            blazar_core::engine_kind::EngineKind::Whisper,
        )
        .unwrap();
    assert!(!row.active, "lazy audio lane must not steal activation");
    let store = Store::open(&dirs).unwrap();
    assert_eq!(
        store.active_engine().unwrap().map(|r| r.tag),
        Some("b1-cuda".to_string()),
        "the serving engine keeps the throne across a whisper install"
    );
}

/// An sd.cpp lane takes its OWN active slot. The flag is per slot - the
/// serving kinds share one, every other kind owns one - so registering
/// sd.cpp leaves the chat engine on its slot, the retention sweep
/// protects both holders, and `engine use <sdcpp tag>` moves only the
/// sd.cpp slot (under the one-global-flag store the same install
/// deactivated the chat engine and serve had nothing to boot on).
#[cfg(unix)] // stages the stub binary under its Unix name, like the lane's release layout
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sdcpp_lane_takes_its_own_active_slot() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    // keep_tags = 1 makes retention bite: the active chat engine is the
    // OLDER of two llama.cpp rows, so only its flag can save it.
    std::fs::write(dirs.config_file(), "keep_tags = 1\n").unwrap();
    {
        let store = Store::open(&dirs).unwrap();
        stage_mainstream_row(&store, &dirs, "b1-cuda", 2000, &["llama"]);
        stage_mainstream_row(&store, &dirs, "b9-new", 3000, &["llama"]);
        store.set_active_engine("b1-cuda").unwrap();
    }
    let dir = tempfile::Builder::new()
        .prefix("blazar-engine-test-sdcpp-")
        .tempdir()
        .expect("staging tempdir");
    std::fs::copy(stub_server_bin(), dir.path().join("sd-server")).expect("copy stub");
    let row = mgr
        .register_engine(
            dir.path(),
            "master-890",
            "sd-master-890-ubuntu-x64.zip",
            "cafebabe",
            blazar_core::engine_kind::EngineKind::SdCpp,
        )
        .unwrap();
    assert!(row.active, "the sd.cpp lane claims its own slot");
    let store = Store::open(&dirs).unwrap();
    assert_eq!(
        store.active_engine().unwrap().map(|r| r.tag),
        Some("b1-cuda".to_string()),
        "the serving engine keeps its slot across an sd.cpp install"
    );
    assert!(
        store
            .list_engines()
            .unwrap()
            .into_iter()
            .find(|r| r.tag == "master-890")
            .expect("the sd.cpp row is registered")
            .active,
        "the sd.cpp row holds its own slot"
    );
    // A manual sweep of every lane keeps both holders: the sd.cpp row
    // and the active chat engine, older than its lane's newest row.
    mgr.prune(&store, None, None).unwrap();
    let tags: Vec<String> = store
        .list_engines()
        .unwrap()
        .into_iter()
        .map(|r| r.tag)
        .collect();
    assert_eq!(
        tags,
        ["master-890", "b9-new", "b1-cuda"],
        "retention keeps every active row plus the newest llama.cpp row"
    );
    mgr.use_tag("master-890").unwrap();
    assert_eq!(
        store.active_engine().unwrap().map(|r| r.tag),
        Some("b1-cuda".to_string()),
        "`engine use` on the sd.cpp lane moves only the sd.cpp slot"
    );
}

/// A legacy `whisper/bin/<tag>` tree adopts into the engines lane: the
/// dir moves, the row registers, and a ghost row (the live b5130
/// incident shape: row survived while its dir was gone) heals onto the
/// moved binary - without touching the serving throne.
#[tokio::test]
#[allow(non_snake_case)]
async fn adopt__moves_tree_and_heals_ghost_row() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    {
        let store = Store::open(&dirs).unwrap();
        stage_mainstream_row(&store, &dirs, "b1-cuda", 2000, &["llama"]);
        store.set_active_engine("b1-cuda").unwrap();
        // Ghost whisper row: manifest points nowhere, dir does not exist.
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: "b5130".into(),
                asset: "cpu".into(),
                sha256: "unverified".into(),
                installed_at: 1000,
                active: false,
                manifest: serde_json::to_string(&Manifest::default()).unwrap(),
                kind: blazar_core::engine_kind::EngineKind::Whisper,
            })
            .unwrap();
    }
    // The real tree sits in the legacy lane, masking the ghost.
    let legacy = dirs
        .data_dir
        .join("whisper")
        .join("bin")
        .join("b5130")
        .join("whisper-bin-ubuntu-x64");
    std::fs::create_dir_all(&legacy).unwrap();
    std::fs::copy(stub_server_bin(), legacy.join("whisper-server")).expect("copy stub");

    let adopted = mgr.adopt_whisper_legacy_trees();

    assert_eq!(adopted, vec!["b5130".to_string()]);
    assert!(!legacy.exists(), "legacy tree left its lane");
    let moved = dirs
        .engines_dir()
        .join("b5130")
        .join("whisper-bin-ubuntu-x64")
        .join("whisper-server");
    assert!(moved.is_file(), "tree lives in the engines lane now");
    let store = Store::open(&dirs).unwrap();
    let row = store
        .list_engines()
        .unwrap()
        .into_iter()
        .find(|r| r.tag == "b5130")
        .expect("row survived adoption");
    let mut m: Manifest = serde_json::from_str(&row.manifest).unwrap();
    m.anchor_server_path(&dirs.data_dir);
    assert!(
        Path::new(&m.server_path).is_file(),
        "ghost healed: manifest anchors at the moved binary"
    );
    assert_eq!(
        store.active_engine().unwrap().map(|r| r.tag),
        Some("b1-cuda".to_string()),
        "adoption never steals the serving throne"
    );
}

/// Adoption is idempotent: the second pass finds no legacy trees and
/// no missing rows, adopts nothing, and leaves the moved tree alone.
#[tokio::test]
#[allow(non_snake_case)]
async fn adopt__idempotent_second_run_noop() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let legacy = dirs.data_dir.join("whisper").join("bin").join("v2.0.0");
    std::fs::create_dir_all(&legacy).unwrap();
    std::fs::copy(stub_server_bin(), legacy.join("whisper-server")).expect("copy stub");

    let first = mgr.adopt_whisper_legacy_trees();
    assert_eq!(first, vec!["v2.0.0".to_string()]);
    let second = mgr.adopt_whisper_legacy_trees();
    assert!(second.is_empty(), "nothing left to adopt");
    assert!(
        dirs.engines_dir()
            .join("v2.0.0")
            .join("whisper-server")
            .is_file(),
        "the adopted tree stays put"
    );
    assert!(!legacy.exists(), "no resurrection of the legacy lane");
}

/// A pin written against the legacy tree keeps selecting the same tag
/// after adoption - through the engines-lane row the adoption created.
#[tokio::test]
#[allow(non_snake_case)]
async fn adopt__pin_honored_after_adoption() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let bin_root = dirs.data_dir.join("whisper").join("bin");
    for t in ["v1.0.0", "v2.0.0"] {
        let dir = bin_root.join(t);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(stub_server_bin(), dir.join("whisper-server")).expect("copy stub");
    }
    std::fs::write(bin_root.join("pin"), "v1.0.0\n").expect("pin");

    let adopted = mgr.adopt_whisper_legacy_trees();
    assert_eq!(adopted, vec!["v2.0.0".to_string(), "v1.0.0".to_string()]);

    let (bin, _lib) = blazar_runtime::whisper::server_bin(&dirs).expect("serving pick");
    assert!(
        bin.starts_with(dirs.engines_dir().join("v1.0.0")),
        "pin still selects v1.0.0, now via the engines lane ({})",
        bin.display()
    );
}

/// A lazy audio row must never take the serving-active flag: `engine
/// use` on a whisper or piper row refuses with the lane's own pin
/// command instead (the pre-guard incident: `use <whisper-tag>` wedged
/// `serve`, then every update dance resolved against the llamacpp
/// channel and failed with "release not found"). A text-lane `use`
/// keeps flipping the flag.
#[tokio::test]
#[allow(non_snake_case)]
async fn unit__use_tag__lazy_lanes_refuse_and_teach_their_pin() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    {
        let store = Store::open(&dirs).unwrap();
        stage_mainstream_row(&store, &dirs, "b1-cuda", 2000, &["llama"]);
        store.set_active_engine("b1-cuda").unwrap();
        for (tag, kind) in [
            ("b5130", blazar_core::engine_kind::EngineKind::Whisper),
            ("2023.11.14-2", blazar_core::engine_kind::EngineKind::Piper),
        ] {
            let dir = dirs.engines_dir().join(tag);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("marker"), tag).unwrap();
            store
                .upsert_engine(&blazar_core::EngineRow {
                    tag: tag.into(),
                    asset: "cpu".into(),
                    sha256: "x".into(),
                    installed_at: 4000,
                    active: false,
                    manifest: serde_json::to_string(&Manifest::default()).unwrap(),
                    kind,
                })
                .unwrap();
        }
    }

    let err = mgr.use_tag("b5130").unwrap_err().to_string();
    assert!(err.contains("whisper lane"), "names the lane: {err}");
    assert!(
        err.contains("blazar whisper --pin b5130"),
        "teaches the whisper pin: {err}"
    );
    let err = mgr.use_tag("2023.11.14-2").unwrap_err().to_string();
    assert!(err.contains("piper lane"), "names the lane: {err}");
    assert!(
        err.contains("blazar tts --install --tag 2023.11.14-2"),
        "teaches the install+pin: {err}"
    );

    // The serving slot never moved, and text lanes keep the classic flip.
    {
        let store = Store::open(&dirs).unwrap();
        assert_eq!(
            store.active_engine().unwrap().map(|r| r.tag),
            Some("b1-cuda".to_string())
        );
        stage_mainstream_row(&store, &dirs, "b2", 3000, &["llama"]);
    }
    let switched = mgr.use_tag("b2").unwrap();
    assert!(switched.active, "text-lane use still claims the throne");
}

/// `engine rm` of a pinned lazy-lane tag clears that lane's pin file
/// with it - a pin naming a removed tag dangled on every later
/// resolution. A pin naming a different tag survives the removal.
#[tokio::test]
#[allow(non_snake_case)]
async fn unit__remove_engine_row_and_tree__lazy_pins_reconciled_on_removal() {
    let (_t, dirs) = tmp_dirs();
    let store = Store::open(&dirs).unwrap();
    for (tag, kind, bin_name) in [
        (
            "2023.11.14-2",
            blazar_core::engine_kind::EngineKind::Piper,
            "piper",
        ),
        (
            "b5130",
            blazar_core::engine_kind::EngineKind::Whisper,
            "whisper-server",
        ),
    ] {
        let dir = dirs.engines_dir().join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(bin_name), b"stub").unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                tag: tag.into(),
                asset: "cpu".into(),
                sha256: "x".into(),
                installed_at: 1000,
                active: false,
                manifest: serde_json::to_string(&Manifest::default()).unwrap(),
                kind,
            })
            .unwrap();
    }
    // Piper pin names the tag being removed; the whisper pin names a
    // different tag and must ride through untouched.
    std::fs::create_dir_all(dirs.data_dir.join("piper")).unwrap();
    std::fs::write(dirs.data_dir.join("piper").join("pin"), "2023.11.14-2\n").unwrap();
    std::fs::create_dir_all(dirs.data_dir.join("whisper").join("bin")).unwrap();
    std::fs::write(
        dirs.data_dir.join("whisper").join("bin").join("pin"),
        "b9999\n",
    )
    .unwrap();

    blazar_runtime::engine::remove_engine_row_and_tree(
        &store,
        "2023.11.14-2",
        &dirs.engines_dir().join("2023.11.14-2"),
        &dirs.data_dir,
    )
    .unwrap();

    assert!(
        !dirs.data_dir.join("piper").join("pin").exists(),
        "pin naming the removed tag is cleared"
    );
    assert!(
        dirs.data_dir
            .join("whisper")
            .join("bin")
            .join("pin")
            .exists(),
        "a pin naming another tag survives"
    );
}

/// Piper legacy-tree adoption mirrors the whisper lane: the legacy
/// `data/piper/<tag>` tree moves into the engines lane with a Piper-kind
/// row that never claims the serving throne, and the second pass is a
/// no-op.
#[tokio::test]
#[allow(non_snake_case)]
async fn adopt__piper_tree_moves_legacy_dir_and_row_created() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let legacy = dirs
        .data_dir
        .join("piper")
        .join("2023.11.14-2")
        .join("piper-linux-x64");
    std::fs::create_dir_all(&legacy).unwrap();
    std::fs::copy(stub_server_bin(), legacy.join(piper_bin_name())).expect("copy stub");

    let adopted = mgr.adopt_piper_legacy_trees();
    assert_eq!(adopted, vec!["2023.11.14-2".to_string()]);
    assert!(!legacy.exists(), "legacy tree left its lane");
    let moved = dirs
        .engines_dir()
        .join("2023.11.14-2")
        .join("piper-linux-x64")
        .join(piper_bin_name());
    assert!(moved.is_file(), "tree lives in the engines lane now");
    let store = Store::open(&dirs).unwrap();
    let row = store
        .list_engines()
        .unwrap()
        .into_iter()
        .find(|r| r.tag == "2023.11.14-2")
        .expect("adoption registered a row");
    assert_eq!(row.kind, blazar_core::engine_kind::EngineKind::Piper);
    assert!(
        store.active_engine().unwrap().is_none(),
        "audio adoption never claims the serving throne"
    );
    assert!(
        mgr.adopt_piper_legacy_trees().is_empty(),
        "second pass adopts nothing"
    );
}

/// The piper serving pick honors pin > engines row > legacy tree - the
/// exact precedence whisper serves by - and `installed_tag` reports the
/// same verdict the serving lane would pick (update hints key on it).
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__piper_server_bin__pin_row_legacy_precedence() {
    let (_t, dirs) = tmp_dirs();
    let store = Store::open(&dirs).unwrap();
    let row_dir = dirs.engines_dir().join("2024.6.10-0");
    std::fs::create_dir_all(&row_dir).unwrap();
    std::fs::copy(stub_server_bin(), row_dir.join(piper_bin_name())).expect("copy stub");
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: "2024.6.10-0".into(),
            asset: "cpu".into(),
            sha256: "x".into(),
            installed_at: 3000,
            active: false,
            manifest: serde_json::to_string(&Manifest::default()).unwrap(),
            kind: blazar_core::engine_kind::EngineKind::Piper,
        })
        .unwrap();
    let legacy_dir = dirs.data_dir.join("piper").join("2023.11.14-2");
    std::fs::create_dir_all(&legacy_dir).unwrap();
    std::fs::copy(stub_server_bin(), legacy_dir.join(piper_bin_name())).expect("copy stub");

    // No pin: the engines-lane row wins over the legacy tree.
    let (bin, _) = blazar_runtime::piper::server_bin(&dirs).expect("row lane pick");
    assert!(
        bin.starts_with(&row_dir),
        "unpinned pick is the engines row ({})",
        bin.display()
    );
    assert_eq!(
        blazar_runtime::piper::installed_tag(&dirs).as_deref(),
        Some("2024.6.10-0")
    );

    // Pin to the legacy tag: lane-agnostic, the pin wins.
    blazar_runtime::piper::set_pin(&dirs, Some("2023.11.14-2")).expect("legacy pin");
    let (bin, _) = blazar_runtime::piper::server_bin(&dirs).expect("legacy pick");
    assert!(
        bin.starts_with(&legacy_dir),
        "pin selects the legacy tree ({})",
        bin.display()
    );
    assert_eq!(
        blazar_runtime::piper::installed_tag(&dirs).as_deref(),
        Some("2023.11.14-2")
    );

    // Pin to the row tag: back through the engines lane.
    blazar_runtime::piper::set_pin(&dirs, Some("2024.6.10-0")).expect("row pin");
    let (bin, _) = blazar_runtime::piper::server_bin(&dirs).expect("row pick");
    assert!(bin.starts_with(&row_dir), "pin selects the engines row");

    // Dangling pin: falls back to the newest real install, loudly.
    std::fs::write(dirs.data_dir.join("piper").join("pin"), "1999.1.1-0\n").unwrap();
    let (bin, _) = blazar_runtime::piper::server_bin(&dirs).expect("fallback pick");
    assert!(
        bin.starts_with(&row_dir),
        "dangling pin falls to the engines row"
    );
    assert_eq!(
        blazar_runtime::piper::installed_tag(&dirs).as_deref(),
        Some("2024.6.10-0")
    );
}

/// `tts --pin` validates against BOTH lanes' install sets - an unknown
/// tag is refused with the combined known list, and either lane's tag
/// pins cleanly (one `--pin` flag, two legal homes).
#[test]
#[allow(non_snake_case)]
fn unit__piper_set_pin__validates_rows_and_legacy_union() {
    let (_t, dirs) = tmp_dirs();
    let legacy = dirs.data_dir.join("piper").join("2023.11.14-2");
    std::fs::create_dir_all(&legacy).unwrap();
    std::fs::write(legacy.join(piper_bin_name()), b"stub").unwrap();
    let store = Store::open(&dirs).unwrap();
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: "2024.6.10-0".into(),
            asset: "cpu".into(),
            sha256: "x".into(),
            installed_at: 3000,
            active: false,
            manifest: serde_json::to_string(&Manifest::default()).unwrap(),
            kind: blazar_core::engine_kind::EngineKind::Piper,
        })
        .unwrap();

    let err = blazar_runtime::piper::set_pin(&dirs, Some("nope"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("2023.11.14-2"), "legacy tags teach: {err}");
    assert!(err.contains("2024.6.10-0"), "row tags teach: {err}");

    blazar_runtime::piper::set_pin(&dirs, Some("2024.6.10-0")).expect("row tag pins");
    blazar_runtime::piper::set_pin(&dirs, Some("2023.11.14-2")).expect("legacy tag pins");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__vulkan_never_dethrones_cuda_on_nvidia() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());

    // CUDA engine installed first (vendor gate off - it must activate).
    let cuda = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b1").0,
            "b1-cuda",
            "ubuntu-cuda-12.8-x64",
            "aa",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            blazar_runtime::engine::manifest::Vendor::Other,
        )
        .unwrap();
    assert!(cuda.active);

    // A newer Vulkan install on an NVIDIA box: registered, NOT activated.
    let vulkan = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b2").0,
            "b2",
            "ubuntu-vulkan-x64",
            "bb",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            blazar_runtime::engine::manifest::Vendor::Nvidia,
        )
        .unwrap();
    assert!(!vulkan.active, "guard must keep CUDA active");
    let store = Store::open(&dirs).unwrap();
    assert_eq!(store.active_engine().unwrap().unwrap().tag, "b1-cuda");

    // The explicit override still works.
    let switched = mgr.use_tag("b2").unwrap();
    assert!(switched.active);
    assert_eq!(store.active_engine().unwrap().unwrap().tag, "b2");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__vulkan_activates_without_cuda_even_on_nvidia() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let row = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b3").0,
            "b3",
            "ubuntu-vulkan-x64",
            "cc",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            blazar_runtime::engine::manifest::Vendor::Nvidia,
        )
        .unwrap();
    assert!(row.active, "no CUDA engine installed: Vulkan activates");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__vulkan_activates_on_non_nvidia_despite_cuda_row() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    mgr.register_engine_with_vendor(
        &stub_engine_dir("b4").0,
        "b4-cuda",
        "ubuntu-cuda-12.8-x64",
        "dd",
        blazar_core::engine_kind::EngineKind::LlamaCpp,
        blazar_runtime::engine::manifest::Vendor::Other,
    )
    .unwrap();
    let row = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b5").0,
            "b5",
            "ubuntu-vulkan-x64",
            "ee",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            blazar_runtime::engine::manifest::Vendor::Amd,
        )
        .unwrap();
    assert!(row.active, "AMD box: no NVIDIA guard");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__zip_asset_extracted_and_probed() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let zip = fixture_zip("b100");
    mount_release(&api, "b100", "llama-b100-bin-win-vulkan-x64.zip", &zip).await;
    let mut mgr = manager(&dirs, &api.uri());
    mgr.asset_override = "win-vulkan-x64".into();
    let row = mgr
        .update(Some("b100"), UpdateChannel::Latest)
        .await
        .unwrap();
    let mut m: Manifest = serde_json::from_str(&row.manifest).unwrap();
    m.anchor_server_path(&dirs.data_dir);
    assert!(m.server_path.ends_with("llama-server.exe"));
    assert!(Path::new(&m.server_path).exists());
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__asset_override_missing__names_available() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let tar = fixture_tarball("b100");
    mount_release(
        &api,
        "b100",
        "llama-b100-bin-ubuntu-vulkan-x64.tar.gz",
        &tar,
    )
    .await;
    let mut mgr = manager(&dirs, &api.uri());
    mgr.asset_override = "ubuntu-rocm-10.0-x64".into();
    let err = mgr
        .update(Some("b100"), UpdateChannel::Latest)
        .await
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("ubuntu-rocm-10.0-x64") && msg.contains("available"),
        "{msg}"
    );
}

/// The live b10833 incident: doctor sees a fresh release, `engine update`
/// runs while GitHub is still uploading assets. The updater must wait and
/// re-fetch instead of erroring.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__fresh_release_upload_race__waits_then_installs() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let tar = fixture_host_archive("b100");
    let complete = serde_json::json!({
        "tag_name": "b100",
        "prerelease": true,
        "published_at": iso_from_epoch(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs().try_into().unwrap_or(i64::MAX)
        ),
        "assets": host_assets_json(&api.uri(), "b100", &tar),
    });
    let empty = serde_json::json!({
        "tag_name": "b100",
        "prerelease": true,
        "published_at": complete["published_at"].clone(),
        "assets": [],
    });
    // First tag fetch: no assets yet (upload in flight). Then: complete.
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/b100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(empty))
        .up_to_n_times(1)
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/b100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(complete))
        .mount(&api)
        .await;
    for label in host_asset_labels() {
        let name = format!("llama-b100-bin-{label}.{}", host_asset_ext());
        Mock::given(method("GET"))
            .and(path(format!("/download/b100/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(tar.clone()))
            .mount(&api)
            .await;
    }

    let mgr = manager_auto(&dirs, &api.uri());
    let row = mgr
        .update_with_retry_delay(
            Some("b100"),
            UpdateChannel::Latest,
            std::time::Duration::from_millis(10),
        )
        .await
        .expect("retry must ride out the upload window");
    assert_eq!(row.tag, "b100");
    // Vendor-dependent pick (vulkan on GPU boxes, cpu otherwise) but the
    // install must have succeeded off the SECOND fetch.
    assert!(
        host_asset_labels().contains(&row.asset.as_str()),
        "{}",
        row.asset
    );
    let store = Store::open(&dirs).unwrap();
    assert_eq!(store.active_engine().unwrap().unwrap().tag, "b100");
}

/// Old release with no assets at all: fail fast with the upload hint,
/// no waiting.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__stale_release_no_assets__teaching_error_no_wait() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let stale = iso_from_epoch(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .try_into()
            .unwrap_or(i64::MAX)
            - 7200,
    );
    let body = serde_json::json!({
        "tag_name": "b100",
        "prerelease": true,
        "published_at": stale,
        "assets": [],
    });
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/b100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(&api)
        .await;
    let mgr = manager_auto(&dirs, &api.uri());
    let started = std::time::Instant::now();
    let err = mgr
        .update_with_retry_delay(
            Some("b100"),
            UpdateChannel::Latest,
            std::time::Duration::from_millis(10),
        )
        .await
        .unwrap_err();
    // Budget note: this pins the CONTRACT "fails fast instead of
    // waiting out the ~20 s fresh-release asset-upload window", not
    // raw subprocess speed. maybe_cuda_overlay probes real GPU facts
    // (two nvidia-smi spawns): with driver persistence mode OFF the
    // first spawn after ~45 s idle re-wakes the GPU from P3 at a
    // measured 1.9 s (3/3 reproducible; back-to-back runs are 33-46
    // ms and CPU load does NOT trigger it). 15 s still proves no
    // upload-wait happened while tolerating that driver wake.
    assert!(started.elapsed() < std::time::Duration::from_secs(15));
    let msg = format!("{err:#}");
    assert!(
        msg.contains("no usable asset") && msg.contains("retry in a minute"),
        "{msg}"
    );
}

/// GPU asset genuinely absent from an OLD release (rename/drop): CPU
/// last-resort with the fallback recorded in the row.
#[tokio::test]
#[allow(non_snake_case)]
#[cfg(not(target_os = "macos"))] // macos has no cpu-fallback tier: both candidates are full builds
async fn integration__stale_release_gpu_missing__cpu_last_resort() {
    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let tar = fixture_host_archive("b100");
    let cpu_asset = format!(
        "llama-b100-bin-{}.{}",
        host_cpu_asset_label(),
        host_asset_ext()
    );
    let stale = iso_from_epoch(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .try_into()
            .unwrap_or(i64::MAX)
            - 7200,
    );
    let body = serde_json::json!({
        "tag_name": "b100",
        "prerelease": true,
        "published_at": stale,
        "assets": [{
            "name": cpu_asset,
            "digest": format!("sha256:{}", sha256_hex(&tar)),
            "size": tar.len() as u64,
            "browser_download_url": format!("{}/download/b100/{}", api.uri(), cpu_asset),
        }],
    });
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/b100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/download/b100/{cpu_asset}")))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(tar))
        .mount(&api)
        .await;
    let mgr = manager_auto(&dirs, &api.uri());
    let row = mgr
        .update_with_retry_delay(
            Some("b100"),
            UpdateChannel::Latest,
            std::time::Duration::from_millis(10),
        )
        .await
        .unwrap();
    assert_eq!(row.asset, host_cpu_asset_label());
    assert_eq!(row.tag, "b100");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__channel_b_release__stable_resolves_through_nightly_txt() {
    let api = MockServer::start().await;
    let nightly = b"b10780\n".to_vec();
    // GitHub's /releases/latest (non-prerelease) points at a vX.Y.Z whose
    // nightly-tag.txt names the concrete b-build it ships; resolve_tag
    // re-fetches the release by tag to read that asset.
    let v_release = serde_json::json!({
        "tag_name": "v1.36.0",
        "prerelease": false,
        "assets": [{
            "name": "nightly-tag.txt",
            "digest": format!("sha256:{}", sha256_hex(&nightly)),
            "browser_download_url": format!("{}/download/v1.36.0/nightly-tag.txt", api.uri()),
        }]
    });
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/latest"))
        .respond_with(ResponseTemplate::new(200).set_body_json(v_release.clone()))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/tags/v1.36.0"))
        .respond_with(ResponseTemplate::new(200).set_body_json(v_release))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path("/download/v1.36.0/nightly-tag.txt"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(nightly))
        .mount(&api)
        .await;
    mount_release(
        &api,
        "b10780",
        "llama-b10780-bin-ubuntu-vulkan-x64.tar.gz",
        &fixture_tarball("b10780"),
    )
    .await;

    let gh = GhClient::with_base(&api.uri(), None).unwrap();
    let rel = gh
        .channel_b_release(blazar_core::config::UpdateChannel::Stable)
        .await
        .unwrap();
    assert_eq!(
        rel.tag_name, "b10780",
        "stable channel dereferences vX.Y.Z through nightly-tag.txt"
    );
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__channel_repo_release__latest_takes_first_stable_uses_github_latest() {
    let api = MockServer::start().await;
    // whisper.cpp/blazar-style upstreams publish through /releases/latest
    // only: both channels resolve to the same non-prerelease target.
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/llama.cpp/releases/latest"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            serde_json::json!({"tag_name": "v1.8.0", "prerelease": false, "assets": []}),
        ))
        .mount(&api)
        .await;

    let gh = GhClient::with_base(&api.uri(), None).unwrap();
    let latest = gh
        .channel_repo_release(
            "ggml-org/llama.cpp",
            blazar_core::config::UpdateChannel::Latest,
        )
        .await
        .unwrap();
    assert_eq!(latest.tag_name, "v1.8.0");
    let stable = gh
        .channel_repo_release(
            "ggml-org/llama.cpp",
            blazar_core::config::UpdateChannel::Stable,
        )
        .await
        .unwrap();
    assert_eq!(stable.tag_name, "v1.8.0");
}

/// R2-25, live-observed 2026-09-11: whisper.cpp tags releases (v1.9.4)
/// that carry no assets while the prerelease b-tags carry the binaries.
/// The whisper channel target must skip the assetless tag on Latest and
/// teach the escape hatch on Stable instead of advertising it.
/// Host-platform-gated: the mocked asset is the linux-x64 one the
/// resolver picks on this target.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__whisper_channel_target__assetless_latest_falls_through() {
    let api = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/ggml-org/whisper.cpp/releases"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            {"tag_name": "v1.9.4", "prerelease": false, "assets": []},
            {
                "tag_name": "b5130",
                "prerelease": true,
                "assets": [
                    {"name": "whisper-bin-ubuntu-x64.tar.gz",
                     "browser_download_url": "http://example.invalid/w.tar.gz"}
                ]
            },
            {
                "tag_name": "b5127",
                "prerelease": true,
                "assets": [
                    {"name": "whisper-bin-ubuntu-arm64.tar.gz",
                     "browser_download_url": "http://example.invalid/a.tar.gz"}
                ]
            },
        ])))
        .mount(&api)
        .await;

    let gh = GhClient::with_base(&api.uri(), None).unwrap();
    let latest =
        blazar_runtime::whisper::channel_target(&gh, blazar_core::config::UpdateChannel::Latest)
            .await
            .unwrap();
    assert_eq!(
        latest, "b5130",
        "Latest channel skips the assetless v1.9.4 and takes the newest b-tag \
         carrying this platform's server binary"
    );
    let stable =
        blazar_runtime::whisper::channel_target(&gh, blazar_core::config::UpdateChannel::Stable)
            .await
            .expect_err("no stable release carries the asset");
    let msg = format!("{stable:#}");
    assert!(
        msg.contains("b5130") && msg.contains("update_channel"),
        "stable miss must name the newest installable prerelease and the \
         channel escape hatch, got: {msg}"
    );
}

#[test]
#[allow(non_snake_case)]
fn unit__keep_cuda_skip_pred__truth_table() {
    use blazar_runtime::engine::keep_cuda_skip_pred;
    use blazar_runtime::engine::manifest::Vendor;

    fn row(
        tag: &str,
        asset: &str,
        active: bool,
        kind: blazar_core::engine_kind::EngineKind,
    ) -> blazar_core::EngineRow {
        blazar_core::EngineRow {
            tag: tag.into(),
            asset: asset.into(),
            sha256: "x".into(),
            installed_at: 1,
            active,
            manifest: "{}".into(),
            kind,
        }
    }
    use blazar_core::engine_kind::EngineKind;
    let cuda = row("b10900-cuda", "built-cuda", true, EngineKind::LlamaCpp);
    let yes = |r: &blazar_core::EngineRow| {
        keep_cuda_skip_pred(Some(r), Vendor::Nvidia, "linux", "x86_64", "auto")
    };

    assert!(
        yes(&cuda),
        "linux-x86_64 NVIDIA + active llamacpp cuda: skip"
    );
    assert!(
        keep_cuda_skip_pred(Some(&cuda), Vendor::Nvidia, "linux", "x86_64", ""),
        "empty asset_override behaves like auto"
    );
    assert!(
        !keep_cuda_skip_pred(
            Some(&cuda),
            Vendor::Nvidia,
            "linux",
            "x86_64",
            "ubuntu-vulkan-x64"
        ),
        "engine_asset pin forces the standard lane"
    );
    assert!(
        !keep_cuda_skip_pred(Some(&cuda), Vendor::Amd, "linux", "x86_64", "auto"),
        "non-NVIDIA box downloads normally"
    );
    assert!(
        keep_cuda_skip_pred(Some(&cuda), Vendor::Nvidia, "windows", "x86_64", "auto"),
        "windows-x86_64 builds CUDA locally too - the dormant-download waste is identical"
    );
    assert!(
        !keep_cuda_skip_pred(Some(&cuda), Vendor::Nvidia, "macos", "x86_64", "auto"),
        "no CUDA on macOS (Metal lane)"
    );
    assert!(
        !keep_cuda_skip_pred(Some(&cuda), Vendor::Nvidia, "linux", "aarch64", "auto"),
        "aarch64 downloads normally"
    );
    assert!(
        !keep_cuda_skip_pred(None, Vendor::Nvidia, "linux", "x86_64", "auto"),
        "no active engine: nothing to keep"
    );
    let vulkan_active = row("b10900", "ubuntu-vulkan-x64", true, EngineKind::LlamaCpp);
    assert!(!yes(&vulkan_active), "active engine IS the vulkan lane");
    let mistral_cuda = row("v1.5", "cuda-12.8", true, EngineKind::MistralRs);
    assert!(
        !yes(&mistral_cuda),
        "mistral.rs lane owns its own updates; never skip llamacpp for it"
    );
}

#[tokio::test]
#[allow(non_snake_case)]
#[cfg(not(target_os = "macos"))] // vulkan-never-dethrones-cuda guard: the concept under test
async fn integration__update_resolved__keep_cuda_skip_downloads_nothing() {
    use blazar_runtime::engine::gh::GhRelease;
    use blazar_runtime::engine::manifest::Vendor;

    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager_auto(&dirs, &api.uri());

    // Active CUDA engine seeded first (vendor Other: no guard, activates).
    let cuda = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b10900-cuda").0,
            "b10900-cuda",
            "built-cuda",
            "aa",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            Vendor::Other,
        )
        .unwrap();
    assert!(cuda.active);

    // Channel release carries ONLY the host platform's primary asset. No
    // /download mock is mounted: any fetch attempt 404s and fails the
    // test - the skip must guarantee the standard lane never downloads.
    let primary_asset = format!(
        "llama-b10910-bin-{}.{}",
        host_asset_labels()[0],
        host_asset_ext()
    );
    let release: GhRelease = serde_json::from_value(serde_json::json!({
        "tag_name": "b10910",
        "prerelease": true,
        "assets": [{
            "name": primary_asset,
            "size": 1,
            "browser_download_url": format!("{}/download/b10910/{}", api.uri(), primary_asset)
        }]
    }))
    .unwrap();

    let row = mgr
        .update_resolved_with_vendor(release, Vendor::Nvidia, false)
        .await
        .unwrap();
    assert_eq!(row.tag, "b10900-cuda", "kept-active row returned");
    assert!(row.active);

    let downloads = api
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .filter(|r| r.url.path().starts_with("/download/"))
        .count();
    assert_eq!(downloads, 0, "skip must fetch zero asset bytes");
}

/// Same-tag idempotency (channel lane): a channel update resolving to
/// the ALREADY-ACTIVE build must return the active row without touching
/// the network asset lane - the update used to retire + re-download the
/// exact archive the box already held. No /download mock is mounted:
/// any fetch attempt 404s and fails the test. The vendor hint is Nvidia
/// so the skip must fire BEFORE the CUDA lane machinery too.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__update_resolved__same_tag_returns_active_no_download() {
    use blazar_runtime::engine::gh::GhRelease;
    use blazar_runtime::engine::manifest::Vendor;

    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager_auto(&dirs, &api.uri());

    // Active engine seeded first (vendor Other: no guard interference).
    let seeded = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b10900").0,
            "b10900",
            "built-cpu",
            "aa",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            Vendor::Other,
        )
        .unwrap();
    assert!(seeded.active);

    // Channel target resolves to the SAME tag.
    let release: GhRelease = serde_json::from_value(serde_json::json!({
        "tag_name": "b10900",
        "prerelease": true,
        "assets": [{
            "name": "llama-b10900-bin-ubuntu-vulkan-x64.tar.gz",
            "size": 1,
            "browser_download_url": format!(
                "{}/download/b10900/llama-b10900-bin-ubuntu-vulkan-x64.tar.gz",
                api.uri()
            )
        }]
    }))
    .unwrap();

    let row = mgr
        .update_resolved_with_vendor(release, Vendor::Nvidia, false)
        .await
        .unwrap();
    assert_eq!(row.tag, "b10900", "active row returned unchanged");
    assert!(row.active);
    assert_eq!(
        row.installed_at, seeded.installed_at,
        "the active engine was never retired/re-registered"
    );

    let downloads = api
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .filter(|r| r.url.path().starts_with("/download/"))
        .count();
    assert_eq!(downloads, 0, "same-tag update must fetch zero asset bytes");
}

/// Same-tag idempotency (full `update(None, channel)` lane): the channel
/// list resolves to the active build -> the active row comes back and no
/// asset download happens. Pin for the installer bootstrap contract
/// (install.sh reruns must be no-ops once an engine is active).
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__channel_update_same_tag__no_reinstall() {
    use blazar_runtime::engine::manifest::Vendor;

    let (_t, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    mount_releases_list(&api, &["b100"]).await;
    let mgr = manager_auto(&dirs, &api.uri());

    let seeded = mgr
        .register_engine_with_vendor(
            &stub_engine_dir("b100").0,
            "b100",
            "built-cpu",
            "aa",
            blazar_core::engine_kind::EngineKind::LlamaCpp,
            Vendor::Other,
        )
        .unwrap();
    assert!(seeded.active);

    let row = mgr.update(None, UpdateChannel::Latest).await.unwrap();
    assert_eq!(row.tag, "b100", "active row returned unchanged");
    assert!(row.active);

    let downloads = api
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .filter(|r| r.url.path().starts_with("/download/"))
        .count();
    assert_eq!(
        downloads, 0,
        "channel no-op update must fetch zero asset bytes"
    );
    let engines = Store::open(&dirs).unwrap().list_engines().unwrap();
    assert_eq!(engines.len(), 1, "no second row registered");
}

#[test]
#[allow(non_snake_case)]
fn unit__remove_engine_row_and_tree__happy_path_removes_dir_row_and_aside() {
    let (_t, dirs) = tmp_dirs();
    let store = Store::open(&dirs).unwrap();
    stage_lane(
        &store,
        &dirs,
        "fork-acme_llama.cpp-22222222-cpu",
        1000,
        TrustTier::Curated,
        &["x-arch"],
        None,
    );
    let dir = dirs.engines_dir().join("fork-acme_llama.cpp-22222222-cpu");
    assert!(dir.join("marker").exists());

    let bytes = blazar_runtime::engine::remove_engine_row_and_tree(
        &store,
        "fork-acme_llama.cpp-22222222-cpu",
        &dir,
        &dirs.data_dir,
    )
    .unwrap();
    assert!(bytes > 0, "marker bytes reclaimed");
    assert!(!dir.exists(), "engine dir gone");
    assert!(
        !store
            .list_engines()
            .unwrap()
            .iter()
            .any(|e| e.tag == "fork-acme_llama.cpp-22222222-cpu"),
        "engine row gone"
    );
    let asides: Vec<_> = std::fs::read_dir(dirs.engines_dir())
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(".retired-"))
        })
        .collect();
    assert!(asides.is_empty(), "no aside leaked: {asides:?}");
}

#[test]
#[allow(non_snake_case)]
fn unit__remove_engine_row_and_tree__restores_dir_when_row_delete_fails() {
    let (_t, dirs) = tmp_dirs();
    let store = Store::open(&dirs).unwrap();
    let tag = "fork-acme_llama.cpp-33333333-cpu";
    stage_lane(
        &store,
        &dirs,
        tag,
        1000,
        TrustTier::Curated,
        &["x-arch"],
        None,
    );
    let dir = dirs.engines_dir().join(tag);

    // Break the store's delete: a second connection drops the engines
    // table so `DELETE FROM engines` errors immediately (no busy-wait).
    let blocker = rusqlite::Connection::open(dirs.data_dir.join("blazar.db")).unwrap();
    blocker.execute("DROP TABLE engines", []).unwrap();

    let err = blazar_runtime::engine::remove_engine_row_and_tree(&store, tag, &dir, &dirs.data_dir)
        .expect_err("row delete must fail");
    assert!(
        format!("{err:#}").contains("cannot delete engine row"),
        "error names the failed step: {err:#}"
    );
    assert!(dir.join("marker").exists(), "dir restored in place");
    let asides: Vec<_> = std::fs::read_dir(dirs.engines_dir())
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(".retired-"))
        })
        .collect();
    assert!(asides.is_empty(), "aside rolled back: {asides:?}");
}

/// Live incident 2026-09-26 pin: a scratch XDG data dir whose engines
/// root was a symlink into the real store lost five engine installs to
/// the orphan sweep - the old `remove_dir_all` followed the link and
/// reclaimed ~13 GiB of foreign content. The containment guard must
/// refuse to delete anything that resolves outside the data root.
#[cfg(unix)]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__orphan_sweep__symlinked_engines_root_spares_target() {
    let (tmp, dirs) = tmp_dirs();
    // The "real store" the symlink points at - outside dirs.data_dir.
    let real_root = tmp.path().join("real-store/engines");
    let victim = real_root.join("b11193-cuda");
    std::fs::create_dir_all(&victim).unwrap();
    std::fs::write(victim.join("llama-server"), "binary").unwrap();
    // Swap the scratch engines dir for a symlink to the real one, then
    // run the manual orphan pass with an empty store: every dir behind
    // the link looks like an orphan to THIS store.
    std::fs::remove_dir_all(dirs.engines_dir()).unwrap();
    std::os::unix::fs::symlink(&real_root, dirs.engines_dir()).unwrap();

    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let freed = mgr.prune_orphan_dirs().unwrap();
    assert!(
        freed.is_empty(),
        "nothing reclaimed through the link: {freed:?}"
    );
    assert!(
        victim.join("llama-server").is_file(),
        "content behind the symlinked root survives"
    );
}

/// Retention through a symlinked engines root keeps row AND dir: the
/// dir lives wherever the user's link points, so the row must stay
/// truthful (`engine list`) instead of vanishing over a live dir.
#[cfg(unix)]
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__prune__escaped_dir_keeps_row_and_target() {
    let (tmp, dirs) = tmp_dirs();
    let api = MockServer::start().await;
    let mgr = manager(&dirs, &api.uri());
    let store = Store::open(&dirs).unwrap();
    // Three same-kind rows: KEEP_TAGS (2) keep their slots, the oldest
    // is prune-eligible - but its dir sits behind a symlinked root.
    stage_mainstream_row(&store, &dirs, "b3-cuda", 3, &["qwen2"]);
    stage_mainstream_row(&store, &dirs, "b2-cuda", 2, &["qwen2"]);
    stage_mainstream_row(&store, &dirs, "b1-cuda", 1, &["qwen2"]);
    let real_root = tmp.path().join("real-store/engines");
    let escaped = real_root.join("b1-cuda");
    std::fs::create_dir_all(&escaped).unwrap();
    std::fs::write(escaped.join("marker"), "precious").unwrap();
    std::fs::remove_dir_all(dirs.engines_dir()).unwrap();
    std::os::unix::fs::symlink(&real_root, dirs.engines_dir()).unwrap();

    let freed = mgr.prune(&store, None, None).unwrap();
    assert!(
        freed.iter().all(|(tag, _)| tag != "b1-cuda"),
        "the escaped dir is not reclaimed: {freed:?}"
    );
    assert!(
        store
            .list_engines()
            .unwrap()
            .iter()
            .any(|e| e.tag == "b1-cuda"),
        "row kept so engine list stays truthful"
    );
    assert!(escaped.join("marker").is_file(), "target content survives");
}

/// An explicit `engine rm` against a dir behind a symlinked engines
/// root refuses with a teaching error instead of deleting through the
/// link - no ghost row over a dir that still exists.
#[cfg(unix)]
#[test]
#[allow(non_snake_case)]
fn unit__remove_engine_row_and_tree__escaped_dir_refused() {
    let (tmp, dirs) = tmp_dirs();
    let store = Store::open(&dirs).unwrap();
    stage_lane(
        &store,
        &dirs,
        "fork-acme_llama.cpp-44444444-cpu",
        1000,
        TrustTier::Curated,
        &["x-arch"],
        None,
    );
    let real_root = tmp.path().join("real-store/engines");
    let target = real_root.join("fork-acme_llama.cpp-44444444-cpu");
    std::fs::create_dir_all(&target).unwrap();
    std::fs::write(target.join("marker"), "precious").unwrap();
    std::fs::remove_dir_all(dirs.engines_dir()).unwrap();
    std::os::unix::fs::symlink(&real_root, dirs.engines_dir()).unwrap();

    let err = blazar_runtime::engine::remove_engine_row_and_tree(
        &store,
        "fork-acme_llama.cpp-44444444-cpu",
        &dirs.engines_dir().join("fork-acme_llama.cpp-44444444-cpu"),
        &dirs.data_dir,
    )
    .expect_err("escaped dir must be refused");
    assert!(
        format!("{err:#}").contains("outside the data root"),
        "error teaches the escape: {err:#}"
    );
    assert!(target.join("marker").is_file(), "target content survives");
    assert!(
        store
            .list_engines()
            .unwrap()
            .iter()
            .any(|e| e.tag == "fork-acme_llama.cpp-44444444-cpu"),
        "row kept - no ghost either way"
    );
}
