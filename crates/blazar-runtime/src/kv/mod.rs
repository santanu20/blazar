//! Engine-neutral KV cache connector layer.
//!
//! The enum (not `dyn`) is the dispatch: one real connector today
//! (llama.cpp slot banks, the protocol `bank_save`/`bank_restore_sync`
//! have always spoken) and an explicit `Unsupported` arm for every
//! other engine kind. Unsupported is a *capability statement*: callers
//! fall back to cold prefill, never to a simulated transfer.

pub mod certification;
pub mod compatibility;
pub mod interchange;
pub mod inventory;
pub mod mlx_preload;
pub mod registry;
pub mod repack;
pub mod translation;

use blazar_core::kv::{KvCapabilities, KvError};

/// Request/response shapes for prefix export/import. v1 carries the
/// slot-bank semantics (engine-local file, slot id); richer artifact
/// flows (cross-process transfer) extend this in later waves without
/// changing the connector surface.
#[derive(Debug, Clone)]
pub struct KvExportRequest<'a> {
    pub slot: u32,
    pub filename: &'a str,
    pub client: &'a reqwest::Client,
    pub base: &'a str,
}

#[derive(Debug, Clone)]
pub struct KvImportRequest<'a> {
    pub slot: u32,
    pub filename: &'a str,
    pub client: &'a reqwest::Client,
    pub base: &'a str,
}

/// Token count llama-server reports in slot save/restore responses
/// (`n_saved` / `n_restored`). `Some(0)` is a real answer - HTTP 200
/// with zero tokens is the silent re-prefill bug class, not a warm
/// start. Missing or non-numeric fields are `None`: unverifiable.
pub(crate) fn slot_reported_tokens(body: &serde_json::Value, field: &str) -> Option<u64> {
    body.get(field).and_then(serde_json::Value::as_u64)
}

/// Receipt for one completed slot operation: how many tokens the
/// engine actually saved/restored, as reported by the engine itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSlotReceipt {
    pub tokens: Option<u64>,
}

/// How long a child-state request may take before the child counts as
/// unable to say (`GET /props`) or the touch as failed
/// (`GET /lora-adapters`): both answer in milliseconds when healthy.
const STATE_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1000);

/// The llama.cpp slot-bank protocol: `POST /slots/{id}?action=save|restore`.
///
/// Holds per-instance request context; the HTTP client and base URL
/// are loaned per call so the supervisor can dial once and reuse the
/// connection across slots exactly as before.
pub struct LlamaCppSlotIo {
    auth: Option<String>,
    router_model: Option<String>,
}

impl LlamaCppSlotIo {
    #[must_use]
    pub fn new(auth: Option<String>, router_model: Option<String>) -> Self {
        Self { auth, router_model }
    }

    /// Ask the engine to persist one slot's KV state. `None` tokens =
    /// engine reported nothing saved (empty slot); errors are failures.
    pub async fn export_prefix(&self, req: KvExportRequest<'_>) -> Result<KvSlotReceipt, KvError> {
        let url = format!(
            "{}/slots/{}?action=save&filename={}",
            req.base, req.slot, req.filename
        );
        let mut body = serde_json::json!({ "filename": req.filename });
        if let Some(model) = &self.router_model {
            // Router mode: the child serves many models and needs the
            // bank tagged with which one produced it.
            body["model"] = serde_json::Value::String(model.clone());
        }
        let mut http = req
            .client
            .post(&url)
            .json(&body)
            .timeout(std::time::Duration::from_secs(2));
        if let Some(secret) = &self.auth {
            http = http.bearer_auth(secret);
        }
        let resp = http
            .send()
            .await
            .map_err(|e| KvError::Transport(e.to_string()))?;
        let ok = resp.status().is_success();
        let v: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KvError::Transport(e.to_string()))?;
        if !ok {
            return Err(KvError::Engine(format!(
                "slot save rejected: {}",
                v["error"]["message"].as_str().unwrap_or("unknown")
            )));
        }
        Ok(KvSlotReceipt {
            tokens: slot_reported_tokens(&v, "n_saved"),
        })
    }

    /// Ask the engine to reload one slot's KV state. The response's
    /// `n_restored` is the truth: HTTP 200 alone can hide a re-prefill
    /// (the original bug class this protocol wraps).
    pub async fn import_prefix(&self, req: KvImportRequest<'_>) -> Result<KvSlotReceipt, KvError> {
        let url = format!(
            "{}/slots/{}?action=restore&filename={}",
            req.base, req.slot, req.filename
        );
        let mut body = serde_json::json!({ "filename": req.filename });
        if let Some(model) = &self.router_model {
            body["model"] = serde_json::Value::String(model.clone());
        }
        let mut http = req
            .client
            .post(&url)
            .json(&body)
            .timeout(std::time::Duration::from_secs(5));
        if let Some(secret) = &self.auth {
            http = http.bearer_auth(secret);
        }
        let resp = http
            .send()
            .await
            .map_err(|e| KvError::Transport(e.to_string()))?;
        let ok = resp.status().is_success();
        let v: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KvError::Transport(e.to_string()))?;
        if !ok {
            return Err(KvError::Engine(format!(
                "slot restore rejected: {}",
                v["error"]["message"].as_str().unwrap_or("unknown")
            )));
        }
        Ok(KvSlotReceipt {
            tokens: slot_reported_tokens(&v, "n_restored"),
        })
    }

    /// Whether the engine reports itself asleep. llama-server drops its
    /// slot KV when it goes to sleep on its own clock
    /// (`--sleep-idle-seconds`), so a save would first wake it into a
    /// model reload. `None` when the engine cannot say: a build without
    /// the field, an error, no answer in time. Asking does not wake a
    /// sleeping child (probed live 2026-12-27: 2-16 ms, VRAM unchanged).
    pub async fn is_asleep(&self, client: &reqwest::Client, base: &str) -> Option<bool> {
        let mut http = client
            .get(format!("{base}/props"))
            .timeout(STATE_PROBE_TIMEOUT);
        if let Some(secret) = &self.auth {
            http = http.bearer_auth(secret);
        }
        let resp = http.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: serde_json::Value = resp.json().await.ok()?;
        body.get("is_sleeping").and_then(serde_json::Value::as_bool)
    }

    /// Restart the child's own idle-sleep clock without running a request.
    ///
    /// llama-server resets that clock only when a task is queued
    /// (`tools/server/server-queue.cpp`, tag b13721, source read
    /// 2026-12-27). `GET /health`, `/props`, `/models` and
    /// `POST /tokenize` queue nothing, so they never delay a sleep.
    /// `GET /lora-adapters` queues a `GET_LORA` task that only reads the
    /// adapter list - no inference and no feature flag - which makes it
    /// the cheapest request that restarts the clock. The 2xx is sent
    /// once that task has run.
    ///
    /// The same handler first wakes a sleeping child, and a wake is a
    /// model reload: ask [`Self::is_asleep`] before sending this.
    pub async fn stay_awake(&self, client: &reqwest::Client, base: &str) -> Result<(), String> {
        const PATH: &str = "/lora-adapters";
        let mut http = client
            .get(format!("{base}{PATH}"))
            .timeout(STATE_PROBE_TIMEOUT);
        if let Some(secret) = &self.auth {
            http = http.bearer_auth(secret);
        }
        let resp = http
            .send()
            .await
            .map_err(|e| format!("GET {PATH} did not answer: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("GET {PATH} answered {status}"));
        }
        // Drain the body so the pooled loopback connection stays reusable.
        resp.bytes()
            .await
            .map_err(|e| format!("GET {PATH} body failed: {e}"))?;
        Ok(())
    }
}

/// The vllm offload store: a filesystem tier the ENGINE manages for
/// itself (`[vllm.kv_offload]` spawns the child with the built-in
/// `OffloadingConnector`). There is no gateway-commanded transfer
/// protocol - the connector exists so capability inquiries (doctor,
/// route scoring) report the persistent prefix store honestly instead
/// of "unsupported protocol", and transfer attempts fail with
/// teaching rather than simulation.
pub struct VllmOffloadIo;

impl VllmOffloadIo {
    const TRANSFER_TEACHING: &str = concat!(
        "the vllm offload store is engine-managed ([vllm.kv_offload]): ",
        "the child tiers and reloads blocks itself; the gateway observes ",
        "reuse via cached_tokens, it does not command individual transfers"
    );
}

/// Engine-dispatched connector. Construct through
/// [`registry::connector_for`]; never matched by callers.
pub enum KvConnector {
    LlamaCpp(LlamaCppSlotIo),
    Vllm(VllmOffloadIo),
    /// sglang lane opted into the shared `[kv.lmcache]` daemon: the
    /// store is real (prefixes restore across engine instances of the
    /// same lane - verified by `cached_tokens` on a fresh child) but
    /// daemon-mediated - no gateway-commanded transfer exists.
    SglangLmcache(SglangLmcacheIo),
    Unsupported(&'static str),
}

/// Marker IO for the sglang `LMCache` lane: every method teaches - the
/// daemon owns the protocol, the gateway only owns its lifecycle.
pub struct SglangLmcacheIo;

impl SglangLmcacheIo {
    pub const TRANSFER_TEACHING: &'static str = "sglang LMCache transfers are daemon-mediated ([kv.lmcache]) - the \
         gateway commands none; prefix reuse happens across instances of the \
         same engine lane through the shared daemon";
}

impl KvConnector {
    #[must_use]
    pub fn capabilities(&self) -> KvCapabilities {
        match self {
            Self::LlamaCpp(_) => KvCapabilities {
                export: true,
                import: true,
                persistent: true,
                prefix_blocks: false,
                cross_process: false,
                supported_formats: vec!["llama-slot-bank".into()],
            },
            Self::Vllm(_) => KvCapabilities {
                // Gateway-commanded transfers do not exist for this
                // store - but the engine-side persistence it provides
                // (prefix reuse across restarts, content-addressed by
                // run-config digest) is exactly what the persistent /
                // prefix_blocks / cross_process flags describe.
                export: false,
                import: false,
                persistent: true,
                prefix_blocks: true,
                cross_process: true,
                supported_formats: vec!["vllm-offload-fs ([vllm.kv_offload])".into()],
            },
            Self::SglangLmcache(_) => KvCapabilities {
                // The shared daemon store: prefixes persist and cross
                // engine instances of the lane (the entire point of
                // the lane, verified via cached_tokens on a fresh
                // child) - but the gateway cannot command individual
                // transfers, only the daemon lifecycle.
                export: false,
                import: false,
                persistent: true,
                prefix_blocks: true,
                cross_process: true,
                supported_formats: vec!["lmcache-mp ([kv.lmcache] + sglang.lmcache)".into()],
            },
            Self::Unsupported(_) => KvCapabilities {
                export: false,
                import: false,
                persistent: false,
                prefix_blocks: false,
                cross_process: false,
                supported_formats: Vec::new(),
            },
        }
    }

    pub async fn export_prefix(&self, req: KvExportRequest<'_>) -> Result<KvSlotReceipt, KvError> {
        match self {
            Self::LlamaCpp(io) => io.export_prefix(req).await,
            Self::Vllm(_) => Err(KvError::Unsupported(
                VllmOffloadIo::TRANSFER_TEACHING.into(),
            )),
            Self::SglangLmcache(_) => Err(KvError::Unsupported(
                SglangLmcacheIo::TRANSFER_TEACHING.into(),
            )),
            Self::Unsupported(why) => Err(KvError::Unsupported((*why).to_string())),
        }
    }

    pub async fn import_prefix(&self, req: KvImportRequest<'_>) -> Result<KvSlotReceipt, KvError> {
        match self {
            Self::LlamaCpp(io) => io.import_prefix(req).await,
            Self::Vllm(_) => Err(KvError::Unsupported(
                VllmOffloadIo::TRANSFER_TEACHING.into(),
            )),
            Self::SglangLmcache(_) => Err(KvError::Unsupported(
                SglangLmcacheIo::TRANSFER_TEACHING.into(),
            )),
            Self::Unsupported(why) => Err(KvError::Unsupported((*why).to_string())),
        }
    }

    /// The engine's own report of whether it is asleep; `None` for every
    /// store that cannot say, so callers proceed exactly as before.
    pub async fn is_asleep(&self, client: &reqwest::Client, base: &str) -> Option<bool> {
        match self {
            Self::LlamaCpp(io) => io.is_asleep(client, base).await,
            Self::Vllm(_) | Self::SglangLmcache(_) | Self::Unsupported(_) => None,
        }
    }

    /// Restart the engine's own idle-sleep clock; see
    /// [`LlamaCppSlotIo::stay_awake`]. Every store without that request
    /// answers `Err`, so no caller mistakes silence for a touch.
    pub async fn stay_awake(&self, client: &reqwest::Client, base: &str) -> Result<(), String> {
        match self {
            Self::LlamaCpp(io) => io.stay_awake(client, base).await,
            Self::Vllm(_) | Self::SglangLmcache(_) | Self::Unsupported(_) => {
                Err("this engine has no keep-awake request".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected
    use super::*;

    /// The state probe reads what the engine says about itself and
    /// nothing else. A child that cannot say (a build without the field,
    /// an error, a closed port) is `None` = unknown, and callers then
    /// save exactly as before. The probe carries the child's own auth.
    #[tokio::test]
    async fn unit__llama_slot_io__is_asleep__reads_the_flag_and_answers_unknown_when_the_engine_cannot_say()
     {
        // The dial helper's provider-configured client (a bare
        // `reqwest::Client::new()` panics under rustls-no-provider).
        let client = crate::supervisor::test_local_http();
        let io = LlamaCppSlotIo::new(Some("child-secret".into()), None);

        let asleep = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/props"))
            .and(wiremock::matchers::header(
                "Authorization",
                "Bearer child-secret",
            ))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "is_sleeping": true })),
            )
            .expect(1)
            .mount(&asleep)
            .await;
        assert_eq!(io.is_asleep(client, &asleep.uri()).await, Some(true));

        let awake = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/props"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "is_sleeping": false,
                    "default_generation_settings": {}
                })),
            )
            .mount(&awake)
            .await;
        assert_eq!(io.is_asleep(client, &awake.uri()).await, Some(false));

        // A build without the field.
        let silent = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/props"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .mount(&silent)
            .await;
        assert_eq!(io.is_asleep(client, &silent.uri()).await, None);

        // No such route.
        let missing = wiremock::MockServer::start().await;
        assert_eq!(io.is_asleep(client, &missing.uri()).await, None);

        // Nothing listening.
        let binder = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = binder.local_addr().unwrap().port();
        drop(binder);
        assert_eq!(
            io.is_asleep(client, &format!("http://127.0.0.1:{port}"))
                .await,
            None
        );

        // Stores without the protocol never claim a state.
        assert_eq!(
            KvConnector::Unsupported("no slot protocol")
                .is_asleep(client, "http://127.0.0.1:1")
                .await,
            None
        );
    }

    /// The keep-awake touch is one `GET /lora-adapters` carrying the
    /// child's own key, and only a 2xx counts: a refused or unanswered
    /// touch must read as a failure, never as a touch.
    #[tokio::test]
    async fn unit__llama_slot_io__stay_awake__posts_the_adapter_list_request_with_the_child_key() {
        let client = crate::supervisor::test_local_http();
        let io = LlamaCppSlotIo::new(Some("child-secret".into()), None);

        let ok = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/lora-adapters"))
            .and(wiremock::matchers::header(
                "Authorization",
                "Bearer child-secret",
            ))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .expect(1)
            .mount(&ok)
            .await;
        assert_eq!(io.stay_awake(client, &ok.uri()).await, Ok(()));

        // Refused.
        let broken = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/lora-adapters"))
            .respond_with(wiremock::ResponseTemplate::new(500))
            .expect(1)
            .mount(&broken)
            .await;
        let err = io
            .stay_awake(client, &broken.uri())
            .await
            .expect_err("a refused touch is not a touch");
        assert!(err.contains("500"), "{err}");

        // Nothing listening.
        let binder = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = binder.local_addr().unwrap().port();
        drop(binder);
        let err = io
            .stay_awake(client, &format!("http://127.0.0.1:{port}"))
            .await
            .expect_err("an unanswered touch is not a touch");
        assert!(err.contains("did not answer"), "{err}");

        // Stores without the request never claim a touch.
        assert_eq!(
            KvConnector::Unsupported("no slot protocol")
                .stay_awake(client, "http://127.0.0.1:1")
                .await,
            Err("this engine has no keep-awake request".to_string())
        );
    }
}
