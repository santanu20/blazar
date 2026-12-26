//! Pure ollama <-> `OpenAI` translation functions. No I/O - every function
//! is table-testable, including stream-chunk splitting across boundaries.

use serde_json::{Value, json};

/// llama-server's default sampler chain (verified live via /props on
/// b10896). Used when `adaptive_p` is enabled without an explicit
/// `samplers` list - the engine then appends the adaptive sampler itself.
const DEFAULT_SAMPLER_CHAIN: &[&str] = &[
    "penalties",
    "dry",
    "top_n_sigma",
    "top_k",
    "typ_p",
    "top_p",
    "min_p",
    "xtc",
    "temperature",
];

/// Ollama sampling options -> `OpenAI` request fields. Unknown option keys
/// are returned so the caller can 400 listing them (fail fast, complaint
/// #15's sibling: never silently drop what the user asked for).
pub fn apply_ollama_options(openai_req: &mut Value, options: &Value) -> Vec<String> {
    let mut unknown = Vec::new();
    // Recorded during the pass, applied after it: with serde_json's
    // alphabetical object order "adaptive_p" runs before "samplers", so
    // an explicit samplers list would clobber the merged chain.
    let mut adaptive_p = false;
    let Some(map) = options.as_object() else {
        return unknown;
    };
    for (k, v) in map {
        match k.as_str() {
            "temperature" => openai_req["temperature"] = v.clone(),
            "top_p" => openai_req["top_p"] = v.clone(),
            "top_k" => {
                // No direct OpenAI equiv; llama-server accepts top_k
                // natively, keep it as an extension field.
                openai_req["top_k"] = v.clone();
            }
            "min_p" => openai_req["min_p"] = v.clone(),
            "seed" => openai_req["seed"] = v.clone(),
            "num_predict" => openai_req["max_tokens"] = v.clone(),
            "stop" => openai_req["stop"] = v.clone(),
            "repeat_penalty" => openai_req["repeat_penalty"] = v.clone(),
            "repeat_last_n" => openai_req["repeat_last_n"] = v.clone(),
            "presence_penalty" => openai_req["presence_penalty"] = v.clone(),
            "frequency_penalty" => openai_req["frequency_penalty"] = v.clone(),
            // llama-server native sampler fields (verified against the
            // b10896 request schema): pass through 1:1 like top_k/min_p.
            "xtc_probability" => openai_req["xtc_probability"] = v.clone(),
            "xtc_threshold" => openai_req["xtc_threshold"] = v.clone(),
            "top_n_sigma" => openai_req["top_n_sigma"] = v.clone(),
            "logit_bias" => openai_req["logit_bias"] = v.clone(),
            "dry_multiplier" => openai_req["dry_multiplier"] = v.clone(),
            "dry_base" => openai_req["dry_base"] = v.clone(),
            "dry_allowed_length" => openai_req["dry_allowed_length"] = v.clone(),
            "dry_penalty_last_n" => openai_req["dry_penalty_last_n"] = v.clone(),
            "dry_sequence_breakers" => {
                // Upstream asserts a non-empty array of strings; a bad
                // shape must 400 here, not die in the child.
                let ok = v
                    .as_array()
                    .is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string));
                if ok {
                    openai_req["dry_sequence_breakers"] = v.clone();
                } else {
                    unknown.push(
                        "dry_sequence_breakers (must be a non-empty array of strings)".into(),
                    );
                }
            }
            "mirostat" => openai_req["mirostat"] = v.clone(),
            "mirostat_tau" => openai_req["mirostat_tau"] = v.clone(),
            "mirostat_eta" => openai_req["mirostat_eta"] = v.clone(),
            "dynatemp_range" => openai_req["dynatemp_range"] = v.clone(),
            "dynatemp_exponent" => openai_req["dynatemp_exponent"] = v.clone(),
            "adaptive_target" => openai_req["adaptive_target"] = v.clone(),
            "adaptive_decay" => openai_req["adaptive_decay"] = v.clone(),
            "samplers" => openai_req["samplers"] = v.clone(),
            "adaptive_p" => {
                // No bool field upstream: adaptive_p activates by joining
                // the samplers chain (engine appends it at chain end).
                // Applied post-loop - see the flag comment above.
                if v.as_bool() == Some(true) {
                    adaptive_p = true;
                }
            }
            "num_ctx" | "spec" | "num_batch" | "num_gpu" | "num_thread" | "num_keep" | "numa" => {
                // Runner options: num_ctx (instance restart) and spec
                // (spawn-shape override, the `--no-draft` rail) are
                // handled by the caller from the ORIGINAL request; the
                // rest are accepted-and-ignored only for num_ctx's
                // siblings - explicitly listed, not silently swallowed.
                if k != "num_ctx" && k != "spec" {
                    unknown.push(format!(
                        "{k} (not settable per-request in blazar; use config)"
                    ));
                }
            }
            _ => unknown.push(k.clone()),
        }
    }
    if adaptive_p {
        let mut chain = openai_req
            .get("samplers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_else(|| DEFAULT_SAMPLER_CHAIN.iter().map(|s| json!(s)).collect());
        if !chain.iter().any(|s| s == "adaptive_p") {
            chain.push(json!("adaptive_p"));
        }
        openai_req["samplers"] = Value::Array(chain);
    }
    unknown
}

/// ollama `format` -> `OpenAI` `response_format`.
#[must_use]
pub fn translate_format(format: &Value) -> Option<Value> {
    match format {
        Value::String(s) if s == "json" => Some(json!({"type": "json_object"})),
        // Structured schema: ollama accepts a raw JSON schema in format.
        // `name` is synthesized: the OpenAI shape requires it and
        // sglang's pydantic union hard-rejects its absence (6
        // validation errors, live-receipted) while llama.cpp ignores
        // it - one synthesized name keeps every child happy.
        Value::Object(_) => Some(json!({
            "type": "json_schema",
            "json_schema": {"name": "blazar_format", "schema": format}
        })),
        _ => None,
    }
}

/// Standard-alphabet base64 symbol -> 6-bit value.
fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decode the first `n` bytes of a standard-alphabet base64 string -
/// enough for magic-byte sniffing without a full decoder (or a new
/// dependency). Short/garbage input yields fewer bytes than asked.
fn b64_prefix_bytes(b64: &str, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let bytes = b64.as_bytes();
    for g in 0..bytes.len() / 4 {
        let Some(v) = b64_val(bytes[4 * g])
            .zip(b64_val(bytes[4 * g + 1]))
            .and_then(|(a, b)| {
                b64_val(bytes[4 * g + 2])
                    .zip(b64_val(bytes[4 * g + 3]))
                    .map(|(c, d)| (a, b, c, d))
            })
        else {
            break;
        };
        out.extend_from_slice(&[v.0 << 2 | v.1 >> 4, v.1 << 4 | v.2 >> 2, v.2 << 6 | v.3]);
        if out.len() >= n {
            break;
        }
    }
    out.truncate(n);
    out
}

/// Sniff the image MIME type from decoded magic bytes.
fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF8") {
        Some("image/gif")
    } else if bytes.starts_with(b"RIFF") && bytes.len() >= 12 && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// ollama base64 image -> `data:` URL for `OpenAI` `image_url` parts.
/// 12 decoded bytes cover every supported magic; an unrecognized (or
/// undecodable) prefix fails fast instead of guessing a MIME (H1).
///
/// MIME-tolerant input (RFC 2045): ollama clients - python's
/// `base64.encodebytes`, go's mime writers - may wrap payloads in
/// newlines every 76 chars. The engine's strict decoder rejects
/// whitespace inside data-URL base64 (live-caught on b10970: client
/// fixture images 400'd as "Failed to load image or audio file" while
/// ollama accepted the same payload). Strip it once here so both the
/// magic sniff and the forwarded URL see clean base64.
pub(crate) fn image_data_url(b64: &str) -> Result<String, String> {
    let clean: std::borrow::Cow<'_, str> = if b64.contains(char::is_whitespace) {
        std::borrow::Cow::Owned(b64.chars().filter(|c| !c.is_whitespace()).collect())
    } else {
        std::borrow::Cow::Borrowed(b64)
    };
    let head = b64_prefix_bytes(&clean, 12);
    let mime = sniff_image_mime(&head)
        .ok_or_else(|| "unsupported image format (supported: png, jpeg, gif, webp)".to_string())?;
    Ok(format!("data:{mime};base64,{clean}"))
}

/// ollama messages -> `OpenAI` messages: any message carrying ollama-style
/// `images: [<base64>]` becomes multimodal content parts with `image_url`
/// data-URLs; messages without images pass through verbatim.
fn translate_message_images(messages: &Value) -> Result<Value, String> {
    let Some(list) = messages.as_array() else {
        return Ok(messages.clone());
    };
    let mut out = Vec::with_capacity(list.len());
    for msg in list {
        let Some(images) = msg.get("images").filter(|i| i.is_array()) else {
            out.push(msg.clone());
            continue;
        };
        let mut parts = Vec::new();
        if let Some(text) = msg.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            parts.push(json!({"type": "text", "text": text}));
        }
        if let Some(arr) = images.as_array() {
            for img in arr {
                let b64 = img
                    .as_str()
                    .ok_or("message images must be base64 strings")?;
                parts
                    .push(json!({"type": "image_url", "image_url": {"url": image_data_url(b64)?}}));
            }
        }
        let mut m = msg.clone();
        if let Some(obj) = m.as_object_mut() {
            obj.remove("images");
        }
        m["content"] = Value::Array(parts);
        out.push(m);
    }
    Ok(Value::Array(out))
}

/// ollama's `tool_name` (api.md: "add the name of the tool that was
/// executed to inform the model of the result") rides tool-result
/// messages; the `OpenAI` dialect spells the same slot `name`. Map it on
/// the way in so templates that render the tool's name (llama-server
/// tool-call rendering) see it; children without `name` support ignore
/// the field. Everything else passes through untouched.
fn normalize_tool_result_names(messages: &Value) -> Value {
    let Some(list) = messages.as_array() else {
        return messages.clone();
    };
    let mut out = Vec::with_capacity(list.len());
    for msg in list {
        let is_tool = msg.get("role").and_then(Value::as_str) == Some("tool");
        let tool_name = msg
            .get("tool_name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty());
        if is_tool && let Some(name) = tool_name {
            let mut m = msg.clone();
            if let Some(obj) = m.as_object_mut() {
                obj.remove("tool_name");
                obj.entry("name".to_string())
                    .or_insert_with(|| Value::String(name.to_string()));
            }
            out.push(m);
        } else {
            out.push(msg.clone());
        }
    }
    Value::Array(out)
}

/// ollama assistant `tool_calls` entries may omit the `type` field
/// (ollama's own wire shape); llama-server rejects them with
/// "Missing tool call type". Fill `type: "function"` where absent so
/// multi-turn tool transcripts replay 1:1. Non-array messages and
/// entries that already carry a string `type` pass through verbatim.
fn normalize_tool_call_types(messages: &Value) -> Value {
    let Some(list) = messages.as_array() else {
        return messages.clone();
    };
    let mut out = Vec::with_capacity(list.len());
    for msg in list {
        let Some(calls) = msg.get("tool_calls").filter(|c| c.is_array()) else {
            out.push(msg.clone());
            continue;
        };
        let mut m = msg.clone();
        let mut fixed = Vec::with_capacity(calls.as_array().unwrap().len());
        for call in calls.as_array().unwrap() {
            let has_type = call
                .get("type")
                .is_some_and(|t| t.as_str().is_some_and(|s| !s.is_empty()));
            if has_type {
                fixed.push(call.clone());
            } else {
                let mut c = call.clone();
                if let Some(obj) = c.as_object_mut() {
                    // Insertion order: type first, then the function body.
                    // The stale (empty) type entry, if any, must not
                    // overwrite the filled one during the merge.
                    let old = std::mem::take(obj);
                    let mut entry = serde_json::Map::new();
                    entry.insert("type".into(), json!("function"));
                    for (k, v) in old {
                        if k != "type" {
                            entry.insert(k, v);
                        }
                    }
                    *obj = entry;
                }
                fixed.push(c);
            }
        }
        // ollama's dialect sends `arguments` as a PARSED object; the child
        // demands a JSON STRING. Clients that capture our ollama-shape
        // responses replay them verbatim, so stringify object arguments
        // on the way in.
        for call in &mut fixed {
            if let Some(args) = call
                .get_mut("function")
                .and_then(|f| f.get_mut("arguments"))
                && args.is_object()
            {
                *args = Value::String(args.to_string());
            }
        }
        m["tool_calls"] = Value::Array(fixed);
        out.push(m);
    }
    Value::Array(out)
}

/// /api/chat request -> /v1/chat/completions body.
pub fn chat_to_openai(req: &Value) -> Result<(Value, Option<i64>), String> {
    let model = req["model"].as_str().unwrap_or_default().to_string();
    if model.is_empty() {
        return Err("missing field: model".into());
    }
    if !req["messages"].is_array() {
        return Err("missing field: messages".into());
    }
    let mut out = json!({
        "model": model,
        // ollama-style message images[] become multimodal content parts
        // (children ignore the raw field - this was silent vision loss),
        // and ollama tool_calls entries gain the `type` the child demands.
        "messages": normalize_tool_result_names(&normalize_tool_call_types(
            &translate_message_images(&req["messages"])?,
        )),
    });
    // ollama defaults stream=true; OpenAI defaults false - mirror the
    // caller's explicit choice only.
    if let Some(stream) = req["stream"].as_bool() {
        out["stream"] = json!(stream);
    }
    if let Some(tools) = req
        .get("tools")
        .filter(|t| t.is_array() && !t.as_array().unwrap().is_empty())
    {
        out["tools"] = tools.clone();
    }
    if let Some(rf) = translate_format(&req["format"]) {
        out["response_format"] = rf;
    }
    // Raw GBNF passthrough (R9): an explicit grammar is forwarded 1:1 -
    // the child skips schema conversion entirely for it.
    if let Some(g) = req.get("grammar").and_then(Value::as_str)
        && !g.is_empty()
    {
        out["grammar"] = json!(g);
    }
    // Confidence scoring (R2): ollama clients asking for logprobs get
    // them passed through 1:1 - the sentinel turns them into response
    // confidence in `why`. Absent = unchanged request.
    if let Some(lp) = req.get("logprobs").and_then(Value::as_bool) {
        out["logprobs"] = json!(lp);
        if let Some(n) = req.get("top_logprobs").and_then(Value::as_u64) {
            out["top_logprobs"] = json!(n);
        }
    }
    // User-supplied `chat_template_kwargs` forwards 1:1 (audit H1: the
    // field used to be silently dropped - power users coming from
    // llama-server/vllm/sglang lost their template switches with no
    // error). Copied BEFORE the think injection so explicit user keys
    // beat blazar's derived pair.
    if let Some(kw) = req.get("chat_template_kwargs").filter(|k| k.is_object()) {
        let mut merged = kw.clone();
        if let Some(dst) = out
            .get_mut("chat_template_kwargs")
            .and_then(Value::as_object_mut)
        {
            for (k, v) in dst.iter() {
                merged
                    .as_object_mut()
                    .expect("checked object")
                    .entry(k.clone())
                    .or_insert(v.clone());
            }
        }
        out["chat_template_kwargs"] = merged;
    }
    // ollama `think` toggle -> template-level switch. No OpenAI
    // equivalent field exists; llama-server consumes
    // `chat_template_kwargs`, whose variable name varies by model
    // family (qwen3: `enable_thinking`, others: `thinking`) - set both;
    // a template only reads the var it knows, so the extra is inert.
    // Absent = template default (unchanged behavior). mistral.rs
    // children ignore unknown body fields; the toggle is llama-lane
    // effective and harmless elsewhere. Keys already present (copied
    // from the user's own chat_template_kwargs above) keep the user's
    // value - explicit beats derived.
    if let Some(think) = req.get("think").and_then(Value::as_bool) {
        if out.get("chat_template_kwargs").is_none() {
            out["chat_template_kwargs"] = json!({});
        }
        if let Some(kw) = out
            .get_mut("chat_template_kwargs")
            .and_then(Value::as_object_mut)
        {
            // Fill-only: a user-supplied key (copied above) keeps its
            // value - explicit beats derived.
            kw.entry("thinking".to_string()).or_insert(json!(think));
            kw.entry("enable_thinking".to_string())
                .or_insert(json!(think));
        }
    }
    let mut num_ctx = None;
    if let Some(opts) = req.get("options").filter(|o| o.is_object()) {
        if let Some(nc) = opts.get("num_ctx").and_then(Value::as_i64) {
            num_ctx = Some(nc);
        }
        let unknown = apply_ollama_options(&mut out, opts);
        if !unknown.is_empty() {
            return Err(format!("unsupported options: {}", unknown.join(", ")));
        }
    }
    Ok((out, num_ctx))
}

/// Child `timings` (llama-server non-stream shape, milliseconds) ->
/// ollama nanosecond duration. Returns `None` when the child omitted
/// the field so callers skip the key instead of emitting a lie.
// Durations are non-negative by construction; ns precision past the u64
// range (~584 years) cannot occur with real requests.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn timing_ns(openai: &Value, key: &str) -> Option<u64> {
    openai
        .pointer(&format!("/timings/{key}"))
        .and_then(Value::as_f64)
        .map(|ms| (ms * 1e6).max(0.0) as u64)
}

/// Merge child `timings` into an ollama response object: prompt/eval
/// durations plus an honest `total_duration` (prompt+eval, queue time
/// excluded - the child never saw it).
fn merge_timing_fields(v: &mut Value, openai: &Value) {
    let prompt_ns = timing_ns(openai, "prompt_ms");
    let eval_ns = timing_ns(openai, "predicted_ms");
    if let Some(p) = prompt_ns {
        v["prompt_eval_duration"] = json!(p);
    }
    if let Some(e) = eval_ns {
        v["eval_duration"] = json!(e);
    }
    if let (Some(p), Some(e)) = (prompt_ns, eval_ns) {
        v["total_duration"] = json!(p.saturating_add(e));
    }
}

/// Fill `total_duration` from gateway-measured wall time when the child
/// reported none. The venv lanes (litert, sglang) never emit `timings`,
/// so without this their ollama-shape responses answer `total_duration: 0`.
/// Never overrides a child-reported total - local timings stay exact.
pub fn apply_total_duration_fallback(v: &mut Value, wall_ns: u64) {
    // Fill when absent OR reported as 0: a zero total is never a real
    // measurement (a served request took wall time by definition), and
    // the ollama-shape translation pre-seeds `total_duration: 0` for
    // lanes whose children emit no timings at all (litert, sglang).
    if v.get("total_duration").and_then(Value::as_u64).unwrap_or(0) == 0 {
        v["total_duration"] = json!(wall_ns);
    }
}

/// Extract the cached prompt-token count from an `OpenAI` usage object
/// (`prompt_tokens_details` -> `cached_tokens`; llama-server emits it on
/// stream usage chunks and non-stream chat). 0 when absent - callers
/// treat absent as "cold, unmeasured".
#[must_use]
pub fn cached_prompt_tokens(usage: Option<&Value>) -> u64 {
    usage
        .and_then(|u| {
            u.pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
        })
        .unwrap_or(0)
}

/// Ollama dialect contract: `function.arguments` is always a JSON object.
/// Malformed model output (invalid/truncated JSON the child emitted as a
/// string) degrades to an empty object — a raw string crashes
/// pydantic-typed ollama clients mid-stream — and the raw payload is
/// warned so the degradation stays observable instead of silent.
fn arguments_object(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) if v.is_object() => v,
        _ => {
            tracing::warn!(
                malformed_tool_arguments = raw,
                "tool arguments not a JSON object; emitting empty object"
            );
            json!({})
        }
    }
}

/// `OpenAI` non-stream chat response -> ollama `ChatResponse` (done:true with
/// counts from usage).
#[must_use]
pub fn openai_chat_to_ollama(model: &str, openai: &Value) -> Value {
    let choice = &openai["choices"][0];
    let message = &choice["message"];
    let mut msg = json!({"role": "assistant", "content": message["content"].clone()});
    if let Some(tc) = message.get("tool_calls").and_then(Value::as_array) {
        // Ollama dialect: `index` inside `function`, `arguments` as a
        // PARSED object (the child returns a JSON string). Clients replay
        // these verbatim, so the shape must match ollama's exactly.
        let calls = tc
            .iter()
            .enumerate()
            .map(|(i, call)| {
                let f = &call["function"];
                // The raw-lane adapters already hand over a parsed
                // object; the child's native lane sends a JSON string.
                let args = match f.get("arguments") {
                    Some(Value::String(raw)) => arguments_object(raw),
                    Some(other) if other.is_object() => other.clone(),
                    // Non-object garbage (number/array) still violates the
                    // contract — normalize to an empty object, not a passthrough.
                    Some(_) => json!({}),
                    None => Value::Null,
                };
                json!({
                    "id": call["id"].clone(),
                    "function": {"index": i, "name": f["name"].clone(), "arguments": args},
                })
            })
            .collect::<Vec<_>>();
        msg["tool_calls"] = Value::Array(calls);
    }
    if let Some(reasoning) = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
    {
        msg["thinking"] = reasoning.clone();
    }
    let mut v = json!({
        "model": model,
        "created_at": iso_now(),
        "message": msg,
        "done_reason": choice["finish_reason"].clone(),
        "done": true,
        "total_duration": 0,
        "prompt_eval_count": openai["usage"]["prompt_tokens"].clone(),
        "eval_count": openai["usage"]["completion_tokens"].clone(),
    });
    // Cache-hit transparency (A9): surface reused prompt tokens under the
    // same ollama-shaped key the gateway's /metrics uses.
    let cached = cached_prompt_tokens(openai.get("usage"));
    if cached > 0 {
        v["prompt_eval_cached_count"] = json!(cached);
    }
    // Confidence scoring (R2): map the child's token logprobs back into
    // ollama's native top-level array (field names align 1:1 - pure clone).
    if let Some(lp) = choice
        .get("logprobs")
        .and_then(|l| l.get("content"))
        .filter(|c| c.as_array().is_some_and(|a| !a.is_empty()))
    {
        v["logprobs"] = lp.clone();
    }
    merge_timing_fields(&mut v, openai);
    v
}

/// Accumulates `OpenAI` streaming `tool_call` fragments into complete calls.
#[derive(Default)]
pub struct ToolCallAccum {
    calls: Vec<Value>,
}

impl ToolCallAccum {
    /// Merge one delta's `tool_calls` array (keyed by `index`).
    fn absorb(&mut self, fragments: &[Value]) {
        for frag in fragments {
            let idx = frag
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .try_into()
                .unwrap_or(usize::MAX);
            while self.calls.len() <= idx {
                let i = self.calls.len();
                self.calls.push(json!({
                    "id": null,
                    "function": {"index": i, "name": null, "arguments": ""},
                }));
            }
            let slot = &mut self.calls[idx];
            if let Some(id) = frag.get("id").and_then(Value::as_str) {
                slot["id"] = Value::String(id.to_string());
            }
            if let Some(f) = frag.get("function") {
                if let Some(n) = f.get("name").and_then(Value::as_str) {
                    slot["function"]["name"] = Value::String(n.to_string());
                }
                match f.get("arguments") {
                    // Fragment dialect (llama.cpp/OpenAI): string shards
                    // concatenate.
                    Some(Value::String(a)) => {
                        let joined = format!(
                            "{}{a}",
                            slot["function"]["arguments"].as_str().unwrap_or("")
                        );
                        slot["function"]["arguments"] = Value::String(joined);
                    }
                    // Complete-args dialect: an object fragment is terminal —
                    // it replaces any partial accumulation instead of being
                    // dropped (a drop left the slot empty and flush emitted
                    // a contract-breaking string).
                    Some(obj) if obj.is_object() => {
                        slot["function"]["arguments"] =
                            Value::String(serde_json::to_string(obj).unwrap_or_default());
                    }
                    _ => {}
                }
            }
        }
    }

    /// True while merged calls await their flush.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// Flush merged calls as a ready-to-write NDJSON line (with newline).
    #[must_use]
    pub fn flush_line(&mut self, model: &str) -> Option<String> {
        self.flush()
            .map(|calls| format!("{}\n", tool_calls_line(model, &calls)))
    }

    /// Drain merged calls as one ollama-dialect `tool_calls` array.
    /// Accumulated arguments parse to a JSON object; malformed model
    /// output (truncated/invalid JSON) degrades to an empty object with
    /// a warning — never a raw string, which crashes pydantic-typed
    /// ollama clients mid-stream.
    fn flush(&mut self) -> Option<Value> {
        if self.calls.is_empty() {
            return None;
        }
        let calls = std::mem::take(&mut self.calls);
        let mut out = Vec::with_capacity(calls.len());
        for mut call in calls {
            let raw = call["function"]["arguments"]
                .as_str()
                .unwrap_or("")
                .to_string();
            call["function"]["arguments"] = arguments_object(&raw);
            out.push(call);
        }
        Some(Value::Array(out))
    }
}

fn tool_calls_line(model: &str, calls: &Value) -> Value {
    json!({
        "model": model,
        "created_at": iso_now(),
        "message": {"role": "assistant", "tool_calls": calls},
        "done": false,
    })
}

/// One `OpenAI` SSE chunk -> zero or more ollama NDJSON lines.
///
/// Tool-call deltas are MERGED across chunks: ollama-native streaming
/// emits each call exactly once, complete, in ollama dialect
/// (`{id, function: {index, name, arguments: <parsed object>}}`), while
/// the child streams fragments (id+name first, argument shards after).
/// Clients built for the ollama wire (replay-compare harnesses)
/// `extend()` fragments verbatim and replay them, which the child rejects
/// ("Missing tool call name") - merging at the edge restores the contract.
#[must_use]
pub fn openai_chunk_to_ollama(accum: &mut ToolCallAccum, model: &str, chunk: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(choices) = chunk["choices"].as_array() {
        for choice in choices {
            let delta = &choice["delta"];
            let has_content = delta
                .get("content")
                .is_some_and(|c| c.as_str().is_some_and(|s| !s.is_empty()));
            let has_thinking = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .is_some_and(|c| c.as_str().is_some_and(|s| !s.is_empty()));
            let fragments = delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty());
            // A non-tool delta after fragments means the call is complete -
            // flush the merged calls as their own line first.
            if fragments.is_none()
                && !accum.is_empty()
                && let Some(merged) = accum.flush()
            {
                out.push(tool_calls_line(model, &merged));
            }
            if let Some(frags) = fragments {
                accum.absorb(frags);
                continue;
            }
            if has_content || has_thinking {
                let mut msg = json!({"role": "assistant"});
                if let Some(c) = delta.get("content")
                    && c.as_str().is_some_and(|s| !s.is_empty())
                {
                    msg["content"] = c.clone();
                }
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                {
                    msg["thinking"] = rc.clone();
                }
                let mut line = json!({
                    "model": model,
                    "created_at": iso_now(),
                    "message": msg,
                    "done": false,
                });
                // R2: streaming logprobs ride the line top-level, same
                // ollama-native shape as the non-stream path.
                if let Some(lp) = choice
                    .get("logprobs")
                    .and_then(|l| l.get("content"))
                    .filter(|c| c.as_array().is_some_and(|a| !a.is_empty()))
                {
                    line["logprobs"] = lp.clone();
                }
                out.push(line);
            }
        }
    }
    out
}

/// Final ollama chunk from the usage/finish information. `eval_ns` /
/// `total_ns` are the gateway-measured decode window and full wall
/// (streaming children do not report timings); prompt duration is
/// omitted there rather than inflated with queue wait.
#[must_use]
pub fn ollama_final_chunk(
    model: &str,
    usage: Option<&Value>,
    finish: Option<&str>,
    eval_ns: Option<u64>,
    total_ns: Option<u64>,
) -> Value {
    let mut v = json!({
        "model": model,
        "created_at": iso_now(),
        "message": {"role": "assistant", "content": ""},
        "done_reason": finish.unwrap_or("stop"),
        "done": true,
        "total_duration": 0,
        "prompt_eval_count": usage.and_then(|u| u["prompt_tokens"].as_i64()).unwrap_or(0),
        "eval_count": usage.and_then(|u| u["completion_tokens"].as_i64()).unwrap_or(0),
    });
    // Cache-hit transparency (A9): stream usage chunks carry the same
    // prompt_tokens_details.cached_tokens as non-stream bodies.
    let cached = cached_prompt_tokens(usage);
    if cached > 0 {
        v["prompt_eval_cached_count"] = json!(cached);
    }
    if let Some(e) = eval_ns {
        v["eval_duration"] = json!(e);
    }
    if let Some(t) = total_ns {
        v["total_duration"] = json!(t);
    }
    v
}

/// Chunk-boundary-safe text accumulator for streaming decodes (F70):
/// buffers RAW BYTES and only lossily-decodes the region up to the last
/// complete `\n`, so a multi-byte UTF-8 char split across TCP chunk
/// boundaries never decodes into twin U+FFFD. Feed every chunk; push
/// the returned text into the lane's existing line/parsing buffer.
#[derive(Default)]
pub struct LineBuffer {
    buf: Vec<u8>,
}

impl LineBuffer {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Decode everything up to and including the last complete newline;
    /// a trailing partial line (possibly a split UTF-8 char) stays
    /// buffered until the next chunk completes it.
    pub fn feed(&mut self, chunk: &[u8]) -> String {
        self.buf.extend_from_slice(chunk);
        let Some(nl) = self.buf.iter().rposition(|&b| b == b'\n') else {
            return String::new();
        };
        let complete: Vec<u8> = self.buf.drain(..=nl).collect();
        // In-place decode: valid UTF-8 moves the buffer into the String
        // with no copy (the lossy path validates AND clones). Invalid
        // sequences take the same U+FFFD replacement as before.
        match String::from_utf8(complete) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }
    }
}

/// Parse `data: {...}` SSE lines from a byte buffer; returns (events, rest).
/// Handles events split across chunk boundaries and the [DONE] sentinel.
#[must_use]
pub fn parse_sse(buf: &str) -> (Vec<Value>, bool /*done*/, usize /*consumed*/) {
    let mut events = Vec::new();
    let mut done = false;
    let mut lines = buf.split_inclusive('\n').peekable();
    let mut complete_line_count = 0;
    for line in lines.by_ref() {
        if !line.ends_with('\n') {
            break; // partial line stays in buffer
        }
        complete_line_count += 1;
        let trimmed = line.trim_end();
        if let Some(payload) = trimmed.strip_prefix("data: ") {
            if payload == "[DONE]" {
                done = true;
            } else if let Ok(v) = serde_json::from_str::<Value>(payload) {
                events.push(v);
            }
        }
    }
    let consumed: usize = buf
        .split_inclusive('\n')
        .take(complete_line_count)
        .map(str::len)
        .sum();
    (events, done, consumed)
}

/// /api/embeddings request -> /v1/embeddings body.
pub fn embeddings_to_openai(req: &Value) -> Result<Value, String> {
    let model = req["model"].as_str().unwrap_or_default();
    let prompt = req["prompt"].as_str().unwrap_or_default();
    if model.is_empty() {
        return Err("missing field: model".into());
    }
    Ok(json!({"model": model, "input": prompt}))
}

/// `OpenAI` /v1/embeddings response -> ollama embeddings response.
#[must_use]
pub fn openai_embeddings_to_ollama(model: &str, openai: &Value) -> Value {
    json!({
        "model": model,
        "embedding": openai["data"][0]["embedding"].clone(),
    })
}

/// /api/generate request -> /v1/chat/completions body (chat-bus unified
/// translation): `system` -> messages[0], `prompt` -> user text part,
/// `images` -> `image_url` data-URL parts, `think` ->
/// `chat_template_kwargs` - the same machinery as /api/chat, so the
/// engine's own template shapes the request exactly like ollama's
/// (templated) generate. `template`/`suffix` stay unsupported (the
/// engine owns the template) -> `Ok(None)` for the caller's teaching
/// 400. Unknown sampling options are an `Err` - the generate lane must
/// fail fast exactly like the chat lane, never silently drop what was
/// asked for.
pub fn generate_to_openai(req: &Value) -> Result<Option<Value>, String> {
    let templated = ["template", "suffix"]
        .iter()
        .any(|k| req.get(*k).is_some_and(|v| !v.is_null()));
    if templated {
        return Ok(None);
    }
    let model = req["model"].as_str().ok_or("missing field: model")?;
    let prompt = req["prompt"].as_str().ok_or("missing field: prompt")?;
    let mut messages = Vec::new();
    if let Some(system) = req.get("system").and_then(Value::as_str)
        && !system.is_empty()
    {
        messages.push(json!({"role": "system", "content": system}));
    }
    let mut user = json!({"role": "user", "content": prompt});
    if let Some(images) = req
        .get("images")
        .filter(|i| i.is_array() && !i.as_array().unwrap().is_empty())
    {
        let mut parts = vec![json!({"type": "text", "text": prompt})];
        for img in images.as_array().unwrap() {
            let b64 = img.as_str().ok_or("images must be base64 strings")?;
            parts.push(json!({"type": "image_url", "image_url": {"url": image_data_url(b64)?}}));
        }
        user["content"] = Value::Array(parts);
    }
    messages.push(user);
    let mut out = json!({"model": model, "messages": messages});
    if let Some(stream) = req["stream"].as_bool() {
        out["stream"] = json!(stream);
    }
    // ollama `think` toggle - identical mapping to the chat lane (both
    // template variable names set; a template reads only the one it knows).
    if let Some(think) = req.get("think").and_then(Value::as_bool) {
        // Fill only missing keys: user-supplied chat_template_kwargs
        // (forwarded below) beats the derived pair - same precedence
        // as the chat lane.
        if out.get("chat_template_kwargs").is_none() {
            out["chat_template_kwargs"] = json!({});
        }
        let kw = out
            .get_mut("chat_template_kwargs")
            .and_then(Value::as_object_mut)
            .expect("just inserted");
        kw.entry("thinking".to_string()).or_insert(json!(think));
        kw.entry("enable_thinking".to_string())
            .or_insert(json!(think));
    }
    // Same forwarding as the chat lane (audit H1: silently dropped).
    if let Some(kw) = req.get("chat_template_kwargs").filter(|k| k.is_object()) {
        let mut merged = kw.clone();
        if let Some(dst) = out
            .get_mut("chat_template_kwargs")
            .and_then(Value::as_object_mut)
        {
            for (k, v) in dst.iter() {
                merged
                    .as_object_mut()
                    .expect("checked object")
                    .entry(k.clone())
                    .or_insert(v.clone());
            }
        }
        out["chat_template_kwargs"] = merged;
    }
    if let Some(opts) = req.get("options").filter(|o| o.is_object()) {
        let unknown = apply_ollama_options(&mut out, opts);
        if !unknown.is_empty() {
            return Err(format!("unsupported options: {}", unknown.join(", ")));
        }
    }
    Ok(Some(out))
}

/// `OpenAI` non-stream chat response -> ollama `GenerateResponse`
/// (chat-bus generate: the response is the assistant message content).
#[must_use]
pub fn openai_chat_to_generate(model: &str, openai: &Value) -> Value {
    let choice = &openai["choices"][0];
    let message = &choice["message"];
    let mut v = json!({
        "model": model,
        "created_at": iso_now(),
        "response": message["content"].clone(),
        "done_reason": choice["finish_reason"].clone(),
        "done": true,
        "total_duration": 0,
        "prompt_eval_count": openai["usage"]["prompt_tokens"].clone(),
        "eval_count": openai["usage"]["completion_tokens"].clone(),
    });
    if let Some(reasoning) = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
    {
        v["thinking"] = reasoning.clone();
    }
    let cached = cached_prompt_tokens(openai.get("usage"));
    if cached > 0 {
        v["prompt_eval_cached_count"] = json!(cached);
    }
    merge_timing_fields(&mut v, openai);
    v
}

/// One `OpenAI` SSE chunk -> ollama generate NDJSON lines (`response`
/// deltas; empty deltas emit nothing, mirroring the chat mapper).
#[must_use]
pub fn openai_chunk_to_generate(model: &str, chunk: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(choices) = chunk["choices"].as_array() {
        for choice in choices {
            let delta = &choice["delta"];
            let has_content = delta
                .get("content")
                .is_some_and(|c| c.as_str().is_some_and(|s| !s.is_empty()));
            let has_thinking = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .is_some_and(|c| c.as_str().is_some_and(|s| !s.is_empty()));
            if has_content || has_thinking {
                let mut v = json!({"model": model, "created_at": iso_now(), "done": false});
                if has_content {
                    v["response"] = delta["content"].clone();
                }
                if has_thinking {
                    v["thinking"] = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .cloned()
                        .unwrap_or(Value::Null);
                }
                out.push(v);
            }
        }
    }
    out
}

/// Streaming `<think>` suppressor (ollama parity). Models whose chat
/// template ignores the thinking-off kwargs still emit raw
/// `<think>...</think>` blocks inside ordinary content; the ollama
/// dialect expects the gateway to hide reasoning when thinking is not
/// requested. Feed each content delta through [`ThinkSplitter::feed`]
/// and forward only what it returns - think blocks and their markers
/// vanish, plain text passes through untouched, and a marker split
/// across chunk boundaries is handled by holding back the ambiguous
/// tail until it resolves.
pub struct ThinkSplitter {
    in_think: bool,
    held: String,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl Default for ThinkSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkSplitter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            in_think: false,
            held: String::new(),
        }
    }

    /// Feed one content delta; returns the text to forward. Everything
    /// inside a think block (and the markers themselves) is dropped.
    /// A partial marker at the tail is held back until the next feed
    /// or [`ThinkSplitter::finish`] resolves it.
    pub fn feed(&mut self, delta: &str) -> String {
        self.feed_split(delta).0
    }

    /// Feed one content delta; returns `(content, reasoning)`. Text
    /// inside a think block lands in `reasoning` instead of vanishing:
    /// the OpenAI-plane stream filter re-labels it as
    /// `delta.reasoning_content`, so an engine that cannot turn
    /// thinking off still delivers the tokens it spent. Callers that
    /// genuinely want suppression (ollama-plane parity, buffered
    /// one-shot helpers) use [`ThinkSplitter::feed`], which keeps
    /// returning only the content half.
    pub fn feed_split(&mut self, delta: &str) -> (String, String) {
        let mut pending = std::mem::take(&mut self.held);
        pending.push_str(delta);
        let mut out = String::new();
        let mut think = String::new();
        loop {
            if self.in_think {
                let Some(pos) = pending.find(THINK_CLOSE) else {
                    // No close marker yet: suppress everything except a
                    // possible marker prefix at the tail.
                    let keep = tail_marker_prefix_len(&pending, THINK_CLOSE);
                    let suppress = pending.len() - keep;
                    think.push_str(&pending[..suppress]);
                    pending.drain(..suppress);
                    self.held = pending;
                    return (out, think);
                };
                think.push_str(&pending[..pos]);
                pending.drain(..pos + THINK_CLOSE.len());
                self.in_think = false;
            } else {
                let Some(pos) = pending.find(THINK_OPEN) else {
                    let keep = tail_marker_prefix_len(&pending, THINK_OPEN);
                    let emit = pending.len() - keep;
                    out.push_str(&pending[..emit]);
                    pending.drain(..emit);
                    self.held = pending;
                    return (out, think);
                };
                out.push_str(&pending[..pos]);
                pending.drain(..pos + THINK_OPEN.len());
                self.in_think = true;
            }
        }
    }

    /// End of stream: an unterminated think block was reasoning all
    /// the way down (drop it); otherwise a held partial marker is
    /// literal text and ships as content.
    pub fn finish(&mut self) -> String {
        let held = std::mem::take(&mut self.held);
        if self.in_think { String::new() } else { held }
    }

    /// No pending think state: not inside a block and nothing held.
    /// A marker-free delta fed to a settled splitter returns verbatim.
    fn settled(&self) -> bool {
        !self.in_think && self.held.is_empty()
    }
}

/// Conservative byte scan for anything that could make a data frame
/// non-verbatim under the think filter: a literal `<think>`/`</think>`
/// marker or a partial marker prefix (a `<` that could grow into one
/// at a content end, or any `\u` escape - which could spell `<` as
/// `\u003c`). Marker-free prose never trips it; marker-carrying or
/// escape-carrying chunks fall through to the full per-frame parse.
/// Also reused as the no-op proof for complete non-stream bodies
/// (`finalize_buffered_body`): no risk bytes anywhere means no decoded
/// string in the body can contain `<think>`, so suppression is
/// provably an identity on every content field.
pub(crate) fn marker_risk(chunk: &[u8]) -> bool {
    chunk
        .windows(2)
        .any(|w| matches!(w, b"<t" | b"</" | b"<\"" | b"\\u"))
}

/// Length of the longest proper prefix of `marker` that the string
/// ends with - the bytes that might grow into the marker on the next
/// delta. Char-boundary checked so multibyte tails never split.
fn tail_marker_prefix_len(s: &str, marker: &str) -> usize {
    let marker_bytes = marker.as_bytes();
    for len in (1..marker_bytes.len()).rev() {
        if len > s.len() {
            continue;
        }
        if s.as_bytes().ends_with(&marker_bytes[..len]) && s.is_char_boundary(s.len() - len) {
            return len;
        }
    }
    0
}

/// One-shot think suppression for a complete content string.
#[must_use]
pub fn suppress_think_text(text: &str) -> String {
    let mut splitter = ThinkSplitter::new();
    let mut out = splitter.feed(text);
    out.push_str(&splitter.finish());
    out
}

/// Whether the translated child request carries thinking ON. The
/// gateway think gates plus the translator fill
/// `chat_template_kwargs.thinking`/`enable_thinking` for every
/// explicit or defaulted toggle, so a missing or false pair means the
/// effective request runs with thinking off.
pub fn request_think_on(body: &[u8]) -> bool {
    let Ok(v) = serde_json::from_slice::<Value>(body) else {
        return false;
    };
    let kwargs = v.get("chat_template_kwargs");
    kwargs
        .and_then(|k| k.get("thinking"))
        .and_then(Value::as_bool)
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false)
}

/// Strip raw think blocks from a complete ollama-shaped response
/// (chat `message.content` and generate `response` - whichever key
/// exists). Idempotent: an already-split response passes through.
/// Returns whether any content string actually changed so callers can
/// skip a pointless re-serialization of untouched bodies.
pub fn suppress_raw_think_response(v: &mut Value) -> bool {
    let mut changed = false;
    if let Some(choices) = v.get_mut("choices").and_then(Value::as_array_mut) {
        for choice in choices {
            if let Some(Value::String(content)) =
                choice.get_mut("message").and_then(|m| m.get_mut("content"))
            {
                let filtered = suppress_think_text(content);
                if filtered != *content {
                    *content = filtered;
                    changed = true;
                }
            }
        }
    }
    if let Some(Value::String(response)) = v.get_mut("response") {
        let filtered = suppress_think_text(response);
        if filtered != *response {
            *response = filtered;
            changed = true;
        }
    }
    // Ollama chat shape (non-stream): the content lives on a top-level
    // `message` object, not under `choices`.
    if let Some(Value::String(content)) = v.get_mut("message").and_then(|m| m.get_mut("content")) {
        let filtered = suppress_think_text(content);
        if filtered != *content {
            *content = filtered;
            changed = true;
        }
    }
    changed
}

/// Whether a chat request asks for thinking in ANY dialect the gateway
/// speaks: template kwargs (`thinking`/`enable_thinking`), the mistral.rs
/// top-level `enable_thinking`, or an explicit `reasoning_effort`
/// (deliberate reasoning steering). Suppression of raw `<think>` blocks
/// must run only when this returns false - the caller did not ask for
/// reasoning, so content is expected clean. Unparseable body = no
/// suppression (fail-open passthrough, same rule as `request_think_on`).
#[must_use]
pub fn request_asks_thinking(body: &[u8]) -> bool {
    let Ok(v) = serde_json::from_slice::<Value>(body) else {
        return true; // cannot prove "not asked" - do not touch content
    };
    let kwargs = v.get("chat_template_kwargs");
    let kwargs_on = kwargs
        .and_then(|k| k.get("thinking"))
        .and_then(Value::as_bool)
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false);
    let top_level_on = v
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let effort_on = v
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(|e| !e.is_empty() && e != "off" && e != "none");
    kwargs_on || top_level_on || effort_on
}

/// Streaming `text/event-stream` filter that separates raw think-marker
/// blocks out of `choices[].delta.content` frames: think text is
/// re-labeled as `delta.reasoning_content` (content hygiene without
/// information loss - a truncated-thinking stream is never an empty
/// one). Frame-preserving: `data:` lines
/// whose content survives untouched (the common case once thinking is
/// off) re-emit byte-identical, so exotic clients see the child's own
/// serialization. Only mutated frames re-serialize (compact JSON - the
/// `OpenAI` wire format is JSON, spacing is not semantic). Per-choice
/// state: each `choices[].index` gets its own [`ThinkSplitter`], so a
/// multi-choice stream filters independently. Fail-open: a `data:` line
/// that does not parse passes through verbatim; non-data lines (comments,
/// `event:`, `id:`) always pass through.
pub struct SseThinkFilter {
    buf: String,
    splitters: std::collections::HashMap<u64, ThinkSplitter>,
}

impl Default for SseThinkFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl SseThinkFilter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            splitters: std::collections::HashMap::new(),
        }
    }

    /// Feed one raw byte chunk from the child; returns the bytes to
    /// forward (possibly empty when everything is held or suppressed).
    /// Incomplete trailing lines stay buffered until the next chunk.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<u8> {
        // Identity fast path: with no buffered partial line, every
        // splitter settled, the chunk ending on a line boundary, and no
        // marker-risk bytes anywhere, every line provably passes through
        // verbatim - skip the per-frame JSON parse entirely. This is
        // the steady state for engines that never emit think markers;
        // the scan costs nanoseconds against the ~microsecond parse it
        // replaces, and any marker/escape/hold condition falls through
        // to the full pipeline below with unchanged behavior.
        if self.buf.is_empty()
            && chunk.last() == Some(&b'\n')
            && self.splitters.values().all(ThinkSplitter::settled)
            && !marker_risk(chunk)
        {
            return chunk.to_vec();
        }
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        let mut out = Vec::new();
        while let Some(nl) = self.buf.find('\n') {
            let line: String = self.buf.drain(..=nl).collect();
            out.extend_from_slice(&self.filter_line(&line));
        }
        out
    }

    /// Stream ended without a `[DONE]` line (child abort): resolve held
    /// partial markers the same way the ollama lane's splitter does -
    /// literal tail text ships, an unterminated think block is dropped.
    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = self.flush_splitters();
        if !self.buf.is_empty() {
            out.extend_from_slice(self.buf.as_bytes());
            self.buf.clear();
        }
        out
    }

    fn filter_line(&mut self, line: &str) -> Vec<u8> {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let Some(payload) = trimmed.strip_prefix("data: ") else {
            return line.as_bytes().to_vec();
        };
        if payload == "[DONE]" {
            // Held partial-marker text must reach the client before the
            // stream closes: emit it as a synthetic content delta.
            let mut out = self.flush_splitters();
            out.extend_from_slice(line.as_bytes());
            return out;
        }
        let Ok(mut v) = serde_json::from_str::<Value>(payload) else {
            return line.as_bytes().to_vec();
        };
        let Some(choices) = v.get_mut("choices").and_then(Value::as_array_mut) else {
            return line.as_bytes().to_vec();
        };
        let mut touched = false;
        for choice in choices.iter_mut() {
            let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
            let Some(delta) = choice.get_mut("delta") else {
                continue;
            };
            let Some(Value::String(content)) = delta.get_mut("content") else {
                continue;
            };
            let splitter = self.splitters.entry(index).or_default();
            let (filtered, reasoning) = splitter.feed_split(content);
            if filtered != *content {
                touched = true;
                *content = filtered;
            }
            if !reasoning.is_empty() {
                // Re-label, do not swallow: the engine spent these
                // tokens on thinking even though the request asked it
                // off (a template that ignores the off-kwargs). Content
                // hygiene is the filter's job - raw markers must not
                // leak - but deleting the text would turn a
                // truncated-thinking stream into an empty one. Lanes
                // that split thinking natively already deliver it here.
                touched = true;
                match delta.get_mut("reasoning_content") {
                    Some(Value::String(existing)) => existing.push_str(&reasoning),
                    _ => {
                        if let Some(obj) = delta.as_object_mut() {
                            obj.insert("reasoning_content".to_string(), Value::String(reasoning));
                        }
                    }
                }
            }
        }
        if touched {
            // Line-for-line replacement: the original data line ends with
            // \n (or \r\n) and the frame's blank-line separator follows as
            // its own (unmodified) line - re-emit only the data line so
            // framing stays byte-faithful.
            let line_end = if line.ends_with("\r\n") { "\r\n" } else { "\n" };
            format!("data: {v}{line_end}").into_bytes()
        } else {
            line.as_bytes().to_vec()
        }
    }

    /// Emit each splitter's held literal tail as synthetic delta frames.
    fn flush_splitters(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        let indices: Vec<u64> = self.splitters.keys().copied().collect();
        for index in indices {
            if let Some(splitter) = self.splitters.get_mut(&index) {
                let tail = splitter.finish();
                if !tail.is_empty() {
                    let frame = json!({
                        "choices": [{"index": index, "delta": {"content": tail}}],
                    });
                    out.extend_from_slice(format!("data: {frame}\n\n").as_bytes());
                }
            }
        }
        out
    }
}

/// Streaming `text/event-stream` filter that rewrites the top-level
/// `model` field of `data:` frames to the caller-facing name. Stamped
/// lanes (mistral.rs, sglang, mlx) answer under their own child-side
/// ids - `default`, sanitized registration names, or full model paths -
/// so this restores the model-name round trip the `OpenAI` wire contract
/// implies: the client asked for `X`, every frame says `X` back.
/// Frame-preserving: frames already carrying the target (or carrying no
/// `model` field at all) re-emit byte-identical; only rewritten frames
/// re-serialize. Fail-open: non-`data:` lines, the `[DONE]` sentinel,
/// and unparseable payloads pass through verbatim.
pub struct SseRestamper {
    buf: String,
    target: String,
}

impl SseRestamper {
    #[must_use]
    pub fn new(target: String) -> Self {
        Self {
            buf: String::new(),
            target,
        }
    }

    /// Feed one raw byte chunk from the child; returns the bytes to
    /// forward. Incomplete trailing lines stay buffered until the next
    /// chunk (frames may split anywhere, including mid-`model` value).
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<u8> {
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        let mut out = Vec::new();
        while let Some(nl) = self.buf.find('\n') {
            let line: String = self.buf.drain(..=nl).collect();
            out.extend_from_slice(&self.filter_line(&line));
        }
        out
    }

    /// Stream ended: any incomplete trailing line ships verbatim - a
    /// truncated frame is the child's story, not ours to rewrite.
    pub fn finish(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf).into_bytes()
    }

    fn filter_line(&mut self, line: &str) -> Vec<u8> {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let Some(payload) = trimmed.strip_prefix("data: ") else {
            return line.as_bytes().to_vec();
        };
        if payload == "[DONE]" {
            return line.as_bytes().to_vec();
        }
        let Ok(mut v) = serde_json::from_str::<Value>(payload) else {
            return line.as_bytes().to_vec();
        };
        if let Some(m) = v.get_mut("model")
            && m.is_string()
            && m.as_str() != Some(self.target.as_str())
        {
            *m = Value::String(self.target.clone());
            // Line-for-line replacement: the original data line ends
            // with \n (or \r\n) and the frame's blank-line separator
            // follows as its own (unmodified) line.
            let line_end = if line.ends_with("\r\n") { "\r\n" } else { "\n" };
            return format!("data: {v}{line_end}").into_bytes();
        }
        line.as_bytes().to_vec()
    }
}

/// Final ollama generate line from usage/finish (stream path - gateway-
/// measured durations, same contract as `ollama_final_chunk`).
#[must_use]
pub fn ollama_generate_final_chunk(
    model: &str,
    usage: Option<&Value>,
    finish: Option<&str>,
    eval_ns: Option<u64>,
    total_ns: Option<u64>,
) -> Value {
    let mut v = json!({
        "model": model,
        "created_at": iso_now(),
        "response": "",
        "done_reason": finish.unwrap_or("stop"),
        "done": true,
        "total_duration": 0,
        "prompt_eval_count": usage.and_then(|u| u["prompt_tokens"].as_i64()).unwrap_or(0),
        "eval_count": usage.and_then(|u| u["completion_tokens"].as_i64()).unwrap_or(0),
    });
    let cached = cached_prompt_tokens(usage);
    if cached > 0 {
        v["prompt_eval_cached_count"] = json!(cached);
    }
    if let Some(e) = eval_ns {
        v["eval_duration"] = json!(e);
    }
    if let Some(t) = total_ns {
        v["total_duration"] = json!(t);
    }
    v
}

pub(crate) fn iso_now() -> String {
    // Cheap UTC timestamp without pulling chrono.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("{secs}Z")
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use proptest::prelude::*;

    #[test]
    fn unit__line_buffer__split_utf8_char_across_chunks() {
        // F70 pin: a multi-byte char split across TCP chunk boundaries
        // must reassemble, never decode into twin U+FFFD.
        let mut lb = super::LineBuffer::new();
        let text = "data: {\"delta\":\"\u{4f60}\u{597d}\"}\n\n";
        let bytes = text.as_bytes();
        let cut = text.find("\u{597d}").expect("char present") + 1; // inside 好's bytes
        let a = lb.feed(&bytes[..cut]);
        assert!(a.is_empty(), "partial line held back, got {a:?}");
        let b = lb.feed(&bytes[cut..]);
        let joined = format!("{a}{b}");
        assert_eq!(joined, text);
        assert!(!joined.contains('\u{fffd}'), "replacement char leaked");
    }

    #[test]
    fn unit__line_buffer__complete_lines_pass_through() {
        let mut lb = super::LineBuffer::new();
        assert_eq!(lb.feed(b"hello\nworld"), "hello\n");
        assert_eq!(lb.feed(b"!\n"), "world!\n");
        assert_eq!(lb.feed(b"tail"), "");
    }

    use super::*;

    #[test]
    fn unit__tool_calls__malformed_args_never_string() {
        // Ollama contract: function.arguments is ALWAYS a JSON object.
        // Malformed model output must degrade to {} — a raw string crashes
        // pydantic-typed ollama clients mid-stream (live hit: a tool-
        // calling python client decoding our NDJSON stream).
        let mut accum = ToolCallAccum::default();
        accum.absorb(&[json!({
            "index": 0,
            "function": {"name": "add", "arguments": "{\"a\": 2"}
        })]);
        let line = accum.flush_line("m").expect("line");
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let args = &v["message"]["tool_calls"][0]["function"]["arguments"];
        assert!(args.is_object(), "arguments must be an object, got {args}");
    }

    #[test]
    fn unit__tool_calls__empty_accumulation_is_object_not_empty_string() {
        // absorb() with no arguments fragment leaves the slot at "" —
        // flush must still emit an object, never "".
        let mut accum = ToolCallAccum::default();
        accum.absorb(&[json!({
            "index": 0,
            "function": {"name": "ping"}
        })]);
        let line = accum.flush_line("m").expect("line");
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let args = &v["message"]["tool_calls"][0]["function"]["arguments"];
        assert!(args.is_object(), "arguments must be an object, got {args}");
    }

    #[test]
    fn unit__tool_calls__object_fragment_absorbed_not_dropped() {
        // Complete-args dialect: an object fragment replaces the slot
        // instead of being silently dropped.
        let mut accum = ToolCallAccum::default();
        accum.absorb(&[json!({
            "index": 0,
            "function": {"name": "add", "arguments": {"a": 2, "b": 3}}
        })]);
        let line = accum.flush_line("m").expect("line");
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let args = &v["message"]["tool_calls"][0]["function"]["arguments"];
        assert_eq!(args["a"], json!(2));
        assert_eq!(args["b"], json!(3));
    }

    #[test]
    fn unit__tool_calls__fragment_merge_still_dict() {
        // Pin existing behavior: string shards concatenate then parse.
        let mut accum = ToolCallAccum::default();
        accum.absorb(&[json!({
            "index": 0,
            "function": {"name": "add", "arguments": "{\"a\":"}
        })]);
        accum.absorb(&[json!({
            "index": 0,
            "function": {"arguments": "2, \"b\": 3}"}
        })]);
        let line = accum.flush_line("m").expect("line");
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let args = &v["message"]["tool_calls"][0]["function"]["arguments"];
        assert_eq!(args["a"], json!(2));
        assert_eq!(args["b"], json!(3));
    }

    #[test]
    fn unit__nonstream__malformed_args_never_string() {
        // Non-stream path shares the contract: malformed child args
        // degrade to {} — never Value::String.
        let openai = json!({
            "choices": [{"message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "function": {"name": "add", "arguments": "{\"a\": 2"}
                }]
            }}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        });
        let v = openai_chat_to_ollama("m", &openai);
        let args = &v["message"]["tool_calls"][0]["function"]["arguments"];
        assert!(args.is_object(), "arguments must be an object, got {args}");
    }

    #[test]
    fn unit__sampler_options__native_passthrough_table() {
        // Every llama-server-native sampler field passes through 1:1
        // (field names verified against the b10896 request schema).
        let cases: &[(&str, serde_json::Value)] = &[
            ("xtc_probability", json!(0.5)),
            ("xtc_threshold", json!(0.1)),
            ("top_n_sigma", json!(2)),
            ("logit_bias", json!({"12834": -3.0})),
            ("dry_multiplier", json!(0.8)),
            ("dry_base", json!(1.75)),
            ("dry_allowed_length", json!(2)),
            ("dry_penalty_last_n", json!(256)),
            ("mirostat", json!(2)),
            ("mirostat_tau", json!(5.0)),
            ("mirostat_eta", json!(0.1)),
            ("dynatemp_range", json!(1.5)),
            ("dynatemp_exponent", json!(1.0)),
            ("adaptive_target", json!(0.9)),
            ("adaptive_decay", json!(0.9)),
            ("samplers", json!(["top_k", "temperature"])),
        ];
        for (key, val) in cases {
            let mut out = json!({});
            let unknown = apply_ollama_options(&mut out, &json!({*key: val.clone()}));
            assert!(unknown.is_empty(), "{key} flagged unknown: {unknown:?}");
            assert_eq!(&out[*key], val, "{key} passthrough");
        }
    }

    #[test]
    fn unit__sampler_options__dry_sequence_breakers_shape_checked() {
        let mut out = json!({});
        let unknown = apply_ollama_options(
            &mut out,
            &json!({"dry_sequence_breakers": ["\\n", ":", "\""]}),
        );
        assert_eq!(unknown.len(), 0);
        assert_eq!(
            out["dry_sequence_breakers"].as_array().map(Vec::len),
            Some(3)
        );
        // Empty array / non-strings must 400, not die in the child.
        for bad in [json!([]), json!("\\n"), json!([1, 2])] {
            let mut out2 = json!({});
            let unknown = apply_ollama_options(&mut out2, &json!({"dry_sequence_breakers": bad}));
            assert!(
                unknown.len() == 1 && unknown[0].contains("non-empty array"),
                "bad shape {bad} must be flagged: {unknown:?}"
            );
        }
    }

    #[test]
    fn unit__sampler_options__adaptive_p_joins_chain() {
        // Without an explicit samplers list: default chain + adaptive_p.
        let mut out = json!({});
        apply_ollama_options(&mut out, &json!({"adaptive_p": true}));
        let chain = out["samplers"].as_array().expect("chain built");
        assert_eq!(chain.last(), Some(&json!("adaptive_p")));
        assert_eq!(chain.len(), DEFAULT_SAMPLER_CHAIN.len() + 1);
        // With an explicit list (processed AFTER adaptive_p alphabetically):
        // the user chain is honored and adaptive_p is appended, not lost.
        let mut out2 = json!({});
        apply_ollama_options(
            &mut out2,
            &json!({"adaptive_p": true, "samplers": ["top_k"]}),
        );
        assert_eq!(out2["samplers"], json!(["top_k", "adaptive_p"]));
        // false / absent: never touched.
        let mut out3 = json!({});
        apply_ollama_options(&mut out3, &json!({"adaptive_p": false}));
        assert!(out3.get("samplers").is_none());
    }

    #[test]
    fn unit__chat_to_openai__sampling_and_schema() {
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
            "format": {"type": "object", "properties": {"x": {"type": "number"}}},
            "options": {"temperature": 0.7, "num_predict": 100, "stop": ["\n"], "seed": 42},
        });
        let (out, num_ctx) = chat_to_openai(&req).unwrap();
        assert_eq!(num_ctx, None);
        assert_eq!(out["messages"][0]["content"], "hi");
        assert_eq!(out["temperature"], 0.7);
        assert_eq!(out["max_tokens"], 100);
        assert_eq!(out["stop"][0], "\n");
        assert_eq!(out["seed"], 42);
        assert_eq!(out["response_format"]["type"], "json_schema");
        assert_eq!(out["stream"], false);
    }

    #[test]
    fn unit__chat_to_openai__think_maps_to_template_kwargs() {
        // think=false is the ollama "answer directly" switch: both known
        // template vars carry it; absent think leaves no kwargs key.
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "think": false,
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        assert_eq!(out["chat_template_kwargs"]["thinking"], false);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], false);

        let req_on = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "think": true,
        });
        let (out_on, _) = chat_to_openai(&req_on).unwrap();
        assert_eq!(out_on["chat_template_kwargs"]["enable_thinking"], true);

        let req_none = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let (out_none, _) = chat_to_openai(&req_none).unwrap();
        assert!(out_none.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn unit__chat_to_openai__num_ctx_extracted() {
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"num_ctx": 32768, "temperature": 0.1},
        });
        let (out, num_ctx) = chat_to_openai(&req).unwrap();
        assert_eq!(num_ctx, Some(32768));
        assert!(
            out.get("num_ctx").is_none(),
            "num_ctx never forwarded per-request"
        );
    }

    #[test]
    fn unit__chat_to_openai__unknown_option__lists_all() {
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"temperature": 1, "vram_magic": true, "num_gpu": 5},
        });
        let err = chat_to_openai(&req).unwrap_err();
        assert!(
            err.contains("vram_magic") && err.contains("num_gpu"),
            "{err}"
        );
    }

    #[test]
    fn unit__chat_to_openai__format_json_string() {
        let req = json!({"model": "m", "messages": [], "format": "json"});
        let (out, _) = chat_to_openai(&req).unwrap();
        assert_eq!(out["response_format"]["type"], "json_object");
    }

    #[test]
    fn unit__chat_to_openai__missing_model__error() {
        assert!(chat_to_openai(&json!({"messages": []})).is_err());
    }

    #[test]
    fn unit__chat_to_openai__tool_name_maps_to_openai_name_slot() {
        // ollama api.md: tool-result messages may carry `tool_name`;
        // the OpenAI dialect spells the slot `name`.
        let req = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}
                ]},
                {"role": "tool", "content": "22C", "tool_name": "get_weather"}
            ]
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        let tool_msg = &out["messages"][2];
        assert_eq!(tool_msg["role"], "tool");
        assert_eq!(tool_msg["name"], "get_weather");
        assert!(tool_msg.get("tool_name").is_none());
        // An explicit `name` wins; `tool_name` never overwrites it.
        let req = json!({
            "model": "m",
            "messages": [
                {"role": "tool", "content": "x", "name": "explicit", "tool_name": "ignored"}
            ]
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        assert_eq!(out["messages"][0]["name"], "explicit");
        // Non-tool roles pass through verbatim (unknown-field fidelity).
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi", "tool_name": "weird"}]
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        assert_eq!(out["messages"][0]["tool_name"], "weird");
        assert!(out["messages"][0].get("name").is_none());
    }

    #[test]
    fn unit__total_duration_fallback__fills_only_when_child_silent() {
        // Venv lanes (litert, sglang, vllm) emit no `timings`: the wall fallback
        // fills total_duration so the ollama shape never reports a lying 0...
        let mut silent = serde_json::json!({"model": "m", "message": {"role": "assistant", "content": "hi"}, "done": true});
        apply_total_duration_fallback(&mut silent, 1_234_000_000);
        assert_eq!(silent["total_duration"].as_u64(), Some(1_234_000_000));
        // ...but a child-reported prompt+eval total is exact and wins.
        let mut timed = serde_json::json!({"total_duration": 500_000_000});
        apply_total_duration_fallback(&mut timed, 9_999_999_999);
        let mut zero_seeded = serde_json::json!({"total_duration": 0});
        apply_total_duration_fallback(&mut zero_seeded, 7_777_000_000);
        assert_eq!(zero_seeded["total_duration"].as_u64(), Some(7_777_000_000));
        assert_eq!(timed["total_duration"].as_u64(), Some(500_000_000));
    }

    #[test]
    fn unit__openai_chat_to_ollama__counts_from_usage() {
        let openai = json!({
            "choices": [{"message": {"role": "assistant", "content": "hi there"},
                          "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        });
        let o = openai_chat_to_ollama("m", &openai);
        assert_eq!(o["message"]["content"], "hi there");
        assert_eq!(o["done"], true);
        assert_eq!(o["prompt_eval_count"], 5);
        assert_eq!(o["eval_count"], 2);
    }

    #[test]
    fn unit__openai_chunk_to_ollama__content_and_tool_deltas() {
        let c1 = json!({"choices": [{"delta": {"content": "he"}}]});
        let c2 = json!({"choices": [{"delta": {"tool_calls": [{"id": "t1", "function": {"name": "f", "arguments": "{\"a"}}]}}]});
        let c2b = json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\":1}"}}]}}]});
        let c3 = json!({"choices": [{"delta": {}}]});
        let o1 = openai_chunk_to_ollama(&mut ToolCallAccum::default(), "m", &c1);
        assert_eq!(o1.len(), 1);
        assert_eq!(o1[0]["message"]["content"], "he");
        assert_eq!(o1[0]["done"], false);
        // Fragments MERGE: the id+name delta absorbs, the argument shard
        // appends, and the empty delta after them flushes ONE complete
        // ollama-dialect call (index inside function, parsed arguments).
        let mut acc = ToolCallAccum::default();
        assert_eq!(openai_chunk_to_ollama(&mut acc, "m", &c2).len(), 0);
        assert_eq!(openai_chunk_to_ollama(&mut acc, "m", &c2b).len(), 0);
        let o2 = openai_chunk_to_ollama(&mut acc, "m", &c3);
        assert_eq!(o2.len(), 1);
        let call = &o2[0]["message"]["tool_calls"][0];
        assert_eq!(call["id"], "t1");
        assert_eq!(call["function"]["name"], "f");
        assert_eq!(call["function"]["index"], 0);
        assert_eq!(call["function"]["arguments"], json!({"a": 1}));
        assert_eq!(o2[0]["done"], false);
        // Thinking deltas (reasoning_content) map to message.thinking.
        let c4 = json!({"choices": [{"delta": {"reasoning_content": "hmm"}}]});
        let o4 = openai_chunk_to_ollama(&mut ToolCallAccum::default(), "m", &c4);
        assert_eq!(o4.len(), 1);
        assert_eq!(o4[0]["message"]["thinking"], "hmm");
        assert_eq!(
            openai_chunk_to_ollama(&mut ToolCallAccum::default(), "m", &c3).len(),
            0
        );
    }

    #[test]
    fn unit__tool_call_accum__parallel_indexes_and_malformed_fallback() {
        let mut acc = ToolCallAccum::default();
        acc.absorb(&[
            json!({"index": 0, "id": "a", "function": {"name": "fa", "arguments": "{\"x\":"}}),
        ]);
        acc.absorb(&[
            json!({"index": 1, "id": "b", "function": {"name": "fb", "arguments": "not-json"}}),
        ]);
        acc.absorb(&[json!({"index": 0, "function": {"arguments": "1}"}})]);
        let line = acc.flush_line("m").unwrap();
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let calls = v["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "fa");
        assert_eq!(calls[0]["function"]["arguments"], json!({"x": 1}));
        // Malformed accumulated arguments degrade to {} - tool_calls
        // arguments are always a JSON object (Value::String crashes
        // pydantic-typed ollama clients mid-stream); the raw text rides
        // the malformed_tool_arguments warn instead.
        assert_eq!(calls[1]["function"]["arguments"], json!({}));
        assert_eq!(calls[1]["function"]["index"], 1);
        assert!(acc.is_empty());
        assert!(acc.flush_line("m").is_none());
    }

    #[test]
    fn unit__parse_sse__split_across_chunks() {
        // Full events.
        let (ev, done, used) = parse_sse("data: {\"a\":1}\n\ndata: [DONE]\n\n");
        assert_eq!(ev.len(), 1);
        assert!(done);
        assert_eq!(used, 29);
        // Event split mid-payload: nothing consumed.
        let (ev, done, used) = parse_sse("data: {\"a\":");
        assert_eq!(ev.len(), 0);
        assert!(!done);
        assert_eq!(used, 0);
        // First line complete, second partial.
        let (ev, _, used) = parse_sse("data: {\"a\":1}\ndata: {\"b\"");
        assert_eq!(ev.len(), 1);
        assert_eq!(used, 14);
    }

    #[test]
    fn unit__embeddings_translation() {
        let req = json!({"model": "m", "prompt": "hello"});
        let oai = embeddings_to_openai(&req).unwrap();
        assert_eq!(oai["input"], "hello");
        let back = openai_embeddings_to_ollama("m", &json!({"data": [{"embedding": [0.1, 0.2]}]}));
        assert_eq!(back["embedding"][1], 0.2);
    }

    #[test]
    fn unit__generate_raw_and_templated() {
        // Raw: user message carries the prompt, engine template applies.
        let raw = json!({"model": "m", "prompt": "say x", "stream": false});
        let oai = generate_to_openai(&raw).unwrap().unwrap();
        assert_eq!(oai["messages"][0]["role"], "user");
        assert_eq!(oai["messages"][0]["content"], "say x");
        assert_eq!(oai["stream"], false);
        assert!(
            oai.get("prompt").is_none(),
            "chat bus carries no raw prompt"
        );
        // template/suffix stay rejected (engine owns the template).
        let templated = json!({"model": "m", "prompt": "x", "template": "..."});
        assert!(generate_to_openai(&templated).unwrap().is_none());
        let suffixed = json!({"model": "m", "prompt": "x", "suffix": "..."});
        assert!(generate_to_openai(&suffixed).unwrap().is_none());
    }

    #[test]
    fn unit__chat_to_openai__user_template_kwargs_beat_derived_think() {
        // Audit H1 pin: user chat_template_kwargs forward 1:1 and WIN
        // over the think-derived pair (explicit beats derived).
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "think": true,
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let (out, _) = chat_to_openai(&req).expect("translate");
        let kw = &out["chat_template_kwargs"];
        assert_eq!(kw["enable_thinking"], json!(false), "user key must win");
        assert_eq!(kw["thinking"], json!(true), "missing key filled from think");

        // Without user kwargs the derived pair lands whole.
        let req2 = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "think": false
        });
        let (out2, _) = chat_to_openai(&req2).expect("translate2");
        assert_eq!(out2["chat_template_kwargs"]["thinking"], json!(false));
        assert_eq!(
            out2["chat_template_kwargs"]["enable_thinking"],
            json!(false)
        );
    }

    #[test]
    fn unit__generate_system_images_think_options() {
        // Full-surface vision shape: system + prompt + images + options.
        // "iVBORw0KGgo" = 12-byte PNG magic prefix.
        let req = json!({
            "model": "m",
            "prompt": "describe",
            "system": "be terse",
            "images": ["iVBORw0KGgo"],
            "think": true,
            "stream": false,
            "options": {"temperature": 0.2, "num_predict": 64, "num_ctx": 8192}
        });
        let oai = generate_to_openai(&req).unwrap().unwrap();
        assert_eq!(oai["messages"].as_array().unwrap().len(), 2);
        assert_eq!(oai["messages"][0]["role"], "system");
        assert_eq!(oai["messages"][0]["content"], "be terse");
        let user = &oai["messages"][1];
        assert_eq!(user["role"], "user");
        let parts = user["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2, "text + image: {parts:?}");
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "describe");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo"
        );
        assert_eq!(oai["chat_template_kwargs"]["thinking"], true);
        assert_eq!(oai["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(oai["temperature"], 0.2);
        assert_eq!(oai["max_tokens"], 64);
        // Empty system is dropped, not an empty system message.
        let no_sys = json!({"model": "m", "prompt": "x", "system": ""});
        let oai2 = generate_to_openai(&no_sys).unwrap().unwrap();
        assert_eq!(oai2["messages"].as_array().unwrap().len(), 1);
        // think:false still forwards the explicit toggle (chat-lane parity).
        let off = json!({"model": "m", "prompt": "x", "think": false});
        let oai3 = generate_to_openai(&off).unwrap().unwrap();
        assert_eq!(oai3["chat_template_kwargs"]["thinking"], false);
        // No think key: nothing injected.
        let bare = json!({"model": "m", "prompt": "x"});
        let oai4 = generate_to_openai(&bare).unwrap().unwrap();
        assert!(oai4.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn unit__generate_image_mime_sniffing() {
        let mimes = [
            ("iVBORw0KGgo", "image/png"),       // \x89PNG
            ("/9j/4AAQ", "image/jpeg"),         // \xff\xd8\xff
            ("R0lGODlh", "image/gif"),          // GIF8
            ("UklGRgAAAABXRUJQ", "image/webp"), // RIFF....WEBP
        ];
        for (b64, mime) in mimes {
            let req = json!({"model": "m", "prompt": "x", "images": [b64]});
            let oai = generate_to_openai(&req)
                .unwrap()
                .unwrap_or_else(|| panic!("{b64} should map to {mime}"));
            let url = oai["messages"][0]["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap();
            assert!(url.starts_with(&format!("data:{mime};base64,")), "{url}");
        }
        // Unrecognized magic fails fast, never guesses a MIME.
        let bad = json!({"model": "m", "prompt": "x", "images": ["AAAAAAAA"]});
        let err = generate_to_openai(&bad).unwrap_err();
        assert!(err.contains("unsupported image format"), "{err}");
        // Garbage (non-base64) fails fast too.
        let garbage = json!({"model": "m", "prompt": "x", "images": ["!!not-b64!!"]});
        assert!(generate_to_openai(&garbage).is_err());
        // Non-string image entries are a shape error.
        let shaped = json!({"model": "m", "prompt": "x", "images": [42]});
        let err2 = generate_to_openai(&shaped).unwrap_err();
        assert!(err2.contains("base64 strings"), "{err2}");
    }

    #[test]
    fn unit__assistant_tool_calls_gain_type_function() {
        // ollama wire shape omits `type` on tool_calls entries; the child
        // rejects them with "Missing tool call type" (live-repro'd via a
        // server-compare harness: every MULTITURN replay 500'd).
        let req = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Compute Mg# for Fo=90"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "compute_geochem", "arguments": {"query": "Mg# Fo=90"}}}
                ]},
                {"role": "tool", "name": "compute_geochem", "content": "Mg# = 90.9"}
            ]
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        let call = &out["messages"][1]["tool_calls"][0];
        assert_eq!(call["type"], "function", "type filled");
        assert_eq!(call["function"]["name"], "compute_geochem");
        // ollama sends `arguments` as a parsed object; the child demands a
        // JSON string - the request translator stringifies it.
        let want_args = json!({"query": "Mg# Fo=90"}).to_string();
        assert_eq!(
            call["function"]["arguments"], want_args,
            "arguments stringified for the child"
        );
        // Explicit type is preserved verbatim (never overwritten), and
        // empty-string type is treated as absent (children reject "").
        let typed = json!({
            "model": "m",
            "messages": [
                {"role": "assistant", "tool_calls": [
                    {"type": "custom", "function": {"name": "f", "arguments": {}}}
                ]},
                {"role": "assistant", "tool_calls": [
                    {"type": "", "function": {"name": "g", "arguments": {}}}
                ]}
            ]
        });
        let (out2, _) = chat_to_openai(&typed).unwrap();
        assert_eq!(out2["messages"][0]["tool_calls"][0]["type"], "custom");
        assert_eq!(out2["messages"][1]["tool_calls"][0]["type"], "function");
        // Messages without tool_calls ride through untouched.
        let (out3, _) = chat_to_openai(&json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(out3["messages"][0]["content"], "hi");
    }

    #[test]
    fn unit__chat_message_images_become_parts() {
        // ollama-style message images[] -> multimodal content parts.
        let req = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "what is this?", "images": ["iVBORw0KGgo"]},
                {"role": "assistant", "content": "a png"},
                {"role": "user", "content": "plain"}
            ]
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        let msgs = out["messages"].as_array().unwrap();
        let parts = msgs[0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo"
        );
        assert!(msgs[0].get("images").is_none(), "ollama field removed");
        assert_eq!(msgs[1]["content"], "a png", "untouched message verbatim");
        assert_eq!(msgs[2]["content"], "plain");
        // Images-only message (empty content): no empty text part.
        let img_only = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "", "images": ["iVBORw0KGgo"]}]
        });
        let (out2, _) = chat_to_openai(&img_only).unwrap();
        let parts2 = out2["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts2.len(), 1);
        assert_eq!(parts2[0]["type"], "image_url");
        // Bad image in a message: hard error, not silent text-only.
        let bad = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x", "images": ["zzz"]}]
        });
        assert!(chat_to_openai(&bad).is_err());
    }

    #[test]
    fn unit__image_data_url__strips_mime_wrapped_base64() {
        // RFC 2045 line-wrapped base64 (python base64.encodebytes, go mime
        // writers): the engine's strict decoder rejects whitespace inside
        // data URLs (live-caught on b10970 - client fixture images 400'd).
        let wrapped = "iVBORw0KGgoAAA\nANSUhEUgAAAAg=\n";
        let url = image_data_url(wrapped).unwrap();
        assert_eq!(url, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAg=");
        // Clean input passes through byte-identical (no rebuild churn).
        assert_eq!(
            image_data_url("iVBORw0KGgo").unwrap(),
            "data:image/png;base64,iVBORw0KGgo"
        );
        // CRLF + spaces are stripped too; garbage still fails loudly.
        assert_eq!(
            image_data_url("iVBORw0KGgo\r\n").unwrap(),
            "data:image/png;base64,iVBORw0KGgo"
        );
        assert!(image_data_url("zzz\nzzz").is_err());
    }

    #[test]
    fn unit__logprobs_mapped_back_in_chat_response() {
        // ollama-parity verifier shape: top-level logprobs array with
        // token/logprob/top_logprobs, cloned 1:1 from the child.
        let openai = json!({
            "choices": [{
                "message": {"content": "hi"},
                "finish_reason": "stop",
                "logprobs": {"content": [
                    {"token": "h", "logprob": -0.1, "top_logprobs": [
                        {"token": "h", "logprob": -0.1}, {"token": "i", "logprob": -2.0}
                    ]}
                ]}
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}
        });
        let v = openai_chat_to_ollama("m", &openai);
        let lp = v["logprobs"].as_array().unwrap();
        assert_eq!(lp.len(), 1);
        assert_eq!(lp[0]["token"], "h");
        assert_eq!(lp[0]["logprob"], -0.1);
        assert_eq!(lp[0]["top_logprobs"].as_array().unwrap().len(), 2);
        // Absent logprobs: key stays absent (native parity).
        let bare = json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}
        });
        assert!(openai_chat_to_ollama("m", &bare).get("logprobs").is_none());
    }

    #[test]
    fn unit__logprobs_mapped_back_in_stream_chunks() {
        let chunk = json!({
            "choices": [{
                "delta": {"content": "h"},
                "logprobs": {"content": [
                    {"token": "h", "logprob": -0.1, "top_logprobs": [
                        {"token": "h", "logprob": -0.1}
                    ]}
                ]}
            }]
        });
        let lines = openai_chunk_to_ollama(&mut ToolCallAccum::default(), "m", &chunk);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["logprobs"][0]["token"], "h");
        assert_eq!(lines[0]["logprobs"][0]["logprob"], -0.1);
        // No logprobs on the chunk: line stays lean.
        let bare = json!({"choices": [{"delta": {"content": "h"}}]});
        let lines2 = openai_chunk_to_ollama(&mut ToolCallAccum::default(), "m", &bare);
        assert_eq!(lines2.len(), 1);
        assert!(lines2[0].get("logprobs").is_none());
    }

    #[test]
    fn unit__generate_response_mappers() {
        // Non-stream: response = assistant content, thinking passthrough.
        let openai = json!({
            "choices": [{
                "message": {"content": "42", "reasoning_content": "thinking..."},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "timings": {"prompt_ms": 100.0, "predicted_ms": 200.0}
        });
        let g = openai_chat_to_generate("m", &openai);
        assert_eq!(g["response"], "42");
        assert_eq!(g["thinking"], "thinking...");
        assert_eq!(g["done"], true);
        assert_eq!(g["done_reason"], "stop");
        assert_eq!(g["prompt_eval_count"], 10);
        assert_eq!(g["eval_count"], 2);
        assert_eq!(g["prompt_eval_duration"], 100_000_000);
        assert_eq!(g["eval_duration"], 200_000_000);
        assert_eq!(g["total_duration"], 300_000_000);
        // Stream chunks: response deltas, empty deltas dropped.
        let chunks = json!({"choices": [{"delta": {"content": "he"}}]});
        let lines = openai_chunk_to_generate("m", &chunks);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["response"], "he");
        assert_eq!(lines[0]["done"], false);
        let think_only = json!({"choices": [{"delta": {"reasoning_content": "hm"}}]});
        let lines2 = openai_chunk_to_generate("m", &think_only);
        assert_eq!(lines2.len(), 1);
        assert_eq!(lines2[0]["thinking"], "hm");
        let empty = json!({"choices": [{"delta": {"content": ""}}]});
        assert_eq!(openai_chunk_to_generate("m", &empty).len(), 0);
        // Final line: counts + done_reason + measured durations.
        let usage = json!({"prompt_tokens": 10, "completion_tokens": 2});
        let fin = ollama_generate_final_chunk("m", Some(&usage), Some("length"), Some(1), Some(2));
        assert_eq!(fin["response"], "");
        assert_eq!(fin["done"], true);
        assert_eq!(fin["done_reason"], "length");
        assert_eq!(fin["eval_count"], 2);
        assert_eq!(fin["eval_duration"], 1);
        assert_eq!(fin["total_duration"], 2);
    }

    #[test]
    fn unit__generate_unknown_option__fails_fast() {
        let bad = json!({"model": "m", "prompt": "x", "options": {"num_batch": 512}});
        let err = generate_to_openai(&bad).unwrap_err();
        assert!(
            err.contains("num_batch"),
            "error names the unknown option: {err}"
        );
        // Supported options still pass through untouched.
        let ok = json!({"model": "m", "prompt": "x", "options": {"temperature": 0.7, "seed": 42}});
        let oai = generate_to_openai(&ok).unwrap().unwrap();
        assert_eq!(oai["temperature"], 0.7);
        assert_eq!(oai["seed"], 42);
    }

    #[test]
    fn unit__ollama_final_chunk__usage_optional() {
        let c = ollama_final_chunk("m", None, Some("length"), None, None);
        assert_eq!(c["done"], true);
        assert_eq!(c["done_reason"], "length");
        assert_eq!(c["eval_count"], 0);
        assert_eq!(c["total_duration"], 0);
        // Measured stream timings ride the final line.
        let timed = ollama_final_chunk("m", None, None, Some(1_500_000), Some(2_500_000));
        assert_eq!(timed["eval_duration"], 1_500_000);
        assert_eq!(timed["total_duration"], 2_500_000);
    }

    #[test]
    fn unit__durations_from_child_timings() {
        // ollama parity: t/s displays read eval_duration/prompt_eval_duration.
        let openai = json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "timings": {"prompt_ms": 100.5, "predicted_ms": 200.25}
        });
        let c = openai_chat_to_ollama("m", &openai);
        assert_eq!(c["eval_count"], 2);
        assert_eq!(c["prompt_eval_duration"], 100_500_000);
        assert_eq!(c["eval_duration"], 200_250_000);
        assert_eq!(c["total_duration"], 300_750_000);
        let g = openai_chat_to_generate("m", &openai);
        assert_eq!(g["response"], "hi");
        assert_eq!(g["eval_duration"], 200_250_000);
        assert_eq!(g["total_duration"], 300_750_000);
        // No timings: keys stay absent, total stays the legacy 0.
        let bare = openai_chat_to_ollama(
            "m",
            &json!({
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            }),
        );
        assert!(bare.get("eval_duration").is_none());
        assert_eq!(bare["total_duration"], 0);
    }

    #[test]
    fn unit__keep_alive_values__accepted_shapes() {
        // keep_alive parsing: number (secs), "-1" (forever), "0" (evict).
        for (raw, expect) in [("-1", -1i64), ("0", 0), ("300", 300)] {
            let v: Value = serde_json::from_str(raw).unwrap();
            let parsed = v
                .as_i64()
                .or_else(|| v.as_str().and_then(|s| s.parse::<i64>().ok()));
            assert_eq!(parsed, Some(expect));
        }
    }

    #[test]
    fn unit__cached_prompt_tokens__present_absent_nested() {
        let full = json!({"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 96}});
        assert_eq!(cached_prompt_tokens(Some(&full)), 96);
        // Absent details / None usage / non-numeric: 0, never a panic.
        assert_eq!(cached_prompt_tokens(Some(&json!({"prompt_tokens": 5}))), 0);
        assert_eq!(cached_prompt_tokens(None), 0);
        assert_eq!(
            cached_prompt_tokens(Some(
                &json!({"prompt_tokens_details": {"cached_tokens": "x"}})
            )),
            0
        );
    }

    #[test]
    fn unit__ollama_final_chunk__cached_count_emitted_only_when_nonzero() {
        let warm = json!({"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 96}, "completion_tokens": 4});
        let v = ollama_final_chunk("m", Some(&warm), Some("stop"), None, None);
        assert_eq!(v["prompt_eval_cached_count"], json!(96));
        assert_eq!(v["prompt_eval_count"], json!(120));
        let cold = json!({"prompt_tokens": 40, "completion_tokens": 4});
        let v2 = ollama_final_chunk("m", Some(&cold), Some("stop"), None, None);
        assert!(v2.get("prompt_eval_cached_count").is_none(), "{v2}");
        let v3 = ollama_final_chunk("m", None, None, None, None);
        assert!(v3.get("prompt_eval_cached_count").is_none(), "{v3}");
    }

    #[test]
    fn unit__openai_chat_to_ollama__cached_count_passthrough() {
        let openai = json!({
            "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 96}, "completion_tokens": 4},
        });
        let v = openai_chat_to_ollama("m", &openai);
        assert_eq!(v["prompt_eval_cached_count"], json!(96));
        assert_eq!(v["prompt_eval_count"], json!(120));
        let cold = json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 4},
        });
        assert!(
            openai_chat_to_ollama("m", &cold)
                .get("prompt_eval_cached_count")
                .is_none()
        );
    }

    #[test]
    fn unit__chat_to_openai__logprobs_passthrough() {
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "top_logprobs": 5,
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        assert_eq!(out["logprobs"], json!(true));
        assert_eq!(out["top_logprobs"], json!(5));
        // top_logprobs without logprobs=true is NOT forwarded (OpenAI
        // requires the flag; forwarding it alone would 400 upstream).
        let req2 = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "top_logprobs": 5,
        });
        let (out2, _) = chat_to_openai(&req2).unwrap();
        assert!(out2.get("logprobs").is_none());
        assert!(out2.get("top_logprobs").is_none());
        // Plain request: nothing added.
        let (out3, _) = chat_to_openai(&json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(out3.get("logprobs").is_none());
    }

    #[test]
    fn unit__chat_to_openai__grammar_passthrough() {
        let gbnf = "root ::= \"yes\" | \"no\"";
        let req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "grammar": gbnf,
        });
        let (out, _) = chat_to_openai(&req).unwrap();
        assert_eq!(out["grammar"], json!(gbnf));
        // Empty grammar = absent (nothing forwarded).
        let req2 = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "grammar": "",
        });
        let (out2, _) = chat_to_openai(&req2).unwrap();
        assert!(out2.get("grammar").is_none());
        // Non-string grammar never forwarded (the sentinel lint 400s it
        // before translate; translate stays defensive).
        let req3 = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "grammar": 42,
        });
        let (out3, _) = chat_to_openai(&req3).unwrap();
        assert!(out3.get("grammar").is_none());
        // Plain request: nothing added.
        let (out4, _) = chat_to_openai(&json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(out4.get("grammar").is_none());
    }

    #[test]
    fn unit__think_splitter__suppresses_whole_block_in_one_delta() {
        let mut sp = ThinkSplitter::new();
        assert_eq!(
            sp.feed("Hello!<think>secret reasoning</think>Bye."),
            "Hello!Bye."
        );
        assert_eq!(sp.finish(), "");
    }

    #[test]
    fn unit__think_splitter__handles_marker_split_across_deltas() {
        // '<th' is ambiguous (could grow into <think>) - held back; the
        // next delta completes the marker and the block is suppressed.
        let mut sp = ThinkSplitter::new();
        assert_eq!(sp.feed("A<th"), "A");
        assert_eq!(sp.feed("ink>x</th"), "");
        assert_eq!(sp.feed("ink>B"), "B");
        assert_eq!(sp.finish(), "");
        // Same for a closing marker split mid-shard.
        let mut sp2 = ThinkSplitter::new();
        assert_eq!(sp2.feed("<think>reasoning</"), "");
        assert_eq!(sp2.feed("think>done"), "done");
        assert_eq!(sp2.finish(), "");
    }

    #[test]
    fn unit__think_splitter__unterminated_think_drops_at_finish() {
        let mut sp = ThinkSplitter::new();
        assert_eq!(sp.feed("ok<think>half a thought, stream cut"), "ok");
        assert_eq!(sp.finish(), "");
    }

    #[test]
    fn unit__think_splitter__partial_marker_tail_ships_literal_at_finish() {
        let mut sp = ThinkSplitter::new();
        // 'hi<' is not a marker prefix... '<' alone IS a prefix of
        // <think> - held at EOS it must ship literally.
        assert_eq!(sp.feed("plain text <"), "plain text ");
        assert_eq!(sp.finish(), "<");
    }

    #[test]
    fn unit__think_splitter__no_think_passthrough_exact() {
        let mut sp = ThinkSplitter::new();
        assert_eq!(
            sp.feed("plain answer, no markers at all"),
            "plain answer, no markers at all"
        );
        assert_eq!(sp.finish(), "");
    }

    #[test]
    fn unit__think_splitter__multiple_blocks_in_one_delta() {
        let mut sp = ThinkSplitter::new();
        assert_eq!(sp.feed("A<think>x</think>B<think>y</think>C"), "ABC");
        assert_eq!(sp.finish(), "");
    }

    #[test]
    fn unit__think_splitter__empty_deltas_are_inert() {
        let mut sp = ThinkSplitter::new();
        assert_eq!(sp.feed(""), "");
        assert_eq!(sp.feed("<think>"), "");
        assert_eq!(sp.feed(""), "");
        assert_eq!(sp.feed("</think>"), "");
        assert_eq!(sp.finish(), "");
    }

    #[test]
    fn unit__think_splitter__every_two_way_split_never_leaks_or_loses() {
        // Characterization sweep: the full open+close pattern fed as
        // TWO deltas at EVERY split point - including every boundary
        // inside both markers - must always yield exactly the outer
        // text, never the markers, never the hidden block.
        let text = "pre<think>hidden</think>post";
        for split in 1..text.len() {
            if !text.is_char_boundary(split) {
                continue;
            }
            let (a, b) = text.split_at(split);
            let mut sp = ThinkSplitter::new();
            let mut emitted = sp.feed(a);
            emitted.push_str(&sp.feed(b));
            emitted.push_str(&sp.finish());
            assert_eq!(emitted, "prepost", "split at byte {split}");
        }
    }

    #[test]
    fn unit__think_splitter__marker_free_text_identity_at_every_split() {
        // Text with no COMPLETE marker - including partial-prefix
        // lookalikes - is literal content at every two-way split: what
        // went in comes out, byte for byte, via feed+finish.
        let text = "a <th <thinkx < b <text </thi end";
        assert!(!text.contains("<think>") && !text.contains("</think>"));
        for split in 0..=text.len() {
            if !text.is_char_boundary(split) {
                continue;
            }
            let (a, b) = text.split_at(split);
            let mut sp = ThinkSplitter::new();
            let mut emitted = sp.feed(a);
            emitted.push_str(&sp.feed(b));
            emitted.push_str(&sp.finish());
            assert_eq!(emitted, text, "split at byte {split}");
        }
    }

    #[test]
    fn unit__suppress_think_text__idempotent_on_clean_text() {
        assert_eq!(suppress_think_text("clean"), "clean");
        assert_eq!(
            suppress_think_text(&suppress_think_text("a<think>b</think>c")),
            "ac"
        );
    }

    #[test]
    fn unit__suppress_raw_think_response__reports_whether_changed() {
        // Clean content on every shape: no change reported, value intact.
        let mut clean = json!({
            "choices": [{"message": {"content": "plain"}}],
            "response": "plain",
            "message": {"content": "plain"},
        });
        assert!(!suppress_raw_think_response(&mut clean));
        assert_eq!(clean["choices"][0]["message"]["content"], json!("plain"));

        // Markers on any shape: change reported per content site.
        let mut marked = json!({
            "choices": [{"message": {"content": "<think>x</think>y"}}],
            "response": "<think>r</think>z",
            "message": {"content": "<think>m</think>n"},
        });
        assert!(suppress_raw_think_response(&mut marked));
        assert_eq!(marked["choices"][0]["message"]["content"], json!("y"));
        assert_eq!(marked["response"], json!("z"));
        assert_eq!(marked["message"]["content"], json!("n"));

        // Partial-marker tails ("<th" at end) are literal text: one-shot
        // feed+finish returns them unchanged - no false positive.
        let mut tail = json!({"choices": [{"message": {"content": "abc<th"}}]});
        assert!(!suppress_raw_think_response(&mut tail));
        assert_eq!(tail["choices"][0]["message"]["content"], json!("abc<th"));
    }

    #[test]
    fn unit__line_buffer__inplace_utf8_matches_lossy_semantics() {
        // Valid multibyte decodes identically to the lossy path.
        let mut lb = LineBuffer::new();
        assert_eq!(lb.feed("héllo ✓ 你好\n".as_bytes()), "héllo ✓ 你好\n");
        // Invalid bytes take the same U+FFFD replacement the lossy
        // decoder produced.
        let mut lb2 = LineBuffer::new();
        assert_eq!(
            lb2.feed(b"bad \xff\xff tail\n"),
            "bad \u{fffd}\u{fffd} tail\n"
        );
    }

    #[test]
    fn unit__suppress_raw_think_response__chat_and_generate_shapes() {
        let mut chat = json!({
            "choices": [{"message": {"role": "assistant", "content": "<think>why</think>answer"}}],
        });
        suppress_raw_think_response(&mut chat);
        assert_eq!(chat["choices"][0]["message"]["content"], json!("answer"));
        // Idempotent: a second pass leaves the clean text untouched.
        suppress_raw_think_response(&mut chat);
        assert_eq!(chat["choices"][0]["message"]["content"], json!("answer"));

        let mut generated = json!({"response": "<think>plan</think>result"});
        suppress_raw_think_response(&mut generated);
        assert_eq!(generated["response"], json!("result"));

        // Ollama chat non-stream shape: top-level message.content.
        let mut ollama_chat =
            json!({"message": {"role": "assistant", "content": "<think>why</think>answer"}});
        suppress_raw_think_response(&mut ollama_chat);
        assert_eq!(ollama_chat["message"]["content"], json!("answer"));
    }

    #[test]
    fn unit__request_think_on__reads_translator_kwargs() {
        let on = json!({"chat_template_kwargs": {"thinking": true, "enable_thinking": true}});
        assert!(request_think_on(on.to_string().as_bytes()));
        let enable_only = json!({"chat_template_kwargs": {"enable_thinking": true}});
        assert!(request_think_on(enable_only.to_string().as_bytes()));
        // Absent or false means the answer should be clean content.
        assert!(!request_think_on(br"{}"));
        let off = json!({"chat_template_kwargs": {"thinking": false, "enable_thinking": false}});
        assert!(!request_think_on(off.to_string().as_bytes()));
        // Garbage bytes are not a think-on request.
        assert!(!request_think_on(b"not json"));
    }

    #[test]
    fn unit__request_asks_thinking__kwargs_top_level_and_effort() {
        // Kwargs dialect (the translator's output shape).
        assert!(request_asks_thinking(
            json!({"chat_template_kwargs": {"thinking": true}})
                .to_string()
                .as_bytes()
        ));
        assert!(!request_asks_thinking(
            json!({"chat_template_kwargs": {"thinking": false}})
                .to_string()
                .as_bytes()
        ));
        assert!(!request_asks_thinking(br"{}"));
        // mistral.rs top-level dialect (set by the think bridge).
        assert!(request_asks_thinking(br#"{"enable_thinking": true}"#));
        assert!(!request_asks_thinking(br#"{"enable_thinking": false}"#));
        // A non-empty reasoning_effort asks for thinking; explicit
        // "off"/"none" is the caller pinning it off.
        assert!(request_asks_thinking(br#"{"reasoning_effort": "high"}"#));
        assert!(!request_asks_thinking(br#"{"reasoning_effort": "off"}"#));
        assert!(!request_asks_thinking(br#"{"reasoning_effort": "none"}"#));
        assert!(!request_asks_thinking(br#"{"reasoning_effort": ""}"#));
        // Unparseable body: fail OPEN (never suppress on a body we could
        // not read - the worst case is a leaked think block, not a
        // mangled answer).
        assert!(request_asks_thinking(b"not json"));
    }

    #[test]
    fn unit__sse_think_filter__plain_stream_passthrough_byte_exact() {
        let mut f = SseThinkFilter::new();
        let raw = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
        assert_eq!(f.feed(raw.as_bytes()), raw.as_bytes());
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_think_filter__marker_free_chunks_skip_parse_byte_exact() {
        // Steady-state decode traffic: content with quotes, code-style
        // comparisons, and tag-ish text - none of it marker-risk. The
        // fast path must return each chunk byte-for-byte and leave the
        // filter inert at finish.
        let mut f = SseThinkFilter::new();
        let frames = [
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a < b and x<y holds\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<div class=\\\"x\\\">\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done.\"},\"finish_reason\":null}]}\n\n",
            "data: [DONE]\n\n",
        ];
        for frame in frames {
            assert_eq!(f.feed(frame.as_bytes()), frame.as_bytes());
        }
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_think_filter__skip_then_marker_chunk_still_relabels() {
        // Fast-path chunks must not poison later marker handling: the
        // splitter map stays empty on skips, and the first real marker
        // chunk still opens (and here never closes) a think block. The
        // think text must leave the content field - and survive, in the
        // reasoning_content field, instead of being swallowed.
        let mut f = SseThinkFilter::new();
        let plain = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n";
        assert_eq!(f.feed(plain.as_bytes()), plain.as_bytes());
        let open = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{THINK_OPEN}secret\"}}}}]}}\n\n"
        );
        let out = f.feed(open.as_bytes());
        let text = String::from_utf8_lossy(&out);
        assert!(
            text.contains("\"content\":\"\""),
            "think text leaves the content field empty: {text}"
        );
        assert!(
            text.contains("\"reasoning_content\":\"secret\""),
            "think text re-labeled as reasoning after skip-prefixed stream: {text}"
        );
        // Inside the block: marker-free chunks must NOT take the skip
        // path (in_think splitters are unsettled) - the re-label holds.
        let mid =
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"still hidden\"}}]}\n\n";
        let out = f.feed(mid.as_bytes());
        let text = String::from_utf8_lossy(&out);
        assert!(
            !text.contains("\"content\":\"still"),
            "in-think text stays out of content: {text}"
        );
        assert!(
            text.contains("\"content\":\"\""),
            "frame shape kept: {text}"
        );
        assert!(
            text.contains("\"reasoning_content\":\"still hidden\""),
            "in-think text re-labeled as reasoning: {text}"
        );
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_think_filter__content_ending_with_lt_takes_full_path() {
        // A trailing `<` in content is a held partial-marker prefix:
        // the chunk carries `"<"` before the closing quote, which the
        // risk scan catches so the buffered pipeline (and its hold)
        // runs exactly as before the fast path existed.
        let mut f = SseThinkFilter::new();
        let part = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"abc<\"}}]}\n\n";
        let out = String::from_utf8_lossy(&f.feed(part.as_bytes())).into_owned();
        assert!(
            out.contains("\"content\":\"abc\"") && !out.contains("abc<"),
            "held `<` deferred out of the frame: {out}"
        );
        let rest = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\">done\"}}]}\n\ndata: [DONE]\n\n";
        let out = f.feed(rest.as_bytes());
        let text = String::from_utf8_lossy(&out);
        assert!(
            text.contains("\"content\":\"<>done\""),
            "held `<` rejoins next delta: {text}"
        );
    }

    #[test]
    fn unit__sse_think_filter__escaped_unicode_takes_full_path() {
        // `\u` escapes could spell `<` as `\u003c` and hide a marker
        // from the byte scan - such chunks must not skip. The parse
        // resolves them to plain text, which passes through verbatim.
        let mut f = SseThinkFilter::new();
        let raw = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\u003cb\\u003e bold \\u003c/b\\u003e\"}}]}\n\n";
        assert_eq!(f.feed(raw.as_bytes()), raw.as_bytes());
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_think_filter__partial_line_chunk_buffers_not_skips() {
        // A chunk not ending on a line boundary must buffer through
        // the full path (skip requires a complete final line), keeping
        // cross-chunk frame reassembly intact.
        let mut f = SseThinkFilter::new();
        assert_eq!(f.feed(b"data: {\"choices\":[{\"index\":0"), b"");
        // The buffered partial reassembles with the tail into complete
        // lines; identity filtering forwards them verbatim.
        let tail = b",\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
        let expect = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
        assert_eq!(f.feed(tail), expect);
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_restamper__rewrites_model_split_across_chunks() {
        let mut f = SseRestamper::new("store-name".to_string());
        // Frame straddles two chunks - the rewrite must survive the split.
        let out = f.feed(b"data: {\"model\": \"/engines/m");
        assert!(out.is_empty(), "incomplete line held: {out:?}");
        let out = String::from_utf8(f.feed(b"odel.gguf\", \"choices\": []}\n\n")).unwrap();
        assert!(
            out.contains("\"model\":\"store-name\""),
            "child id rewritten to caller spelling: {out}"
        );
        assert!(!out.contains("/engines/m"), "child path never ships: {out}");
        assert!(out.ends_with("\n\n"), "frame framing preserved: {out:?}");
    }

    #[test]
    fn unit__sse_restamper__already_target_and_fieldless_verbatim() {
        let mut f = SseRestamper::new("store-name".to_string());
        let hit = "data: {\"model\":\"store-name\",\"choices\": []}\n\n";
        assert_eq!(f.feed(hit.as_bytes()), hit.as_bytes());
        // No model field (gateway-synthetic frames): nothing to rewrite.
        let bare = "data: {\"choices\": []}\n\n";
        assert_eq!(f.feed(bare.as_bytes()), bare.as_bytes());
        // [DONE], comments, and junk data lines stay verbatim.
        let tail = ": comment\ndata: [DONE]\ndata: {{{\n";
        assert_eq!(f.feed(tail.as_bytes()), tail.as_bytes());
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_restamper__finish_ships_partial_line_verbatim() {
        let mut f = SseRestamper::new("store-name".to_string());
        f.feed(b"data: {\"model\": \"trunc");
        // Truncated frame = the child's story; ships untouched.
        assert_eq!(f.finish(), b"data: {\"model\": \"trunc");
        // finish() is a drain - a second call returns empty.
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_restamper__crlf_line_endings_preserved() {
        let mut f = SseRestamper::new("store-name".to_string());
        let out =
            String::from_utf8(f.feed(b"data: {\"model\": \"default\", \"choices\": []}\r\n\r\n"))
                .unwrap();
        assert!(
            out.contains("\"model\":\"store-name\"") && out.ends_with("\r\n\r\n"),
            "CRLF framing preserved: {out:?}"
        );
    }

    #[test]
    fn unit__sse_think_filter__suppresses_think_split_across_chunks() {
        let mut f = SseThinkFilter::new();
        // The think block arrives in three separate SSE chunks.
        let c1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<thi\"}}]}\n\n";
        let c2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nk>secret \"}}]}\n\n";
        let c3 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"</think>ans\"}}]}\n\n";
        let out1 = String::from_utf8(f.feed(c1.as_bytes())).unwrap();
        // c1 ends inside the marker -> text held; the frame re-emits with
        // empty content so framing stays line-faithful.
        assert!(out1.contains("\"content\":\"\""), "held frame: {out1}");
        let out2 = String::from_utf8(f.feed(c2.as_bytes())).unwrap();
        assert!(
            out2.contains("\"content\":\"\""),
            "think-frame content emptied: {out2}"
        );
        assert!(
            out2.contains("\"reasoning_content\":\"secret \""),
            "think text re-labeled as reasoning, not dropped: {out2}"
        );
        let out3 = String::from_utf8(f.feed(c3.as_bytes())).unwrap();
        // The re-labeled chunk still re-emits the frame so framing and
        // finish_reason flow stay line-faithful; the close marker ends
        // the block and the answer tail ships as content.
        assert!(
            out3.contains("\"content\":\"ans\""),
            "answer tail must ship: {out3}"
        );
        assert!(
            !out3.contains("secret"),
            "think text stays out of content after close: {out3}"
        );
        let done = String::from_utf8(f.feed(b"data: [DONE]\n\n")).unwrap();
        assert_eq!(done, "data: [DONE]\n\n");
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_think_filter__done_flushes_held_literal_tail() {
        let mut f = SseThinkFilter::new();
        // Trailing '<' is a potential marker prefix -> held back.
        f.feed(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer<\"}}]}\n\n");
        let out = String::from_utf8(f.feed(b"data: [DONE]\n\n")).unwrap();
        assert!(
            out.contains("\"content\":\"<\""),
            "held literal tail must ship as a synthetic delta before [DONE]: {out}"
        );
        assert!(out.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn unit__sse_think_filter__non_data_and_comments_verbatim() {
        let mut f = SseThinkFilter::new();
        let raw = ": keep-alive comment\ndata: [DONE]\r\n\r\n";
        assert_eq!(f.feed(raw.as_bytes()), raw.as_bytes());
        assert_eq!(f.finish(), b"");
    }

    #[test]
    fn unit__sse_think_filter__multi_choice_independent_and_unparseable_verbatim() {
        let mut f = SseThinkFilter::new();
        // Two choices with independent think state in one frame.
        let frame = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<think>x\"}},{\"index\":1,\"delta\":{\"content\":\"B\"}}]}\n\n";
        let out = String::from_utf8(f.feed(frame.as_bytes())).unwrap();
        assert!(out.contains("\"index\":1"), "choice 1 frame ships: {out}");
        assert!(
            !out.contains("\"index\":0,\"delta\":{\"content\":\"<think>x\"}"),
            "choice 0 think text suppressed: {out}"
        );
        // Unparseable data lines pass through untouched.
        let junk = "data: {{{not json\n\n";
        assert_eq!(f.feed(junk.as_bytes()), junk.as_bytes());
        let fin = String::from_utf8(f.finish()).unwrap();
        // Unterminated think on choice 0 drops at finish; nothing held.
        assert_eq!(fin, "");
    }

    #[test]
    fn unit__sse_think_filter__truncated_thinking_stream_is_not_empty() {
        // The vllm/qwen3 shape: thinking is on inside content (the lane
        // ignores the off-kwargs) and the token budget runs out before
        // the think block closes. Swallowing the think text produced a
        // stream of empty content deltas - to a client (and the
        // contract checker) the model answered nothing. The filter must
        // re-label every think delta as reasoning_content instead.
        let mut f = SseThinkFilter::new();
        let think = |t: &str| {
            format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{t}\"}}}}]}}\n\n")
        };
        let open = format!("{THINK_OPEN}musing about");
        let out1 = String::from_utf8(f.feed(think(&open).as_bytes())).unwrap();
        assert!(
            out1.contains("\"content\":\"\""),
            "marker frame empties content: {out1}"
        );
        assert!(
            out1.contains("\"reasoning_content\":\"musing about\""),
            "think text re-labeled: {out1}"
        );
        let out2 = String::from_utf8(f.feed(think("the answer").as_bytes())).unwrap();
        assert!(
            out2.contains("\"reasoning_content\":\"the answer\""),
            "still inside the block: {out2}"
        );
        // Legal close with no content ever delivered: the client saw a
        // full reasoning stream, not 63 empty frames.
        let done = String::from_utf8(f.feed(b"data: [DONE]\n\n")).unwrap();
        assert_eq!(done, "data: [DONE]\n\n");
    }

    #[test]
    fn unit__sse_think_filter__relabel_merges_with_native_reasoning() {
        // An engine that already splits thinking into reasoning_content
        // AND leaks think-marker text into content (a half-broken
        // template): the re-label must append, never clobber.
        let mut f = SseThinkFilter::new();
        let frame = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"native\",\"content\":\"{THINK_OPEN}leaked\"}}}}]}}\n\n"
        );
        let out = String::from_utf8(f.feed(frame.as_bytes())).unwrap();
        assert!(
            out.contains("\"reasoning_content\":\"nativeleaked\""),
            "native reasoning preserved and leak appended: {out}"
        );
        assert!(
            out.contains("\"content\":\"\""),
            "leaked think text out of content: {out}"
        );
    }

    /// Recursive arbitrary-JSON strategy for the message-transform
    /// properties: null/bool/number/string leaves, nested arrays and
    /// objects up to depth 4.
    fn arb_json() -> impl proptest::strategy::Strategy<Value = serde_json::Value> {
        use proptest::prelude::*;
        let leaf = prop_oneof![
            Just(serde_json::Value::Null),
            any::<bool>().prop_map(serde_json::Value::Bool),
            any::<i64>().prop_map(serde_json::Value::from),
            any::<String>().prop_map(serde_json::Value::String),
        ];
        leaf.prop_recursive(3, 4, 4, |inner| {
            prop_oneof![
                proptest::collection::vec(inner.clone(), 0..4).prop_map(serde_json::Value::Array),
                proptest::collection::vec((any::<String>(), inner), 0..4)
                    .prop_map(|pairs| { serde_json::Value::Object(pairs.into_iter().collect()) }),
            ]
        })
    }

    proptest::proptest! {
        /// Client-supplied base64 is untrusted input: on arbitrary strings
        /// `image_data_url` must stay total (never panic) and every Ok path
        /// must be a well-formed data: URL - known mime, no whitespace in
        /// the payload (the forwarded engine URL would break on it).
        #[test]
        #[allow(non_snake_case)] // unit__ prefix matches the suite convention
        fn unit__image_data_url__arbitrary_input_total_and_clean(s in "\\PC{0,64}") {
            match super::image_data_url(&s) {
                Err(_) => {}
                Ok(url) => {
                    let mimes = ["image/png", "image/jpeg", "image/gif", "image/webp"];
                    let matched = mimes.iter().find_map(|m| url.strip_prefix(&format!("data:{m};base64,")));
                    let (mime, payload) = match matched {
                        Some(p) => (mimes.iter().find(|m| url.contains(&format!("data:{m};"))).copied().unwrap_or(""), p),
                        None => panic!("bad data url shape: {url}"),
                    };
                    prop_assert!(mimes.contains(&mime), "unknown mime: {mime}");
                    prop_assert!(!payload.chars().any(char::is_whitespace), "payload not cleaned");
                }
            }
        }

        /// A valid PNG-magic payload - with arbitrary whitespace woven
        /// through it, as real client encoders emit - must classify as
        /// image/png with the payload equal to the whitespace-stripped
        /// original.
        #[test]
        #[allow(non_snake_case)] // unit__ prefix matches the suite convention
        fn unit__image_data_url__png_with_woven_whitespace_still_png(seed in proptest::arbitrary::any::<u64>()) {
            // "iVBORw0KGgoA" decodes to 89 50 4E 47 ... = PNG magic.
            let png = "iVBORw0KGgoAAAA";
            let mut woven = String::new();
            for (i, c) in png.chars().enumerate() {
                if (seed >> (i % 64)) & 1 == 1 && i > 0 {
                    woven.push(if (seed >> ((i + 3) % 64)) & 1 == 1 { '\n' } else { ' ' });
                }
                woven.push(c);
            }
            let url = super::image_data_url(&woven).expect("woven png must classify");
            prop_assert!(url.starts_with("data:image/png;base64,"));
            let payload = url.trim_start_matches("data:image/png;base64,");
            prop_assert_eq!(payload, png);
        }

        /// Message-image translation is total over arbitrary JSON and
        /// shape-preserving: arrays map 1:1 per message, non-arrays pass
        /// through verbatim. Panics or length changes here corrupt
        /// conversations wholesale.
        #[test]
        #[allow(non_snake_case)] // unit__ prefix matches the suite convention
        fn unit__translate_message_images__total_and_shape_preserving(v in arb_json()) {
            let out = super::translate_message_images(&v).expect("transform must stay total");
            match v {
                Value::Array(msgs) => {
                    let out_list = out.as_array().expect("array input must map to array");
                    prop_assert_eq!(msgs.len(), out_list.len(), "per-message 1:1 mapping");
                }
                other => prop_assert_eq!(out, other, "non-array input passes through verbatim"),
            }
        }
    }
}
