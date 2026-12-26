//! Trusted checks: the only things allowed to reject or replace an
//! answer. Every evaluator reads what the sentinel's shared predicates
//! saw in one buffered answer, so a check can never disagree with the
//! observation layer about the same body.
//!
//! The verifier's evaluator arrives with its HTTP adapter. Until then
//! `Check::Verifier` names the check without judging anything.

use serde_json::Value;

use crate::sentinel::{Code, Inspection, Sentinel};

/// The trusted checks, in receipt order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    /// The answer satisfies the structured output the request asked for.
    Schema,
    /// The answer is complete: not empty, not cut off, and reasoning
    /// that produced an answer.
    Contract,
    /// Every tool call the answer carries names a tool the request
    /// offered and carries arguments that tool's schema accepts.
    ToolArgs,
    /// The answer's number equals the task's mechanically computed
    /// expression value.
    Arithmetic,
    /// The configured verifier endpoint passed the answer.
    Verifier,
    /// The fenced Python code an answer carries ran clean in the
    /// isolated child process.
    Code,
    /// The reasoning chain that produced the answer is coherent
    /// step-wise: it moves instead of repeating itself.
    Steps,
}

impl Check {
    /// The receipt's spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Schema => "schema",
            Self::Contract => "contract",
            Self::ToolArgs => "toolargs",
            Self::Arithmetic => "arithmetic",
            Self::Verifier => "verifier",
            Self::Code => "code",
            Self::Steps => "steps",
        }
    }
}

/// One check's result for one answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// `Some(true)` passed, `Some(false)` failed, `None` when the check
    /// could not judge.
    pub passed: Option<bool>,
    /// What is wrong, specific enough to quote in a repair request;
    /// empty when nothing is.
    pub detail: String,
    /// The check that judged.
    pub source: Check,
}

impl Verdict {
    /// True when the check failed. An unjudged answer is not a failure:
    /// it must never trigger a repair.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.passed == Some(false)
    }

    fn passed_by(check: Check) -> Self {
        Self {
            passed: Some(true),
            detail: String::new(),
            source: check,
        }
    }

    fn failed_by(check: Check, detail: impl Into<String>) -> Self {
        Self {
            passed: Some(false),
            detail: detail.into(),
            source: check,
        }
    }

    fn unjudged_by(check: Check) -> Self {
        Self {
            passed: None,
            detail: String::new(),
            source: check,
        }
    }
}

/// Step-wise verification thresholds: reasoning shorter than this is
/// too little chain to judge, a fragment this short is not a step, and
/// one step repeated this many times is a model stuck in a loop.
const STEPS_MIN_CHARS: usize = 96;
const STEPS_MIN_STEP: usize = 24;
const STEPS_LOOP_REPEATS: usize = 3;

/// Verify the reasoning chain step-wise: split it into steps and fail
/// when one step repeats to the run-length that names a loop - the
/// measured small-model failure mode where reasoning spins without
/// advancing while the answer below it passes every answer-side check.
/// Fenced code blocks are stripped first (repeated code lines are the
/// work, not the reasoning), and a chain too short to split abstains:
/// an unjudged answer is never a failure. Deterministic and zero-call,
/// so the economics ride the stages that already pay for the round.
#[must_use]
pub fn steps(reasoning: &str) -> Verdict {
    let prose = strip_code_fences(reasoning);
    if prose.chars().count() < STEPS_MIN_CHARS {
        return Verdict::unjudged_by(Check::Steps);
    }
    let mut counts: std::collections::HashMap<String, (usize, String)> =
        std::collections::HashMap::new();
    for step in step_fragments(&prose) {
        let normalized = normalize_step(&step);
        let entry = counts.entry(normalized).or_insert((0, step.clone()));
        entry.0 += 1;
    }
    let Some((repeats, step)) = counts
        .values()
        .max_by_key(|(repeats, _)| *repeats)
        .map(|(repeats, step)| (*repeats, step.clone()))
    else {
        return Verdict::unjudged_by(Check::Steps);
    };
    if repeats < STEPS_LOOP_REPEATS {
        return Verdict::passed_by(Check::Steps);
    }
    let quoted: String = step.chars().take(80).collect();
    Verdict::failed_by(
        Check::Steps,
        format!("the reasoning repeats one step {repeats} times without advancing: {quoted}"),
    )
}

/// Split reasoning prose into candidate steps: sentence and line
/// boundaries, keeping only fragments long enough to be a step.
fn step_fragments(prose: &str) -> Vec<String> {
    prose
        .split(['.', '!', '?', '\n', ';'])
        .map(str::trim)
        .filter(|fragment| fragment.chars().count() >= STEPS_MIN_STEP)
        .map(str::to_owned)
        .collect()
}

/// The identity of a step for repeat counting: case, spacing and
/// punctuation-stripped, so a model echoing itself with fresh
/// capitals still counts as the same step.
fn normalize_step(step: &str) -> String {
    let mut normalized = String::with_capacity(step.len());
    let mut pending_space = false;
    for ch in step.chars() {
        if ch.is_alphanumeric() {
            if pending_space && !normalized.is_empty() {
                normalized.push(' ');
            }
            pending_space = false;
            normalized.extend(ch.to_lowercase());
        } else {
            pending_space = true;
        }
    }
    normalized
}

/// Drop fenced code blocks from reasoning: the code a model reasons
/// about is quoted verbatim by design, and repeated code lines are the
/// work, not a stuck chain.
fn strip_code_fences(text: &str) -> String {
    let mut prose = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence {
            prose.push_str(line);
            prose.push('\n');
        }
    }
    prose
}

/// The structured output a request asked for, as the schema check reads
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaRequest<'a> {
    /// `response_format: json_schema`: the answer must validate against
    /// this schema.
    JsonSchema(&'a Value),
    /// `response_format: json_object`: the answer must parse to an object.
    JsonObject,
}

impl<'a> SchemaRequest<'a> {
    /// Read the request off a `response_format` value. Both spellings in
    /// the tree resolve: the `OpenAI` one (`json_schema.schema`) and the
    /// engine child's (`schema`).
    #[must_use]
    pub fn from_response_format(response_format: &'a Value) -> Option<Self> {
        match response_format.get("type").and_then(Value::as_str)? {
            "json_schema" => response_format
                .pointer("/json_schema/schema")
                .or_else(|| response_format.get("schema"))
                .filter(|schema| schema.is_object())
                .map(Self::JsonSchema),
            "json_object" => Some(Self::JsonObject),
            _ => None,
        }
    }
}

/// Schema check. The answer must parse as JSON and then satisfy what the
/// request asked for. An uncompilable schema reads as clean, the
/// sentinel's rule: that is not the answer's fault, and the request-side
/// lint refuses such a schema before inference.
#[must_use]
pub fn schema(sentinel: &Sentinel, request: SchemaRequest<'_>, inspection: &Inspection) -> Verdict {
    let parsed = match serde_json::from_str::<Value>(&inspection.answer) {
        Ok(parsed) => parsed,
        Err(error) => {
            return Verdict::failed_by(
                Check::Schema,
                format!("response is not valid JSON: {error}"),
            );
        }
    };
    match request {
        SchemaRequest::JsonSchema(schema) => match sentinel.schema_check(schema, &parsed) {
            Some(violation) => Verdict::failed_by(Check::Schema, violation),
            None => Verdict::passed_by(Check::Schema),
        },
        SchemaRequest::JsonObject if parsed.is_object() => Verdict::passed_by(Check::Schema),
        SchemaRequest::JsonObject => Verdict::failed_by(
            Check::Schema,
            format!("response is not a JSON object: {}", json_kind(&parsed)),
        ),
    }
}

/// Contract check. The sentinel's predicates come first because their
/// detail is the specific one (it names the token budget a runaway
/// reasoning ate); the bare finish reasons cover what they leave out.
#[must_use]
pub fn contract(inspection: &Inspection) -> Verdict {
    // An error body carries nothing to judge. Without this it would pass:
    // "no choices" is only an empty response under a success status.
    if !(200..300).contains(&inspection.status) {
        return Verdict::failed_by(
            Check::Contract,
            format!("engine answered with HTTP {}", inspection.status),
        );
    }
    let empty_or_unanswered = inspection.detections.iter().find(|detection| {
        matches!(
            detection.code,
            Code::EmptyResponse | Code::ReasoningNoAnswer
        )
    });
    if let Some(detection) = empty_or_unanswered {
        return Verdict::failed_by(Check::Contract, detection.detail.clone());
    }
    match inspection.finish.as_deref() {
        Some("length") => Verdict::failed_by(
            Check::Contract,
            "cut off by the token limit (finish_reason = length)",
        ),
        Some("content_filter") => Verdict::failed_by(
            Check::Contract,
            "withheld by the engine's content filter (finish_reason = content_filter)",
        ),
        _ => Verdict::passed_by(Check::Contract),
    }
}

/// A non-answer is an objective absence: no content at all, or a
/// finish reason that never completed one. Repair rounds treat this
/// class differently from a wrong-but-present answer - the retry
/// re-asks the question rather than correcting a draft.
#[must_use]
pub fn is_non_answer(content: &str, finish: Option<&str>) -> bool {
    content.trim().is_empty() || matches!(finish, Some("length" | "content_filter"))
}

/// A re-ask for a cut-off answer can come back talking about the cutoff
/// itself - "previous response cut off; the gateway reported a length
/// finish reason" (live 2026-12-26, qwen2.5-1.5b-instruct at
/// `max_tokens` 24) - which is a complete sentence, so the contract
/// check alone would let it replace a correct cut-off answer. The
/// markers name the conversation about the previous turn, not the
/// bare technical senses ("a cut-off voltage") that an answer may
/// legitimately use.
const CUTOFF_TALK_MARKERS: [&str; 9] = [
    "previous response",
    "previous candidate",
    "previous answer",
    "was cut off",
    "cut off by the token limit",
    "token limit",
    "finish_reason",
    "finish reason",
    "the gateway",
];

/// Whether a repair answer describes the cutoff instead of answering.
#[must_use]
pub fn describes_the_cutoff(content: &str) -> bool {
    let content = content.to_lowercase();
    CUTOFF_TALK_MARKERS
        .iter()
        .any(|marker| content.contains(marker))
}

/// The tool schemas a request offered, parsed once and consulted for
/// every answer that replies with tool calls. Holds the `OpenAI`
/// function shape the gateway forwards to the engine on every lane
/// (the ollama-compat client shape is translated back after the
/// controller, so the check always reads the engine's own body).
#[derive(Debug, Clone)]
pub struct ToolSchemas {
    entries: Vec<ToolSchema>,
}

#[derive(Debug, Clone)]
struct ToolSchema {
    name: String,
    parameters: Value,
}

impl ToolSchemas {
    /// Parse the request's `tools` array. `None` when the request
    /// offers no recognizable function entries - no check arms.
    #[must_use]
    pub fn from_tools(tools: Option<&Value>) -> Option<Self> {
        let array = tools?.as_array()?;
        let mut entries = Vec::new();
        for tool in array {
            let function = tool.get("function")?;
            let name = function.get("name")?.as_str()?;
            let parameters = function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            entries.push(ToolSchema {
                name: name.to_string(),
                parameters,
            });
        }
        if entries.is_empty() {
            return None;
        }
        Some(Self { entries })
    }

    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<&Value> {
        self.entries
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| &entry.parameters)
    }
}

/// The tool-args check: every tool call the answer carries must name
/// a tool the request offered, and its arguments must parse and pass
/// that tool's parameter schema - the same subset validator the MCP
/// loop applies before it executes a call. An answer with no tool
/// calls passes (the contract check owns non-answers); the check runs
/// on the buffered engine body where tool calls are already complete,
/// before the client could execute anything.
#[must_use]
pub fn tool_args(schemas: &ToolSchemas, body: &Value) -> Verdict {
    let Some(calls) = body
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
    else {
        return Verdict::passed_by(Check::ToolArgs);
    };
    if calls.is_empty() {
        return Verdict::passed_by(Check::ToolArgs);
    }
    for call in calls {
        let name = call
            .pointer("/function/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(parameters) = schemas.lookup(name) else {
            return Verdict::failed_by(
                Check::ToolArgs,
                format!("tool '{name}' is not among the request's tools"),
            );
        };
        let arguments = call
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("");
        let parsed: Value = match serde_json::from_str(arguments) {
            Ok(parsed) => parsed,
            Err(error) => {
                return Verdict::failed_by(
                    Check::ToolArgs,
                    format!("tool '{name}' arguments are not valid JSON: {error}"),
                );
            }
        };
        if let Err(violation) = crate::mcp::validate_args_subset(parameters, &parsed) {
            return Verdict::failed_by(Check::ToolArgs, format!("tool '{name}': {violation}"));
        }
    }
    Verdict::passed_by(Check::ToolArgs)
}

/// The arithmetic check: the answer's number must equal the value the
/// task's own expression computes. An answer that does not reduce to a
/// number stays unjudged (an unjudgeable answer is not a failure), and
/// the failure detail quotes the expression, its value and the answer's
/// number so one repair round converges.
#[must_use]
pub(crate) fn arithmetic(expected: &super::arithmetic::Expected, answer: &str) -> Verdict {
    match super::arithmetic::compare(expected, answer) {
        Some((true, _)) => Verdict::passed_by(Check::Arithmetic),
        Some((false, detail)) => Verdict::failed_by(Check::Arithmetic, detail),
        None => Verdict {
            passed: None,
            detail: String::new(),
            source: Check::Arithmetic,
        },
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// The opening token a schema request's answer continues from when the
/// serving lane's decoder cannot constrain itself to the requested
/// shape (mlx and mistralrs lanes decorate or drift off JSON; the
/// gate lives in the callers). `json_object` roots at an object; a
/// `json_schema` seeds from its root `type` - anything the JSON
/// vocabulary cannot open (`integer`, `string`, missing or exotic
/// roots) declines to seed rather than guess.
#[must_use]
pub fn schema_seed(request: SchemaRequest<'_>) -> Option<String> {
    let root = match request {
        SchemaRequest::JsonObject => "object",
        SchemaRequest::JsonSchema(schema) => {
            let kind = schema.get("type")?;
            match kind {
                Value::String(name) => name.as_str(),
                // A union root (`["object", "null"]`) seeds from its
                // first arm: a null-rooted answer needs no help.
                Value::Array(arms) => arms.iter().find_map(Value::as_str)?,
                _ => return None,
            }
        }
    };
    match root {
        "object" => Some("{".to_string()),
        "array" => Some("[".to_string()),
        _ => None,
    }
}

/// Seed the request with the schema's opening token as a trailing
/// assistant turn, so a decoder that ignores `response_format` still
/// continues from inside the JSON it owes. Idempotent: a seed turn the
/// body already carries (a re-ask built from a seeded request, with
/// repair turns or tool results appended after it) is dropped before
/// the fresh one lands, keeping the seed the last message at
/// generation time. A prior turn whose entire content equals the seed
/// is the seed - a real assistant message that is exactly one opening
/// brace carries nothing to lose. A body without a messages array is
/// left alone; the lane that cannot carry a conversation cannot carry
/// a prefill either.
pub fn apply_schema_prefill(body: &mut Value, seed: &str) {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    messages.retain(|message| {
        !(message.get("role") == Some(&Value::String("assistant".into()))
            && message.get("content") == Some(&Value::String(seed.to_string())))
    });
    messages.push(serde_json::json!({"role": "assistant", "content": seed}));
}

/// Rejoin a prefilled answer: an engine that honored the prefill
/// returns only the continuation, so the seed goes back on the front -
/// but only when it repairs the parse. A continuation that already
/// parses (the model echoed the whole JSON, or answered a new turn
/// after the seed's) and one no prefix can salvage both ship verbatim:
/// the join must fix the answer or leave it alone, never invent one.
/// Returns whether the content changed.
pub fn rejoin_schema_prefill(body: &mut Value, seed: &str) -> bool {
    let Some(choices) = body.get_mut("choices").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut rejoined = false;
    for choice in choices.iter_mut() {
        let Some(content) = choice
            .get_mut("message")
            .and_then(|message| message.get_mut("content"))
            .and_then(|content| content.as_str())
            .map(str::to_string)
        else {
            continue;
        };
        let joined = format!("{seed}{content}");
        let mended = if serde_json::from_str::<Value>(content.trim()).is_ok() {
            continue;
        } else if serde_json::from_str::<Value>(joined.trim()).is_ok() {
            joined
        } else {
            continue;
        };
        if let Some(message) = choice.get_mut("message") {
            message["content"] = Value::String(mended);
            rejoined = true;
        }
    }
    rejoined
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use serde_json::json;

    use super::*;

    fn object_schema() -> Value {
        json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        })
    }

    /// One buffered chat answer, read by a real sentinel.
    fn inspect(body: &Value, status: u16) -> Inspection {
        Sentinel::new(true, 0, None).inspect(
            &crate::sentinel::RequestCtx::default(),
            &serde_json::to_vec(body).expect("body serializes"),
            status,
        )
    }

    fn answer(content: &str, finish: &str) -> Inspection {
        inspect(
            &json!({
                "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]
            }),
            200,
        )
    }

    fn judged(inspection: &Inspection, request: SchemaRequest<'_>) -> Verdict {
        schema(&Sentinel::new(true, 0, None), request, inspection)
    }

    #[test]
    fn unit__schema_seed__opens_the_root_the_schema_declares() {
        assert_eq!(
            schema_seed(SchemaRequest::JsonObject),
            Some("{".to_string()),
            "a json_object demand roots at an object"
        );
        assert_eq!(
            schema_seed(SchemaRequest::JsonSchema(&object_schema())),
            Some("{".to_string())
        );
        let array_root = json!({"type": "array", "items": {"type": "number"}});
        assert_eq!(
            schema_seed(SchemaRequest::JsonSchema(&array_root)),
            Some("[".to_string())
        );
        // A union root seeds from its first arm.
        let union_root = json!({"type": ["object", "null"]});
        assert_eq!(
            schema_seed(SchemaRequest::JsonSchema(&union_root)),
            Some("{".to_string())
        );
        // Roots a brace cannot open decline instead of guessing.
        for unopenable in [
            json!({"type": "string"}),
            json!({"type": ["integer", "null"]}),
            json!({}),
        ] {
            assert_eq!(
                schema_seed(SchemaRequest::JsonSchema(&unopenable)),
                None,
                "no seed for root {unopenable}"
            );
        }
    }

    #[test]
    fn unit__apply_schema_prefill__seeds_the_last_turn_and_reapplies_cleanly() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "Name the city."},
                {"role": "assistant", "content": "Paris, obviously."},
                {"role": "user", "content": "Now as JSON."}
            ]
        });
        apply_schema_prefill(&mut body, "{");
        assert_eq!(
            body["messages"][3],
            json!({"role": "assistant", "content": "{"}),
            "the seed rides as the final turn"
        );
        // A re-ask built from the seeded body gains a repair turn after
        // the old seed; reapplying drops exactly the stale seed and
        // keeps the repair in place, seed still last.
        body["messages"]
            .as_array_mut()
            .expect("messages")
            .push(json!({"role": "user", "content": "The answer must be JSON."}));
        apply_schema_prefill(&mut body, "{");
        let messages = body["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 5, "one stale seed dropped, one fresh added");
        assert_eq!(
            messages.last(),
            Some(&json!({"role": "assistant", "content": "{"}))
        );
        // A body with no conversation to seed is left alone.
        let mut bare = json!({"model": "m"});
        apply_schema_prefill(&mut bare, "{");
        assert_eq!(bare, json!({"model": "m"}));
    }

    #[test]
    fn unit__rejoin_schema_prefill__repairs_only_what_the_seed_fixes() {
        let round = |content: &str| json!({"choices": [{"message": {"role": "assistant", "content": content}}]});
        // A continuation the prefill left open parses once seeded.
        let mut continuation = round("\"city\": \"Paris\"}");
        assert!(rejoin_schema_prefill(&mut continuation, "{"));
        assert_eq!(
            continuation["choices"][0]["message"]["content"],
            json!("{\"city\": \"Paris\"}")
        );
        // A complete echo (the model rewrote the whole object after the
        // seed) is untouched.
        let mut complete = round("{\"city\": \"Paris\"}");
        assert!(!rejoin_schema_prefill(&mut complete, "{"));
        // Prose no prefix can salvage ships verbatim.
        let mut prose = round("The city is Paris, France.");
        assert!(!rejoin_schema_prefill(&mut prose, "{"));
        assert_eq!(
            prose["choices"][0]["message"]["content"],
            json!("The city is Paris, France.")
        );
        // An empty continuation is an empty object once seeded.
        let mut empty = round("");
        assert!(!rejoin_schema_prefill(&mut empty, "{"));
        // Bodies with no choices change nothing.
        let mut bare = json!({"model": "m"});
        assert!(!rejoin_schema_prefill(&mut bare, "{"));
    }

    /// What the sentinel itself says about the answer, straight from its
    /// own probe, so the check can be held to the very same words.
    fn sentinel_detail(inspection: &Inspection, schema: &Value) -> String {
        let parsed = serde_json::from_str::<Value>(&inspection.answer).expect("answer is JSON");
        Sentinel::new(true, 0, None)
            .schema_check(schema, &parsed)
            .expect("the sentinel reports the violation")
    }

    #[test]
    fn unit__check__as_str_is_the_receipt_spelling() {
        assert_eq!(Check::Schema.as_str(), "schema");
        assert_eq!(Check::Contract.as_str(), "contract");
        assert_eq!(Check::Verifier.as_str(), "verifier");
    }

    #[test]
    fn unit__verdict__failed_is_true_only_for_a_failed_check() {
        assert!(!Verdict::passed_by(Check::Schema).failed());
        assert!(Verdict::failed_by(Check::Schema, "off by one").failed());
        // An unjudged answer is neither: it must not trigger a repair.
        assert!(
            !Verdict {
                passed: None,
                detail: String::new(),
                source: Check::Verifier
            }
            .failed()
        );
        assert_eq!(Verdict::passed_by(Check::Schema).detail, "");
        let failed = Verdict::failed_by(Check::Schema, "off by one");
        assert_eq!(
            (failed.detail.as_str(), failed.source),
            ("off by one", Check::Schema)
        );
    }

    #[test]
    fn unit__schema__an_answer_that_satisfies_the_request_passes() {
        let valid = answer(r#"{"city": "Oslo"}"#, "stop");
        assert_eq!(
            judged(&valid, SchemaRequest::JsonSchema(&object_schema())),
            Verdict::passed_by(Check::Schema)
        );
        assert_eq!(
            judged(&valid, SchemaRequest::JsonObject),
            Verdict::passed_by(Check::Schema)
        );
        // Any object passes the json_object request; only a schema looks inside.
        assert!(!judged(&answer("{}", "stop"), SchemaRequest::JsonObject).failed());
    }

    #[test]
    fn unit__schema__a_violation_carries_the_sentinel_detail() {
        // The required property is missing.
        let invalid = answer(r#"{"town": "Oslo"}"#, "stop");
        let verdict = judged(&invalid, SchemaRequest::JsonSchema(&object_schema()));
        assert!(verdict.failed());
        assert_eq!(verdict.source, Check::Schema);
        assert_eq!(
            verdict.detail,
            sentinel_detail(&invalid, &object_schema()),
            "the check quotes the sentinel's own words"
        );
    }

    #[test]
    fn unit__schema__an_answer_that_is_not_json_fails() {
        // The answer is read raw, exactly as the sentinel and the
        // Best-of-N judge read it: a fence around the object still fails.
        for content in [
            "",
            "Sure! The answer is Oslo.",
            "```json\n{\"city\": \"Oslo\"}\n```",
        ] {
            let verdict = judged(&answer(content, "stop"), SchemaRequest::JsonObject);
            assert!(verdict.failed(), "content {content:?}");
            assert_eq!(verdict.source, Check::Schema);
            assert!(
                verdict.detail.starts_with("response is not valid JSON: "),
                "{}",
                verdict.detail
            );
        }
    }

    #[test]
    fn unit__schema__json_object_needs_an_object() {
        for content in [r#"[{"city": "Oslo"}]"#, r#""Oslo""#, "42", "null"] {
            let verdict = judged(&answer(content, "stop"), SchemaRequest::JsonObject);
            assert!(verdict.failed(), "content {content:?}");
            assert!(
                verdict
                    .detail
                    .starts_with("response is not a JSON object: "),
                "{}",
                verdict.detail
            );
        }
        assert_eq!(
            judged(&answer("[1]", "stop"), SchemaRequest::JsonObject).detail,
            "response is not a JSON object: an array"
        );
    }

    #[test]
    fn unit__schema__an_uncompilable_schema_is_not_the_answers_fault() {
        let broken = json!({
            "type": "object",
            "properties": {"city": {"type": "strng"}},
            "required": ["city"]
        });
        // The answer parsed, so only the schema is left to blame. The
        // answer would violate the schema if the schema compiled, which
        // makes "passed" mean exactly "the schema did not compile".
        assert_eq!(
            judged(
                &answer(r#"{"city": 7}"#, "stop"),
                SchemaRequest::JsonSchema(&broken)
            ),
            Verdict::passed_by(Check::Schema),
            "the sentinel's rule: an uncompilable schema reads as clean"
        );
        // A non-JSON answer is the response's own fault, settled before
        // the schema is ever consulted.
        let verdict = judged(
            &answer("plain text, not JSON", "stop"),
            SchemaRequest::JsonSchema(&broken),
        );
        assert!(verdict.failed());
        assert!(
            verdict.detail.starts_with("response is not valid JSON: "),
            "{}",
            verdict.detail
        );
    }

    #[test]
    fn unit__schema_request__reads_both_response_format_spellings() {
        let openai = json!({
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "object"}}
        });
        assert_eq!(
            SchemaRequest::from_response_format(&openai),
            Some(SchemaRequest::JsonSchema(&openai["json_schema"]["schema"]))
        );
        let child = json!({"type": "json_schema", "schema": {"type": "object"}});
        assert_eq!(
            SchemaRequest::from_response_format(&child),
            Some(SchemaRequest::JsonSchema(&child["schema"]))
        );
        let object = json!({"type": "json_object"});
        assert_eq!(
            SchemaRequest::from_response_format(&object),
            Some(SchemaRequest::JsonObject)
        );
        for other in [
            json!({"type": "text"}),
            json!({}),
            json!("json_object"),
            json!({"type": "json_schema", "json_schema": {"name": "city"}}),
            json!({"type": "json_schema", "schema": "not an object"}),
        ] {
            assert_eq!(SchemaRequest::from_response_format(&other), None, "{other}");
        }
    }

    #[test]
    fn unit__contract__a_complete_answer_passes() {
        assert_eq!(
            contract(&answer("Oslo", "stop")),
            Verdict::passed_by(Check::Contract)
        );
        // A tool call is an answer too.
        let tool_call = inspect(
            &json!({"choices": [{"message": {"role": "assistant", "content": null,
                "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
                "finish_reason": "tool_calls"}]}),
            200,
        );
        assert_eq!(contract(&tool_call), Verdict::passed_by(Check::Contract));
    }

    #[test]
    fn unit__contract__an_empty_answer_fails_with_the_sentinel_detail() {
        let verdict = contract(&answer("   ", "stop"));
        assert_eq!(
            verdict,
            Verdict::failed_by(
                Check::Contract,
                "no content, tool calls, or reasoning in the response"
            )
        );
        let no_choices = contract(&inspect(
            &json!({"id": "x", "object": "chat.completion"}),
            200,
        ));
        assert_eq!(
            no_choices,
            Verdict::failed_by(Check::Contract, "response carried no choices")
        );
    }

    #[test]
    fn unit__contract__reasoning_without_an_answer_fails() {
        let reasoning = inspect(
            &json!({"choices": [{"message": {"role": "assistant", "content": "",
                "reasoning_content": "Let me think about this one."},
                "finish_reason": "stop"}]}),
            200,
        );
        let verdict = contract(&reasoning);
        assert_eq!(
            verdict,
            Verdict::failed_by(
                Check::Contract,
                "28 reasoning chars, zero answer content - finish=stop"
            )
        );
    }

    #[test]
    fn unit__contract__truncation_and_filtering_fail_by_finish_reason() {
        assert_eq!(
            contract(&answer("The capital of", "length")),
            Verdict::failed_by(
                Check::Contract,
                "cut off by the token limit (finish_reason = length)"
            )
        );
        assert_eq!(
            contract(&answer("I cannot help with that.", "content_filter")),
            Verdict::failed_by(
                Check::Contract,
                "withheld by the engine's content filter (finish_reason = content_filter)"
            )
        );
        // An empty answer is the more specific finding: it wins over the
        // finish reason the engine reported alongside it.
        assert_eq!(
            contract(&answer("", "content_filter")),
            Verdict::failed_by(
                Check::Contract,
                "no content, tool calls, or reasoning in the response"
            )
        );
    }

    #[test]
    fn unit__is_non_answer__classifies_objective_absence() {
        // Empty content is a non-answer whatever the finish reason.
        assert!(is_non_answer("", None));
        assert!(is_non_answer("   \n  ", Some("stop")));
        // A truncated or withheld answer never completed - retry as a
        // re-ask even when partial content exists.
        assert!(is_non_answer("", Some("length")));
        assert!(is_non_answer("The capital of", Some("length")));
        assert!(is_non_answer("", Some("content_filter")));
        // A present answer is a correction target, not a re-ask.
        assert!(!is_non_answer("42", Some("stop")));
        assert!(!is_non_answer("42", None));
    }

    #[test]
    fn unit__contract__the_specific_detail_wins_over_the_bare_finish_reason() {
        // Reasoning ate the whole budget: the sentinel names it.
        let runaway = inspect(
            &json!({"choices": [{"message": {"role": "assistant", "content": "",
                "reasoning_content": "Still thinking"},
                "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4096}}),
            200,
        );
        let verdict = contract(&runaway);
        assert!(verdict.failed());
        assert!(
            verdict.detail.contains(
                "finish=length at 4096 completion tokens (reasoning consumed the budget)"
            ),
            "{}",
            verdict.detail
        );
    }

    #[test]
    fn unit__contract__an_engine_error_fails_even_with_no_choices() {
        let error = inspect(&json!({"error": {"message": "child crashed"}}), 500);
        assert_eq!(
            contract(&error),
            Verdict::failed_by(Check::Contract, "engine answered with HTTP 500")
        );
        let refused = inspect(&json!({"error": {"message": "bad request"}}), 400);
        assert_eq!(
            contract(&refused),
            Verdict::failed_by(Check::Contract, "engine answered with HTTP 400")
        );
    }

    #[test]
    fn unit__steps__a_chain_that_advances_passes() {
        let chain = "First I read the temperature from the chart.                      Then I convert the units from Celsius to Fahrenheit.                      Finally I compare the result against the boiling point.";
        let verdict = steps(chain);
        assert_eq!(verdict.source, Check::Steps);
        assert_eq!(verdict.passed, Some(true));
        assert!(verdict.detail.is_empty(), "{}", verdict.detail);
    }

    #[test]
    fn unit__steps__a_chain_that_spins_fails_and_names_the_step() {
        let stuck = "First I check the units carefully and find them wrong.                      First I check the units carefully and find them wrong.                      First I check the units carefully and find them wrong.                      The answer is forty two degrees.";
        let verdict = steps(stuck);
        assert_eq!(verdict.source, Check::Steps);
        assert_eq!(verdict.passed, Some(false));
        assert!(
            verdict
                .detail
                .contains("repeats one step 3 times without advancing"),
            "{}",
            verdict.detail
        );
        assert!(
            verdict.detail.contains("First I check the units"),
            "the detail quotes the stuck step: {}",
            verdict.detail
        );
    }

    #[test]
    fn unit__steps__an_echo_with_fresh_capitals_still_counts() {
        let stuck = "compute the sum of the list values. \
                     Compute the sum of the list values! \
                     compute  the sum of the list values; \
                     so the total is ninety.";
        let verdict = steps(stuck);
        assert_eq!(verdict.passed, Some(false), "{}", verdict.detail);
    }

    #[test]
    fn unit__steps__a_short_chain_abstains() {
        let short = "Think. Then answer: yes.";
        assert_eq!(steps(short).passed, None);
        assert_eq!(steps("").passed, None);
    }

    #[test]
    fn unit__steps__code_fences_are_not_the_chain() {
        // The same three code lines in every block are the work, not a
        // loop; the prose between them is what gets judged.
        let code_reasoning = "I will write the helper twice for clarity. \
             ```python \
             total = sum(values) \
             total = sum(values) \
             total = sum(values) \
             ``` \
             ```python \
             total = sum(values) \
             total = sum(values) \
             total = sum(values) \
             ``` \
             ```python \
             total = sum(values) \
             total = sum(values) \
             total = sum(values) \
             ``` \
             With the helper in place, apply it to the input list and \
             report the total, then check it against the hand count.";
        let verdict = steps(code_reasoning);
        assert_eq!(verdict.passed, Some(true), "{}", verdict.detail);
    }

    /// A tools array in the `OpenAI` function shape, with one nested
    /// schema (the BOOK shape the live battery's T9 exercises).
    fn book_tools() -> Value {
        json!([
            {"type": "function", "function": {
                "name": "book",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "country": {"type": "string"}
                            },
                            "required": ["city", "country"]
                        },
                        "passengers": {"type": "integer"},
                        "class": {"type": "string", "enum": ["economy", "business"]}
                    },
                    "required": ["origin", "passengers"]
                }
            }}
        ])
    }

    fn called(name: &str, arguments: &str) -> Value {
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": name, "arguments": arguments}}
                    ]
                }
            }]
        })
    }

    fn schemas_of(tools: &Value) -> ToolSchemas {
        ToolSchemas::from_tools(Some(tools)).expect("recognizable function entries")
    }

    #[test]
    fn unit__tool_args__matrix() {
        let tools = book_tools();
        let schemas = schemas_of(&tools);

        // A call the schema accepts passes.
        let verdict = tool_args(
            &schemas,
            &called(
                "book",
                r#"{"origin": {"city": "Lisbon", "country": "Portugal"}, "passengers": 3, "class": "economy"}"#,
            ),
        );
        assert_eq!(verdict.passed, Some(true), "{}", verdict.detail);
        assert_eq!(verdict.source, Check::ToolArgs);
        assert_eq!(verdict.source.as_str(), "toolargs");

        // An answer with no tool calls passes: the contract check owns
        // non-answers, and a plain prose answer is not this check's.
        let prose =
            json!({"choices": [{"message": {"role": "assistant", "content": "No call needed."}}]});
        assert_eq!(tool_args(&schemas, &prose).passed, Some(true));
        let empty = json!({"choices": [{"message": {"role": "assistant", "tool_calls": []}}]});
        assert_eq!(tool_args(&schemas, &empty).passed, Some(true));

        // A tool the request never offered.
        let verdict = tool_args(&schemas, &called("search", "{}"));
        assert_eq!(verdict.passed, Some(false));
        assert!(verdict.detail.contains("not among the request's tools"));

        // Arguments that do not parse as JSON.
        let verdict = tool_args(&schemas, &called("book", r#"{"passengers": }"#));
        assert_eq!(verdict.passed, Some(false));
        assert!(verdict.detail.contains("not valid JSON"));

        // A required argument the call omits.
        let verdict = tool_args(&schemas, &called("book", r#"{"passengers": 2}"#));
        assert_eq!(verdict.passed, Some(false));
        assert!(verdict.detail.contains("missing required argument"));

        // A nested violation: the origin object exists but drops the
        // country the inner schema requires.
        let verdict = tool_args(
            &schemas,
            &called("book", r#"{"origin": {"city": "Lisbon"}, "passengers": 2}"#),
        );
        assert_eq!(verdict.passed, Some(false));
        assert!(
            verdict.detail.contains("missing required argument")
                && verdict.detail.contains("country"),
            "nested violation names the missing key: {}",
            verdict.detail
        );

        // An enum the schema does not offer.
        let verdict = tool_args(
            &schemas,
            &called(
                "book",
                r#"{"origin": {"city": "Lisbon", "country": "Portugal"}, "passengers": 2, "class": "first"}"#,
            ),
        );
        assert_eq!(verdict.passed, Some(false));
        assert!(verdict.detail.contains("class"));
    }

    #[test]
    fn unit__tool_schemas__from_tools_shapes() {
        // None when the request carries no tools at all.
        assert!(ToolSchemas::from_tools(None).is_none());
        assert!(ToolSchemas::from_tools(Some(&json!([]))).is_none());
        // None when the entries are not function definitions.
        assert!(ToolSchemas::from_tools(Some(&json!([{"type": "web_search"}]))).is_none());
        // A function without parameters still validates its arguments
        // against an empty schema (the subset validator's call shape).
        let tools = json!([
            {"type": "function", "function": {"name": "ping"}},
            {"type": "function", "function": {"name": "echo", "parameters": {"type": "object"}}}
        ]);
        let schemas = schemas_of(&tools);
        assert!(schemas.lookup("ping").is_some());
        assert!(schemas.lookup("echo").is_some());
        assert!(schemas.lookup("missing").is_none());
    }

    #[test]
    fn unit__describes_the_cutoff__reads_the_live_meta_answers_only() {
        let meta = [
            "Previous response cut off; gateway reported \"length\" finish reason.",
            "The previous candidate was cut off by the token limit.",
            "I cannot continue: the gateway's check reported a finish_reason of length.",
        ];
        for answer in meta {
            assert!(
                describes_the_cutoff(answer),
                "a repair that talks about the cutoff must not replace the first answer: {answer}"
            );
        }
        let answers = [
            "A binary search tree keeps its keys ordered, so each lookup halves the range.",
            "A diode conducts only above its cut-off voltage of about 0.7 V.",
            "HTTP status 404 means the requested resource was not found on the server.",
        ];
        for answer in answers {
            assert!(
                !describes_the_cutoff(answer),
                "a real answer must stay eligible to replace the cut-off one: {answer}"
            );
        }
    }
}
