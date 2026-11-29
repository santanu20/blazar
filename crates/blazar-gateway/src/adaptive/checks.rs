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
    /// The answer's number equals the task's mechanically computed
    /// expression value.
    Arithmetic,
    /// The configured verifier endpoint passed the answer.
    Verifier,
}

impl Check {
    /// The receipt's spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Schema => "schema",
            Self::Contract => "contract",
            Self::Arithmetic => "arithmetic",
            Self::Verifier => "verifier",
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
}
