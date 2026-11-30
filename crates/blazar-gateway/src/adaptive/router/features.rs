//! Request features the router routes on. None of them judges an
//! answer: they describe what the caller asked for, so a plan can be
//! drawn before the first model call.

use serde_json::Value;

/// Structured output a request asks for. Routing only: the schema
/// itself stays in the request body for the checks to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuredOutput {
    /// No `response_format`: free-form text.
    Plain,
    /// `response_format: json_object`.
    JsonObject,
    /// `response_format: json_schema`.
    JsonSchema,
}

/// A user turn longer than this is a document to work through, not a
/// question to reason about.
pub const REASONING_MAX_USER_CHARS: usize = 4_000;

const QUESTION_MARKS: [char; 2] = ['?', '\u{ff1f}'];
/// Operators that count as arithmetic once a digit sits beside them, so
/// a hyphenated word or a slash in a path does not.
const ARITHMETIC_OPERATORS: [char; 9] = ['+', '-', '*', '/', '%', '^', '=', '\u{d7}', '\u{f7}'];
/// Comparison words, matched case-insensitively on whole words.
const COMPARISON_WORDS: [&str; 23] = [
    "more", "less", "fewer", "greater", "larger", "smaller", "bigger", "higher", "lower",
    "earlier", "later", "longer", "shorter", "faster", "slower", "better", "worse", "best",
    "worst", "most", "least", "minimum", "maximum",
];

/// What one chat request asks for, read off its OpenAI-format body.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // a request's shape is a row of flags by nature
pub struct RequestFeatures {
    /// The caller wants a stream.
    pub stream: bool,
    /// The request carries at least one tool definition.
    pub caller_tools: bool,
    /// Structured output the request asks for.
    pub structured_output: StructuredOutput,
    /// Completions asked for. `1` when `n` is absent or null, `0` when
    /// the field is not a positive integer, so the router keeps a
    /// request it cannot read on the legacy path.
    pub n: u64,
    /// The request's `seed`, when it is an integer.
    pub seed: Option<i64>,
    /// The request's `temperature`, when it is a number.
    pub temperature: Option<f64>,
    /// Prompt size figure: the UPPER bound of the same token bracket the
    /// prompt-fit preflight uses (tool definitions included), so "does it
    /// fit" has one answer in the gateway - and the router's answer stays
    /// safe when the real count lands at the top of the bracket. Never
    /// below one: an empty body is still at least one token to an engine.
    pub prompt_tokens: u64,
    /// Characters of the last user turn.
    pub last_user_turn_chars: usize,
    /// The last user turn is a bare arithmetic ask, so its one right
    /// answer is mechanically computable and the deterministic check
    /// can judge it. Only plain free-text asks arm: a structured-output
    /// request is judged by its published schema instead.
    pub computable_answer: bool,
    /// The last user turn looks like a question or a computation: no
    /// tools, no schema, at most [`REASONING_MAX_USER_CHARS`] characters,
    /// and a question mark, an arithmetic operator or a comparison word.
    pub reasoning_like: bool,
}

impl RequestFeatures {
    /// True when the request asks for structured output, which the
    /// schema check can judge.
    #[must_use]
    pub fn schema_requested(&self) -> bool {
        self.structured_output != StructuredOutput::Plain
    }
}

/// Read the routing features off an OpenAI-format chat body.
#[must_use]
pub fn inspect(body: &Value) -> RequestFeatures {
    let caller_tools = has_caller_tools(body);
    let structured_output = structured_output(body);
    let last_user_turn = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| last_user_texts(messages));
    let last_user_turn_chars: usize = last_user_turn
        .iter()
        .flatten()
        .map(|text| text.chars().count())
        .sum();
    let reasoning_like = !caller_tools
        && structured_output == StructuredOutput::Plain
        && last_user_turn_chars <= REASONING_MAX_USER_CHARS
        && last_user_turn
            .as_ref()
            .is_some_and(|texts| texts.iter().any(|text| looks_like_reasoning(text)));
    let computable_answer = structured_output == StructuredOutput::Plain
        && last_user_turn.is_some_and(|texts| {
            crate::adaptive::arithmetic::expected_answer(&texts.join("\n")).is_some()
        });
    RequestFeatures {
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        caller_tools,
        structured_output,
        n: completion_count(body),
        seed: body.get("seed").and_then(Value::as_i64),
        temperature: body.get("temperature").and_then(Value::as_f64),
        prompt_tokens: crate::preflight::prompt_token_bounds(body).1.max(1),
        last_user_turn_chars,
        reasoning_like,
        computable_answer,
    }
}

fn has_caller_tools(body: &Value) -> bool {
    body.get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
}

fn structured_output(body: &Value) -> StructuredOutput {
    match body
        .pointer("/response_format/type")
        .and_then(Value::as_str)
    {
        Some("json_schema") => StructuredOutput::JsonSchema,
        Some("json_object") => StructuredOutput::JsonObject,
        _ => StructuredOutput::Plain,
    }
}

fn completion_count(body: &Value) -> u64 {
    match body.get("n") {
        None | Some(Value::Null) => 1,
        Some(value) => value.as_u64().filter(|n| *n > 0).unwrap_or(0),
    }
}

/// The text of the last user turn: its string content, or the `text` of
/// its text parts. `None` when the request has no user turn at all.
fn last_user_texts(messages: &[Value]) -> Option<Vec<&str>> {
    let turn = messages
        .iter()
        .rev()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))?;
    match turn.get("content") {
        Some(Value::String(text)) => Some(vec![text.as_str()]),
        Some(Value::Array(parts)) => Some(
            parts
                .iter()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect(),
        ),
        _ => Some(Vec::new()),
    }
}

fn looks_like_reasoning(text: &str) -> bool {
    text.chars().any(|c| QUESTION_MARKS.contains(&c))
        || has_arithmetic_operator(text)
        || has_comparison_word(text)
}

fn has_arithmetic_operator(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    (0..chars.len()).any(|at| {
        ARITHMETIC_OPERATORS.contains(&chars[at])
            && (digit_before(&chars, at) || digit_after(&chars, at))
    })
}

/// A digit immediately left of `at`, with any run of spaces skipped.
fn digit_before(chars: &[char], at: usize) -> bool {
    chars[..at]
        .iter()
        .rev()
        .find(|c| !c.is_whitespace())
        .is_some_and(char::is_ascii_digit)
}

/// A digit immediately right of `at`, with any run of spaces skipped.
fn digit_after(chars: &[char], at: usize) -> bool {
    chars[at + 1..]
        .iter()
        .find(|c| !c.is_whitespace())
        .is_some_and(char::is_ascii_digit)
}

fn has_comparison_word(text: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric()).any(|word| {
        COMPARISON_WORDS
            .iter()
            .any(|known| word.eq_ignore_ascii_case(known))
    })
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;
    use serde_json::json;

    fn nearly(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12
    }

    #[test]
    fn unit__inspect__reads_the_sampling_and_shape_fields() {
        let features = inspect(&json!({
            "stream": true,
            "n": 3,
            "seed": -7,
            "temperature": 0.7,
            "messages": [{"role": "user", "content": "Write a haiku."}]
        }));
        assert!(features.stream);
        assert_eq!(features.n, 3);
        assert_eq!(features.seed, Some(-7));
        assert!(
            features
                .temperature
                .is_some_and(|temperature| nearly(temperature, 0.7))
        );
        // Everything absent: the OpenAI defaults, one completion, no seed.
        let bare = inspect(&json!({"messages": []}));
        assert!(!bare.stream);
        assert_eq!(bare.n, 1);
        assert_eq!(bare.seed, None);
        assert_eq!(bare.temperature, None);
    }

    #[test]
    fn unit__inspect__completion_count_is_one_when_absent_and_zero_when_unreadable() {
        for body in [json!({}), json!({"n": null}), json!({"n": 1})] {
            assert_eq!(inspect(&body).n, 1, "body {body}");
        }
        // A shape the router cannot read stays off the adaptive path.
        for body in [
            json!({"n": 0}),
            json!({"n": -1}),
            json!({"n": 2.5}),
            json!({"n": "2"}),
        ] {
            assert_eq!(inspect(&body).n, 0, "body {body}");
        }
    }

    #[test]
    fn unit__inspect__caller_tools_need_a_non_empty_array() {
        let tool = json!({"type": "function", "function": {"name": "f"}});
        for body in [
            json!({}),
            json!({"tools": []}),
            json!({"tools": "f"}),
            json!({"tools": null}),
        ] {
            assert!(!inspect(&body).caller_tools, "body {body}");
        }
        assert!(inspect(&json!({"tools": [tool]})).caller_tools);
    }

    #[test]
    fn unit__inspect__structured_output_follows_the_response_format_type() {
        for (response_format, expected) in [
            (json!({"type": "text"}), StructuredOutput::Plain),
            (
                json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {}}}),
                StructuredOutput::JsonSchema,
            ),
            (
                json!({"type": "json_schema", "schema": {}}),
                StructuredOutput::JsonSchema,
            ),
            (json!({"type": "json_object"}), StructuredOutput::JsonObject),
        ] {
            let features = inspect(&json!({"response_format": response_format}));
            assert_eq!(features.structured_output, expected, "{response_format}");
            assert_eq!(
                features.schema_requested(),
                expected != StructuredOutput::Plain
            );
        }
        assert!(!inspect(&json!({})).schema_requested());
    }

    #[test]
    fn unit__inspect__prompt_tokens_share_the_preflight_estimator() {
        let body = json!({"messages": [{"role": "user", "content": "abcd"}]});
        // "user" + "abcd" = 8 letters: the preflight bracket is (2, 6)
        // tokens by class priors, and the router carries the upper bound
        // so its fit check holds even at the worst count.
        assert_eq!(inspect(&body).prompt_tokens, 6);
        assert_eq!(
            inspect(&body).prompt_tokens,
            crate::preflight::prompt_token_bounds(&body).1
        );
        assert_eq!(inspect(&json!({})).prompt_tokens, 1, "never below one");
    }

    #[test]
    fn unit__inspect__last_user_turn_reads_strings_and_text_parts() {
        let string_turn = inspect(&json!({"messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second turn"}
        ]}));
        assert_eq!(string_turn.last_user_turn_chars, 11);
        let parts_turn = inspect(&json!({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "hello "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                {"type": "text", "text": "world"}
            ]}
        ]}));
        assert_eq!(parts_turn.last_user_turn_chars, 11);
        let image_only = inspect(&json!({"messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
        ]}));
        assert_eq!(image_only.last_user_turn_chars, 0);
        for body in [
            json!({}),
            json!({"messages": [{"role": "system", "content": "x"}]}),
            json!({"messages": [{"role": "user"}]}),
        ] {
            assert_eq!(inspect(&body).last_user_turn_chars, 0, "body {body}");
        }
    }

    #[test]
    fn unit__inspect__reasoning_like_needs_a_short_plain_turn() {
        let at_limit = format!("{}?", "x".repeat(REASONING_MAX_USER_CHARS - 1));
        let over_limit = format!("{}?", "x".repeat(REASONING_MAX_USER_CHARS));
        let ask = |content: String| json!({"messages": [{"role": "user", "content": content}]});
        assert!(
            inspect(&ask(at_limit)).reasoning_like,
            "exactly at the limit"
        );
        assert!(
            !inspect(&ask(over_limit)).reasoning_like,
            "one character over the limit"
        );
        // Tools or a schema take the request out of the reasoning shape,
        // however question-like the text is.
        let tool = json!({"type": "function", "function": {"name": "f"}});
        let with_tools =
            json!({"tools": [tool], "messages": [{"role": "user", "content": "Why 1 + 1?"}]});
        assert!(!inspect(&with_tools).reasoning_like);
        let with_schema = json!({
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Why 1 + 1?"}]
        });
        assert!(!inspect(&with_schema).reasoning_like);
    }

    #[test]
    fn unit__inspect__reasoning_like_matches_its_three_signals() {
        let asks = |content: &str| {
            inspect(&json!({"messages": [{"role": "user", "content": content}]})).reasoning_like
        };
        for content in [
            "What is the capital of France?",
            "3 \u{52a0} 4 \u{7b49}\u{4e8e}\u{591a}\u{5c11}\u{ff1f}",
            "Compute 2 + 2.",
            "Take 15% of 80.",
            "Given x = 5, proceed.",
            "Pick the smaller option.",
            "Which option is LARGER here",
            "Find the MINIMUM of the set.",
        ] {
            assert!(asks(content), "must read as reasoning-like: {content:?}");
        }
        for content in [
            "Write a haiku about the sea.",
            "Rewrite the state-of-the-art summary. Keep the and/or phrasing.",
            "Open docs/readme.md and fix the path a/b.",
            "Bump to version 2.0.1 and rebuild.",
            "Handle the utmost care with the utmost tool.",
        ] {
            assert!(
                !asks(content),
                "must not read as reasoning-like: {content:?}"
            );
        }
    }
}
