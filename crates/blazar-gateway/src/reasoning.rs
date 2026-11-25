//! Answer agreement for adaptive inference.
//!
//! Nothing in this module decides what the right answer is. A requested
//! JSON Schema is the only trusted check; agreement between normalized
//! answers is a self-consistency signal, never proof of correctness.

use std::cmp::Reverse;
use std::collections::HashMap;

use serde_json::Value;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CandidateDecision {
    pub(crate) winner_index: usize,
    pub(crate) agreement: usize,
    pub(crate) candidates: usize,
    pub(crate) answer_hash: Option<u64>,
    pub(crate) vote_tallies: Vec<(u64, usize)>,
    pub(crate) verifier: &'static str,
}

/// Select a candidate by HTTP success, schema validity, completion,
/// non-empty content and then answer agreement. Consensus is only a
/// tie-breaker / confidence signal; it is never described as factual
/// verification.
pub(crate) fn pick_candidate(
    sentinel: &crate::sentinel::Sentinel,
    candidates: &[(u16, Value)],
    schema: Option<&Value>,
) -> CandidateDecision {
    let answer_keys: Vec<Option<String>> = candidates
        .iter()
        .map(|(_, body)| response_content(body).and_then(normalize_answer))
        .collect();
    let mut counts = HashMap::<String, usize>::new();
    for key in answer_keys.iter().flatten() {
        *counts.entry(key.clone()).or_default() += 1;
    }

    let score = |index: usize| {
        let (status, body) = &candidates[index];
        let http_success = (200..300).contains(status);
        let schema_valid = schema.is_none_or(|schema| {
            response_content(body)
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
                .is_some_and(|instance| sentinel.schema_check(schema, &instance).is_none())
        });
        let finish_reason = body
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str);
        let complete = matches!(finish_reason, Some("stop" | "content_filter") | None);
        let non_empty = response_content(body).is_some_and(|text| !text.trim().is_empty());
        let votes = answer_keys[index]
            .as_ref()
            .and_then(|key| counts.get(key))
            .copied()
            .unwrap_or(0);
        (
            u8::from(http_success),
            u8::from(schema_valid),
            u8::from(complete),
            u8::from(non_empty),
            votes,
            Reverse(index),
        )
    };

    let winner_index = (0..candidates.len())
        .max_by_key(|index| score(*index))
        .unwrap_or(0);
    let winning_key = answer_keys.get(winner_index).and_then(Option::as_ref);
    let agreement = winning_key
        .and_then(|key| counts.get(key))
        .copied()
        .unwrap_or(0);
    let verifier = if schema.is_some() {
        "json_schema+consensus"
    } else {
        "answer_consensus"
    };

    let mut vote_tallies: Vec<(u64, usize)> = counts
        .iter()
        .map(|(answer, count)| (stable_hash(answer), *count))
        .collect();
    vote_tallies.sort_unstable_by_key(|(hash, _)| *hash);

    CandidateDecision {
        winner_index,
        agreement,
        candidates: candidates.len(),
        answer_hash: winning_key.map(|key| stable_hash(key)),
        vote_tallies,
        verifier,
    }
}

/// Extract a final-answer span without treating arbitrary chain-of-thought
/// text as an answer. If no explicit marker is present, the last non-empty
/// line is the bounded fallback.
pub(crate) fn answer_text(content: &str) -> Option<String> {
    if content.len() > 16_384 {
        return None;
    }
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(start) = trimmed.rfind("\\boxed{") {
        let after = &trimmed[start + "\\boxed{".len()..];
        let mut depth = 1usize;
        for (index, ch) in after.char_indices() {
            match ch {
                '{' => depth = depth.saturating_add(1),
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(after[..index].trim().to_string());
                    }
                }
                _ => {}
            }
        }
    }

    let lower = trimmed.to_ascii_lowercase();
    for marker in ["####", "final answer:", "answer:", "result:"] {
        if let Some(index) = lower.rfind(marker) {
            let start = index + marker.len();
            let rest = trimmed[start..].trim();
            if !rest.is_empty() {
                return Some(rest.lines().next().unwrap_or(rest).trim().to_string());
            }
        }
    }

    trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

pub(crate) fn answer_hash(content: &str) -> Option<u64> {
    answer_text(content)
        .and_then(|answer| normalize_answer(&answer))
        .map(|answer| stable_hash(&answer))
}

fn response_content(body: &Value) -> Option<&str> {
    body.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
}

/// Map an answer to a key that is equal for two spellings of the same
/// answer. A bare number becomes `number:<value>`, with or without digit
/// groups; anything else becomes `text:` plus its lowercase alphanumeric
/// characters.
fn normalize_answer(content: &str) -> Option<String> {
    let answer = answer_text(content)?;
    let answer = answer
        .trim()
        .trim_matches(|ch: char| matches!(ch, '`' | '$' | '.' | '!' | '?' | ';' | ','));
    if answer.is_empty() {
        return None;
    }
    if let Some(number) = parse_number_literal(answer) {
        return Some(format!("number:{}", format_number(number)));
    }

    let mut normalized = String::new();
    let mut previous_space = true;
    for ch in answer.chars().flat_map(char::to_lowercase) {
        if ch.is_alphanumeric() {
            normalized.push(ch);
            previous_space = false;
        } else if !previous_space {
            normalized.push(' ');
            previous_space = true;
        }
    }
    let normalized = normalized.trim();
    (!normalized.is_empty()).then(|| format!("text:{normalized}"))
}

/// Parse a bare decimal number such as `42`, `-1.5`, `1,000` or `1 000 000`.
/// Digit-group separators are dropped so the grouped and ungrouped
/// spellings of one number compare equal.
///
/// Only the thousands convention counts as grouping. A separator that is
/// not followed by exactly three digits is something else (the decimal
/// comma in `1,5`), so the text is not a number and `None` is returned.
/// Operators, exponents and units are not numbers either: an answer is
/// compared as written, never evaluated.
fn parse_number_literal(text: &str) -> Option<f64> {
    let text = text.trim();
    let (negative, body) = match text.strip_prefix('-') {
        Some(body) => (true, body),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let is_group_separator = |ch: char| matches!(ch, ',' | '_' | ' ' | '\u{a0}' | '\u{202f}');
    let (integer_part, fraction) = match body.split_once('.') {
        Some((integer_part, fraction)) => (integer_part, Some(fraction)),
        None => (body, None),
    };

    let mut groups = integer_part.split(is_group_separator);
    let leading = groups.next()?;
    if leading.is_empty() || !leading.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let mut digits = String::with_capacity(body.len());
    digits.push_str(leading);
    for group in groups {
        if group.len() != 3 || !group.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        digits.push_str(group);
    }
    if let Some(fraction) = fraction {
        if fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        digits.push('.');
        digits.push_str(fraction);
    }
    let magnitude = digits
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())?;
    Some(if negative { -magnitude } else { magnitude })
}

fn stable_hash(text: &str) -> u64 {
    // FNV-1a is used only as a request-local answer-key fingerprint in a
    // response receipt. It is not an authentication or integrity primitive.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn format_number(value: f64) -> String {
    if value.fract().abs() < 1.0e-10 {
        format!("{value:.0}")
    } else {
        format!("{value:.10}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]
    use super::*;
    use serde_json::json;

    fn candidate(content: &str) -> (u16, Value) {
        (
            200,
            json!({"choices":[{"message":{"content":content},"finish_reason":"stop"}]}),
        )
    }

    #[test]
    fn unit__answer_text__prefers_boxed_and_final_answer_markers() {
        assert_eq!(answer_text("work\n\\boxed{42}"), Some("42".into()));
        assert_eq!(
            answer_text("derivation\nFinal answer: 17."),
            Some("17.".into())
        );
    }

    #[test]
    fn unit__answer_hash__normalizes_equivalent_numeric_answers() {
        assert_eq!(
            answer_hash("Final answer: 267."),
            answer_hash("\\boxed{267}")
        );
    }

    #[test]
    fn unit__normalize_answer__grouped_numbers_compare_equal() {
        for (grouped, plain) in [
            ("1,000", "1000"),
            ("1 000 000", "1000000"),
            ("-1,000.50", "-1000.5"),
            ("Final answer: $1,000.", "1000"),
        ] {
            assert_eq!(
                normalize_answer(grouped),
                normalize_answer(plain),
                "{grouped:?}"
            );
            assert_eq!(answer_hash(grouped), answer_hash(plain), "{grouped:?}");
        }
        assert_eq!(normalize_answer("1,000"), Some("number:1000".into()));
    }

    #[test]
    fn unit__normalize_answer__answers_are_compared_as_written() {
        // A separator that is not a thousands group is not dropped, and
        // nothing is evaluated: neither spelling is a bare number.
        assert_eq!(normalize_answer("1,5"), Some("text:1 5".into()));
        assert_ne!(normalize_answer("1,5"), normalize_answer("15"));
        assert_eq!(normalize_answer("2 + 2"), Some("text:2 2".into()));
        assert_ne!(normalize_answer("2 + 2"), normalize_answer("4"));
    }

    #[test]
    fn unit__pick_candidate__consensus_breaks_general_answer_ties() {
        let sentinel = crate::sentinel::Sentinel::new(false, 0, None);
        let candidates = vec![
            candidate("Final answer: Paris"),
            candidate("Final answer: Rome"),
            candidate("Final answer: Paris"),
        ];
        let decision = pick_candidate(&sentinel, &candidates, None);
        assert_eq!(decision.winner_index, 0);
        assert_eq!(decision.agreement, 2);
        assert_eq!(decision.candidates, 3);
        assert_eq!(decision.verifier, "answer_consensus");
        assert_eq!(decision.vote_tallies.len(), 2);
        assert_eq!(
            decision
                .vote_tallies
                .iter()
                .map(|(_, votes)| votes)
                .sum::<usize>(),
            3
        );
    }

    #[test]
    fn unit__pick_candidate__unit_conversion_majority_beats_bare_product() {
        // The candidate list takes no request, so nothing about the prompt
        // can promote the minority that only multiplied the two numbers.
        let sentinel = crate::sentinel::Sentinel::new(false, 0, None);
        let candidates = vec![
            candidate("60 minutes"),
            candidate("60 minutes"),
            candidate("3600"),
        ];
        let decision = pick_candidate(&sentinel, &candidates, None);
        assert_eq!(decision.winner_index, 0);
        assert_eq!(decision.agreement, 2);
        assert_eq!(decision.verifier, "answer_consensus");
    }
}
