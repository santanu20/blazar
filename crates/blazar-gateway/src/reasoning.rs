//! Answer agreement for adaptive inference.
//!
//! Nothing in this module decides what the right answer is. A requested
//! JSON Schema is the only trusted check; agreement between normalized
//! answers is a self-consistency signal, never proof of correctness.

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

    let mut fence_open = false;
    for line in trimmed.lines().rev() {
        let line = line.trim();
        if line.starts_with("```") {
            fence_open = !fence_open;
            continue;
        }
        if line.is_empty() || !line.chars().any(|ch| ch.is_alphanumeric()) {
            continue;
        }
        // A fenced block keys nothing: code is never one answer.
        if fence_open {
            return None;
        }
        return Some(line.to_string());
    }
    None
}

pub(crate) fn answer_hash(content: &str) -> Option<u64> {
    answer_text(content)
        .and_then(|answer| normalize_answer(&answer))
        .map(|answer| stable_hash(&answer))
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
    fn unit__answer_hash__a_derivation_ending_in_display_math_still_keys() {
        assert_eq!(
            answer_hash("The train arrives at 03:45.\n$$\n"),
            answer_hash("The train arrives at 03:45.")
        );
    }

    #[test]
    fn unit__answer_hash__a_fenced_code_block_keys_nothing() {
        assert_eq!(
            answer_hash("Here it is:\n```python\ndef solve():\n    return 1\n```"),
            None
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
}
