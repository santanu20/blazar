//! Deterministic arithmetic expectations for computable answers.
//!
//! A task whose last user turn is a bare arithmetic expression ("compute
//! 250 * 1.2 * 0.9") has exactly one right answer, and the gateway can
//! know it without trusting any model. [`expected_answer`] derives that
//! expectation from the task text with a deliberately conservative
//! arming rule - anything that smells like a word problem, a percentage
//! or a multi-part question stays unjudged, because a wrong expectation
//! would fail correct answers.
//!
//! Arming rule, in order:
//! 1. The task mentions a percentage (a `%` sign or the words
//!    "percent"/"percentage") - never arm: percent semantics ("of what
//!    base?") are not mechanically recoverable.
//! 2. The task contains a maximal "math run": a span of digits,
//!    operators (`+ - * / × ÷`), parentheses, and commas that sit
//!    between digits. Any letter breaks the run, so "120 liters" or
//!    "first 1/4 drains" never contributes a bare operand and word
//!    problems never arm.
//! 3. The run must carry at least one operator and two operands, parse
//!    cleanly, and evaluate to a finite number below the magnitude cap.
//!    More than one distinct candidate run in the task abstains ("compute
//!    5+5 and 7*2" has no single expectation).
//! 4. The expression must be what the task asks for: an ask verb
//!    (compute/calculate/evaluate/solve, "what is"/"how much is") near
//!    the run, or the run ending in a trailing ask ("= ?", "?").
//!
//! Answers are compared through [`crate::reasoning::answer_text`] with a
//! relative tolerance that absorbs decimal float noise; an answer that
//! does not parse as a number is unjudged, not failed.

use crate::reasoning::answer_text;

/// A mechanically computed expectation for a computable task.
#[derive(Clone, Debug)]
pub(crate) struct Expected {
    /// The expression as written in the task, quoted in verdict details.
    pub(crate) expression: String,
    /// The expression's value, the one right answer.
    pub(crate) value: f64,
}

/// Values at or above this magnitude are treated as unjudgeable: real
/// tasks do not carry 15-digit exact answers, and float drift there is
/// indistinguishable from a wrong answer.
const MAGNITUDE_CAP: f64 = 1e15;

/// Relative tolerance for comparing the answer against the value.
/// `250 * 1.2 * 0.9` in f64 is 269.99999999999994; a correct answer of
/// `270` must pass.
const RELATIVE_TOLERANCE: f64 = 1e-9;

/// Base forms of the measurement words that mark a unit-qualified
/// expression. When one of these follows the expression and a different
/// one appears in the ask, the task converts units ("60 * 60 seconds in
/// minutes?" wants 60, not 3600) and no computed value can judge it. The
/// set deliberately covers the common conversions; an exotic unit
/// qualifier falls back to arming, where the battery's paired gate would
/// surface any resulting regression.
const UNIT_WORDS: [&str; 44] = [
    "second",
    "sec",
    "minute",
    "min",
    "hour",
    "hr",
    "day",
    "week",
    "month",
    "year",
    "meter",
    "metre",
    "kilometer",
    "kilometre",
    "km",
    "centimeter",
    "centimetre",
    "millimeter",
    "millimetre",
    "mile",
    "yard",
    "foot",
    "inch",
    "gram",
    "kilogram",
    "kg",
    "pound",
    "lb",
    "ounce",
    "ton",
    "liter",
    "litre",
    "milliliter",
    "millilitre",
    "gallon",
    "quart",
    "pint",
    "cup",
    "celsius",
    "fahrenheit",
    "kelvin",
    "byte",
    "bit",
    "mb",
];

/// The base form of a unit word, if `word` is one: a trailing plural `s`
/// is folded before the lookup.
fn base_unit(word: &str) -> Option<&'static str> {
    let singular = word.strip_suffix('s').unwrap_or(word);
    UNIT_WORDS
        .iter()
        .copied()
        .find(|unit| *unit == word || *unit == singular)
}

/// The measurement word that immediately follows a run, if any. The run
/// scanner stops at the first non-run byte, so `at` is already positioned
/// there; the following word must be purely alphabetic.
fn unit_word_after(task: &str, at: usize) -> Option<&'static str> {
    let bytes = task.as_bytes();
    let mut end = at;
    while end < bytes.len() && bytes[end].is_ascii_lowercase() {
        end += 1;
    }
    if end == at {
        return None;
    }
    base_unit(&task[at..end])
}

/// Whether the task mentions a unit different from the one qualifying
/// the expression: the conversion target of a unit-conversion ask.
fn names_other_unit(task: &str, source: &str) -> bool {
    let bytes = task.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at].is_ascii_lowercase() {
            let start = at;
            while at < bytes.len() && bytes[at].is_ascii_lowercase() {
                at += 1;
            }
            if let Some(unit) = base_unit(&task[start..at])
                && unit != source
            {
                return true;
            }
        } else {
            at += 1;
        }
    }
    false
}

/// Derive the deterministic expectation from the task text, if the task
/// is a single bare arithmetic ask.
pub(crate) fn expected_answer(task: &str) -> Option<Expected> {
    let lowered = task.to_lowercase();
    if lowered.contains('%') || lowered.contains("percent") || lowered.contains("percentage") {
        return None;
    }
    let mut candidates = Vec::new();
    let bytes = lowered.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if is_run_start(bytes[index]) {
            let start = index;
            while index < bytes.len() && is_run_byte(bytes, index) {
                // Multiplication and division signs are two bytes wide.
                index += if bytes[index] == 0xc3 { 2 } else { 1 };
            }
            let raw = &lowered[start..index];
            if let Some((expression, ask)) = clean_run(raw) {
                // A unit word glued to the expression's tail marks a
                // quantity, and a second unit in the ask marks a
                // conversion: "60 * 60 seconds in minutes?" is judged by
                // no computed value.
                let conversion = unit_word_after(&lowered, index)
                    .is_some_and(|source| names_other_unit(&lowered, source));
                if conversion {
                    return None;
                }
                candidates.push((expression, ask));
            }
        } else {
            index += 1;
        }
    }
    // Multiple distinct expressions mean the task has several answers;
    // a single expectation would fail all but one of them.
    candidates.dedup_by(|left, right| left.0 == right.0);
    let [(expression, trailing_ask)] = &candidates[..] else {
        return None;
    };
    if !asked_for(&lowered, expression, *trailing_ask) {
        return None;
    }
    let value = evaluate(expression)?;
    if !value.is_finite() || value.abs() >= MAGNITUDE_CAP {
        return None;
    }
    Some(Expected {
        expression: expression.clone(),
        value,
    })
}

/// Judge an extracted answer against the expectation. `None` means
/// unjudged (the answer is not a bare number); `Some(false)` carries a
/// detail that quotes the expression, its value and the answer's number
/// so the repair round converges in one step.
pub(crate) fn compare(expected: &Expected, answer: &str) -> Option<(bool, String)> {
    let number = parse_answer(answer)?;
    if (number - expected.value).abs() <= RELATIVE_TOLERANCE * expected.value.abs().max(1.0) {
        Some((true, String::new()))
    } else {
        Some((
            false,
            format!(
                "The answer {} does not match the computed value of {} ({} = {})",
                number, expected.value, expected.expression, expected.value
            ),
        ))
    }
}

/// Last number in the answer text, with digit-group commas, a trailing
/// percent sign and trailing periods stripped; `None` when the answer
/// does not reduce to a number. The last run is taken, not the first:
/// answers conventionally state the result last ("= 270", "is 42").
fn parse_answer(answer: &str) -> Option<f64> {
    let text = answer_text(answer)?;
    let cleaned: String = text
        .trim()
        .trim_end_matches('%')
        .trim_end_matches('.')
        .chars()
        .filter(|ch| *ch != ',')
        .collect();
    let bytes = cleaned.as_bytes();
    let mut best: Option<&str> = None;
    let mut index = 0;
    while index < bytes.len() {
        let signed =
            bytes[index] == b'-' && index + 1 < bytes.len() && bytes[index + 1].is_ascii_digit();
        if !bytes[index].is_ascii_digit() && !signed {
            index += 1;
            continue;
        }
        let start = index;
        let mut end = index;
        let mut dots = 0_usize;
        while end < bytes.len()
            && (bytes[end].is_ascii_digit() || (bytes[end] == b'.' && dots == 0))
        {
            if bytes[end] == b'.' {
                dots += 1;
            }
            end += 1;
        }
        index = end;
        best = Some(&cleaned[start..end]);
    }
    best.and_then(|run| run.parse::<f64>().ok())
        .filter(|number| number.is_finite())
}

/// A math run starts at a digit, a sign or an opening parenthesis.
fn is_run_start(byte: u8) -> bool {
    byte.is_ascii_digit() || matches!(byte, b'+' | b'-' | b'(')
}

/// A byte continues a run when it is a digit, an operator, a
/// parenthesis, a space, an equals sign, or a comma/decimal that sits
/// between digits. Letters always break the run: "120 liters" stops at
/// the space before "liters", and any letter-adjacent number is not a
/// bare operand.
fn is_run_byte(bytes: &[u8], index: usize) -> bool {
    let byte = bytes[index];
    if byte.is_ascii_digit()
        || matches!(byte, b'+' | b'-' | b'*' | b'/' | b'(' | b')' | b'=' | b' ')
    {
        return true;
    }
    if byte == b',' || byte == b'.' {
        // A separator only continues the run when digits sit on both
        // sides ("1,250", "3.5"); "5, then add" breaks at the comma.
        let before = index > 0 && bytes[index - 1].is_ascii_digit();
        let after = index + 1 < bytes.len() && bytes[index + 1].is_ascii_digit();
        return before && after;
    }
    // Multiplication and division signs in UTF-8.
    if byte == 0xc3 {
        let next = bytes.get(index + 1).copied().unwrap_or(0);
        return matches!(next, 0x97 | 0xb7); // × ÷
    }
    false
}

/// Normalize one raw run into its compact expression. The second field
/// of the pair is whether the run itself ended in a trailing ask marker
/// (an `=` that is the remnant of "= ?"), which arms the expression
/// even without an ask verb. Returns `None` for runs without an
/// operator.
fn clean_run(raw: &str) -> Option<(String, bool)> {
    let trimmed = raw.trim_end();
    let trailing_ask = trimmed.ends_with('=');
    let trimmed = trimmed.trim_end_matches('=').trim_end();
    let compact: String = trimmed.replace(' ', "");
    let has_operator = compact
        .chars()
        .any(|ch| matches!(ch, '+' | '-' | '*' | '/' | '×' | '÷'));
    if !has_operator {
        return None;
    }
    Some((compact, trailing_ask))
}

/// Whether the task actually asks for the expression's value: an ask
/// verb anywhere in the task, or the expression ending in a trailing
/// ask marker.
fn asked_for(task: &str, expression: &str, trailing_ask: bool) -> bool {
    const ASK_PREFIXES: [&str; 7] = [
        "compute",
        "calculate",
        "evaluate",
        "solve",
        "what is",
        "how much is",
        "work out",
    ];
    if trailing_ask || ASK_PREFIXES.iter().any(|verb| task.contains(verb)) {
        return true;
    }
    // The ask marker may survive glued to the expression in compact
    // tasks ("847*396=?").
    task.contains(&format!("{expression}=?"))
}

/// Recursive-descent evaluator over the compact expression. Grammar:
/// `expr := term (('+'|'-') term)*`, `term := factor (('*'|'/'|'×'|'÷')
/// factor)*`, `factor := ('+'|'-')* atom`, `atom := number | '(' expr ')'`.
/// Returns `None` on trailing tokens, unbalanced parentheses, division
/// by zero or non-finite results.
fn evaluate(expression: &str) -> Option<f64> {
    // Digit-group commas were already validated as digit-adjacent by the
    // scanner; the evaluator works on the comma-free form.
    let tokens = tokenize(&expression.replace(',', ""))?;
    let mut parser = Parser {
        tokens: &tokens,
        position: 0,
    };
    let value = parser.expr()?;
    if parser.position != tokens.len() {
        return None;
    }
    if !value.is_finite() {
        return None;
    }
    Some(value)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Token {
    Number(f64),
    Plus,
    Minus,
    Times,
    Divide,
    Open,
    Close,
}

fn tokenize(expression: &str) -> Option<Vec<Token>> {
    let bytes = expression.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        match byte {
            b'+' => tokens.push(Token::Plus),
            b'-' => tokens.push(Token::Minus),
            b'*' => tokens.push(Token::Times),
            b'/' => tokens.push(Token::Divide),
            b'(' => tokens.push(Token::Open),
            b')' => tokens.push(Token::Close),
            0xc3 if matches!(bytes.get(index + 1), Some(0x97 | 0xb7)) => {
                // × (0xd7) or ÷ (0xf7) as multiplication/division.
                tokens.push(match bytes[index + 1] {
                    0x97 => Token::Times,
                    _ => Token::Divide,
                });
                index += 1;
            }
            digit if digit.is_ascii_digit() => {
                let start = index;
                while index < bytes.len() && (bytes[index].is_ascii_digit() || bytes[index] == b'.')
                {
                    index += 1;
                }
                let text = &expression[start..index];
                let number = text.parse::<f64>().ok()?;
                tokens.push(Token::Number(number));
                continue;
            }
            _ => return None,
        }
        index += 1;
    }
    if tokens.is_empty() {
        return None;
    }
    Some(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    position: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<Token> {
        self.tokens.get(self.position).copied()
    }

    fn expr(&mut self) -> Option<f64> {
        let mut value = self.term()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.position += 1;
                    value += self.term()?;
                }
                Some(Token::Minus) => {
                    self.position += 1;
                    value -= self.term()?;
                }
                _ => return Some(value),
            }
        }
    }

    fn term(&mut self) -> Option<f64> {
        let mut value = self.factor()?;
        loop {
            match self.peek() {
                Some(Token::Times) => {
                    self.position += 1;
                    value *= self.factor()?;
                }
                Some(Token::Divide) => {
                    self.position += 1;
                    let divisor = self.factor()?;
                    if divisor == 0.0 {
                        return None;
                    }
                    value /= divisor;
                }
                _ => return Some(value),
            }
        }
    }

    fn factor(&mut self) -> Option<f64> {
        match self.peek() {
            Some(Token::Plus) => {
                self.position += 1;
                self.factor()
            }
            Some(Token::Minus) => {
                self.position += 1;
                Some(-self.factor()?)
            }
            _ => self.atom(),
        }
    }

    fn atom(&mut self) -> Option<f64> {
        match self.peek() {
            Some(Token::Number(number)) => {
                self.position += 1;
                Some(number)
            }
            Some(Token::Open) => {
                self.position += 1;
                let value = self.expr()?;
                if self.peek() == Some(Token::Close) {
                    self.position += 1;
                    Some(value)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    fn expected(task: &str) -> Option<f64> {
        expected_answer(task).map(|item| item.value)
    }

    #[test]
    fn unit__expected_answer__arms_on_a_bare_expression_ask() {
        assert_eq!(expected("Compute 250 * 1.2 * 0.9"), Some(270.0));
        assert_eq!(expected("what is 12 + 30"), Some(42.0));
        assert_eq!(expected("calculate (734 * 12) - 891"), Some(7917.0));
        assert_eq!(expected("847 * 396 = ?"), Some(335_412.0));
    }

    #[test]
    fn unit__expected_answer__word_problems_never_arm() {
        // Units and letters break the math run: no bare expression.
        assert_eq!(
            expected(
                "A tank holds 120 liters. 1/4 drains, then 10 liters are added. How many liters remain?"
            ),
            None
        );
        // A verbal story with numbers but no bare expression.
        assert_eq!(
            expected("Tom has 3 apples and buys 5 more. How many does he have?"),
            None
        );
    }

    #[test]
    fn unit__expected_answer__percent_questions_never_arm() {
        assert_eq!(expected("What is 20% of 150?"), None);
        assert_eq!(
            expected("A price rises from 80 to 100. What is the percentage increase?"),
            None
        );
    }

    #[test]
    fn unit__expected_answer__unit_conversion_asks_never_arm() {
        // The ask converts the expression's unit; the computed value of
        // the expression itself is the wrong answer. Found live by the
        // 2026-11-29 battery: the correct "60" was failed against 3600.
        assert_eq!(
            expected("What is 60 * 60 seconds in minutes? Reply with the number of minutes only."),
            None
        );
        assert_eq!(expected("how many minutes is 2 * 60 seconds?"), None);
        assert_eq!(expected("how much is 90 * 60 seconds in minutes?"), None);
        assert_eq!(expected("what is 3 * 1000 meters in kilometers?"), None);
        assert_eq!(expected("convert for me: 2 * 500 grams in kg?"), None);
    }

    #[test]
    fn unit__expected_answer__unit_qualified_count_still_arms() {
        // One unit word alone qualifies the quantity; the ask still wants
        // the bare count, which the parsed answer carries.
        assert_eq!(expected("compute 5 * 5 apples"), Some(25.0));
        assert_eq!(expected("what is 60 * 60 seconds?"), Some(3600.0));
    }

    #[test]
    fn unit__expected_answer__multi_expression_tasks_abstain() {
        assert_eq!(expected("Compute 5+5 and 7*2"), None);
    }

    #[test]
    fn unit__expected_answer__guards_magnitude_and_parsing() {
        assert_eq!(expected("compute 9,000,000,000,000,001 + 1"), None);
        assert_eq!(expected("compute 10 / 0"), None);
        assert_eq!(expected("compute 8 / (3 - 3)"), None);
        // Plain numbers without an operator are not expressions.
        assert_eq!(expected("what is 42"), None);
    }

    #[test]
    fn unit__expected_answer__comma_groups_and_unicode_operators_parse() {
        assert_eq!(expected("compute 1,250 * 4"), Some(5_000.0));
        assert_eq!(expected("compute 6 × 7"), Some(42.0));
        assert_eq!(expected("compute 84 ÷ 2"), Some(42.0));
    }

    #[test]
    fn unit__compare__tolerates_float_noise_and_reports_the_gap() {
        let item = expected_answer("compute 250 * 1.2 * 0.9").unwrap();
        let (passed, detail) = compare(&item, "270").unwrap();
        assert!(passed);
        assert_eq!(detail, "", "a passing comparison reports no detail");
        let (passed, detail) = compare(&item, "225").unwrap();
        assert!(!passed);
        assert!(detail.contains("250*1.2*0.9"));
        assert!(detail.contains("270"));
        assert!(detail.contains("225"));
    }

    #[test]
    fn unit__compare__non_numeric_answers_are_unjudged() {
        let item = expected_answer("compute 5 + 5").unwrap();
        assert!(compare(&item, "I cannot compute that").is_none());
        assert!(compare(&item, "").is_none());
    }

    #[test]
    fn unit__parse_answer__strips_commas_percent_and_periods() {
        assert_eq!(parse_answer("1,250"), Some(1250.0));
        assert_eq!(parse_answer("25%."), Some(25.0));
        assert_eq!(parse_answer("The answer is 42."), Some(42.0));
    }
}
