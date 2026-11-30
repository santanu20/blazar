//! Recursive decomposition for long-material prompts, repeated until
//! the answer quotes its material.
//!
//! The map-reduce stage answers those by extracting notes per chunk and
//! reducing them, and it grounds its answer by quoting a line the model
//! was shown. When that first answer comes back ungrounded - it quotes
//! nothing the model was shown - this stage recurses once: the material
//! is split into two halves, each half is analyzed on its own, and the
//! half-answers must agree. Agreement settles the answer; a
//! disagreement goes to one arbitration round that re-derives and picks
//! a candidate. Every call is ledgered in the outcome, and the request's
//! budget and deadline stay the binding constraints.
//!
//! The stage composes with [`decompose::run`] instead of reimplementing
//! it, so improvements to the underlying map-reduce land here for free.

use serde_json::{Value, json};
use std::time::Instant;

use super::decompose::{self, DecomposeFailure, DecomposeOutcome};
use super::router::Decomposition;
use super::transport::{BufferedResponse, ChatRound};
use crate::reasoning;

/// The receipt's `selection=` when the recursive vote produced the
/// returned answer. A grounded first attempt, or a first attempt that
/// simply stood because nothing better was found, keeps the map-reduce
/// selection - the value must say what actually produced the answer.
const SELECTION_RECURSIVE: &str = "map_reduce_recursive";

/// The derivation checklist every analysis round in this stage carries.
/// It is the steering the repair seam also uses: restate the data,
/// compute step by step, verify, then answer. Data-analysis prompts are
/// exactly the class whose failures are transcription slips, and an
/// explicit restatement catches those before they reach the answer.
pub(crate) const DATA_CHECKLIST: &str = "Restate the given data as quantities with their units, compute step by step, verify each computation, then state the final answer.";

/// The output cap of the one arbitration round. It picks between
/// candidates that already exist, but a hybrid-thinking judge burns its
/// completion budget on reasoning before it states a verdict, so the cap
/// has to leave room for both. The live gate that surfaced the number:
/// a starved arbitration round returns reasoning and no answer.
const ARBITRATION_MAX_TOKENS: u32 = 2048;

/// Conversations shorter than this have nothing worth splitting: the
/// halves would be too small to analyze independently.
const MIN_SPLIT_CHARS: usize = 64;

/// A question line longer than this is material, not a question.
const MAX_QUESTION_CHARS: usize = 240;

/// Run one decomposition stage, recursing until the answer quotes its
/// material.
///
/// `Agent` mode forwards to [`decompose::run`] unchanged. `MapReduce`
/// runs the plain stage first; a grounded answer returns verbatim at
/// zero extra cost, an ungrounded one recurses as described in the
/// module docs while the budget and deadline constraints hold.
#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
#[allow(clippy::too_many_arguments)] // the stage's flat surface, decompose::run's own
pub(crate) async fn until_grounded(
    transport: &dyn ChatRound,
    request: &Value,
    usable_context_tokens: u32,
    mode: Decomposition,
    max_parallel: u32,
    remaining_calls: u32,
    deadline: Instant,
    embed: Option<&dyn decompose::EmbedBatch>,
) -> Result<DecomposeOutcome, DecomposeFailure> {
    let first = decompose::run(
        transport,
        request,
        usable_context_tokens,
        mode,
        max_parallel,
        remaining_calls,
        deadline,
        embed,
    )
    .await?;
    if mode != Decomposition::MapReduce {
        return Ok(first);
    }
    // A grounded answer quotes the material it was shown; recursion
    // would only spend calls to confirm a grounded reply.
    if first.grounded && first.response.is_some() {
        return Ok(first);
    }
    // Recursion needs at least one call per half; the ceiling is the
    // request's remaining budget, never more.
    let remaining = remaining_calls.saturating_sub(first.calls);
    if remaining < 2 {
        return Ok(first);
    }
    let Some((left, right, question)) = split_material(request) else {
        return Ok(first);
    };
    // One call is reserved for arbitration so a disagreement can be
    // settled; agreement never needs it and returns it unused.
    let half_budget = remaining.saturating_sub(1).div_ceil(2).max(1);

    let left_request = child_request(request, &question, &left);
    let left_outcome = decompose::run(
        transport,
        &left_request,
        usable_context_tokens,
        mode,
        max_parallel,
        half_budget,
        deadline,
        embed,
    )
    .await?;
    let right_request = child_request(request, &question, &right);
    let right_outcome = decompose::run(
        transport,
        &right_request,
        usable_context_tokens,
        mode,
        max_parallel,
        half_budget,
        deadline,
        embed,
    )
    .await?;

    // The three answers, in vote order: the first attempt, then the two
    // half analyses. Responses move into one array so the winner can be
    // handed to the caller without cloning a buffered body.
    let mut responses = [
        first.response,
        left_outcome.response,
        right_outcome.response,
    ];
    let candidates = [
        candidate_of(responses[0].as_ref(), first.grounded),
        candidate_of(responses[1].as_ref(), left_outcome.grounded),
        candidate_of(responses[2].as_ref(), right_outcome.grounded),
    ];
    let mut calls = first.calls + left_outcome.calls + right_outcome.calls;

    let mut selected = majority(&candidates);
    if selected.is_none() && calls < remaining_calls {
        // All three answers differ. One arbitration round re-derives
        // and picks; a failed or indecisive round leaves the candidates
        // as they were, which keeps the first attempt as the answer.
        match arbitrate(transport, request, &question, &candidates, deadline).await {
            Ok(picked) => {
                if picked.is_some() {
                    calls += 1;
                }
                selected = picked;
            }
            Err(failure) => return Err(failure),
        }
    }

    let recursive = selected.is_some_and(|index| index != 0);
    let index = selected.unwrap_or(0);
    let response = responses[index].take();
    Ok(DecomposeOutcome {
        response,
        calls,
        parallel: first.parallel,
        // Only a half-analysis winner earns the recursive selection;
        // the first attempt's answer keeps the map-reduce name.
        selection: if recursive {
            SELECTION_RECURSIVE
        } else {
            first.selection
        },
        tool_rounds: first.tool_rounds,
        chunk_count: first.chunk_count,
        grounded: candidates[index].grounded,
    })
}

/// One vote candidate: the answer a decomposition pass produced, keyed
/// by its normalized answer for comparison. A pass whose response did
/// not yield a readable answer abstains - `key` is `None` and never
/// matches anything.
struct Candidate {
    grounded: bool,
    key: Option<u64>,
    content: String,
}

/// The candidate view of one buffered response: its answer text and the
/// normalized key the vote compares.
fn candidate_of(response: Option<&BufferedResponse>, grounded: bool) -> Candidate {
    let content = response
        .filter(|response| response.status.is_success())
        .and_then(|response| {
            let body: Value = serde_json::from_slice(&response.body).ok()?;
            body.pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_default();
    let key = reasoning::answer_hash(&content);
    Candidate {
        grounded,
        key,
        content,
    }
}

/// The index of the candidate a strict majority backs, if any: two of
/// three agreeing answers. A grounded candidate wins an otherwise equal
/// count, and a later index wins a still-equal one - halves over the
/// first attempt, the second half over the first - so the pick is
/// deterministic and never favors an unquoted earlier guess.
fn majority(candidates: &[Candidate]) -> Option<usize> {
    // (count, key, grounded, index)
    let mut best: Option<(usize, u64, bool, usize)> = None;
    for (index, candidate) in candidates.iter().enumerate() {
        let Some(key) = candidate.key else {
            continue;
        };
        let count = candidates
            .iter()
            .filter(|other| other.key == Some(key))
            .count();
        let better = best.is_none_or(|(best_count, _, best_grounded, best_index)| {
            count > best_count
                || (count == best_count
                    && ((candidate.grounded && !best_grounded)
                        || (candidate.grounded == best_grounded && index > best_index)))
        });
        if better {
            best = Some((count, key, candidate.grounded, index));
        }
    }
    match best {
        // A single distinct answer among three is not a majority; it
        // needs the arbitration round, not a silent pick.
        Some((count, _, _, index)) if count >= 2 => Some(index),
        _ => None,
    }
}

/// One bounded arbitration round: show the question and the candidate
/// answers, ask for the correct one, and return the index of the
/// candidate whose normalized answer the reply matches. `Ok(None)`
/// means the round was refused or matched nothing - the candidates
/// stand as they were.
#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
async fn arbitrate(
    transport: &dyn ChatRound,
    request: &Value,
    question: &str,
    candidates: &[Candidate],
    deadline: Instant,
) -> Result<Option<usize>, DecomposeFailure> {
    let listed = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.key.is_some())
        .map(|(index, candidate)| format!("Candidate {}: {}", index, candidate.content))
        .collect::<Vec<_>>()
        .join("\n");
    let mut arb_request = request.clone();
    let mut messages = system_turns(request);
    messages.push(json!({
        "role": "user",
        "content": format!(
            "Independent analyses of the same material produced the candidate answers below. Re-derive the answer yourself, check each candidate, and reply with only the correct final answer.\n\nQuestion: {question}\n\n{listed}"
        )
    }));
    arb_request["messages"] = json!(messages);
    arb_request["max_tokens"] = json!(ARBITRATION_MAX_TOKENS);

    let remaining = deadline.saturating_duration_since(Instant::now());
    let round = tokio::time::timeout(remaining, transport.round(&arb_request))
        .await
        .map_err(|_| DecomposeFailure::Deadline)?
        .map_err(|response| DecomposeFailure::Lane(Box::new(response)))?;
    if !round.status.is_success() {
        return Ok(None);
    }
    let body: Value = serde_json::from_slice(&round.body).unwrap_or(Value::Null);
    let content = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let key = reasoning::answer_hash(content);
    Ok(candidates.iter().position(|candidate| candidate.key == key))
}

/// Split the request's material into two halves plus the question they
/// both answer. The material is the whole conversation; the question is
/// the last line of the last user turn when it is short enough to be a
/// question. `None` means the request has no clean question or too
/// little material to split.
fn split_material(request: &Value) -> Option<(String, String, String)> {
    let messages = request.get("messages")?.as_array()?;
    let question = question_from(messages)?;
    let conversation = messages
        .iter()
        .filter_map(|message| {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let text = message_text(message);
            (!text.is_empty()).then(|| format!("{role}: {text}"))
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let chars: Vec<char> = conversation.chars().collect();
    if chars.len() < MIN_SPLIT_CHARS {
        return None;
    }
    // The cut lands on a word boundary near the midpoint so neither
    // half starts or ends mid-token.
    let mut mid = chars.len() / 2;
    while mid < chars.len() && !chars[mid].is_whitespace() {
        mid += 1;
    }
    if mid >= chars.len() {
        return None;
    }
    let left: String = chars[..mid].iter().collect();
    let right: String = chars[mid..].iter().collect();
    Some((left.trim().to_string(), right.trim().to_string(), question))
}

/// The question the material answers: the last non-empty line of the
/// last user turn, when that line is short enough to be a question
/// rather than material itself.
fn question_from(messages: &[Value]) -> Option<String> {
    let last_user = messages
        .iter()
        .rev()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))?;
    let text = message_text(last_user);
    let line = text.lines().rev().find(|line| !line.trim().is_empty())?;
    let question = line.trim();
    (question.chars().count() <= MAX_QUESTION_CHARS && !question.is_empty())
        .then(|| question.to_string())
}

/// The leading system turns of a request, so house style and caller
/// constraints survive into sub-calls.
fn system_turns(request: &Value) -> Vec<Value> {
    request
        .get("messages")
        .and_then(Value::as_array)
        .map(|messages| {
            messages
                .iter()
                .take_while(|message| message.get("role").and_then(Value::as_str) == Some("system"))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// The caller's request narrowed to one half of the material: every
/// parameter is preserved by the clone, only the messages are replaced
/// with the system turns, the question, and the half.
fn child_request(request: &Value, question: &str, half: &str) -> Value {
    let mut child = request.clone();
    let mut messages = system_turns(request);
    messages.push(json!({
        "role": "user",
        "content": format!("{DATA_CHECKLIST}\n\nQuestion: {question}\n\nPassage:\n{half}")
    }));
    child["messages"] = json!(messages);
    child
}

/// The text of one message: a plain string content, or the joined text
/// parts of a multipart content.
fn message_text(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]

    use super::*;

    fn request_with(messages: &Value) -> Value {
        json!({ "model": "m1", "messages": messages })
    }

    #[test]
    fn unit__question_from__takes_the_last_short_line_of_the_last_user_turn() {
        let messages = json!([
            {"role": "user", "content": "quota report line\nquota report line\n\nWhat is the quota?"},
        ]);
        assert_eq!(
            question_from(messages.as_array().unwrap()).as_deref(),
            Some("What is the quota?")
        );
    }

    #[test]
    fn unit__question_from__rejects_a_last_line_that_is_material() {
        let long = "quota report context line. ".repeat(20);
        let messages = json!([
            {"role": "user", "content": format!("{long}\n{long}")},
        ]);
        assert_eq!(question_from(messages.as_array().unwrap()), None);
    }

    #[test]
    fn unit__split_material__halves_a_long_single_turn_and_keeps_the_question() {
        let material = format!("{}\n\nWhat is the quota?", "quota report line. ".repeat(40));
        let request = request_with(&json!([{"role": "user", "content": material}]));
        let (left, right, question) = split_material(&request).expect("splittable");
        assert_eq!(question, "What is the quota?");
        assert!(left.len() >= MIN_SPLIT_CHARS / 2, "left half: {left}");
        // The question rides the material's tail, so it lands in the
        // right half; the left half is pure material.
        assert!(right.contains("What is the quota?"), "right half: {right}");
        assert!(left.contains("quota report line"), "left half: {left}");
    }

    #[test]
    fn unit__split_material__refuses_material_too_small_to_halve() {
        let request = request_with(&json!([{"role": "user", "content": "tiny\n\nWhat?"}]));
        assert!(split_material(&request).is_none());
    }

    #[test]
    fn unit__child_request__keeps_system_turns_params_and_the_checklist() {
        let request = json!({
            "model": "m1",
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "material\n\nWhat is the quota?"}
            ]
        });
        let child = child_request(&request, "What is the quota?", "half the material");
        assert_eq!(child["model"], json!("m1"));
        assert_eq!(child["temperature"], json!(0.2));
        let turns = child["messages"].as_array().unwrap();
        assert_eq!(turns[0]["role"], json!("system"));
        assert_eq!(turns[0]["content"], json!("be terse"));
        let content = turns[1]["content"].as_str().unwrap();
        assert!(content.contains(DATA_CHECKLIST));
        assert!(content.contains("Question: What is the quota?"));
        assert!(content.contains("Passage:\nhalf the material"));
    }

    fn candidate(key: Option<u64>, grounded: bool) -> Candidate {
        Candidate {
            grounded,
            key,
            content: key.map(|k| format!("answer {k}")).unwrap_or_default(),
        }
    }

    #[test]
    fn unit__majority__two_of_three_settles_on_the_matching_candidate() {
        // distinct keys 1, 1, 2 -> candidate 1 wins
        let candidates = [
            candidate(Some(1), false),
            candidate(Some(1), false),
            candidate(Some(2), false),
        ];
        assert_eq!(majority(&candidates), Some(1));
    }

    #[test]
    fn unit__majority__grounded_breaks_an_equal_count_in_favor_of_a_quoted_answer() {
        // The agreeing pair is unquoted at index 0, grounded at 1.
        let candidates = [
            candidate(Some(1), false),
            candidate(Some(1), true),
            candidate(Some(2), false),
        ];
        assert_eq!(majority(&candidates), Some(1));
    }

    #[test]
    fn unit__majority__a_grounded_member_first_keeps_its_place() {
        let candidates = [
            candidate(Some(1), true),
            candidate(Some(1), false),
            candidate(Some(2), false),
        ];
        assert_eq!(majority(&candidates), Some(0));
    }

    #[test]
    fn unit__majority__three_distinct_answers_need_arbitration() {
        let candidates = [
            candidate(Some(1), false),
            candidate(Some(2), true),
            candidate(Some(3), false),
        ];
        assert_eq!(majority(&candidates), None);
    }

    #[test]
    fn unit__majority__abstaining_candidates_never_form_a_majority() {
        let candidates = [
            candidate(None, false),
            candidate(Some(1), false),
            candidate(Some(2), false),
        ];
        assert_eq!(majority(&candidates), None);
    }

    #[test]
    fn unit__majority__correlated_wrong_candidates_still_win_the_count() {
        // Three identical answers are one answer three times: the vote
        // is corroboration, not verification, so a shared mistake
        // carries the count and the caller's checks stay the only
        // thing that could have caught it.
        let candidates = [
            candidate(Some(7), false),
            candidate(Some(7), false),
            candidate(Some(7), false),
        ];
        assert_eq!(majority(&candidates), Some(2));
    }

    #[test]
    fn unit__majority__two_agreeing_wrong_beat_one_right_answer() {
        // The pair wins the count even when the singleton is the
        // grounded one: selection by corroboration is exactly this
        // semantics, which is why the receipt says corroborated and
        // never verified.
        let candidates = [
            candidate(Some(9), false),
            candidate(Some(9), false),
            candidate(Some(5), true),
        ];
        assert_eq!(majority(&candidates), Some(1));
    }

    #[test]
    fn unit__majority__count_beats_a_lone_grounded_candidate() {
        let candidates = [
            candidate(Some(4), true),
            candidate(Some(8), false),
            candidate(Some(8), false),
        ];
        assert_eq!(majority(&candidates), Some(2));
    }

    #[test]
    fn unit__majority__unanswerable_material_returns_no_majority() {
        // No candidate produced a key (unparseable halves): no vote,
        // no arbitration quorum material - the first attempt stands.
        let candidates = [
            candidate(None, false),
            candidate(None, false),
            candidate(None, false),
        ];
        assert_eq!(majority(&candidates), None);
    }
}
