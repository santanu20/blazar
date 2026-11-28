//! Request-time decomposition for prompts that overflow, or nearly fill, the
//! model's usable context.
//!
//! Two shapes share one chunk store:
//! * map-reduce - one extract call per chunk (concurrent within the parallel
//!   budget), one reduce call over the joined notes. Works for every model.
//! * agent - an orchestrator loop of depth one over four deterministic
//!   gateway-built tools. Adapted from recursive language models (arXiv
//!   2512.24601) and the depth-1 reproduction (arXiv 2603.02615), which found
//!   deeper recursion degrades quality while inflating cost; recursion here is
//!   therefore fixed at one level.
//!
//! No code execution ever runs: the tools are deterministic text operations
//! plus one no-tools model sub-call, so a model cannot turn the loop into a
//! sandbox. Every model call is counted against the request budget and every
//! await sits under the request deadline.

use std::fmt::Write as _;
use std::time::Instant;

use serde_json::{Value, json};

use crate::adaptive::router::Decomposition;
use crate::adaptive::transport::{BufferedResponse, ChatRound};

/// The orchestrator gives up after this many tool rounds and asks for a final
/// answer directly; eight keeps the worst case inside the default call budget.
const MAX_AGENT_ROUNDS: u32 = 8;
/// Per-turn tool output cap; without it one `context_read` reply can eat the
/// remaining context the loop is trying to save.
const TOOL_OUTPUT_CAP: usize = 8_000;
const TRUNCATION_MARKER: &str = "\n[truncated]";
/// Extract and sub-query replies stay short on purpose: the notes must fit
/// beside the question in the reduce call.
const EXTRACT_MAX_TOKENS: u64 = 512;
const REDUCE_MAX_TOKENS: u64 = 512;
const SUB_QUERY_MAX_TOKENS: u64 = 512;
/// Output floor for the agent loop's own calls: a caller capping the whole
/// run at a handful of tokens must not starve the orchestration or the
/// answer it is waiting for into repetition.
const AGENT_MAX_TOKENS: u64 = 512;
/// Fallback chunk size when the usable context is unknown; the router only
/// leads with decomposition when it is known, so this is a safety net.
const DEFAULT_CHUNK_TOKENS: u32 = 512;
/// Tail of the last user message, kept verbatim in prompts so the actual ask
/// survives when the blob is stored away.
const QUESTION_HINT_CHARS: usize = 240;
/// Tokens reserved for the question and the answer in the reduce call.
const NOTES_HEADROOM_TOKENS: u32 = 1_024;
const SEARCH_DEFAULT_RESULTS: usize = 4;
const SEARCH_MAX_RESULTS: usize = 8;
/// Matching lines quoted under each chunk hit, and the characters a
/// quoted line may show.
const SEARCH_HITS_PER_CHUNK: usize = 6;
const SEARCH_LINE_CHARS: usize = 200;

const TOOL_PROBE: &str = "blazar__context_probe";
const TOOL_SEARCH: &str = "blazar__context_search";
const TOOL_READ: &str = "blazar__context_read";
const TOOL_QUERY: &str = "blazar__llm_query";

/// Terminal failure of a decomposition run; the controller turns `Deadline`
/// into its usual 504 and passes `Lane` through as the final response.
pub(crate) enum DecomposeFailure {
    Lane(axum::response::Response),
    Deadline,
}

/// Manual impl: the lane variant carries a response whose own Debug is not
/// needed anywhere, and tests unwrap results holding this type.
impl std::fmt::Debug for DecomposeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lane(_) => f.write_str("Lane(<response>)"),
            Self::Deadline => f.write_str("Deadline"),
        }
    }
}

/// What a decomposition run produced. `calls` counts every model call the
/// stage made (extracts, sub-queries, orchestrator rounds, reduce, fallback),
/// `parallel` the widest concurrent burst, `chunk_count` the store size.
pub(crate) struct DecomposeOutcome {
    pub(crate) response: Option<BufferedResponse>,
    pub(crate) calls: u32,
    pub(crate) parallel: u32,
    pub(crate) selection: &'static str,
    pub(crate) tool_rounds: u32,
    pub(crate) chunk_count: u32,
}

/// Run one decomposition stage. `request` is the caller's chat request as the
/// engine would have received it; `usable_context_tokens` drives the chunk
/// size; `remaining_calls` is what is left of the request's call budget.
#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
pub(crate) async fn run(
    transport: &dyn ChatRound,
    request: &Value,
    usable_context_tokens: u32,
    mode: Decomposition,
    max_parallel: u32,
    remaining_calls: u32,
    deadline: Instant,
) -> Result<DecomposeOutcome, DecomposeFailure> {
    let chunk_tokens = chunk_cap(usable_context_tokens);
    let store = ContextStore::new(&conversation_text(request), chunk_tokens);
    match mode {
        Decomposition::MapReduce => {
            map_reduce(
                transport,
                request,
                &store,
                usable_context_tokens,
                max_parallel,
                remaining_calls,
                deadline,
            )
            .await
        }
        Decomposition::Agent => agent(transport, request, &store, remaining_calls, deadline).await,
    }
}

/// Chunk size the store cuts for a model with this much usable context,
/// as the controller resolves it. `None` (unknown) falls back to
/// [`DEFAULT_CHUNK_TOKENS`], the same way [`run`] does.
pub(crate) fn chunk_cap_for(usable_context_tokens: Option<u64>) -> u32 {
    chunk_cap(u32::try_from(usable_context_tokens.unwrap_or_default()).unwrap_or(u32::MAX))
}

/// Chunks a prompt of `prompt_tokens` tokens is cut into, by the same
/// size [`run`] cuts with. The router reads it to tell whether the call
/// budget can extract every chunk.
pub(crate) fn estimated_chunks(prompt_tokens: u64, usable_context_tokens: Option<u64>) -> u64 {
    prompt_tokens
        .div_ceil(u64::from(chunk_cap_for(usable_context_tokens)))
        .max(1)
}

fn chunk_cap(usable_context_tokens: u32) -> u32 {
    if usable_context_tokens == 0 {
        DEFAULT_CHUNK_TOKENS
    } else {
        (usable_context_tokens / 4).max(256)
    }
}

/// One stored chunk of the original prompt.
struct Chunk {
    id: u32,
    text: String,
}

/// The request-side home of the original prompt: chunked once, then served to
/// the orchestrator through the deterministic tools.
struct ContextStore {
    chunks: Vec<Chunk>,
    chars: usize,
}

impl ContextStore {
    fn new(text: &str, max_chunk_tokens: u32) -> Self {
        let chunks = chunk_text(text, max_chunk_tokens);
        let chars = chunks.iter().map(|c| c.text.len()).sum();
        Self { chunks, chars }
    }

    fn probe(&self) -> String {
        let mut out = format!(
            "context store: {} chunks, {} chars\n",
            self.chunks.len(),
            self.chars
        );
        for chunk in &self.chunks {
            let head: String = chunk.text.chars().take(60).collect();
            let _ = writeln!(
                out,
                "chunk {} ({} chars): {}",
                chunk.id,
                chunk.text.len(),
                head.trim()
            );
        }
        capped(&out)
    }

    fn search(&self, query: &str, max_results: usize) -> String {
        let words = query_words(query);
        let mut scored: Vec<(u32, &Chunk)> = self
            .chunks
            .iter()
            .map(|chunk| (search_score(&words, &chunk.text), chunk))
            .filter(|(score, _)| *score > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.id.cmp(&b.1.id)));
        let take = max_results.clamp(1, SEARCH_MAX_RESULTS);
        if scored.is_empty() {
            return "no chunk matched the query words".to_string();
        }
        let mut out = format!("{} matching chunks:\n", scored.len().min(take));
        for (score, chunk) in scored.into_iter().take(take) {
            let head: String = chunk.text.chars().take(120).collect();
            let _ = writeln!(out, "chunk {} (score {}): {}", chunk.id, score, head.trim());
            out.push_str(&matching_lines(&chunk.text, &words));
        }
        capped(&out)
    }

    fn read(&self, id: u32) -> Option<&str> {
        self.chunks
            .iter()
            .find(|chunk| chunk.id == id)
            .map(|chunk| chunk.text.as_str())
    }

    fn tool_result(&self, name: &str, args: &Value) -> String {
        match name {
            TOOL_PROBE => self.probe(),
            TOOL_SEARCH => {
                let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                if query.trim().is_empty() {
                    return "error: search requires a non-empty 'query' string".to_string();
                }
                let max_results = args
                    .get("max_results")
                    .and_then(Value::as_u64)
                    .map_or(SEARCH_DEFAULT_RESULTS, |n| {
                        usize::try_from(n).unwrap_or(SEARCH_MAX_RESULTS)
                    });
                self.search(query, max_results)
            }
            TOOL_READ => match args.get("chunk_id").and_then(Value::as_u64) {
                Some(id) => match u32::try_from(id) {
                    Ok(index) => match self.read(index) {
                        Some(text) => capped(text),
                        None => format!("error: chunk {id} does not exist"),
                    },
                    Err(_) => "error: read requires an integer 'chunk_id'".to_string(),
                },
                None => "error: read requires an integer 'chunk_id'".to_string(),
            },
            _ => format!("error: unknown tool {name}"),
        }
    }
}

/// Keyword search the orchestrator can steer: a word scores at most 3 per
/// chunk so one repeated token cannot drown the ranking.
fn search_score(words: &[String], chunk: &str) -> u32 {
    let haystack = chunk.to_lowercase();
    words
        .iter()
        .map(|word| {
            let mut count = 0;
            let mut at = 0;
            while let Some(found) = haystack[at..].find(word.as_str()) {
                count += 1;
                at += found + word.len();
                if count >= 3 {
                    break;
                }
            }
            count
        })
        .sum()
}

/// The lines a search hit actually matched, grep-style, so the
/// orchestrator reads the evidence instead of the whole chunk. Lines
/// matching more distinct query words come first; ties keep text order.
/// Live receipt 2026-11-28: given only a chunk head, a 9B model read a
/// wrong window out of a 5k-token chunk the line was sitting in.
fn matching_lines(text: &str, words: &[String]) -> String {
    let mut ranked: Vec<(usize, usize, &str)> = text
        .lines()
        .enumerate()
        .filter_map(|(no, line)| {
            let lower = line.to_lowercase();
            let distinct = words
                .iter()
                .filter(|word| lower.contains(word.as_str()))
                .count();
            (distinct > 0).then_some((distinct, no, line))
        })
        .collect();
    ranked.sort_by_key(|(distinct, no, _)| (usize::MAX - *distinct, *no));
    let mut out = String::new();
    for (_, no, line) in ranked.into_iter().take(SEARCH_HITS_PER_CHUNK) {
        let shown: String = line.trim().chars().take(SEARCH_LINE_CHARS).collect();
        let _ = writeln!(out, "  L{}: {shown}", no + 1);
    }
    out
}

fn query_words(query: &str) -> Vec<String> {
    let mut words: Vec<String> = query
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(str::to_string)
        .collect();
    words.sort();
    words.dedup();
    words
}

/// Char-boundary-safe output cap shared by every tool result.
fn capped(text: &str) -> String {
    if text.len() <= TOOL_OUTPUT_CAP {
        return text.to_string();
    }
    let mut end = TOOL_OUTPUT_CAP;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = text[..end].to_string();
    out.push_str(TRUNCATION_MARKER);
    out
}

/// Paragraph-first chunking: accumulate whole paragraphs while they fit, split
/// an oversized paragraph on sentence ends, and hard-split as the last resort.
/// Byte length over four is the same token estimate the prompt preflight uses,
/// so the store and the refusal path agree on what "fits".
fn chunk_text(text: &str, max_chunk_tokens: u32) -> Vec<Chunk> {
    let cap_chars = (max_chunk_tokens as usize) * 4;
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for paragraph in text.split("\n\n") {
        let trimmed = paragraph.trim();
        if trimmed.is_empty() {
            continue;
        }
        if current.is_empty() {
            current.push_str(trimmed);
        } else if current.len() + trimmed.len() + 2 <= cap_chars {
            current.push_str("\n\n");
            current.push_str(trimmed);
        } else {
            chunks.push(current.clone());
            current.clear();
            current.push_str(trimmed);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }

    // Sentence and hard splits for single paragraphs over the cap.
    let mut pieces: Vec<String> = Vec::new();
    for chunk in chunks {
        if chunk.len() <= cap_chars {
            pieces.push(chunk);
            continue;
        }
        let mut piece = String::new();
        for sentence in split_sentences(&chunk) {
            if piece.is_empty() {
                piece.push_str(&sentence);
            } else if piece.len() + sentence.len() < cap_chars {
                piece.push(' ');
                piece.push_str(&sentence);
            } else {
                pieces.push(piece.clone());
                piece.clear();
                piece.push_str(&sentence);
            }
        }
        if !piece.is_empty() {
            pieces.push(piece);
        }
    }

    let mut out: Vec<String> = Vec::new();
    for piece in pieces {
        if piece.len() <= cap_chars {
            out.push(piece);
            continue;
        }
        let mut start = 0;
        while start < piece.len() {
            let mut end = (start + cap_chars).min(piece.len());
            while end > start && !piece.is_char_boundary(end) {
                end -= 1;
            }
            out.push(piece[start..end].to_string());
            start = end;
        }
    }

    out.into_iter()
        .filter(|text| !text.is_empty())
        .enumerate()
        .map(|(id, text)| Chunk {
            id: u32::try_from(id).unwrap_or(u32::MAX),
            text,
        })
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        current.push(c);
        if c == '.' || c == '!' || c == '?' {
            sentences.push(current.trim().to_string());
            current.clear();
        }
    }
    if !current.trim().is_empty() {
        sentences.push(current.trim().to_string());
    }
    sentences.into_iter().filter(|s| !s.is_empty()).collect()
}

/// The whole conversation as the corpus: the oversized part is usually the
/// last user turn, but a long history is just as unreadable to the model.
fn conversation_text(request: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(messages) = request.get("messages").and_then(Value::as_array) {
        for message in messages {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let text = message_text(message);
            if !text.is_empty() {
                parts.push(format!("{role}: {text}"));
            }
        }
    }
    parts.join("\n\n")
}

pub(super) fn message_text(message: &Value) -> String {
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

/// Tail of the last user message: the instruction usually follows the blob.
fn task_hint(request: &Value) -> String {
    let last_user = request
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        });
    let text = last_user.map(message_text).unwrap_or_default();
    let trimmed = text.trim();
    if trimmed.chars().count() <= QUESTION_HINT_CHARS {
        return trimmed.to_string();
    }
    let tail: String = trimmed.chars().rev().take(QUESTION_HINT_CHARS).collect();
    tail.chars().rev().collect()
}

/// Keep the original system prompts: they carry persona and format rules that
/// the decomposed calls still need.
fn system_messages(request: &Value) -> Vec<Value> {
    request
        .get("messages")
        .and_then(Value::as_array)
        .map(|messages| {
            messages
                .iter()
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn response_content(body: &Value) -> String {
    body.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn response_tool_calls(body: &Value) -> Vec<Value> {
    body.pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn message_has_tool_calls(body: &Value) -> bool {
    !response_tool_calls(body).is_empty()
}
#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
async fn bounded_round(
    transport: &dyn ChatRound,
    request: &Value,
    deadline: Instant,
) -> Result<BufferedResponse, DecomposeFailure> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    match tokio::time::timeout(remaining, transport.round(request)).await {
        Ok(Ok(response)) => Ok(response),
        Ok(Err(response)) => Err(DecomposeFailure::Lane(response)),
        Err(_) => Err(DecomposeFailure::Deadline),
    }
}

#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
async fn map_reduce(
    transport: &dyn ChatRound,
    request: &Value,
    store: &ContextStore,
    usable_context_tokens: u32,
    max_parallel: u32,
    remaining_calls: u32,
    deadline: Instant,
) -> Result<DecomposeOutcome, DecomposeFailure> {
    let question = task_hint(request);
    let chunk_count = u32::try_from(store.chunks.len()).unwrap_or(u32::MAX);

    // One call is reserved for the reduce step; the chunk list shrinks to
    // whatever budget is left rather than silently exceeding it.
    let budget = remaining_calls.max(1);
    if budget <= 1 {
        let response = bounded_round(transport, request, deadline).await?;
        return Ok(DecomposeOutcome {
            response: Some(response),
            calls: 1,
            parallel: 1,
            selection: Decomposition::MapReduce.as_str(),
            tool_rounds: 0,
            chunk_count,
        });
    }

    let usable_chunks: Vec<&Chunk> = store.chunks.iter().take((budget - 1) as usize).collect();
    let parallel = max_parallel.clamp(
        1,
        u32::try_from(usable_chunks.len())
            .unwrap_or(u32::MAX)
            .max(1),
    );

    // A pool of `parallel` workers, each walking its own stride of chunks, so
    // concurrency is bounded no matter how many chunks the store holds.
    let extracts = crate::burst::issue(parallel, |offset| {
        let offset = offset as usize;
        let chunk_texts: Vec<String> = (offset..usable_chunks.len())
            .step_by(parallel as usize)
            .filter_map(|i| usable_chunks.get(i).map(|c| c.text.clone()))
            .collect();
        // The pool calls this closure once per worker, so the shared hint
        // must be cloned per future instead of moved out of the FnMut.
        let question = question.clone();
        async move {
            let mut notes = Vec::new();
            for text in chunk_texts {
                let mut extract_request = json!({
                    "messages": [
                        {"role": "user", "content": format!(
                            "Extract the facts from the passage below that help answer the question. Reply with compact notes only, no preamble.\n\nQuestion: {question}\n\nPassage:\n{text}"
                        )}
                    ],
                    "max_tokens": EXTRACT_MAX_TOKENS,
                });
                merge_system_and_params(request, &mut extract_request);
                strip_alt_token_keys(&mut extract_request);
                match bounded_round(transport, &extract_request, deadline).await {
                    Ok(response) if response.status.is_success() => {
                        let body: Value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
                        notes.push(response_content(&body));
                    }
                    Ok(_) => {} // a failed extract skips its chunk's notes
                    Err(failure) => return Err(failure),
                }
            }
            Ok::<_, DecomposeFailure>(notes)
        }
    })
    .await;

    let mut all_notes: Vec<String> = Vec::new();
    for result in extracts {
        match result {
            Ok(notes) => all_notes.extend(notes),
            Err(failure) => return Err(failure),
        }
    }
    let mut calls = u32::try_from(usable_chunks.len()).unwrap_or(u32::MAX);

    let notes_cap = notes_char_cap(usable_context_tokens);
    let joined = cap_notes(&all_notes, notes_cap);

    let mut reduce_request = json!({
        "messages": [
            {"role": "user", "content": format!(
                "Answer the question using only the notes below.\n\nQuestion: {question}\n\nNotes:\n{joined}"
            )}
        ],
    });
    merge_system_and_params(request, &mut reduce_request);
    // The reduce is a stage call, not the caller's: it gets the stage
    // output cap so a small caller-side `max_tokens` cannot starve the
    // final answer into nothing.
    reduce_request["max_tokens"] = json!(REDUCE_MAX_TOKENS);
    let response = bounded_round(transport, &reduce_request, deadline).await?;
    calls = calls.saturating_add(1);

    Ok(DecomposeOutcome {
        response: Some(response),
        calls,
        parallel,
        selection: Decomposition::MapReduce.as_str(),
        tool_rounds: 0,
        chunk_count,
    })
}

/// Engines disagree on the output-cap key; the stage always speaks
/// `max_tokens` so the cap cannot be silently ignored.
fn strip_alt_token_keys(target: &mut Value) {
    if let Some(map) = target.as_object_mut() {
        map.remove("max_completion_tokens");
        map.remove("max_output_tokens");
    }
}

/// Extract calls keep the original generation parameters (temperature, stop,
/// the template kwargs that state the thinking preference, and so on) so the
/// notes taste like the model's normal output; only the messages and the
/// short output cap are stage-specific.
fn merge_system_and_params(request: &Value, target: &mut Value) {
    let mut messages = system_messages(request);
    if let Some(Value::Array(base)) = target.get_mut("messages") {
        let stage_messages = base.clone();
        messages.extend(stage_messages);
    }
    if let Some(map) = target.as_object_mut() {
        map.insert("messages".to_string(), Value::Array(messages));
        for key in [
            "temperature",
            "top_p",
            "stop",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        ] {
            if let Some(value) = request.get(key) {
                map.insert(key.to_string(), value.clone());
            }
        }
        // The caller's template kwargs state the thinking preference; a
        // stage call that drops them silently re-enables thinking and can
        // burn its whole output budget on reasoning.
        if let Some(kwargs) = request
            .get("chat_template_kwargs")
            .filter(|kwargs| kwargs.is_object())
        {
            map.insert("chat_template_kwargs".to_string(), kwargs.clone());
        }
    }
}

fn notes_char_cap(usable_tokens: u32) -> usize {
    usable_tokens.saturating_sub(NOTES_HEADROOM_TOKENS).max(256) as usize * 4
}

/// Notes lose the oldest material first: later chunks usually carry the
/// answer-relevant tail of the prompt.
fn cap_notes(notes: &[String], cap: usize) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut used = 0;
    for note in notes.iter().rev() {
        if used + note.len() > cap {
            break;
        }
        used += note.len();
        kept.push(note);
    }
    kept.reverse();
    let joined = kept.join("\n");
    if joined.is_empty() {
        return "(no extract notes were produced)".to_string();
    }
    joined
}

fn stub_user_message(question: &str) -> String {
    format!(
        "Your task materials are stored in the gateway context store; you do not see them directly. \
Available tools: {TOOL_PROBE}() outlines the store; {TOOL_SEARCH}(query, max_results) searches it by keyword; \
{TOOL_READ}(chunk_id) returns one chunk in full; {TOOL_QUERY}(prompt) asks yourself a sub-question without tools. \
Work as an orchestrator, not a solver: probe first, plan, take one step per turn, and verify a candidate answer \
before finishing. When you have gathered enough, reply with the answer directly - a reply with no tool call ends the run.\n\n\
Original request (tail): {question}"
    )
}

fn context_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": TOOL_PROBE,
                "description": "Outline of the stored task material: chunk count, sizes, and first lines.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
            }
        },
        {
            "type": "function",
            "function": {
                "name": TOOL_SEARCH,
                "description": "Keyword search over the stored chunks; returns chunk ids, scores, and snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keywords to look for."},
                        "max_results": {"type": "integer", "description": "How many chunks to return (1-8)."}
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": TOOL_READ,
                "description": "Return the full text of one stored chunk by id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "integer", "description": "Chunk id from probe or search."}
                    },
                    "required": ["chunk_id"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": TOOL_QUERY,
                "description": "Ask the model itself one sub-question, without any tools, on a short prompt.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "The sub-question to answer."}
                    },
                    "required": ["prompt"],
                    "additionalProperties": false
                }
            }
        }
    ])
}

/// The engine rejects an orphan tool result, so the assistant turn is
/// replayed verbatim before any message built from it.
fn replay_assistant(body: &Value, messages: &mut Vec<Value>) {
    if let Some(assistant) = body
        .pointer("/choices/0/message")
        .cloned()
        .filter(|m| m.get("role").and_then(Value::as_str).is_some())
    {
        messages.push(assistant);
    }
}

/// The last user message before the reserved final answer call. After
/// tool rounds it simply asks for the answer; when the model never looked
/// (or no round was funded), the gateway retrieves on its behalf so the
/// answer is grounded in the stored context either way.
fn final_instruction(store: &ContextStore, question: &str, tool_rounds: u32) -> String {
    if tool_rounds > 0 {
        return "Provide the final answer now based on what you have gathered; do not call tools."
            .to_string();
    }
    let excerpt = store.tool_result(TOOL_SEARCH, &json!({"query": question}));
    format!(
        "The system searched the stored task material for the original request and found:\n\n\
{excerpt}\n\n\
Answer the original request using this material; do not call tools."
    )
}

#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
async fn agent(
    transport: &dyn ChatRound,
    request: &Value,
    store: &ContextStore,
    remaining_calls: u32,
    deadline: Instant,
) -> Result<DecomposeOutcome, DecomposeFailure> {
    let question = task_hint(request);
    let chunk_count = u32::try_from(store.chunks.len()).unwrap_or(u32::MAX);
    // The caller's budget governs; one call is always reserved for the final
    // plain answer so the loop can never spend everything on tool rounds.
    let budget = remaining_calls.max(1);

    let mut messages = system_messages(request);
    messages.push(json!({"role": "user", "content": stub_user_message(&question)}));

    let mut calls = 0;
    let mut tool_rounds = 0;

    for _round in 0..MAX_AGENT_ROUNDS {
        if calls >= budget.saturating_sub(1) {
            break;
        }
        let mut round_request = request.clone();
        if let Some(map) = round_request.as_object_mut() {
            map.insert("messages".to_string(), Value::Array(messages.clone()));
            map.insert("tools".to_string(), context_tools());
            map.remove("tool_choice");
            // An orchestrator round is a stage call, not the caller's reply.
            map.insert("max_tokens".to_string(), json!(AGENT_MAX_TOKENS));
        }
        let response = bounded_round(transport, &round_request, deadline).await?;
        calls += 1;
        let body: Value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);

        if !message_has_tool_calls(&body) {
            if tool_rounds > 0 {
                // The model has gathered context through the tools; its
                // direct reply is grounded, so it ends the run.
                return Ok(DecomposeOutcome {
                    response: Some(response),
                    calls,
                    parallel: 1,
                    selection: Decomposition::Agent.as_str(),
                    tool_rounds,
                    chunk_count,
                });
            }
            // Round one answered without looking: the reply has seen none
            // of the stored context, so it can never become the answer.
            // Replay it, then let the reserved final call answer from the
            // excerpt the gateway retrieves below.
            replay_assistant(&body, &mut messages);
            break;
        }

        tool_rounds += 1;
        // The assistant turn must be replayed verbatim before its tool
        // results or the child engine rejects the history.
        replay_assistant(&body, &mut messages);
        for tool_call in response_tool_calls(&body) {
            let id = tool_call
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("call");
            let name = tool_call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let arguments = tool_call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let args: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
            let content = if name == TOOL_QUERY {
                sub_query(transport, request, &args, deadline, &mut calls).await?
            } else {
                store.tool_result(name, &args)
            };
            messages.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": content,
            }));
        }
    }

    // Rounds or budget exhausted: ask for the final answer plainly,
    // grounded in the stored context either way.
    messages.push(json!({
        "role": "user",
        "content": final_instruction(store, &question, tool_rounds),
    }));
    let mut final_request = request.clone();
    if let Some(map) = final_request.as_object_mut() {
        map.insert("messages".to_string(), Value::Array(messages));
        map.remove("tools");
        map.remove("tool_choice");
        // The answer the caller receives must be able to finish: keep the
        // caller's cap when it is larger, floor it at the stage budget
        // when it is smaller or absent.
        let tokens = map
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .max(AGENT_MAX_TOKENS);
        map.insert("max_tokens".to_string(), json!(tokens));
    }
    let response = bounded_round(transport, &final_request, deadline).await?;
    calls += 1;

    Ok(DecomposeOutcome {
        response: Some(response),
        calls,
        parallel: 1,
        selection: Decomposition::Agent.as_str(),
        tool_rounds,
        chunk_count,
    })
}

#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
/// Depth-one model sub-call: same transport, no tools, short output. The
/// recursion stops here by construction.
async fn sub_query(
    transport: &dyn ChatRound,
    request: &Value,
    args: &Value,
    deadline: Instant,
    calls: &mut u32,
) -> Result<String, DecomposeFailure> {
    let prompt = args.get("prompt").and_then(Value::as_str).unwrap_or("");
    if prompt.trim().is_empty() {
        return Ok("error: llm_query requires a non-empty 'prompt' string".to_string());
    }
    let mut sub_request = json!({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": SUB_QUERY_MAX_TOKENS,
    });
    strip_alt_token_keys(&mut sub_request);
    if let Some(map) = sub_request.as_object_mut() {
        for key in ["temperature", "top_p", "seed"] {
            if let Some(value) = request.get(key) {
                map.insert(key.to_string(), value.clone());
            }
        }
    }
    let response = bounded_round(transport, &sub_request, deadline).await?;
    *calls += 1;
    let body: Value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
    Ok(capped(&response_content(&body)))
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]

    use super::*;

    fn chunk_by_id(chunks: &[Chunk], id: u32) -> String {
        chunks
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.text.clone())
            .unwrap_or_default()
    }

    #[test]
    fn unit__chunk_text__merges_small_paragraphs_into_one_chunk() {
        let text = "alpha\n\nbeta\n\ngamma";
        let chunks = chunk_text(text, 512);
        assert_eq!(chunks.len(), 1);
        assert!(chunk_by_id(&chunks, 0).contains("alpha"));
        assert!(chunk_by_id(&chunks, 0).contains("gamma"));
    }

    #[test]
    fn unit__chunk_text__splits_long_paragraph_on_sentences() {
        let sentence = "A sentence that is long enough to matter here. ";
        let text = sentence.repeat(40);
        let chunks = chunk_text(&text, 64);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.text.len() <= 64 * 4);
        }
    }

    #[test]
    fn unit__chunk_text__hard_splits_unsplittable_text() {
        let text = "x".repeat(5_000);
        let chunks = chunk_text(&text, 128);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.text.len() <= 128 * 4 + 3);
        }
        assert_eq!(chunks[0].id, 0);
        assert_eq!(chunks[1].id, 1);
    }

    #[test]
    fn unit__search__ranks_by_keyword_score_and_stable_ids() {
        // A tiny chunk budget keeps each paragraph its own chunk so the
        // ranking, not the chunking, is under test here.
        let store = ContextStore::new("gamma gamma gamma alpha\n\nbeta beta\n\ndelta", 8);
        let out = store.search("gamma beta", 8);
        assert!(out.contains("chunk 0"));
        assert!(out.contains("chunk 1"));
        let gamma_pos = out.find("chunk 0").unwrap();
        let beta_pos = out.find("chunk 1").unwrap();
        assert!(gamma_pos < beta_pos, "higher score first: {out}");
    }

    #[test]
    fn unit__search__no_match_reports_it() {
        let store = ContextStore::new("alpha\n\nbeta", 512);
        assert!(store.search("zzz", 8).contains("no chunk matched"));
    }

    /// A chunk hit quotes the lines that matched, so the orchestrator
    /// reads the evidence itself instead of a whole chunk: a 9B model
    /// with thinking off cannot find one line in five thousand tokens.
    #[test]
    fn unit__search__quotes_the_matching_lines_under_each_chunk() {
        let mut text = String::new();
        for n in 1..=30 {
            let line = if n == 20 {
                "observatory window Thursday 03:40 to 04:15"
            } else {
                "routine check ok"
            };
            let _ = writeln!(text, "line {n:02} {line}");
        }
        let store = ContextStore::new(&text, 4096);
        let out = store.search("observatory window Thursday", 4);
        assert!(out.contains("L20:"), "{out}");
        assert!(
            out.contains("observatory window Thursday 03:40 to 04:15"),
            "{out}"
        );
        assert!(!out.contains("L19:"), "{out}");

        let long = "needle word\n".repeat(4_000);
        let store = ContextStore::new(&long, 1_000_000);
        let out = store.search("needle", 8);
        assert!(
            out.len() <= TOOL_OUTPUT_CAP + TRUNCATION_MARKER.len(),
            "{}",
            out.len()
        );
    }

    #[test]
    fn unit__read__returns_none_for_unknown_chunk() {
        let store = ContextStore::new("alpha\n\nbeta", 512);
        assert!(store.read(0).is_some());
        assert!(store.read(9).is_none());
        assert_eq!(
            store.tool_result(TOOL_READ, &json!({"chunk_id": 9})),
            "error: chunk 9 does not exist"
        );
    }

    #[test]
    fn unit__caps__truncate_on_char_boundary_with_marker() {
        let text = "é".repeat(9_000);
        let long_capped = capped(&text);
        assert!(long_capped.len() < 9_000 * 2);
        assert!(long_capped.ends_with(TRUNCATION_MARKER));
        let short = capped("short");
        assert_eq!(short, "short");
    }

    #[test]
    fn unit__task_hint__keeps_the_tail_of_the_last_user_message() {
        let request = json!({
            "messages": [
                {"role": "user", "content": format!("{}Answer: what is the capital?", "x".repeat(1_000))}
            ]
        });
        let hint = task_hint(&request);
        assert!(hint.contains("what is the capital?"));
        assert!(hint.chars().count() <= QUESTION_HINT_CHARS);
    }

    #[test]
    fn unit__conversation_text__joins_roles_and_text_parts() {
        let request = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"}
                ]}
            ]
        });
        let text = conversation_text(&request);
        assert!(text.contains("system: sys"));
        assert!(text.contains("user: part one\npart two"));
    }

    #[test]
    fn unit__stub_message__names_the_store_and_every_tool() {
        let stub = stub_user_message("q");
        for name in [TOOL_PROBE, TOOL_SEARCH, TOOL_READ, TOOL_QUERY] {
            assert!(stub.contains(name), "missing {name}");
        }
        assert!(stub.contains("context store"));
        assert!(stub.contains('q'));
    }

    #[test]
    fn unit__context_tools__defines_exactly_the_four_builtin_tools() {
        let tools = context_tools();
        let names: Vec<&str> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.pointer("/function/name").and_then(Value::as_str).unwrap())
            .collect();
        assert_eq!(names.len(), 4);
        assert!(names.contains(&TOOL_PROBE));
        assert!(names.contains(&TOOL_QUERY));
    }

    #[test]
    fn unit__cap_notes__drops_oldest_notes_first() {
        let notes = vec!["old note".to_string(), "new note".to_string()];
        let out = cap_notes(&notes, "new note".len());
        assert!(out.contains("new note"));
        assert!(!out.contains("old note"));
        assert_ne!(cap_notes(&[], 100), String::new());
    }

    struct MockRound {
        replies: Vec<Value>,
        seen: std::sync::Mutex<Vec<Value>>,
    }

    impl MockRound {
        fn new(replies: Vec<Value>) -> Self {
            Self {
                replies,
                seen: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<Value> {
            self.seen.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl ChatRound for MockRound {
        async fn round(
            &self,
            request: &Value,
        ) -> Result<BufferedResponse, axum::response::Response> {
            self.seen.lock().unwrap().push(request.clone());
            let index = self.seen.lock().unwrap().len() - 1;
            let body = self.replies.get(index).cloned().unwrap_or_else(
                || json!({"choices": [{"message": {"role": "assistant", "content": "fallback"}}]}),
            );
            Ok(BufferedResponse {
                status: reqwest::StatusCode::OK,
                headers: reqwest::header::HeaderMap::new(),
                body: axum::body::Bytes::from(body.to_string()),
            })
        }
    }

    #[tokio::test]
    async fn unit__map_reduce__extracts_per_chunk_then_reduces() {
        let request = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": format!("{}\n\nQuestion: name the fruit?", "para. ".repeat(400))}
            ],
            "temperature": 0.2
        });
        let store = ContextStore::new(&conversation_text(&request), 64);
        let reply = json!({"choices": [{"message": {"role": "assistant", "content": "note"}}]});
        let transport = MockRound::new(vec![reply; 8]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = map_reduce(&transport, &request, &store, 4096, 2, 7, deadline)
            .await
            .unwrap();
        let requests = transport.requests();
        let reduce = requests.last().unwrap();
        assert_ne!(reduce["messages"].as_array().map(Vec::len), Some(0));
        let last = reduce["messages"].as_array().unwrap().last().unwrap();
        assert!(last["content"].as_str().unwrap().contains("Notes:"));
        assert!(
            last["content"]
                .as_str()
                .unwrap()
                .contains("name the fruit?")
        );
        assert_eq!(reduce["temperature"].as_f64(), Some(0.2));
        assert_eq!(outcome.selection, "map_reduce");
        assert_eq!(outcome.calls as usize, requests.len());
        assert!(outcome.chunk_count >= 2);
    }

    #[tokio::test]
    async fn unit__map_reduce__budget_of_one_falls_back_to_a_plain_call() {
        let request = json!({"messages": [{"role": "user", "content": "huge"}]});
        let transport = MockRound::new(vec![
            json!({"choices": [{"message": {"content": "answer"}}]}),
        ]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("huge", 64);
        let outcome = map_reduce(&transport, &request, &store, 4096, 4, 1, deadline)
            .await
            .unwrap();
        assert_eq!(transport.requests().len(), 1);
        assert_eq!(outcome.calls, 1);
    }

    #[tokio::test]
    async fn unit__agent__runs_tool_rounds_then_finishes_on_a_plain_reply() {
        let request = json!({"messages": [{"role": "user", "content": "blob: find the value"}]});
        let tool_reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "blazar__context_read",
                            "arguments": "{\"chunk_id\": 0}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let final_reply = json!({"choices": [{"message": {"role": "assistant", "content": "42"}}]});
        let transport = MockRound::new(vec![tool_reply, final_reply]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("blob: find the value", 64);
        let outcome = agent(&transport, &request, &store, 8, deadline)
            .await
            .unwrap();
        let requests = transport.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(outcome.calls, 2);
        assert_eq!(outcome.tool_rounds, 1);
        assert_eq!(outcome.selection, "agent");
        let first = requests[0]["messages"].as_array().unwrap();
        assert!(
            first[0]["content"]
                .as_str()
                .unwrap()
                .contains("context store")
        );
        assert!(requests[0].get("tools").is_some());
        let second = requests[1]["messages"].as_array().unwrap();
        assert!(
            second
                .iter()
                .any(|m| m["role"] == "tool" && m["content"].as_str().unwrap().contains("blob"))
        );
    }

    #[tokio::test]
    async fn unit__agent__bad_tool_arguments_get_a_bounded_error() {
        let request = json!({"messages": [{"role": "user", "content": "x"}]});
        let tool_reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "blazar__context_read", "arguments": "not json"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let final_reply = json!({"choices": [{"message": {"content": "done"}}]});
        let transport = MockRound::new(vec![tool_reply, final_reply]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("x", 64);
        let outcome = agent(&transport, &request, &store, 8, deadline)
            .await
            .unwrap();
        let second = transport.requests()[1]["messages"]
            .as_array()
            .unwrap()
            .clone();
        assert!(
            second.iter().any(
                |m| m["role"] == "tool" && m["content"].as_str().unwrap().starts_with("error:")
            )
        );
        assert_eq!(outcome.calls, 2);
    }

    #[tokio::test]
    async fn unit__agent__exhausted_rounds_end_with_one_plain_call() {
        let request = json!({"messages": [{"role": "user", "content": "x"}]});
        let tool_reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_n",
                        "type": "function",
                        "function": {"name": "blazar__context_probe", "arguments": "{}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let transport = MockRound::new(vec![tool_reply; 16]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("x", 64);
        let outcome = agent(&transport, &request, &store, 9, deadline)
            .await
            .unwrap();
        let requests = transport.requests();
        assert_eq!(requests.len(), MAX_AGENT_ROUNDS as usize + 1);
        let last = requests.last().unwrap();
        assert!(last.get("tools").is_none());
        assert!(
            last["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_str()
                .unwrap()
                .contains("final answer")
        );
        assert_eq!(outcome.tool_rounds, MAX_AGENT_ROUNDS);
    }

    #[tokio::test]
    async fn unit__sub_query__counts_and_caps() {
        let request = json!({"messages": [{"role": "user", "content": "x"}], "temperature": 0.1});
        let long = "y".repeat(20_000);
        let transport = MockRound::new(vec![json!({"choices": [{"message": {"content": long}}]})]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let mut calls = 0;
        let out = sub_query(
            &transport,
            &request,
            &json!({"prompt": "summarize"}),
            deadline,
            &mut calls,
        )
        .await
        .unwrap();
        assert_eq!(calls, 1);
        assert!(out.contains(TRUNCATION_MARKER));
        let sent = transport.requests()[0].clone();
        assert_eq!(sent["messages"][0]["content"], "summarize");
        assert_eq!(sent["temperature"], json!(0.1));
    }
}
