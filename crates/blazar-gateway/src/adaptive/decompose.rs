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
/// Verbatim document lines the reduce call sees next to the extract notes.
/// Twelve full-width lines: room for a needle and its near misses.
const RETRIEVED_LINES_CHARS: usize = 2_400;
/// Heading the reduce prompt gives the retrieved lines.
const RETRIEVED_HEADING: &str = "\nDocument lines that share words with the question:\n";
/// BM25 saturation and length normalization, the Robertson defaults
/// the retrieval literature settled on.
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;
/// Reciprocal-rank-fusion constant (Cormack et al. 2009): each leg
/// contributes `1 / (60 + rank)` to a chunk's fused score.
const RRF_K: f64 = 60.0;

const TOOL_PROBE: &str = "blazar__context_probe";
const TOOL_SEARCH: &str = "blazar__context_search";
const TOOL_READ: &str = "blazar__context_read";
const TOOL_QUERY: &str = "blazar__llm_query";

/// Terminal failure of a decomposition run; the controller turns `Deadline`
/// into its usual 504 and passes `Lane` through as the final response.
/// `Lane` is boxed so the failure stays small in every stage result.
pub(crate) enum DecomposeFailure {
    Lane(Box<axum::response::Response>),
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
    /// Whether the answer quoted a line the model was shown in this stage.
    /// That is provenance: the quoted line appears in the material. It is
    /// not a finding that the line supports the answer.
    pub(crate) grounded: bool,
}

/// Run one decomposition stage. `request` is the caller's chat request as the
/// engine would have received it; `usable_context_tokens` drives the chunk
/// size; `remaining_calls` is what is left of the request's call budget.
#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
#[allow(clippy::too_many_arguments)] // the stage's flat surface, map_reduce's plus the embed handle
pub(crate) async fn run(
    transport: &dyn ChatRound,
    request: &Value,
    usable_context_tokens: u32,
    mode: Decomposition,
    max_parallel: u32,
    remaining_calls: u32,
    deadline: Instant,
    embed: Option<&dyn EmbedBatch>,
) -> Result<DecomposeOutcome, DecomposeFailure> {
    let chunk_tokens = chunk_cap(usable_context_tokens);
    let mut store = ContextStore::new(&conversation_text(request), chunk_tokens);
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
        Decomposition::Agent => {
            // One batched embeddings call up front funds the search
            // tool's semantic leg for the whole run. It is charged to
            // the request's call budget like any other sub-call; a leg
            // the lane cannot serve leaves the run lexical, not failed,
            // and is never retried.
            let mut charged = 0u32;
            if let Some(embed) = embed {
                let texts: Vec<String> = store
                    .chunks
                    .iter()
                    .map(|chunk| chunk.text.clone())
                    .collect();
                if !texts.is_empty() {
                    charged = 1;
                    // A short or malformed batch is dropped, never
                    // adopted; the attempt is still charged.
                    if let Some(vectors) = embed.embed(texts).await
                        && vectors.len() == store.chunks.len()
                    {
                        store.semantic = Some(vectors);
                    }
                }
            }
            let mut outcome = agent(
                transport,
                request,
                &store,
                remaining_calls.saturating_sub(charged),
                deadline,
                embed,
            )
            .await?;
            outcome.calls += charged;
            Ok(outcome)
        }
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

/// One batched embeddings call the search tool's semantic leg can
/// make: one vector per input text, or `None` when the lane cannot
/// serve them - the stage then ranks lexically only and says so in
/// the tool's output. The controller owns the call and resolves the
/// lane; the stage never spawns or warms anything.
pub(crate) trait EmbedBatch: Send + Sync {
    fn embed(
        &self,
        texts: Vec<String>,
    ) -> futures::future::BoxFuture<'static, Option<Vec<Vec<f64>>>>;
}

/// BM25 corpus statistics over the store's chunks: per-document term
/// frequencies, document lengths and per-term document frequencies.
/// `score` is the textbook sum of saturated, length-normalized
/// term contributions weighted by inverse document frequency.
struct Bm25Index {
    /// Term frequency per chunk, keyed by the chunk's store position.
    docs: Vec<std::collections::HashMap<String, u32>>,
    lengths: Vec<usize>,
    avgdl: f64,
    /// How many chunks hold each term at least once.
    df: std::collections::HashMap<String, u32>,
}

impl Bm25Index {
    #[allow(clippy::cast_precision_loss)] // corpus lengths sit far below 2^53
    fn new(texts: &[&str]) -> Self {
        let mut docs = Vec::with_capacity(texts.len());
        let mut lengths = Vec::with_capacity(texts.len());
        let mut df: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        for text in texts {
            let mut counts: std::collections::HashMap<String, u32> =
                std::collections::HashMap::new();
            for term in tokenize(text) {
                *counts.entry(term).or_insert(0) += 1;
            }
            for term in counts.keys() {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
            lengths.push(
                counts
                    .values()
                    .map(|tf| usize::try_from(*tf).unwrap_or(usize::MAX))
                    .sum(),
            );
            docs.push(counts);
        }
        let total: usize = lengths.iter().sum();
        let avgdl = if lengths.is_empty() {
            0.0
        } else {
            total as f64 / lengths.len() as f64
        };
        Self {
            docs,
            lengths,
            avgdl,
            df,
        }
    }

    /// The BM25 score of one chunk for one query. Terms the chunk does
    /// not hold contribute nothing; a query that shares no term scores
    /// zero, the same "no match" the word-count scorer produced.
    #[allow(clippy::cast_precision_loss)] // corpus lengths sit far below 2^53
    fn score(&self, query: &[String], doc: usize) -> f64 {
        let n = self.docs.len() as f64;
        let dl = f64::from(u32::try_from(self.lengths[doc]).unwrap_or(u32::MAX));
        let norm = BM25_K1 * (1.0 - BM25_B + BM25_B * dl / self.avgdl.max(1.0));
        query
            .iter()
            .filter_map(|term| {
                let tf = f64::from(self.docs[doc].get(term.as_str()).copied().unwrap_or(0));
                if tf == 0.0 {
                    return None;
                }
                let df = f64::from(self.df.get(term.as_str()).copied().unwrap_or(0));
                let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                Some(idf * (tf * (BM25_K1 + 1.0)) / (tf + norm))
            })
            .sum()
    }
}

/// Cosine similarity of two vectors; mismatched lengths or a zero norm
/// mean no measurable similarity, which ranks as zero.
fn cosine(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

/// Reciprocal-rank fusion of the lexical ranking with the semantic
/// one. Each list arrives sorted best-first; a chunk scores
/// `1 / (RRF_K + rank)` per leg it appears in, so a chunk both legs
/// like wins and a leg disagreement surfaces both candidates instead
/// of the lexical one alone. `None` fuses nothing: the lexical order
/// stands. Ties keep the lower chunk id first, document order.
fn rrf_fuse(lexical: &[(u32, f64)], semantic: Option<&[(u32, f64)]>) -> Vec<(u32, f64)> {
    let mut fused: Vec<(u32, f64)> = lexical
        .iter()
        .enumerate()
        .map(|(rank, (id, _))| {
            (
                *id,
                1.0 / (RRF_K + f64::from(u32::try_from(rank + 1).unwrap_or(u32::MAX))),
            )
        })
        .collect();
    if let Some(semantic) = semantic {
        for (rank, (id, _)) in semantic.iter().enumerate() {
            let contribution =
                1.0 / (RRF_K + f64::from(u32::try_from(rank + 1).unwrap_or(u32::MAX)));
            match fused.iter_mut().find(|(held, _)| held == id) {
                Some(entry) => entry.1 += contribution,
                None => fused.push((*id, contribution)),
            }
        }
    }
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    fused
}

/// One stored chunk of the original prompt, numbered by store
/// position.
struct Chunk {
    id: u32,
    text: String,
}

/// The request-side home of the original prompt: chunked once, then served to
/// the orchestrator through the deterministic tools.
struct ContextStore {
    chunks: Vec<Chunk>,
    chars: usize,
    /// BM25 statistics over the chunks, built once with the store.
    bm25: Bm25Index,
    /// The chunks' embedding vectors, one per chunk in store order,
    /// embedded once at the start of a run whose search has a semantic
    /// leg. `None` while the run is purely lexical.
    semantic: Option<Vec<Vec<f64>>>,
}

impl ContextStore {
    fn new(text: &str, max_chunk_tokens: u32) -> Self {
        let chunks = chunk_text(text, max_chunk_tokens);
        let chars = chunks.iter().map(|c| c.text.len()).sum();
        let texts: Vec<&str> = chunks.iter().map(|chunk| chunk.text.as_str()).collect();
        Self {
            bm25: Bm25Index::new(&texts),
            chunks,
            chars,
            semantic: None,
        }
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

    /// The chunks whose BM25 score for `query` is positive, best
    /// first, document order among equals, at most `max_results` of
    /// them. A question that shares no term with the corpus yields an
    /// empty list, the same "no match" the word-count scorer produced.
    fn lexical_hits(&self, query: &str, max_results: usize) -> Vec<(u32, f64)> {
        let terms = tokenize(query);
        let mut hits: Vec<(u32, f64)> = self
            .bm25
            .docs
            .iter()
            .enumerate()
            .map(|(doc, _)| (self.chunks[doc].id, self.bm25.score(&terms, doc)))
            .filter(|(_, score)| *score > 0.0)
            .collect();
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        hits.truncate(max_results);
        hits
    }

    /// The rendered search hit per matching chunk: its scored header
    /// line followed by the lines it matched, best first. The search
    /// tool concatenates them as-is; the final-answer fallback folds
    /// them to the prompt's edges.
    fn search_hit_blocks(&self, query: &str, max_results: usize) -> Vec<String> {
        let take = max_results.clamp(1, SEARCH_MAX_RESULTS);
        let hits = self.lexical_hits(query, take);
        let words = tokenize(query);
        let mut blocks = Vec::with_capacity(hits.len());
        for (id, score) in hits {
            let chunk = self
                .chunks
                .iter()
                .find(|chunk| chunk.id == id)
                .expect("hit ids come from the store");
            let head: String = chunk.text.chars().take(120).collect();
            let mut block = format!("chunk {} (bm25 {score:.1}): {}\n", chunk.id, head.trim());
            block.push_str(&matching_lines(&chunk.text, &words));
            blocks.push(block);
        }
        blocks
    }

    fn search(&self, query: &str, max_results: usize) -> String {
        let blocks = self.search_hit_blocks(query, max_results);
        if blocks.is_empty() {
            return "no chunk matched the query words".to_string();
        }
        let mut out = format!("{} matching chunks:\n", blocks.len());
        for block in blocks {
            out.push_str(&block);
        }
        capped(&out)
    }

    fn read(&self, id: u32) -> Option<&str> {
        self.chunks
            .iter()
            .find(|chunk| chunk.id == id)
            .map(|chunk| chunk.text.as_str())
    }

    /// The passages of the whole store that share the rarest words with the
    /// query, verbatim and ranked. Map-reduce extracts only the chunks its
    /// budget covers, so a line outside them never reached the reduce call
    /// (live receipt 2026-11-28: a maintenance window was reported as
    /// absent). This retrieval costs no model call. A passage qualifies
    /// when it shares two query words, or one word that over half the
    /// chunks lack; the question's own echo is left out; ties keep document
    /// order.
    fn retrieved_lines(&self, query: &str, char_cap: usize) -> String {
        let words = tokenize(query);
        if words.is_empty() {
            return String::new();
        }
        let chunk_total = u32::try_from(self.chunks.len()).unwrap_or(u32::MAX);
        // A word every chunk holds weighs 1, a word one chunk holds weighs
        // the chunk count: the rare words decide the ranking.
        let rarity: Vec<u32> = words
            .iter()
            .map(|word| {
                let holders = self
                    .chunks
                    .iter()
                    .filter(|chunk| chunk.text.to_lowercase().contains(word.as_str()))
                    .count();
                u32::try_from(self.chunks.len() - holders + 1).unwrap_or(u32::MAX)
            })
            .collect();
        let query_lower = query.trim().to_lowercase();
        let leave_out_echo = query_lower.chars().count() >= 16;
        let mut ranked: Vec<(u32, u32, usize, &str)> = Vec::new();
        for chunk in &self.chunks {
            for (no, passage) in passages(&chunk.text).into_iter().enumerate() {
                let lower = passage.to_lowercase();
                if leave_out_echo && lower.contains(&query_lower) {
                    continue;
                }
                let mut score = 0u32;
                let mut distinct = 0usize;
                let mut rarest = 0u32;
                for (word, weight) in words.iter().zip(&rarity) {
                    if lower.contains(word.as_str()) {
                        score = score.saturating_add(*weight);
                        distinct += 1;
                        rarest = rarest.max(*weight);
                    }
                }
                if distinct >= 2 || (distinct == 1 && rarest > chunk_total / 2) {
                    ranked.push((score, chunk.id, no, passage));
                }
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut out = String::new();
        for (_, id, no, passage) in ranked {
            let shown: String = passage.trim().chars().take(SEARCH_LINE_CHARS).collect();
            let entry = format!("  chunk {id} P{}: {shown}\n", no + 1);
            if out.len() + entry.len() > char_cap {
                break;
            }
            out.push_str(&entry);
        }
        out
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

    /// The `limit` chunks most likely to answer `question`, best first
    /// by BM25 rank, document order among equals. A question that
    /// shares no term with any chunk leaves the document order
    /// untouched. The rank order is what the reduce prompt's edge
    /// placement consumes.
    fn chunks_by_relevance(&self, question: &str, limit: usize) -> Vec<&Chunk> {
        let ranked = self.lexical_hits(question, limit);
        if ranked.is_empty() {
            // A question that shares no term with any chunk leaves the
            // document order untouched.
            return self.chunks.iter().take(limit).collect();
        }
        ranked
            .iter()
            .map(|(id, _)| usize::try_from(*id).unwrap_or(usize::MAX))
            .map(|index| &self.chunks[index])
            .collect()
    }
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

/// The passages a chunk is retrieved by: a sentence, or, when a sentence
/// runs longer than a line, word-bounded runs of at most a line. The pieces
/// joined again are the original text, so a quoted passage is verbatim.
fn passages(text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for sentence in text.split_inclusive(['.', '?', '!', '\n']) {
        if sentence.trim().is_empty() {
            continue;
        }
        let long = sentence.len() > SEARCH_LINE_CHARS;
        let mut start = 0;
        let mut cut = None;
        for (idx, ch) in sentence.char_indices() {
            let end = idx + ch.len_utf8();
            if long && end - start > SEARCH_LINE_CHARS {
                let at = cut.filter(|at| *at > start).unwrap_or(end);
                out.push(&sentence[start..at]);
                start = at;
                cut = None;
            }
            if ch.is_whitespace() {
                cut = Some(end);
            }
        }
        if !sentence[start..].trim().is_empty() {
            out.push(&sentence[start..]);
        }
    }
    out
}

/// The query's terms, lowercased and split on non-alphanumerics, two
/// characters and up, deduplicated. The same tokenizer feeds the BM25
/// index, the matching-line picker and the passage retrieval, so a term
/// counts for a chunk only when the chunk holds it as a word, never as
/// a substring of a longer one.
fn tokenize(query: &str) -> Vec<String> {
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
        Ok(Err(response)) => Err(DecomposeFailure::Lane(Box::new(response))),
        Err(_) => Err(DecomposeFailure::Deadline),
    }
}

#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
/// The shortest quote, counted in letters and digits, that can vouch for an
/// answer.
const MIN_EVIDENCE_CHARS: usize = 6;

const GROUNDED_ANSWER_NOW: &str = "\n\nWrite the reply as exactly two lines:\nAnswer: <the answer, or unknown>\nEvidence: <one line copied word for word from the material above that supports it>";

const GROUNDED_ANSWER_WHEN_READY: &str = "\n\nWhen you give the final answer, write it as exactly two lines:\nAnswer: <the answer, or unknown>\nEvidence: <one line copied word for word from the material above that supports it>";

const UNQUOTED_REPLY: &str = "That reply quoted nothing from the material you were shown. Answer again from it and copy the supporting line after Evidence:";

/// A stage reply written as an `Answer:` line and an `Evidence:` line.
struct GroundedReply {
    answer: Option<String>,
    evidence: Option<String>,
}

/// The value after `label:` on a line, ignoring bullets and bold markers
/// around the label. A line that carries no such label gives `None`.
fn labelled_value(line: &str, label: &str) -> Option<String> {
    let text = line.trim().trim_start_matches(['-', '*', ' ']);
    let head = text.get(..label.len())?;
    if !head.eq_ignore_ascii_case(label) {
        return None;
    }
    let value = text[label.len()..]
        .trim_start_matches(['*', ' '])
        .strip_prefix(':')?
        .trim()
        .trim_matches('*')
        .trim();
    (!value.is_empty()).then(|| value.to_string())
}

/// `text` reduced to its lowercase letters and digits, so spacing, case and
/// punctuation cannot tell a quote apart from its source.
fn letter_digits(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .flat_map(char::to_lowercase)
        .collect()
}

/// Whether `quote` copies a passage of `material`. A quote too short to be
/// more than a label is never evidence.
fn quote_is_in(quote: &str, material: &str) -> bool {
    let quote = quote.trim();
    let haystack = letter_digits(material);
    let needle = letter_digits(quote);
    if needle.chars().count() >= MIN_EVIDENCE_CHARS && haystack.contains(&needle) {
        return true;
    }
    // A quote that carries a prefix of its own, such as a line number the
    // model added, still matches without its first word.
    let first_word = quote.split_whitespace().next();
    match first_word {
        Some(word) if quote.len() > word.len() => {
            let tail = letter_digits(&quote[word.len()..]);
            tail.chars().count() >= MIN_EVIDENCE_CHARS && haystack.contains(&tail)
        }
        _ => false,
    }
}

/// The first `Answer:` and `Evidence:` lines of a stage reply.
fn parse_grounded_reply(content: &str) -> GroundedReply {
    let mut reply = GroundedReply {
        answer: None,
        evidence: None,
    };
    for line in content.lines() {
        let answer = labelled_value(line, "Answer");
        let evidence = labelled_value(line, "Evidence");
        reply.answer = reply.answer.or(answer);
        reply.evidence = reply.evidence.or(evidence);
    }
    reply
}

/// Whether the reply's evidence quotes a passage of the `material` it was
/// written from. A quotation shows where the line came from; whether the
/// line supports the answer is a judgement this check does not make.
fn evidence_is_quoted(reply: &GroundedReply, material: &str) -> bool {
    reply
        .evidence
        .as_deref()
        .is_some_and(|quote| quote_is_in(quote, material))
}

fn stage_content(response: &BufferedResponse) -> String {
    let body: Value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
    response_content(&body)
}

/// The stage reply reduced to its `Answer:` text, which is all the caller
/// asked for. A reply without the label, or a body that is not a chat
/// completion, is returned unchanged.
fn answer_only(response: BufferedResponse, reply: &GroundedReply) -> BufferedResponse {
    let Some(answer) = reply.answer.as_deref() else {
        return response;
    };
    let Ok(mut body) = serde_json::from_slice::<Value>(&response.body) else {
        return response;
    };
    let Some(content) = body.pointer_mut("/choices/0/message/content") else {
        return response;
    };
    if !content.is_string() {
        return response;
    }
    *content = Value::String(answer.to_string());
    let Ok(bytes) = serde_json::to_vec(&body) else {
        return response;
    };
    let mut response = response;
    response.body = axum::body::Bytes::from(bytes);
    response.headers.remove(reqwest::header::CONTENT_LENGTH);
    response
}
/// Run the reduce and check that its reply quotes the notes. A reply that
/// quotes nothing is asked once more while the budget allows; a retry that
/// fails leaves the first reply, unquoted. The reply comes back reduced
/// to its answer, with whether that answer is grounded.
async fn reduce_with_evidence(
    transport: &dyn ChatRound,
    reduce_request: &mut Value,
    notes: &str,
    budget: u32,
    calls: &mut u32,
    deadline: Instant,
) -> Result<(BufferedResponse, bool), DecomposeFailure> {
    let response = bounded_round(transport, reduce_request, deadline).await?;
    *calls = calls.saturating_add(1);
    let written = stage_content(&response);
    let mut reply = parse_grounded_reply(&written);
    let mut grounded = evidence_is_quoted(&reply, notes);
    let mut response = answer_only(response, &reply);
    if grounded || *calls >= budget {
        return Ok((response, grounded));
    }
    // The reply is replayed and the model is told that its quote was not in
    // the notes.
    if let Some(turns) = reduce_request
        .get_mut("messages")
        .and_then(Value::as_array_mut)
    {
        turns.push(json!({"role": "assistant", "content": written}));
        turns.push(json!({"role": "user", "content": UNQUOTED_REPLY}));
    }
    *calls += 1;
    match bounded_round(transport, reduce_request, deadline).await {
        Ok(again) if again.status.is_success() => {
            let again_reply = parse_grounded_reply(&stage_content(&again));
            grounded = evidence_is_quoted(&again_reply, notes);
            if again_reply.answer.is_some() || grounded {
                reply = again_reply;
                response = answer_only(again, &reply);
            }
        }
        Ok(again) => {
            tracing::warn!(
                status = %again.status,
                "the unquoted reduce retry was refused; the first reply stands"
            );
        }
        Err(failure) => {
            tracing::warn!(
                error = ?failure,
                "the unquoted reduce retry failed; the first reply stands"
            );
        }
    }
    Ok((response, grounded))
}

/// The reply reduced to its answer, with whether that answer quotes a
/// passage of `material`.
fn checked_answer(response: BufferedResponse, material: &str) -> (BufferedResponse, bool) {
    let reply = parse_grounded_reply(&stage_content(&response));
    let grounded = evidence_is_quoted(&reply, material);
    (answer_only(response, &reply), grounded)
}

/// The reply as the caller's answer, when it quotes a line of `material`.
fn quoted_answer(response: BufferedResponse, material: &str) -> Option<BufferedResponse> {
    let (answer, grounded) = checked_answer(response, material);
    grounded.then_some(answer)
}

/// The caller's side of a decomposition run: what every stage call needs.
#[derive(Clone, Copy)]
struct RunContext<'a> {
    transport: &'a dyn ChatRound,
    request: &'a Value,
    store: &'a ContextStore,
    deadline: Instant,
    embed: Option<&'a dyn EmbedBatch>,
}

impl RunContext<'_> {
    /// Run the tools the reply calls and append their results to the
    /// conversation and to `seen`, the material a later reply has to quote
    /// from.
    async fn run_tools(
        &self,
        body: &Value,
        messages: &mut Vec<Value>,
        seen: &mut String,
        calls: &mut u32,
    ) -> Result<(), DecomposeFailure> {
        let Self {
            transport,
            request,
            store,
            deadline,
            embed: _,
        } = *self;
        for tool_call in response_tool_calls(body) {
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
                sub_query(transport, request, &args, deadline, calls).await?
            } else if name == TOOL_SEARCH {
                self.search_tool(&args, calls).await
            } else {
                store.tool_result(name, &args)
            };
            seen.push_str(&content);
            seen.push('\n');
            messages.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": content,
            }));
        }
        Ok(())
    }

    /// The search tool with its optional semantic leg. The store's BM25
    /// ranking always runs; when an embed lane is available the query is
    /// embedded and cosined against the chunk vectors embedded at the
    /// start of the run, and the two rankings are fused by reciprocal
    /// rank, so a chunk both legs like wins and a disagreement surfaces
    /// both candidates. The semantic leg costs one sub-call, the same
    /// as a sub-query. A lane that cannot serve the query - or a run
    /// whose chunk vectors never landed - leaves the ranking lexical
    /// with a note, never a failed tool round.
    fn chunks_lookup(&self, id: u32) -> &Chunk {
        self.store
            .chunks
            .iter()
            .find(|chunk| chunk.id == id)
            .expect("search hits come from the store")
    }

    async fn search_tool(&self, args: &Value, calls: &mut u32) -> String {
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
        let Some(embed) = self.embed else {
            return self.store.search(query, max_results);
        };
        // The semantic leg is one embeddings call, charged like a
        // sub-query whether or not the lane serves it.
        *calls += 1;
        let query_vector = embed
            .embed(vec![query.to_string()])
            .await
            .and_then(|mut vectors| vectors.pop());
        let served = query_vector.is_some();
        let semantic = match (query_vector, &self.store.semantic) {
            (Some(query_vector), Some(chunk_vectors)) => {
                let mut hits: Vec<(u32, f64)> = chunk_vectors
                    .iter()
                    .zip(&self.store.chunks)
                    .map(|(vector, chunk)| (chunk.id, cosine(vector, &query_vector)))
                    .filter(|(_, similarity)| *similarity > 0.0)
                    .collect();
                hits.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                hits
            }
            _ => Vec::new(),
        };
        if !served || self.store.semantic.is_none() {
            // The lane could not embed the query, or the run never
            // landed its chunk vectors: either way the semantic leg is
            // unavailable and the ranking says so instead of silently
            // pretending to be fused.
            return format!(
                "semantic leg unavailable; lexical ranking:\n{}",
                self.store.search(query, max_results)
            );
        }
        let take = max_results.clamp(1, SEARCH_MAX_RESULTS);
        let lexical = self.store.lexical_hits(query, take);
        let fused = rrf_fuse(&lexical, (!semantic.is_empty()).then_some(&semantic));
        if fused.is_empty() {
            return "no chunk matched the query words".to_string();
        }
        let words = tokenize(query);
        let mut out = format!("{} matching chunks:\n", fused.len().min(take));
        for (id, fused_score) in fused.into_iter().take(take) {
            let bm25 = lexical
                .iter()
                .find(|(hit, _)| *hit == id)
                .map_or(0.0, |(_, score)| *score);
            let similarity = semantic
                .iter()
                .find(|(hit, _)| *hit == id)
                .map_or(0.0, |(_, score)| *score);
            let chunk = self.chunks_lookup(id);
            let head: String = chunk.text.chars().take(120).collect();
            let _ = writeln!(
                out,
                "chunk {} (rrf {fused_score:.3}, bm25 {bm25:.1}, cosine {similarity:.2}): {}",
                chunk.id,
                head.trim()
            );
            out.push_str(&matching_lines(&chunk.text, &words));
        }
        capped(&out)
    }
}

#[allow(clippy::too_many_lines)] // extract pool plus the ranked, edge-folded reduce assembly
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
            grounded: false,
            chunk_count,
        });
    }

    let usable_chunks = store.chunks_by_relevance(&question, (budget - 1) as usize);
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
        let chunk_texts: Vec<(usize, String)> = (offset..usable_chunks.len())
            .step_by(parallel as usize)
            .filter_map(|i| usable_chunks.get(i).map(|c| (i, c.text.clone())))
            .collect();
        // The pool calls this closure once per worker, so the shared hint
        // must be cloned per future instead of moved out of the FnMut.
        let question = question.clone();
        async move {
            let mut notes: Vec<(usize, String)> = Vec::new();
            for (rank, text) in chunk_texts {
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
                        notes.push((rank, response_content(&body)));
                    }
                    Ok(_) => {} // a failed extract skips its chunk's notes
                    Err(failure) => return Err(failure),
                }
            }
            Ok::<_, DecomposeFailure>(notes)
        }
    })
    .await;

    // Each extract carries the rank of its chunk so the notes can be
    // re-ordered best-first no matter which worker produced them.
    let mut all_notes: Vec<(usize, String)> = Vec::new();
    for result in extracts {
        match result {
            Ok(notes) => all_notes.extend(notes),
            Err(failure) => return Err(failure),
        }
    }
    all_notes.sort_by_key(|(rank, _)| *rank);
    let ranked_notes: Vec<String> = all_notes.into_iter().map(|(_, note)| note).collect();
    let mut calls = u32::try_from(usable_chunks.len()).unwrap_or(u32::MAX);

    // The notes that survive the cap are the best-ranked ones, and they
    // are dealt to the prompt's edges: strongest note first, runner-up
    // last, weakest in the middle where attention is lowest.
    let notes_cap = notes_char_cap(usable_context_tokens);
    let folded = fold_to_edges(&cap_notes(&ranked_notes, notes_cap));
    let notes = if folded.is_empty() {
        "(no extract notes were produced)".to_string()
    } else {
        folded.join("\n")
    };
    // The extracts cover the chunks their budget reached; the retrieved
    // lines bring the matching passages of every other chunk to the same
    // call, at no model cost.
    let retrieved = store.retrieved_lines(&question, RETRIEVED_LINES_CHARS);
    let material = format!("{notes}\n{retrieved}");
    let joined = if retrieved.is_empty() {
        format!("{notes}\n{GROUNDED_ANSWER_NOW}")
    } else {
        format!("{notes}\n{RETRIEVED_HEADING}{retrieved}{GROUNDED_ANSWER_NOW}")
    };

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
    let (response, grounded) = reduce_with_evidence(
        transport,
        &mut reduce_request,
        &material,
        budget,
        &mut calls,
        deadline,
    )
    .await?;

    Ok(DecomposeOutcome {
        response: Some(response),
        calls,
        parallel,
        selection: Decomposition::MapReduce.as_str(),
        tool_rounds: 0,
        chunk_count,
        grounded,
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

/// Deal a best-first ranking onto the two edges of a prompt: the best
/// item opens the block, the second best closes it, and the weakest
/// material lands mid-list where attention is lowest - the U-shaped
/// attention profile long contexts show (Liu et al. 2023, "Lost in the
/// Middle"). Rank `r` ends up `ceil(r / 2)` slots from an edge. Only
/// the final-assembly prompts fold; tool output keeps its ranked order
/// because it rides the conversation history chronologically.
fn fold_to_edges<T: Clone>(items: &[T]) -> Vec<T> {
    let mut head: Vec<T> = Vec::with_capacity(items.len());
    let mut tail: Vec<T> = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        if index % 2 == 0 {
            head.push(item.clone());
        } else {
            tail.push(item.clone());
        }
    }
    tail.reverse();
    head.extend(tail);
    head
}

/// The best-fitting prefix of a rank-ordered note list: the ranking
/// that picked the chunks also decides what survives the cap, so the
/// notes the reduce prompt keeps are the ones most likely to answer.
fn cap_notes(notes: &[String], cap: usize) -> Vec<&str> {
    let mut kept: Vec<&str> = Vec::new();
    let mut used = 0;
    for note in notes {
        if used + note.len() > cap {
            break;
        }
        used += note.len();
        kept.push(note.as_str());
    }
    kept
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
    // An empty question keeps the tool's own complaint: the fallback
    // quotes what the search would say, not a silent no-match.
    if question.trim().is_empty() {
        let excerpt = store.tool_result(TOOL_SEARCH, &json!({"query": question}));
        return format!(
            "The system searched the stored task material for the original request and found:\n\n\
{excerpt}\n\n\
Answer the original request using this material; do not call tools."
        );
    }
    // The no-tool fallback quotes the search hits the way the tool
    // would, but deals them to the prompt's edges: the strongest hit
    // opens the excerpt, the runner-up closes it, the weakest sits
    // mid-list where attention is lowest.
    let blocks = store.search_hit_blocks(question, SEARCH_DEFAULT_RESULTS);
    let excerpt = if blocks.is_empty() {
        "no chunk matched the query words".to_string()
    } else {
        capped(&format!(
            "{} matching chunks:\n{}",
            blocks.len(),
            fold_to_edges(&blocks).concat()
        ))
    };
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
    embed: Option<&dyn EmbedBatch>,
) -> Result<DecomposeOutcome, DecomposeFailure> {
    let question = task_hint(request);
    let chunk_count = u32::try_from(store.chunks.len()).unwrap_or(u32::MAX);
    // The caller's budget governs; one call is always reserved for the final
    // plain answer so the loop can never spend everything on tool rounds.
    let budget = remaining_calls.max(1);

    let mut messages = system_messages(request);
    // Every line the tools return is kept as the material a reply has to
    // quote from.
    let mut seen = String::new();
    messages.push(json!({
        "role": "user",
        "content": format!("{}{GROUNDED_ANSWER_WHEN_READY}", stub_user_message(&question)),
    }));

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
                // The model has gathered context through the tools. Its
                // reply ends the run only when it quotes a line the tools
                // returned; otherwise it is replayed with a correction and
                // the loop asks again inside the same budget.
                if let Some(answer) = quoted_answer(response, &seen) {
                    return Ok(DecomposeOutcome {
                        response: Some(answer),
                        calls,
                        parallel: 1,
                        selection: Decomposition::Agent.as_str(),
                        tool_rounds,
                        chunk_count,
                        grounded: true,
                    });
                }
                replay_assistant(&body, &mut messages);
                messages.push(json!({"role": "user", "content": UNQUOTED_REPLY}));
                continue;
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
        RunContext {
            transport,
            request,
            store,
            deadline,
            embed,
        }
        .run_tools(&body, &mut messages, &mut seen, &mut calls)
        .await?;
    }

    // Rounds or budget exhausted: ask for the final answer plainly,
    // grounded in the stored context either way.
    let instruction = format!(
        "{}{GROUNDED_ANSWER_NOW}",
        final_instruction(store, &question, tool_rounds)
    );
    let material = format!("{seen}\n{instruction}");
    messages.push(json!({"role": "user", "content": instruction}));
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
    let (response, grounded) = checked_answer(response, &material);

    Ok(DecomposeOutcome {
        response: Some(response),
        calls,
        parallel: 1,
        selection: Decomposition::Agent.as_str(),
        tool_rounds,
        chunk_count,
        grounded,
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
    fn unit__cap_notes__keeps_the_strongest_notes_under_the_cap() {
        // The input arrives rank-ordered, best first.
        let notes = vec!["best note".to_string(), "weakest note".to_string()];
        let kept = cap_notes(&notes, "best note".len());
        assert_eq!(kept, vec!["best note"]);
        // An oversized best note still opens the prompt rather than
        // leaving it empty; the placeholder is the caller's concern.
        assert_eq!(cap_notes(&[], 100), [] as [&str; 0]);
        assert_eq!(
            cap_notes(&["a very long note".to_string()], 4),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn unit__fold_to_edges__deals_the_best_to_the_prompt_edges() {
        let ranked = ["1", "2", "3", "4", "5", "6"];
        assert_eq!(fold_to_edges(&ranked), ["1", "3", "5", "6", "4", "2"]);
        // The best opens, the runner-up closes, the worst sits mid-list.
        assert_eq!(fold_to_edges(&["a", "b"]), ["a", "b"]);
        assert_eq!(fold_to_edges(&["a"]), ["a"]);
        assert_eq!(fold_to_edges::<&str>(&[]), [] as [&str; 0]);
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
    async fn unit__map_reduce__places_the_strongest_notes_at_the_prompt_edges() {
        // Three equally sized chunks whose only differing term is the
        // fruit: the BM25 rank is the term-frequency order 3, 2, 1.
        let para = |hits: usize| "fruit ".repeat(hits) + &"x".repeat(60 - 6 * hits);
        let text = format!("{}\n\n{}\n\n{}", para(3), para(2), para(1));
        let request = json!({
            "messages": [{"role": "user", "content": "Question: name the fruit?"}]
        });
        let store = ContextStore::new(&text, 16);
        let transport = MockRound::new(vec![
            json!({"choices": [{"message": {"content": "best note"}}]}),
            json!({"choices": [{"message": {"content": "second note"}}]}),
            json!({"choices": [{"message": {"content": "third note"}}]}),
            json!({"choices": [{"message": {"content": "Answer: ripe\nEvidence: best note"}}]}),
        ]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = map_reduce(&transport, &request, &store, 4096, 1, 8, deadline)
            .await
            .unwrap();
        let requests = transport.requests();
        assert_eq!(requests.len(), 4, "three extracts and one reduce");
        let reduce = requests.last().unwrap();
        let content = reduce["messages"]
            .as_array()
            .and_then(|turns| turns.last())
            .and_then(|turn| turn["content"].as_str())
            .expect("the reduce request carries the notes");
        // The fold deals rank 1 to the head, rank 2 to the tail, rank 3
        // to the middle: the runner-up closes the notes block.
        assert!(
            content.contains("best note\nthird note\nsecond note\n\n\nWrite the reply"),
            "the notes arrive edge-folded, best first and runner-up last: {content}"
        );
        assert!(outcome.grounded);
        assert_eq!(outcome.calls, 4);
    }

    #[test]
    fn unit__final_instruction__folds_the_excerpt_hits_to_the_prompt_edges() {
        let para = |hits: usize| "fruit ".repeat(hits) + &"x".repeat(60 - 6 * hits);
        let text = format!("{}\n\n{}\n\n{}", para(3), para(2), para(1));
        let store = ContextStore::new(&text, 16);
        let instruction = final_instruction(&store, "name the fruit", 0);
        let position = |needle: &str| instruction.find(needle).expect(needle);
        // Hit order in the folded excerpt: chunk 0 (best) opens, chunk 2
        // (rank 3) sits mid-list, chunk 1 (runner-up) closes it.
        assert!(position("chunk 0 (bm25") < position("chunk 2 (bm25"));
        assert!(position("chunk 2 (bm25") < position("chunk 1 (bm25"));
        assert!(instruction.contains("3 matching chunks:"));
        // A run that already used tools is told to answer, not search.
        assert_eq!(
            final_instruction(&store, "name the fruit", 1),
            "Provide the final answer now based on what you have gathered; do not call tools."
        );
        // An empty question keeps the search tool's own complaint
        // instead of a silent no-match.
        assert!(final_instruction(&store, "", 0).contains("error: search requires"));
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
        let final_reply = json!({"choices": [{"message": {"role": "assistant", "content": "Answer: 42\nEvidence: blob: find the value"}}]});
        let transport = MockRound::new(vec![tool_reply, final_reply]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("blob: find the value", 64);
        let outcome = agent(&transport, &request, &store, 8, deadline, None)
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
        let error = ContextStore::new("x", 64).tool_result("blazar__context_read", &Value::Null);
        let final_reply = json!({"choices": [{"message": {"content": format!("Answer: done\nEvidence: {error}")}}]});
        let transport = MockRound::new(vec![tool_reply, final_reply]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("x", 64);
        let outcome = agent(&transport, &request, &store, 8, deadline, None)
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
        let outcome = agent(&transport, &request, &store, 9, deadline, None)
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

    fn reply_with(content: &str) -> Value {
        json!({"choices": [{"message": {"role": "assistant", "content": content}}]})
    }

    fn content_of(outcome: &DecomposeOutcome) -> String {
        let body: Value = serde_json::from_slice(&outcome.response.as_ref().unwrap().body).unwrap();
        response_content(&body)
    }

    #[test]
    fn unit__chunks_by_relevance__picks_the_chunks_that_speak_to_the_question() {
        let ledger = |seed: &str| -> String {
            let mut lines = Vec::with_capacity(40);
            for line in 0..40 {
                lines.push(format!("{seed} entry {line} of the shipping ledger"));
            }
            lines.join("\n")
        };
        let text = format!(
            "{}\n{}\nthe mango ripens in autumn\n\n{}\n\n{}",
            ledger("alpha"),
            ledger("bravo"),
            ledger("delta"),
            ledger("echo")
        );
        let store = ContextStore::new(&text, 64);
        let needle = store
            .chunks
            .iter()
            .position(|chunk| chunk.text.contains("mango"))
            .expect("the needle is stored");
        assert!(needle >= 2, "the needle must sit beyond the first chunks");
        let picked = store.chunks_by_relevance("where does the mango ripen", 2);
        assert_eq!(picked.len(), 2);
        // Best first now: the needle the question asks about opens the
        // extract list instead of keeping its document position.
        assert!(picked[0].text.contains("mango"));

        let untouched = store.chunks_by_relevance("zzz qqq", 3);
        assert!(
            untouched
                .iter()
                .enumerate()
                .all(|(index, chunk)| chunk.text == store.chunks[index].text)
        );
    }

    #[test]
    fn unit__quote_is_in__ignores_case_spacing_and_punctuation_but_not_the_facts() {
        let material = "chunk 3 (score 4)\n  L12: The train arrives at 03:45.\n  L13: platform two";
        assert!(quote_is_in("The train arrives at 03:45.", material));
        assert!(quote_is_in("**the TRAIN arrives at 03:45**", material));
        assert!(quote_is_in("L12: the train arrives at 03:45", material));
        assert!(!quote_is_in("the train arrives at 04:15", material));
        assert!(!quote_is_in("03:45", material));
    }

    #[test]
    fn unit__parse_grounded_reply__reads_labelled_lines_however_they_are_marked_up() {
        let reply = parse_grounded_reply(
            "Sure.\n**Answer:** 03:45\n- **Evidence:** L12: the train arrives at 03:45\nThanks",
        );
        assert_eq!(reply.answer.as_deref(), Some("03:45"));
        assert_eq!(
            reply.evidence.as_deref(),
            Some("L12: the train arrives at 03:45")
        );
        let plain = parse_grounded_reply("The train arrives at 03:45.");
        assert_eq!(plain.answer, None);
        assert_eq!(plain.evidence, None);
    }

    #[test]
    fn unit__answer_only__returns_the_answer_text_and_drops_the_stale_length() {
        let written = "Answer: 03:45\nEvidence: L12: the train arrives at 03:45";
        let completion = json!({
            "choices": [{"message": {"role": "assistant", "content": written}}],
            "usage": {"completion_tokens": 14}
        });
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::CONTENT_LENGTH,
            reqwest::header::HeaderValue::from_static("64"),
        );
        let response = BufferedResponse {
            status: reqwest::StatusCode::OK,
            headers,
            body: axum::body::Bytes::from(completion.to_string()),
        };
        let rewritten = answer_only(response, &parse_grounded_reply(written));
        assert!(
            rewritten
                .headers
                .get(reqwest::header::CONTENT_LENGTH)
                .is_none()
        );
        let body: Value = serde_json::from_slice(&rewritten.body).unwrap();
        assert_eq!(
            body.pointer("/choices/0/message/content")
                .and_then(Value::as_str),
            Some("03:45")
        );
        assert_eq!(
            body.pointer("/usage/completion_tokens")
                .and_then(Value::as_u64),
            Some(14)
        );

        let unlabelled = BufferedResponse {
            status: reqwest::StatusCode::OK,
            headers: reqwest::header::HeaderMap::new(),
            body: axum::body::Bytes::from("not json"),
        };
        let unchanged = answer_only(unlabelled, &parse_grounded_reply("plain"));
        assert_eq!(&unchanged.body[..], b"not json");
    }

    fn lookup_store(question: &str) -> ContextStore {
        let request = json!({"messages": [{"role": "user", "content": format!(
            "{}\n\nQuestion: {question}", "para. ".repeat(120))}]});
        ContextStore::new(&conversation_text(&request), 64)
    }

    #[tokio::test]
    async fn unit__map_reduce__a_reduce_that_quotes_nothing_is_asked_once_again() {
        let request = json!({"messages": [{"role": "user", "content": "para.\n\nQuestion: when does the train arrive?"}]});
        let store = lookup_store("when does the train arrive?");
        let extracts = store.chunks.len();
        assert!(extracts < 29, "the retry needs budget left over");
        let mut replies = vec![reply_with("the train arrives at 03:45"); extracts];
        replies.push(reply_with(
            "Answer: 03:45\nEvidence: the boat departs at noon",
        ));
        replies.push(reply_with(
            "Answer: 03:45\nEvidence: the train arrives at 03:45",
        ));
        let transport = MockRound::new(replies);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = map_reduce(&transport, &request, &store, 4096, 2, 30, deadline)
            .await
            .unwrap();
        assert_eq!(outcome.calls as usize, extracts + 2);
        assert!(outcome.grounded);
        assert_eq!(content_of(&outcome), "03:45");
        let requests = transport.requests();
        assert_eq!(requests.len(), extracts + 2);
        let turns = requests.last().unwrap()["messages"].as_array().unwrap();
        assert_eq!(
            turns[turns.len() - 2]["content"],
            json!("Answer: 03:45\nEvidence: the boat departs at noon")
        );
        assert_eq!(turns[turns.len() - 1]["content"], json!(UNQUOTED_REPLY));
    }

    #[tokio::test]
    async fn unit__map_reduce__a_reduce_that_never_quotes_keeps_its_answer_ungrounded() {
        let request = json!({"messages": [{"role": "user", "content": "para.\n\nQuestion: when does the train arrive?"}]});
        let store = lookup_store("when does the train arrive?");
        let extracts = store.chunks.len();
        assert!(extracts < 29, "the retry needs budget left over");
        let guess = reply_with("Answer: 03:45\nEvidence: the boat departs at noon");
        let mut replies = vec![reply_with("the train arrives at 03:45"); extracts];
        replies.push(guess.clone());
        replies.push(guess);
        let transport = MockRound::new(replies);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = map_reduce(&transport, &request, &store, 4096, 2, 30, deadline)
            .await
            .unwrap();
        assert!(!outcome.grounded);
        assert_eq!(outcome.calls as usize, extracts + 2);
        assert_eq!(content_of(&outcome), "03:45");

        // A budget the extracts and the reduce already spent buys no retry.
        let spent = u32::try_from(extracts).unwrap() + 1;
        let mut replies = vec![reply_with("the train arrives at 03:45"); extracts];
        replies.push(reply_with(
            "Answer: 03:45\nEvidence: the boat departs at noon",
        ));
        let transport = MockRound::new(replies);
        let outcome = map_reduce(&transport, &request, &store, 4096, 2, spent, deadline)
            .await
            .unwrap();
        assert_eq!(outcome.calls, spent);
        assert_eq!(transport.requests().len(), spent as usize);
        assert!(!outcome.grounded);
    }

    #[tokio::test]
    async fn unit__agent__a_reply_that_quotes_nothing_from_the_tools_does_not_end_the_run() {
        let request = json!({"messages": [{"role": "user", "content": "blob: find the value"}]});
        let tool_reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "blazar__context_read", "arguments": "{\"chunk_id\": 0}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let transport = MockRound::new(vec![
            tool_reply,
            reply_with("42"),
            reply_with("Answer: 42\nEvidence: blob: find the value"),
        ]);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let store = ContextStore::new("blob: find the value", 64);
        let outcome = agent(&transport, &request, &store, 8, deadline, None)
            .await
            .unwrap();
        assert_eq!(outcome.calls, 3);
        assert_eq!(outcome.tool_rounds, 1);
        assert!(outcome.grounded);
        assert_eq!(content_of(&outcome), "42");
        let requests = transport.requests();
        let third = requests[2]["messages"].as_array().unwrap();
        assert_eq!(third.last().unwrap()["content"], json!(UNQUOTED_REPLY));
    }

    /// An embed lane that answers canned vectors: the same reply for
    /// every batch, so the batch call and the per-query call both get
    /// the full list and the query vector is the last entry.
    struct MockEmbed {
        vectors: Option<Vec<Vec<f64>>>,
    }

    impl super::EmbedBatch for MockEmbed {
        fn embed(
            &self,
            _texts: Vec<String>,
        ) -> futures::future::BoxFuture<'static, Option<Vec<Vec<f64>>>> {
            let vectors = self.vectors.clone();
            Box::pin(async move { vectors })
        }
    }

    #[test]
    fn unit__bm25__a_rare_term_outranks_a_common_one() {
        let texts = [
            "filler filler filler filler",
            "filler filler filler filler",
            "filler filler needle filler",
        ];
        let index = Bm25Index::new(&texts);
        let rare = tokenize("needle");
        let common = tokenize("filler");
        // The rare term's inverse document frequency outweighs the
        // common one's raw term frequency.
        assert!(index.score(&rare, 2) > index.score(&common, 2));
        // A term no chunk holds scores zero, whatever else matches.
        assert_eq!(index.score(&tokenize("zzz"), 0), 0.0);
    }

    #[test]
    fn unit__tokenize__ranks_words_not_substrings() {
        // The word-count scorer matched "cat" inside "category"; the
        // BM25 tokenizer holds a term only as a whole word.
        let store = ContextStore::new("category category category", 64);
        let out = store.search("cat", 8);
        assert!(
            out.contains("no chunk matched the query words"),
            "a substring is not a term: {out}"
        );
        assert!(store.search("category", 8).contains("matching chunks"));
    }

    #[test]
    fn unit__rrf_fuse__agreement_disagreement_and_ties() {
        let lexical = vec![(0u32, 9.0), (1, 5.0)];
        let semantic = vec![(2u32, 0.9), (0, 0.8)];
        let fused = rrf_fuse(&lexical, Some(&semantic));
        // Chunk 0 is the lexical first rank and the semantic second:
        // its fused score is the sum of both contributions.
        assert_eq!(fused[0].0, 0);
        let first = 1.0 / (RRF_K + 1.0);
        let second = 1.0 / (RRF_K + 2.0);
        assert!((fused[0].1 - (first + second)).abs() < 1e-12);
        // Chunk 2 leads the semantic leg alone and outranks chunk 1,
        // which holds the lexical second rank alone.
        assert_eq!(fused[1].0, 2);
        assert!((fused[1].1 - first).abs() < 1e-12);
        assert_eq!(fused[2].0, 1);
        assert!((fused[2].1 - second).abs() < 1e-12);
        // A missing semantic leg fuses nothing: lexical order stands.
        let solo = rrf_fuse(&lexical, None);
        assert_eq!(solo.len(), 2);
        assert_eq!((solo[0].0, solo[1].0), (0, 1));
    }

    #[test]
    fn unit__cosine__only_measurable_similarity_counts() {
        assert!((cosine(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-12);
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
        assert_eq!(cosine(&[1.0], &[1.0, 0.0]), 0.0);
        assert_eq!(cosine(&[], &[]), 0.0);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[tokio::test]
    async fn unit__search_tool__fuses_both_legs_when_the_lane_serves() {
        let request = json!({"messages": [{"role": "user", "content": "x"}]});
        let transport = MockRound::new(vec![]);
        // Paragraphs long enough that the store cuts one chunk each.
        let material = format!(
            "{}\n\n{}\n\n{}",
            "alpha ".repeat(12).trim(),
            "beta ".repeat(12).trim(),
            "delta ".repeat(12).trim(),
        );
        let mut store = ContextStore::new(&material, 32);
        assert_eq!(store.chunks.len(), 3, "one paragraph per chunk");
        // Chunk vectors orthogonal to each other; the query embeds to
        // the last one, so only chunk 2 is semantically similar.
        store.semantic = Some(vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]);
        let embed = MockEmbed {
            vectors: Some(vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ]),
        };
        let ctx = RunContext {
            transport: &transport,
            request: &request,
            store: &store,
            deadline: Instant::now() + std::time::Duration::from_secs(30),
            embed: Some(&embed),
        };
        let mut calls = 0u32;
        let out = ctx
            .search_tool(&json!({"query": "alpha", "max_results": 4}), &mut calls)
            .await;
        assert_eq!(calls, 1, "the semantic leg is one charged sub-call");
        // Both legs surface: chunk 0 wins lexically, chunk 2 is the
        // semantic hit, and the fused lines carry every score.
        assert!(out.contains("rrf "), "fused lines: {out}");
        assert!(out.contains("bm25 "), "lexical score shown: {out}");
        assert!(out.contains("cosine "), "semantic score shown: {out}");
        assert!(out.contains("chunk 0"));
        assert!(out.contains("chunk 2"));
        let chunk0 = out.find("chunk 0").expect("chunk 0 ranked");
        let chunk2 = out.find("chunk 2").expect("chunk 2 ranked");
        assert!(
            chunk0 < chunk2,
            "an agreed first place outranks a single leg: {out}"
        );
    }

    #[tokio::test]
    async fn unit__search_tool__an_unserving_lane_stays_lexical_and_says_so() {
        let request = json!({"messages": [{"role": "user", "content": "x"}]});
        let transport = MockRound::new(vec![]);
        let store = ContextStore::new("alpha alpha\n\nbeta", 64);
        let embed = MockEmbed { vectors: None };
        let ctx = RunContext {
            transport: &transport,
            request: &request,
            store: &store,
            deadline: Instant::now() + std::time::Duration::from_secs(30),
            embed: Some(&embed),
        };
        let mut calls = 0u32;
        let out = ctx
            .search_tool(&json!({"query": "alpha", "max_results": 4}), &mut calls)
            .await;
        assert_eq!(calls, 1, "the attempt is charged even when unserved");
        assert!(
            out.starts_with("semantic leg unavailable; lexical ranking:"),
            "the run says which leg it lost: {out}"
        );
        assert!(out.contains("chunk 0"));

        // No embed lane at all: plain lexical, no note, no charge.
        let ctx = RunContext {
            transport: &transport,
            request: &request,
            store: &store,
            deadline: Instant::now() + std::time::Duration::from_secs(30),
            embed: None,
        };
        let mut calls = 0u32;
        let out = ctx
            .search_tool(&json!({"query": "alpha", "max_results": 4}), &mut calls)
            .await;
        assert_eq!(calls, 0);
        assert!(!out.contains("semantic leg unavailable"));
        assert!(out.contains("chunk 0"));
    }

    #[tokio::test]
    async fn unit__run__an_embedded_agent_run_charges_the_batch_up_front() {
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
                            "name": "blazar__context_search",
                            "arguments": "{\"query\": \"blob\", \"max_results\": 4}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let final_reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Answer: 42\nEvidence: blob: find the value"
                }
            }]
        });
        let transport = MockRound::new(vec![tool_reply, final_reply]);
        // One chunk, so the batch of one text must answer one vector;
        // the query embeds to the same one, a perfect cosine hit.
        let embed = MockEmbed {
            vectors: Some(vec![vec![1.0, 0.0, 0.0]]),
        };
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = run(
            &transport,
            &request,
            0,
            Decomposition::Agent,
            1,
            8,
            deadline,
            Some(&embed),
        )
        .await
        .unwrap();
        // Two agent rounds, the search's query embedding, and the
        // batched embeddings call that funded it.
        assert_eq!(outcome.calls, 4, "the batch is charged like a sub-call");
        assert_eq!(outcome.tool_rounds, 1);
        let requests = transport.requests();
        // The tool result rides the history of the next round.
        let second = requests[1]["messages"].as_array().unwrap();
        let search = second
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("the search tool ran");
        assert!(
            search["content"].as_str().unwrap().contains("(rrf"),
            "the search ran fused: {}",
            search["content"]
        );
    }

    #[tokio::test]
    async fn unit__run__a_short_vector_batch_stays_lexical() {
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
                            "name": "blazar__context_search",
                            "arguments": "{\"query\": \"blob\", \"max_results\": 4}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let final_reply = json!({
            "choices": [{"message": {"role": "assistant", "content": "Answer: 42\nEvidence: blob: find the value"}}]
        });
        let transport = MockRound::new(vec![tool_reply, final_reply]);
        // Two vectors for one chunk: the shape is wrong, the run must
        // not adopt it.
        let embed = MockEmbed {
            vectors: Some(vec![vec![1.0], vec![1.0]]),
        };
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = run(
            &transport,
            &request,
            0,
            Decomposition::Agent,
            1,
            8,
            deadline,
            Some(&embed),
        )
        .await
        .unwrap();
        // The batch attempt, two agent rounds, and the query embedding
        // the search still spent on the unavailable leg.
        assert_eq!(outcome.calls, 4, "the attempt is still charged");
        let requests = transport.requests();
        // The tool result rides the history of the next round.
        let second = requests[1]["messages"].as_array().unwrap();
        let search = second
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("the search tool ran");
        assert!(
            search["content"]
                .as_str()
                .unwrap()
                .starts_with("semantic leg unavailable; lexical ranking:"),
            "a bad batch is reported, never adopted: {}",
            search["content"]
        );
    }

    /// A document whose one relevant sentence sits among forty filler ones.
    fn needle_request(question: &str) -> Value {
        let mut document =
            String::from("The backup window opens on Thursday at 03:40 and closes at 04:15.\n");
        for no in 0..40 {
            document.push_str(&format!("quota report context line {no}.\n"));
        }
        json!({"messages": [{"role": "user", "content": format!(
            "{document}\n\nQuestion: {question}")}]})
    }

    #[test]
    fn unit__passages__a_long_sentence_is_cut_at_word_boundaries_without_loss() {
        let sentence = format!("{}.", "lorem ipsum dolor sit amet ".repeat(12));
        let pieces = passages(&sentence);
        assert!(pieces.len() > 1, "{pieces:?}");
        assert!(
            pieces.iter().all(|piece| piece.len() <= SEARCH_LINE_CHARS),
            "{pieces:?}"
        );
        assert!(
            pieces.iter().all(|piece| !piece.starts_with(' ')),
            "a piece never starts on a space: {pieces:?}"
        );
        assert_eq!(pieces.concat(), sentence);
    }

    #[test]
    fn unit__retrieved_lines__returns_the_matching_passages_verbatim_and_ranked() {
        let question = "In which window is the backup taken, from what time to what time?";
        let store = ContextStore::new(&conversation_text(&needle_request(question)), 64);
        let lines = store.retrieved_lines(question, RETRIEVED_LINES_CHARS);
        let needle = lines
            .lines()
            .find(|line| line.contains("Thursday at 03:40 and closes at 04:15"))
            .expect("the needle passage is retrieved");
        assert!(
            needle.starts_with("  chunk 0 P1: user: The backup window opens"),
            "{needle}"
        );
        assert!(
            !lines.contains("quota report context line"),
            "a passage sharing no query word is not retrieved: {lines}"
        );
        assert!(
            !lines.contains("Question:"),
            "the question's echo is left out: {lines}"
        );
        assert!(lines.len() <= RETRIEVED_LINES_CHARS);
    }

    #[test]
    fn unit__retrieved_lines__a_cap_too_small_for_one_passage_returns_nothing() {
        let question = "when does the train arrive?";
        let store = lookup_store(question);
        assert_eq!(store.retrieved_lines(question, 10), "");
        assert_eq!(store.retrieved_lines("", RETRIEVED_LINES_CHARS), "");
    }

    #[tokio::test]
    async fn unit__map_reduce__the_reduce_sees_passages_the_extracts_never_wrote_down() {
        let question = "In which window is the backup taken, from what time to what time?";
        let request = needle_request(question);
        let store = ContextStore::new(&conversation_text(&request), 64);
        let extracts = store.chunks.len();
        let mut replies = vec![reply_with("nothing relevant"); extracts];
        replies.push(reply_with(
            "Answer: Thursday, 03:40 to 04:15\nEvidence: The backup window opens on Thursday at 03:40 and closes at 04:15.",
        ));
        let transport = MockRound::new(replies);
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let outcome = map_reduce(&transport, &request, &store, 4096, 2, 60, deadline)
            .await
            .unwrap();
        assert!(
            outcome.grounded,
            "the quote comes from a retrieved passage, not from a note"
        );
        assert_eq!(content_of(&outcome), "Thursday, 03:40 to 04:15");
        let requests = transport.requests();
        let reduce = requests.last().unwrap()["messages"][0]["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(reduce.contains(RETRIEVED_HEADING), "{reduce}");
        assert!(
            reduce.contains("Thursday at 03:40 and closes at 04:15"),
            "{reduce}"
        );
    }
}
