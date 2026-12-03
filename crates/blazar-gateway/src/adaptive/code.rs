//! The code-execution checker: the trusted check that runs the fenced
//! Python blocks an answer carries in an isolated child process and
//! fails the answer when any block exits non-zero or outruns the
//! budget (v2 §5). Where the HTTP verifier asks an endpoint for a
//! judgment, this check earns one: code that crashes cannot pass.
//!
//! No container is involved: the child runs `interpreter -I -B -` with
//! the block on stdin - isolated mode (no user site-packages, no
//! environment influence), no bytecode writes, stdout discarded - and
//! on Unix the process additionally runs under rlimits (address space,
//! CPU seconds, file size, descriptors) set before exec. The wall-clock
//! budget, enforced by the gateway, kills the child wherever the
//! platform offers no limit hooks. An interpreter the host cannot
//! resolve reads as "unavailable" (the check abstains), never as
//! "fail": a missing interpreter must not reject an answer.
//!
//! The check only ever judges answers that carry at least one fenced
//! Python block; anything else abstains. It is armed by the
//! `[code_checker]` section alone - absent, no code is executed.

use std::process::Stdio;
use std::time::Duration;

use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use super::checks::{Check, Verdict};

/// One fenced block runs at most this many characters; the same
/// discipline the verifier applies to the answer it sends.
pub(crate) const MAX_BLOCK_CHARS: usize = 16_384;
/// At most this many blocks per answer - a generator that fences a
/// hundred snippets cannot turn one check into a hundred processes.
pub(crate) const MAX_BLOCKS: usize = 8;
/// Stderr tail quoted into the repair prompt, truncated like verifier
/// feedback.
pub(crate) const MAX_DETAIL_CHARS: usize = 512;

/// The configured code checker. Held by the adaptive runtime, armed at
/// boot from `[code_checker]`.
#[derive(Clone, Debug)]
pub(crate) struct CodeRunner {
    interpreter: String,
    timeout: Duration,
}

impl CodeRunner {
    /// Build the runner from the validated config. Construction cannot
    /// fail: an interpreter the host cannot resolve surfaces per run
    /// as an abstained verdict, not a boot error.
    pub(crate) fn from_config(config: &blazar_core::CodeCheckerConfig) -> Self {
        Self {
            interpreter: config.interpreter.clone(),
            timeout: Duration::from_millis(config.timeout_ms),
        }
    }

    /// Judge one answer: every fenced Python block runs; the first
    /// block that exits non-zero or outruns the budget fails the
    /// answer with the stderr tail as repair detail. An answer with no
    /// Python fences abstains - it is not a code answer.
    pub(crate) async fn check(&self, answer: &str) -> Verdict {
        let blocks = python_blocks(answer);
        if blocks.is_empty() {
            return Verdict {
                passed: None,
                detail: String::new(),
                source: Check::Code,
            };
        }
        for (index, block) in blocks.iter().enumerate() {
            match self.run_block(block).await {
                BlockOutcome::Passed => {}
                BlockOutcome::Failed(detail) => {
                    return Verdict {
                        passed: Some(false),
                        detail: format!("python block {}: {detail}", index + 1),
                        source: Check::Code,
                    };
                }
                BlockOutcome::Unavailable(reason) => {
                    tracing::debug!(
                        interpreter = %self.interpreter,
                        reason,
                        "code checker unavailable; the check abstains"
                    );
                    return Verdict {
                        passed: None,
                        detail: String::new(),
                        source: Check::Code,
                    };
                }
            }
        }
        Verdict {
            passed: Some(true),
            detail: String::new(),
            source: Check::Code,
        }
    }

    /// Run one block: `interpreter -I -B -`, the block on stdin,
    /// stdout discarded, stderr piped for the failure detail. The
    /// gateway's wall-clock budget wraps the run; the child is killed
    /// on drop, so a timeout never leaks a process.
    async fn run_block(&self, block: &str) -> BlockOutcome {
        let mut command = Command::new(&self.interpreter);
        command
            .arg("-I")
            .arg("-B")
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        isolate_child(&mut command);
        harden_child(&mut command);
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(failure) => {
                return BlockOutcome::Unavailable(format!(
                    "the interpreter did not start: {failure}"
                ));
            }
        };
        let mut stdin = child
            .stdin
            .take()
            .expect("stdin was piped when the child was spawned");
        // A closed stdin (the child exited early) is the child's own
        // verdict, not a checker failure: the write error is dropped
        // and the exit status decides.
        let _ = stdin.write_all(block.as_bytes()).await;
        drop(stdin);
        let waited = tokio::time::timeout(self.timeout, child.wait_with_output()).await;
        match waited {
            Ok(Ok(output)) => match output.status.code() {
                Some(0) => BlockOutcome::Passed,
                Some(code) => BlockOutcome::Failed(format!(
                    "exited {code}: {}",
                    tail_chars(&String::from_utf8_lossy(&output.stderr), MAX_DETAIL_CHARS,)
                )),
                // A signal is still the block's own failure; the rlimit
                // CPU ceiling lands here for a runaway compute loop.
                None => BlockOutcome::Failed("killed by a signal".into()),
            },
            Ok(Err(failure)) => {
                BlockOutcome::Unavailable(format!("the child could not be reaped: {failure}"))
            }
            // A block that cannot finish inside the budget is a defect
            // of the code, not of the check.
            Err(_) => BlockOutcome::Failed(format!(
                "ran past the checker's {} ms budget",
                self.timeout.as_millis()
            )),
        }
    }
}

/// What one fenced block's run said.
/// Put the child in its own process group so checker children never
/// share a signal fate with the gateway (the engine supervisor's house
/// pattern). POSIX only; elsewhere the wall-clock budget stands alone.
#[cfg(unix)]
fn isolate_child(command: &mut Command) {
    command.process_group(0);
}

#[cfg(not(unix))]
fn isolate_child(command: &mut Command) {
    let _ = command;
}

enum BlockOutcome {
    Passed,
    Failed(String),
    Unavailable(String),
}

/// Install the platform's process hardening. On Unix the child runs
/// in its own process group under rlimits set before exec (address
/// space, CPU seconds, file size, descriptors); the wall-clock budget
/// already bounds it everywhere, so platforms without these hooks stay
/// honest with the timeout alone.
#[cfg(unix)]
#[allow(unsafe_code)] // one pre_exec arm; the closure is async-signal-safe
fn harden_child(command: &mut Command) {
    // SAFETY: `harden` performs only async-signal-safe calls
    // (setrlimit), runs after fork and before exec, and touches no
    // Rust state - the pre_exec contract.
    unsafe {
        command.pre_exec(harden);
    }
}

#[cfg(not(unix))]
fn harden_child(command: &mut Command) {
    let _ = command;
}

/// Set the child's rlimits: 512 MB of address space, ten CPU seconds
/// (the wall-clock budget kills first; this ceiling catches a runaway
/// between checks), 8 MB of file writes, 64 descriptors. Failing to
/// set one leaves the remaining limits in force - a hardened-mostly
/// child beats no child.
#[cfg(unix)]
#[allow(unsafe_code)] // setrlimit(2) only; no pointers escape the closure
#[allow(clippy::unnecessary_wraps)] // pre_exec demands a Result-returning closure
fn harden() -> std::io::Result<()> {
    // The rlimit resource-id type differs per unix flavor: Linux's libc
    // crate types the constants c_uint, the BSD family (macOS included)
    // c_int, and each platform's setrlimit parameter agrees with its own
    // constants. Routing the constant straight into the call through a
    // macro keeps every flavor compiling with no cross-type cast to
    // audit.
    macro_rules! limit {
        ($resource:expr, $soft:expr, $hard:expr) => {{
            let bounds = libc::rlimit {
                rlim_cur: $soft,
                rlim_max: $hard,
            };
            // SAFETY: a plain rlimit struct owned by this thread.
            unsafe {
                libc::setrlimit($resource, std::ptr::addr_of!(bounds));
            }
        }};
    }
    limit!(libc::RLIMIT_AS, 512 * 1024 * 1024, 512 * 1024 * 1024);
    limit!(libc::RLIMIT_CPU, 10, 10);
    limit!(libc::RLIMIT_FSIZE, 8 * 1024 * 1024, 8 * 1024 * 1024);
    limit!(libc::RLIMIT_NOFILE, 64, 64);
    Ok(())
}

/// The fenced Python blocks an answer carries, in document order:
/// content between a ` ```python ` (or ` ```py `) opening fence and
/// its closing ` ``` `, the opening line's remainder treated as an
/// info string and ignored. Capped at [`MAX_BLOCKS`] blocks of
/// [`MAX_BLOCK_CHARS`] characters each.
pub(crate) fn python_blocks(answer: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current: Option<String> = None;
    for line in answer.lines() {
        let trimmed = line.trim_end();
        match &mut current {
            None => {
                let lowered = trimmed.to_ascii_lowercase();
                if lowered == "```python"
                    || lowered == "```py"
                    || lowered.starts_with("```python ")
                    || lowered.starts_with("```py ")
                {
                    current = Some(String::new());
                }
            }
            Some(buffer) => {
                if trimmed == "```" {
                    let block = std::mem::take(buffer);
                    current = None;
                    let capped: String = block.chars().take(MAX_BLOCK_CHARS).collect();
                    if !capped.trim().is_empty() {
                        blocks.push(capped);
                    }
                } else {
                    buffer.push_str(line);
                    buffer.push('\n');
                }
            }
        }
        if blocks.len() == MAX_BLOCKS {
            break;
        }
    }
    blocks
}

/// Take at most `cap` characters from the tail, on character
/// boundaries: a traceback's last lines are the ones that name the
/// error.
fn tail_chars(text: &str, cap: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let start = chars.len().saturating_sub(cap);
    chars[start..].iter().collect()
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    /// Whether the host can start the configured interpreter at all:
    /// assertions on executed verdicts hold where a Python exists, and
    /// the abstain path is what a Python-less host must produce.
    /// A budget-timeout on the probe still proves the interpreter
    /// STARTED - a cold spawn can out-run the whole budget on a loaded
    /// runner, and `check` returns a definitive verdict on such a host -
    /// so only an `Unavailable` probe (the interpreter did not start)
    /// may route the assertions into the abstain branch. Matching on
    /// `Passed` alone misread that slow start as "no Python" and then
    /// disagreed with the verdict `check` produced for the same runner.
    async fn interpreter_answers(runner: &CodeRunner) -> bool {
        !matches!(
            runner.run_block("print('ok', end='')").await,
            BlockOutcome::Unavailable(_)
        )
    }

    fn runner(timeout_ms: u64) -> CodeRunner {
        CodeRunner::from_config(&blazar_core::CodeCheckerConfig {
            interpreter: "python3".into(),
            timeout_ms,
        })
    }

    #[test]
    fn unit__python_blocks__collects_fenced_python_in_document_order() {
        let answer = "intro\n```python\nx = 1\n```\nmiddle\n```py title=tiny\ny = 2\n```\noutro";
        let blocks = python_blocks(answer);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], "x = 1\n");
        assert_eq!(blocks[1], "y = 2\n");
    }

    #[test]
    fn unit__python_blocks__ignores_other_fences_and_unterminated_ones() {
        let answer = "```rust\nfn main() {}\n```\n```python\nz = 3";
        let blocks = python_blocks(answer);
        // An unterminated python fence never closes, so nothing is
        // collected from it; the rust fence is not python at all.
        assert_eq!(blocks, [] as [String; 0]);
        assert_eq!(python_blocks("plain prose, no fences"), [] as [String; 0]);
    }

    #[test]
    fn unit__python_blocks__caps_the_block_count_and_characters() {
        let one = "```python\npass\n```";
        let many = [one; MAX_BLOCKS + 4].join("\n");
        assert_eq!(python_blocks(&many).len(), MAX_BLOCKS);
        let long = format!("```python\n{}\n```", "x".repeat(MAX_BLOCK_CHARS + 100));
        assert_eq!(python_blocks(&long)[0].chars().count(), MAX_BLOCK_CHARS);
    }

    #[tokio::test]
    async fn unit__code_runner__an_answer_without_python_fences_abstains() {
        let verdict = runner(5_000)
            .check("The answer is 4, computed by hand.")
            .await;
        assert_eq!(verdict.passed, None);
        assert_eq!(verdict.detail, "");
        assert_eq!(verdict.source, Check::Code);
    }

    #[tokio::test]
    async fn unit__code_runner__clean_code_passes_and_crashing_code_fails_with_the_tail() {
        let runner = runner(10_000);
        if !interpreter_answers(&runner).await {
            // A host with no python3 must abstain, never fail.
            let verdict = runner.check("```python\n1/0\n```").await;
            assert_eq!(verdict.passed, None);
            return;
        }
        let clean = runner
            .check("Here you go:\n```python\nprint(6 * 7)\n```")
            .await;
        assert_eq!(clean.passed, Some(true));
        assert_eq!(clean.source, Check::Code);

        let crashing = runner
            .check("```python\nraise ValueError('the units are wrong')\n```")
            .await;
        assert_eq!(crashing.passed, Some(false));
        assert_eq!(crashing.source, Check::Code);
        assert!(
            crashing.detail.contains("python block 1"),
            "the detail names the block: {}",
            crashing.detail
        );
        assert!(
            crashing.detail.contains("the units are wrong"),
            "the detail carries the traceback tail: {}",
            crashing.detail
        );
    }

    #[tokio::test]
    async fn unit__code_runner__a_block_that_outruns_the_budget_fails() {
        // 1.5 s, not 300 ms: the probe must survive a cold interpreter
        // start on a loaded CI runner (the first spawn after the runner
        // image swaps in a fresh python can out-run 300 ms by itself),
        // while a `while True` block still outruns any budget.
        let runner = runner(1500);
        if !interpreter_answers(&runner).await {
            let verdict = runner.check("```python\nwhile True: pass\n```").await;
            assert_eq!(verdict.passed, None);
            return;
        }
        let verdict = runner.check("```python\nwhile True:\n    pass\n```").await;
        assert_eq!(verdict.passed, Some(false));
        assert!(
            verdict.detail.contains("ran past the checker's"),
            "a timeout is the code's defect: {}",
            verdict.detail
        );
    }

    #[tokio::test]
    async fn unit__code_runner__a_missing_interpreter_abstains_instead_of_failing() {
        let runner = CodeRunner::from_config(&blazar_core::CodeCheckerConfig {
            interpreter: "blazar-no-such-interpreter".into(),
            timeout_ms: 1_000,
        });
        let verdict = runner.check("```python\n1/0\n```").await;
        assert_eq!(verdict.passed, None);
        assert!(!verdict.failed(), "an abstained verdict never repairs");
    }

    #[test]
    fn unit__code_runner__detail_tails_keep_the_last_characters() {
        let long = "x".repeat(600);
        assert_eq!(tail_chars(&long, MAX_DETAIL_CHARS).chars().count(), 512);
        assert_eq!(tail_chars("short", MAX_DETAIL_CHARS), "short");
    }
}
