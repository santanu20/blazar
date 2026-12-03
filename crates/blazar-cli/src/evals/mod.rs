//! `blazar evals` - the local quality-evals lane: seeded, deterministic
//! task suites driven through the running gateway so a model's answer
//! quality can be scored next to its benchmarks. Receipts land on disk
//! with the model, engine stamp, suite version and seed - a score
//! without its provenance is exactly the receipt-honesty hole this
//! lane exists to close.
//!
//! The suites design-mirror the quality lanes of
//! `scripts/bench_matrix.py` (see `suites::SUITE_VERSION` - same task
//! shapes and checkers, not byte-parity across languages).

mod receipt;
mod runner;
mod suites;

use anyhow::{Result, anyhow};

use crate::dirs;

/// Resolve the `--suites` flag into a concrete, validated list:
/// absent = every suite, the keyword `fast` = the fast subset,
/// anything else must name a known suite (duplicates dropped,
/// first mention wins).
fn resolve_suite_names(requested: &[String]) -> Result<Vec<String>> {
    if requested.is_empty() {
        return Ok(suites::SUITES.iter().map(|s| s.name.to_owned()).collect());
    }
    let mut out: Vec<String> = Vec::new();
    let push = |name: &str, out: &mut Vec<String>| {
        if !out.iter().any(|n| n == name) {
            out.push(name.to_owned());
        }
    };
    for req in requested {
        if req == "fast" {
            for name in suites::FAST_SUBSET {
                push(name, &mut out);
            }
        } else if suites::SUITES.iter().any(|s| s.name == req.as_str()) {
            push(req, &mut out);
        } else {
            let known: Vec<&str> = suites::SUITES.iter().map(|s| s.name).collect();
            return Err(anyhow!(
                "unknown suite {:?} - known: {} (or 'fast' = {})",
                req,
                known.join(", "),
                suites::FAST_SUBSET.join("+")
            ));
        }
    }
    Ok(out)
}

/// One-line display form of a prompt: newlines flattened so task
/// tables stay rows, not walls of text.
fn one_line(s: &str, cap: usize) -> String {
    let flat: String = s.replace('\n', "\\n");
    truncate_chars(&flat, cap)
}

fn truncate_chars(s: &str, cap: usize) -> String {
    if s.chars().count() <= cap {
        return s.to_owned();
    }
    let cut: String = s.chars().take(cap).collect();
    format!("{cut}...")
}

/// Quality eval suites driven against a model through the gateway.
#[derive(Debug, clap::Subcommand)]
pub enum EvalsCmd {
    /// Run eval suites against a model through the running gateway
    Run {
        /// Model id as the gateway resolves it (bare name or tag)
        model: String,
        /// Suites to run, repeatable; omit for all, `fast` for the
        /// quick subset
        /// Suites to run: comma-separated names, repeatable flags, or
        /// `fast` for the quick pair; default = all
        #[arg(long = "suites", value_name = "SUITE", value_delimiter = ',')]
        suites: Vec<String>,
        /// Seed for deterministic suite generation
        #[arg(long = "seed", default_value_t = suites::DEFAULT_SEED)]
        seed: u64,
        /// Cap tasks per suite (stable head of each suite)
        #[arg(long = "limit", value_name = "N")]
        limit: Option<usize>,
        /// Print the receipt JSON instead of the summary table
        #[arg(long = "json")]
        json: bool,
    },
    /// List the available eval suites
    List,
    /// Show the generated tasks of one suite (default seed)
    Show {
        /// Suite name
        suite: String,
    },
}

pub async fn evals_cmd(cmd: EvalsCmd) -> Result<()> {
    match cmd {
        EvalsCmd::Run {
            model,
            suites: requested,
            seed,
            limit,
            json,
        } => {
            let names = resolve_suite_names(&requested)?;
            // The gateway is the entry point - boot one if none is
            // running, exactly like `blazar run` does.
            let base = crate::ensure_daemon().await?;
            let python3 = suites::python3_available();
            if !python3 && names.iter().any(|n| n == "code") {
                eprintln!(
                    "note: python3 not found on PATH - the code suite will be skipped with a receipt note"
                );
            }
            let engine = receipt::fetch_engine_stamp(&base, &model).await;
            // `kind` is null when the model rides the global engine
            // (no per-model lane) - the tag/source pair still names the
            // serving binary, so show that instead of a fake "unknown".
            let engine_label = engine
                .kind
                .clone()
                .or_else(|| engine.tag.clone())
                .unwrap_or_else(|| "unknown".to_owned());
            let engine_note = engine
                .source
                .as_deref()
                .filter(|_| engine.kind.is_none())
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            println!(
                "evals: model {} (engine: {}{}) seed {} suites {}",
                model,
                engine_label,
                engine_note,
                seed,
                names.join(",")
            );
            let (results, error) = runner::run(&base, &model, &names, seed, limit, python3)
                .await
                .map_err(|e| anyhow!("evals run failed: {e}"))?;
            let receipt = receipt::EvalReceipt {
                schema: receipt::RECEIPT_SCHEMA.to_owned(),
                created_unix: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs()),
                model: model.clone(),
                suite_version: suites::SUITE_VERSION.to_owned(),
                seed,
                engine,
                suites: results.clone(),
                error: error.clone(),
            };
            let path = receipt::save(&receipt::run_dir(&dirs().data_dir, &model), &receipt)
                .map_err(|e| anyhow!("{e}"))?;

            if json {
                let body = serde_json::to_string_pretty(&receipt)
                    .map_err(|e| anyhow!("serialize receipt: {e}"))?;
                println!("{body}");
                eprintln!("receipt: {}", path.display());
                return Ok(());
            }

            print_summary(&model, &results, error.as_deref());
            println!("receipt: {}", path.display());
            Ok(())
        }
        EvalsCmd::List => {
            println!("{:<14} {:>6}  {:<10}  about", "suite", "tasks", "checker");
            for spec in suites::SUITES {
                println!(
                    "{:<14} {:>6}  {:<10}  {}",
                    spec.name, spec.tasks, spec.checker, spec.about
                );
            }
            println!("\nfast subset: {}", suites::FAST_SUBSET.join(", "));
            Ok(())
        }
        EvalsCmd::Show { suite } => {
            let tasks = suites::build_suite(&suite, suites::DEFAULT_SEED, None)
                .map_err(|e| anyhow!("{e}"))?;
            println!(
                "suite {} ({} tasks, seed {}, {})",
                suite,
                tasks.len(),
                suites::DEFAULT_SEED,
                suites::SUITE_VERSION
            );
            for task in &tasks {
                println!("\n[{}] {}", task.id, task.checker.name());
                println!("  {}", one_line(&task.prompt, 200));
            }
            Ok(())
        }
    }
}

fn print_summary(model: &str, results: &[runner::SuiteResult], error: Option<&str>) {
    let mut total_passed = 0usize;
    let mut total_scored = 0usize;
    println!("\nmodel: {model}");
    println!("{:<14} {:>9}  {:>6}  note", "suite", "passed", "rate");
    for r in results {
        let note = r.skipped.clone().unwrap_or_default();
        let passed = format!("{}/{}", r.passed, r.total);
        let rate = r.rate.map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
        if note.is_empty() {
            println!("{:<14} {:>9}  {:>6}", r.suite, passed, rate);
        } else {
            println!("{:<14} {:>9}  {:>6}  {note}", r.suite, passed, rate);
        }
        if r.skipped.is_none() {
            total_passed += r.passed;
            total_scored += r.total;
        }
    }
    if total_scored > 0 {
        // counts live far below 2^53: the division is exact enough for a rate
        #[allow(clippy::cast_precision_loss)]
        let total_rate = total_passed as f64 / total_scored as f64;
        println!(
            "{:<14} {:>9}  {:>6}",
            "total",
            format!("{total_passed}/{total_scored}"),
            format!("{total_rate:.3}")
        );
    }
    if let Some(err) = error {
        eprintln!("\nerror: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__resolve_suites__empty_means_all() {
        let got = resolve_suite_names(&[]).unwrap();
        assert_eq!(got.len(), suites::SUITES.len());
        assert_eq!(got[0], "reason");
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__resolve_suites__fast_expands_and_merges() {
        let got = resolve_suite_names(&sv(&["fast", "safety"])).unwrap();
        assert_eq!(got, sv(&["reason", "schema", "safety"]));
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__resolve_suites__dedups_and_keeps_order() {
        let got = resolve_suite_names(&sv(&["safety", "reason", "safety"])).unwrap();
        assert_eq!(got, sv(&["safety", "reason"]));
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__resolve_suites__unknown_names_every_known_suite() {
        let err = resolve_suite_names(&sv(&["nope"])).unwrap_err().to_string();
        assert!(err.contains("unknown suite \"nope\""));
        for spec in suites::SUITES {
            assert!(err.contains(spec.name), "missing {} in {err}", spec.name);
        }
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__one_line__flattens_and_truncates() {
        assert_eq!(one_line("a\nb", 10), "a\\nb");
        let long = "x".repeat(250);
        let got = one_line(&long, 200);
        assert_eq!(got.chars().count(), 203);
        assert!(got.ends_with("..."));
    }
}
