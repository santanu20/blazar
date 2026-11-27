//! One concurrent burst of model calls, shared by the Best-of-N
//! fan-out and the adaptive controller's Parallel stage: both issue
//! several rounds at once and need the results back in the order they
//! were issued, so the concurrency contract lives in exactly one
//! place. The per-call policy - transport, timeout, loss handling -
//! stays with the caller; this module owns only the fan-out itself.

/// Issue `count` model calls concurrently: each call's future is built
/// from its 0-based issue index, all of them run together, and the
/// results keep issue order however they complete. `make` is called
/// exactly once per index, before anything is awaited, so a caller
/// that varies each request (seeds, temperatures) sees its own
/// numbering and nothing is issued lazily behind the join.
pub(crate) async fn issue<T, F, Fut>(count: u32, make: F) -> Vec<T>
where
    F: FnMut(u32) -> Fut,
    Fut: std::future::Future<Output = T>,
{
    futures::future::join_all((0..count).map(make)).await
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    #[tokio::test]
    async fn unit__issue__results_keep_issue_order_when_completions_invert() {
        // Later indexes resolve first; the results must still come
        // back in the order the calls were issued, the same guarantee
        // the Best-of-N judge and the consensus vote index on.
        let out = super::issue(3, |index| async move {
            tokio::time::sleep(std::time::Duration::from_millis(u64::from(2 - index))).await;
            index
        })
        .await;
        assert_eq!(out, vec![0, 1, 2]);
    }

    #[tokio::test]
    async fn unit__issue__a_zero_count_issues_no_calls() {
        let mut built = 0_u32;
        let out: Vec<u32> = super::issue(0, |_| {
            built += 1;
            std::future::ready(0)
        })
        .await;
        assert_eq!(out, Vec::<u32>::new());
        assert_eq!(built, 0, "no future is built when nothing is issued");
    }

    #[tokio::test]
    async fn unit__issue__builds_one_call_per_issue_index() {
        let built = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&built);
        let out = super::issue(4, move |index| {
            seen.lock().expect("built list").push(index);
            std::future::ready(index * 10)
        })
        .await;
        assert_eq!(out, vec![0, 10, 20, 30]);
        assert_eq!(*built.lock().expect("built list"), vec![0, 1, 2, 3]);
    }
}
