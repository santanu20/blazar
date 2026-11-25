//! Live headroom the router sizes a burst from. A snapshot is one read
//! of what the engine, the queue and the host look like right now; it
//! reserves nothing and notes nothing.

use std::time::Duration;

use crate::state::AppState;

/// The gateway's only yardstick for local time to first token: the
/// declared default pool scoring falls back to. No TTFT objective is
/// configured anywhere, so it is the target a measured lane is read
/// against.
// REMOTE_TTFT_DEFAULT_MS is the positive exact constant 750.0.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const TTFT_TARGET_MS: u64 = crate::remotes::REMOTE_TTFT_DEFAULT_MS as u64;

/// Local-lane time to first token, read against the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ttft {
    /// The measured average, blended toward the target as the sample ages.
    pub ewma_ms: u64,
    /// The target it is read against.
    pub target_ms: u64,
}

impl Ttft {
    /// True while the first token arrives within the target.
    #[must_use]
    pub const fn within_target(&self) -> bool {
        self.ewma_ms <= self.target_ms
    }
}

/// One reading of what a burst can use right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Headroom {
    /// Free decode slots on the model's widest Ready replica.
    pub slot_headroom: u32,
    /// Requests in flight for the model, admitted-but-unspawned included.
    pub request_load: i64,
    /// Requests parked in the gateway queue.
    pub queue_depth: u64,
    /// Local time to first token, when the lane has a fresh sample.
    pub ttft: Option<Ttft>,
    /// Host memory pressure: `normal`, `degraded` or `pressure`.
    pub host_pressure: &'static str,
    /// Concurrent samples a burst may issue. 0 means none: the stages
    /// then run one call at a time.
    pub parallel: u64,
    /// Why `parallel` fell below the free slots: `queue` or `headroom`.
    pub reason: Option<&'static str>,
}

/// Turn raw readings into a headroom snapshot. The capacity follows the
/// best-of-N saturation guard exactly: any queue depth, or fewer than
/// two free slots, means no parallel capacity, because extra samples
/// must never push waiting traffic further back. `ttft` is the lane's
/// measured average with its age.
#[must_use]
pub fn derive(
    queue_depth: u64,
    slot_headroom: u32,
    request_load: i64,
    ttft: Option<(f64, Duration)>,
    host_pressure: &'static str,
) -> Headroom {
    let (size, reason) = crate::bestof::decide_n(queue_depth, u64::from(slot_headroom), u64::MAX);
    Headroom {
        slot_headroom,
        request_load,
        queue_depth,
        ttft: ttft.and_then(|(ewma, age)| {
            let (ewma_ms, fresh) = crate::pools::effective_ttft(ewma, age);
            fresh.then_some(Ttft {
                ewma_ms,
                target_ms: TTFT_TARGET_MS,
            })
        }),
        host_pressure,
        parallel: if reason.is_some() { 0 } else { size },
        reason,
    }
}

/// Read the headroom for `model` right now.
#[must_use]
pub fn snapshot(state: &AppState, model: &str) -> Headroom {
    let now = std::time::Instant::now();
    // Advisory reading, like pool scoring: a poisoned map reads as no sample.
    let ttft = state
        .ttft_ewma_local
        .lock()
        .ok()
        .and_then(|averages| averages.get(model).copied())
        .map(|(ewma, at)| (ewma, now.saturating_duration_since(at)));
    derive(
        u64::try_from(state.queue.depth()).unwrap_or(0),
        state.sup.slot_headroom(model),
        state.sup.request_load(model),
        ttft,
        state.sup.host_pressure_label(),
    )
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    #[test]
    fn unit__derive__any_queue_depth_leaves_no_parallel_capacity() {
        let headroom = derive(1, 5, 1, None, "normal");
        assert_eq!(headroom.parallel, 0);
        assert_eq!(headroom.reason, Some("queue"));
    }

    #[test]
    fn unit__derive__fewer_than_two_free_slots_leave_no_parallel_capacity() {
        for slots in [0_u32, 1] {
            let headroom = derive(0, slots, 0, None, "normal");
            assert_eq!(headroom.parallel, 0, "slots {slots}");
            assert_eq!(headroom.reason, Some("headroom"), "slots {slots}");
        }
    }

    #[test]
    fn unit__derive__free_slots_are_the_parallel_capacity() {
        for slots in [2_u32, 8] {
            let headroom = derive(0, slots, 0, None, "normal");
            assert_eq!(headroom.parallel, u64::from(slots));
            assert_eq!(headroom.reason, None);
        }
    }

    #[test]
    fn unit__derive__ttft_reads_against_the_target_until_the_sample_expires() {
        let quick = derive(0, 4, 0, Some((120.0, Duration::ZERO)), "normal").ttft;
        assert_eq!(
            quick,
            Some(Ttft {
                ewma_ms: 120,
                target_ms: 750
            })
        );
        assert!(quick.expect("a fresh sample").within_target());
        let slow = derive(0, 4, 0, Some((900.4, Duration::ZERO)), "normal").ttft;
        assert_eq!(
            slow,
            Some(Ttft {
                ewma_ms: 901,
                target_ms: 750
            })
        );
        assert!(!slow.expect("a fresh sample").within_target());
        let stale = derive(0, 4, 0, Some((120.0, Duration::from_secs(3_600))), "normal");
        assert_eq!(
            stale.ttft, None,
            "a sample older than the staleness horizon carries no reading"
        );
        assert_eq!(derive(0, 4, 0, None, "normal").ttft, None);
    }

    #[test]
    fn unit__derive__carries_the_readings_and_lets_the_queue_win() {
        let headroom = derive(3, 4, 7, None, "pressure");
        assert_eq!(headroom.queue_depth, 3);
        assert_eq!(headroom.slot_headroom, 4);
        assert_eq!(headroom.request_load, 7);
        assert_eq!(headroom.host_pressure, "pressure");
        // Free slots do not matter while real traffic is waiting.
        assert_eq!(headroom.parallel, 0);
        assert_eq!(headroom.reason, Some("queue"));
    }
}
