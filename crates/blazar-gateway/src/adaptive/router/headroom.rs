//! Live headroom the router sizes a burst from. A snapshot is one read
//! of what the engine, the queue and the host look like right now; it
//! reserves nothing and notes nothing - the controller takes a fresh
//! reading when an optional stage is about to spend, and claims what it
//! uses through the supervisor's burst ledger.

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

/// What optional compute a reading admits. Every signal the snapshot
/// carries shapes this verdict, so a saturated queue, a pressed host or
/// a lane answering slowly all pull in the same direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Admission {
    /// Free slots are there for the taking: a burst may use them.
    Green,
    /// The lane is constrained: optional stages run one call at a time.
    Amber,
    /// Nothing optional runs until a later reading clears.
    Red,
}

impl Admission {
    /// The name the receipt prints.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Amber => "amber",
            Self::Red => "red",
        }
    }

    /// True when no optional compute is admitted.
    #[must_use]
    pub const fn is_red(self) -> bool {
        matches!(self, Self::Red)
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
    /// Local time to first token, when a stream has left a fresh sample.
    pub ttft: Option<Ttft>,
    /// Host memory pressure: `normal`, `degraded` or `pressure`.
    pub host_pressure: &'static str,
    /// What this reading admits.
    pub admission: Admission,
    /// Concurrent samples a burst may issue. 0 means none: the stages
    /// then run one call at a time.
    pub parallel: u64,
    /// Why the verdict fell below green: `queue`, `host_pressure`,
    /// `host_degraded`, `ttft` or `headroom`.
    pub reason: Option<&'static str>,
    /// Whether anything was read. A remote lane has no local slots,
    /// queue or first-token sample, so its reading is a placeholder:
    /// the call budget alone bounds its bursts and the receipt reports
    /// the verdict as not applicable.
    pub measured: bool,
}

impl Headroom {
    /// The reading of a lane with nothing local to read (a remote): no
    /// slot limit applies, so the call budget alone bounds a burst, and
    /// nothing was measured.
    #[must_use]
    pub fn unbounded() -> Self {
        Self {
            slot_headroom: u32::MAX,
            request_load: 0,
            queue_depth: 0,
            ttft: None,
            host_pressure: "normal",
            admission: Admission::Green,
            parallel: u64::from(u32::MAX),
            reason: None,
            measured: false,
        }
    }

    /// The verdict as the receipt prints it: the band alone, the band
    /// and the reading that set it, or `n/a` when nothing was read.
    #[must_use]
    pub fn verdict(&self) -> String {
        if !self.measured {
            return "n/a".to_string();
        }
        verdict_label(self.admission, self.reason)
    }
}

/// The band and, below green, the reading that set it, as the receipt
/// prints them (`green`, `amber:ttft`, `red:queue`).
#[must_use]
pub fn verdict_label(admission: Admission, reason: Option<&'static str>) -> String {
    match reason {
        Some(reason) => format!("{}:{}", admission.label(), reason),
        None => admission.label().to_string(),
    }
}

/// Weigh the readings in order of severity. A queue means someone is
/// already waiting and a burst would push them further back; a pressed
/// host is out of memory for anything optional; a degraded host or a
/// slow first token means the lane is strained, so it runs sequentially;
/// fewer than two free slots cannot host a burst at all.
fn verdict(
    queue_depth: u64,
    slot_headroom: u32,
    ttft: Option<Ttft>,
    host_pressure: &str,
) -> (Admission, Option<&'static str>) {
    if queue_depth > 0 {
        (Admission::Red, Some("queue"))
    } else if host_pressure == "pressure" {
        (Admission::Red, Some("host_pressure"))
    } else if host_pressure == "degraded" {
        (Admission::Amber, Some("host_degraded"))
    } else if ttft.is_some_and(|ttft| !ttft.within_target()) {
        (Admission::Amber, Some("ttft"))
    } else if slot_headroom < 2 {
        (Admission::Amber, Some("headroom"))
    } else {
        (Admission::Green, None)
    }
}

/// Turn raw readings into a headroom snapshot. Only a green reading
/// leaves parallel capacity: the free slots themselves. Anything below
/// green runs the optional stages one call at a time, because extra
/// samples must never push waiting traffic further back or lean on a
/// host that is already short of memory. `ttft` is the lane's measured
/// average with its age.
#[must_use]
pub fn derive(
    queue_depth: u64,
    slot_headroom: u32,
    request_load: i64,
    ttft: Option<(f64, Duration)>,
    host_pressure: &'static str,
) -> Headroom {
    let ttft = ttft.and_then(|(ewma, age)| {
        let (ewma_ms, fresh) = crate::pools::effective_ttft(ewma, age);
        fresh.then_some(Ttft {
            ewma_ms,
            target_ms: TTFT_TARGET_MS,
        })
    });
    let (admission, reason) = verdict(queue_depth, slot_headroom, ttft, host_pressure);
    Headroom {
        slot_headroom,
        request_load,
        queue_depth,
        ttft,
        host_pressure,
        admission,
        parallel: if admission == Admission::Green {
            u64::from(slot_headroom)
        } else {
            0
        },
        reason,
        measured: true,
    }
}

/// Read the headroom for `model` right now.
#[must_use]
pub fn snapshot(state: &AppState, model: &str) -> Headroom {
    let now = std::time::Instant::now();
    // Advisory reading, like pool scoring: a poisoned map reads as no sample.
    // The first-token average, not the first-byte one: a buffered body's
    // first byte is its whole answer, which says nothing about responsiveness.
    let ttft = state
        .ttft_first_token_local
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
        assert_eq!(headroom.admission, Admission::Red);
        assert_eq!(headroom.parallel, 0);
        assert_eq!(headroom.reason, Some("queue"));
        assert_eq!(headroom.verdict(), "red:queue");
    }

    #[test]
    fn unit__derive__host_pressure_refuses_and_a_degraded_host_slows() {
        let pressed = derive(0, 4, 2, None, "pressure");
        assert_eq!(pressed.admission, Admission::Red);
        assert_eq!(
            pressed.parallel, 0,
            "a host out of memory runs nothing optional"
        );
        assert_eq!(pressed.reason, Some("host_pressure"));
        assert_eq!(pressed.verdict(), "red:host_pressure");
        assert_eq!((pressed.request_load, pressed.slot_headroom), (2, 4));

        let strained = derive(0, 4, 2, None, "degraded");
        assert_eq!(strained.admission, Admission::Amber);
        assert_eq!(
            strained.parallel, 0,
            "a strained host runs optional stages one call at a time"
        );
        assert_eq!(strained.reason, Some("host_degraded"));
        assert_eq!(strained.verdict(), "amber:host_degraded");

        let healthy = derive(0, 4, 2, None, "normal");
        assert_eq!(healthy.admission, Admission::Green);
        assert_eq!(healthy.verdict(), "green");
    }

    #[test]
    fn unit__derive__a_slow_first_token_reads_amber_until_the_sample_expires() {
        let slow = derive(0, 4, 0, Some((900.4, Duration::ZERO)), "normal");
        assert_eq!(slow.admission, Admission::Amber);
        assert_eq!(
            slow.parallel, 0,
            "a lane answering slowly is not handed a burst"
        );
        assert_eq!(slow.reason, Some("ttft"));
        assert_eq!(slow.verdict(), "amber:ttft");

        let stale = derive(0, 4, 0, Some((900.4, Duration::from_secs(3_600))), "normal");
        assert_eq!(
            stale.admission,
            Admission::Green,
            "an expired sample no longer counts"
        );
        assert_eq!(stale.parallel, 4);
    }

    #[test]
    fn unit__derive__the_first_saturated_reading_names_the_verdict() {
        let queue_beats_host = derive(2, 4, 0, None, "pressure");
        assert_eq!(queue_beats_host.reason, Some("queue"));
        let host_beats_ttft = derive(0, 4, 0, Some((900.4, Duration::ZERO)), "pressure");
        assert_eq!(host_beats_ttft.reason, Some("host_pressure"));
        let ttft_beats_headroom = derive(0, 1, 0, Some((900.4, Duration::ZERO)), "normal");
        assert_eq!(ttft_beats_headroom.reason, Some("ttft"));
        assert_eq!(ttft_beats_headroom.admission, Admission::Amber);
    }

    #[test]
    fn unit__derive__a_taken_reading_is_measured_and_prints_its_verdict() {
        let taken = derive(0, 4, 1, None, "normal");
        assert!(taken.measured);
        assert_eq!(taken.verdict(), "green");
    }

    #[test]
    fn unit__unbounded__reads_as_not_measured_and_admits_the_whole_budget() {
        let remote = Headroom::unbounded();
        assert!(!remote.measured);
        assert_eq!(remote.admission, Admission::Green);
        assert_eq!(remote.reason, None);
        assert_eq!(remote.parallel, u64::from(u32::MAX));
        assert_eq!(remote.verdict(), "n/a");
    }
}
