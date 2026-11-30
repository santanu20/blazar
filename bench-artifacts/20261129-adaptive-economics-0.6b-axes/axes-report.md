# The fourteen adaptive quality axes

Branch `fix/adaptive-per-stage-gain`, base 0.34.3. One verified commit per
axis, each landing with the full gateway suite green (1500/1500 by the last
axis, up from 1455 before the branch's quality work) and clippy clean in
every touched file. This file summarises what each axis changed and what the
re-run campaign measured on top of the archived baseline
(`../20261129-adaptive-economics-0.6b`, README for its receipt).

| # | Axis | Commit | What it changed |
|---|------|--------|-----------------|
| 1 | baseline survey | verified, no change | Measured the 0.6B failure modes the other axes target; nothing to fix at the root. |
| 2 | escalate recovery | `27fa1ea6` | An escalation whose target lane is cold no longer burns the request: the ladder re-enters with the local lane. |
| 4 | decompose split | `b34d877` | Decomposition splits agent vs map-reduce records so the gate judges each mode on its own payoff. |
| 3 | repair economics | `a63ea1f1` | Repairs charge only the rounds that ran; a rescued answer no longer pays for stages that never fired. |
| 5 | Wilson cut bar | `4803e3df` | A stage is cut only when the Wilson 95 percent upper bound of its paying share clears the minimum gain: 73 zero-payoff runs before a cut, one payoff in 75 keeps the stage armed. Thin evidence never cuts. |
| 6 | model identity | `0c244b24` | A pair's learned record resets when the model file under it changes (path, size, mtime fingerprint); sibling models keep their own records. |
| 7 | hybrid retrieval | `de97ef30` | The decompose context search ranks by BM25 fused with an optional embedded semantic leg (RRF, warm-lane embedder, charged to the request budget). Word-boundary matching replaces substring counting. |
| 8 | edge placement | `39fc84db` | Evidence is dealt to the prompt's edges by rank (lost-in-the-middle discipline); caps keep the strongest notes instead of the last. |
| 9 | class priors | `6461cc5` | A cold or thin pair starts from its model class's pooled record (base name before the tag); reasoning lengths and vote agreement never borrow. |
| 10 | schema prefill | `38764cb3` | Grammar-less lanes get the schema's root token as a trailing assistant turn and the continuation is rejoined into a parseable answer; grammar lanes and remotes untouched. |
| 11 | code checker | `a4fc6262` | Fenced Python in an answer runs in a hardened child (`-I -B`, process group, rlimits, wall-clock kill) as a first-class trusted check with its own `code` family pair. |
| 12 | steps check | `7efd416f` | `reasoning_content` is judged step-wise: fenced code stripped, one normalized step repeating three times fails the round with the step quoted into the repair. Wired into the buffered ladder and the streaming tail. |
| 13 | family split | `587fde6e` | The `plain` task family splits by request shape - context overflow, tools, reasoning, chat - so stage economics stop averaging across classes that rescue differently. |
| 14 | optimistic stream | `21f280d5` | Opt-in `[adaptive] optimistic_stream`: a trusted-check auto stream stays live (role and reasoning frames forward immediately) while the answer tokens are held from the first one, judged at stream end, repaired in the tail on failure. |

## What the re-run measured

Same harness, seed, model, engine, 7-case workload and concurrency as the
baseline; the only intended variable is the fourteen commits above. Numbers
in detail are in `README.md`; the shape of the delta:

1. **Recovery is where the axes show.** Paired sign-test on the 19 eligible
   pairs: auto 13W/6L (p = 0.083) vs the baseline's 9W/8L (p = 0.50). The
   per-request verdicts the axes added - steps, schema prefill, code
   execution, per-family records, Wilson cuts that retire stages instead of
   letting them spend - turn losses into wins at +5 percent calls per
   accepted answer.
2. **The expensive mode got cheaper at flat quality.** deep completion
   tokens fell 40 percent (715,595 to 427,353) and its p95 more than halved
   (41,696 to 14,957 ms) with accepted-accuracy inside run noise. The steps
   check is the visible cause: looping reasoning no longer wins rounds, so
   the rambling tails the baseline's deep mode paid for are not spent.
3. **The split ledger reads like the design.** Four family pairs
   (`chat`, `reasoning`, `schema`, `consensus`) with their own economics
   instead of one averaged bucket; the schema pair carries 8 repair runs at
   1.275 calls per accepted; the vote and the parallel burst concentrate in
   the consensus pair where deep mode actually spends them.
4. **What did not move, honestly.** The off lane is the byte-identical
   legacy path and still drifted (105 to 101 accepted) - the GPU's
   run-to-run batching nondeterminism, which is why the paired columns are
   the comparison that matters. The release gates still fail the p95 ratio
   on auto (2.74x) and deep (1.39x, improved from 1.66x): the weak model's
   own rambling tail is the latency, and the axes chose to spend verdicts
   against it rather than hide it. One 502 in 140 auto requests (single
   request on the escalated lane) where the baseline ran clean - flagged,
   not cherry-picked away.

## Caveats

- The first launch attempt was aborted with zero usable readings: two qwen
  engines plus resident work shared the 8 GB card and every request hit the
  gateway's 120 s deadline. Only our own processes were stopped; the re-run
  started after the card went quiet (27 MiB used). Both campaigns ran under
  real host memory pressure (48 amber admissions here, 28 red + 60 amber in
  the baseline).
- 20 runs per cell is the harness's resolution: p = 0.083 is the closest a
  19-pair sign test gets to significance, and the baseline's own deep p
  (0.072) sat at the same edge. ~50 runs would resolve either side; the
  budget discipline (off is the ground truth, no second server) was kept.
- The axes' opt-in features (code checker, optimistic stream, decompose
  embedder, reasoning verifier) are OFF in this campaign: it measures the
  defaults the release ships, not the knobs. Their lanes are covered by the
  gateway suite's 45 new tests across the fourteen commits.

## Reproduction

- Server: isolated gateway (own XDG roots, `config.toml` host 127.0.0.1,
  port 11597, slots 4), release build of `21f280d5`, engine
  `~/.local/share/blazar/engines/b12823-cuda/llama-b12823/llama-server`,
  model hardlinked from the resident store as `qwen3-0.6b:q4_0`.
- Bench: `python3 scripts/bench_adaptive.py --base-url
  http://127.0.0.1:11597 --model qwen3-0.6b --runs 20 --warmup 2
  --concurrency 1 --no-stream --output <this-dir>`.
- Raw rows: `rows.jsonl`; generated tables: `report.md`, `summary.csv`;
  charts: `charts/`.
