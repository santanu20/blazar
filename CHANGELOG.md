# Changelog

All notable changes to Blazar are documented here. Format follows
Keep a Changelog; versions follow SemVer. Earlier releases were not
tracked here.

## [Unreleased]

### Added

- **A lane whose server cannot start is reported, skipped and repaired.** Every daemon boot asks what each lane's server cannot resolve: the loader (`ldd`) on Linux, the load commands of the server and the `.dylib` files beside it on macOS, the import tables of the server and the `.dll` files beside it on Windows (read against the server's directory, `System32`, the Windows directory and `PATH`). Until now macOS and Windows had no way to ask, so a lane that lacked a library showed as installed, kept its turn in routing and died at start with a loader abort or exit code `0xc0000135`. A lane whose server is no native image or whose tables do not parse is left alone, so nothing is marked broken on a guess. A lane missing libraries is marked broken: `blazar engine list` shows what it needs, routing and the rescue path skip it, and the boot log says it once instead of a reprobe warning on every start. `blazar engine repair [tag]` then restores the missing CUDA runtime into a Linux lane from NVIDIA's official package-index wheels (sha256 taken from the index, verified before install, cached), re-checks the lane, and fails naming any lane it could not fix; it installs, updates and restarts nothing. `blazar engine update` runs the same repair first and refuses a fork tag early with the command that rebuilds it. Found live: two fork lanes built against CUDA 12 died with exit 127 after the host moved to CUDA 13, while `engine list` still showed them as installed. Repaired lanes share one extracted copy of the libraries through hard links into a copy kept under the data dir next to the lanes (a copy where the file system refuses them). The repair records each CUDA wheel it installs in the lane's manifest, and a later repair reuses that exact build while the index still lists it, so two repairs never put two versions of one library into a lane. A repair also turns a lane's own full copies of those libraries (lanes repaired before the shared copy existed) into links to it when name, size and content match, and rebuilds a lost shared copy from the cached wheel.
- **`engine list` shows what each lane holds on disk.** SIZE is what the lane alone holds (what `engine rm` frees) and SHARED is what it hard-links with other lanes or a package cache; `--json` rows carry `size_bytes` and `shared_bytes`. Every byte report summed file lengths per path before, so a library linked into several lanes counted once per lane and a pip venv lane that links its packages from a cache showed the cache's size as its own. `doctor`'s inventory reports own and shared bytes the same way, and `blazar storage` counts each file once.
- **A lane built from source carries the CUDA runtime it links.** `engine build` and registry lanes copy the CUDA runtime libraries the fresh binaries resolve outside the lane (`libcudart`, `libcublas`, `libcublasLt`, `libnvJitLink`) into the lane directory, so the lane keeps starting after a toolkit upgrade. A CUDA library the build host cannot provide fails the build, naming the library.
- **A model's own lane tuning now picks its lane, so no `engine` pin is needed.** In auto mode a model with a nested `sglang` / `vllm` / `mistralrs` / `mlx` tuning table, or `extra_args` that an installed lane's probed flags all accept, runs on that lane's newest installed build ahead of the routing policy. It only chooses among lanes that can decode the model's format, an explicit `engine` pin still wins, and a model with no lane tuning routes exactly as before. A tag pin used to die on the next `engine update` (and without one the model landed on a lane its tuning was not written for: `MODEL_UNSUPPORTED_ENGINE`); `blazar plan` and `/api/explain` name the tuning as the reason (`source: routed_tuning`).

### Changed

- **Fork lanes retire on their own now.** Supersede needs one mainline lane that covers every architecture AND every KV cache grade the fork advertises (a fork that advertises no grade needs its architectures covered). The stamp follows the mainline: it clears when no lane covers the fork any more, and it moves to a newer covering lane without restarting the grace clock. `engine update` runs the check as well. A registry fork lane auto-deletes `fork_retire_days` (default 7) after it is superseded; a hand-built lane keeps its stamp and is never deleted on that evidence unless `fork_retire_hand_built` opts it in. The active lane and lanes a model's `engine` pin names are never retired, and the retire line names the rebuild command.

### Fixed

- **`engine list` and `ps` answer at once from the daemon's last engine check.** Both printed the engine update hint before their table, and every run asked GitHub for the newest llama.cpp build of the configured channel and then, one after the other, for the sd.cpp lane's newest host-installable build: 7.8 s here before the first line. The daemon's engine check (`engine_check_secs`) already writes what it learned to `engine-check.json`; the two commands now read it while it is under 48 h old and for the same channel and installed sd.cpp build, state its age once it is 10 minutes or older, ask upstream only for what it cannot answer (both asks at once), and save a live answer for the next reader.
- **Sessions no longer restore cold after a service stop.** The installed systemd unit had the default stop mode, which signals every child at the same moment as the daemon. The daemon's drain asks each child to write out its session state first, so every such save met a child that was already shutting down and failed; the warning `slot save(s) failed - those sessions restore cold` appeared on every `systemctl stop` or `restart`, while an idle eviction minutes later saved the same session. The unit now sets `KillMode=mixed`: the daemon is signalled alone, saves every loaded session, and whatever is left of the group is killed once it has exited, so no child outlives the unit. An installed service picks it up on the next `install.sh`; until then a drop-in with `KillMode=mixed` does the same.
- **A repair puts a lane's own files back.** `blazar engine repair` could only restore a CUDA runtime from NVIDIA's wheels, so a lane that had lost a library its own install archive carries (a `.dylib` on macOS, a DLL on Windows, any shipped `.so` on Linux) was only named. The repair now puts each such file back from the lane's install archive as the download cache still holds it, at the path the archive gives it and with its permissions; nothing is downloaded, the cache is searched only for a library no CUDA redistribution ships, and a lane whose archive is no longer cached is named with the way out.
- **The publish gate checks the platforms CI builds on, before anything is pushed.** `scripts/push-export.sh` ran fmt, clippy and the tests for the host only, while CI also compiles the workspace on Windows and macOS: code behind a wrong `cfg` (an ungated `std::os::unix` import, a helper only one platform calls) passed every local gate and turned the Windows job red after the push. The gate now runs the same clippy for every target installed for the pinned toolchain other than the host (a host with no C compiler for one of them names the ones it can check through `BLAZAR_PUSH_TARGETS`) and says so when none is installed. A publish also ends with the CI runs of the pushed commit and the reminder to read them. `tests/push_export_e2e.sh` proves the gate's order, the cross-target runs, a red target stopping before the push, and the CI pointer against stubs and a local bare remote; CI runs it.
- **The publish gate also runs CI's MSRV check and the stable canary.** CI blocks on a workspace check on the oldest supported Rust (`rust-version` in `Cargo.toml`) and reports clippy on the current stable; `scripts/push-export.sh` ran neither, so a change that broke one reached CI first. It now checks the workspace on the MSRV toolchain when that toolchain is installed (blocking, as in CI), then runs clippy on the current stable as advice (a red canary is said, the push goes on), and says plainly when either toolchain is absent; it never installs a toolchain. `BLAZAR_PUSH_FAST=1` skips both.
- **A repair names the runtime a lane needs that no install carries.** The binaries of llama.cpp's Windows builds import the Microsoft Visual C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`), and its Vulkan build also imports the Vulkan loader (`vulkan-1.dll`); a Linux CUDA lane links the installed NVIDIA driver's library. None of these comes with a lane, and a lane that lacked one was told to re-install or rebuild itself. `blazar engine repair` now names what to install and asks to be run again, and a repair's own errors state only what is missing and why no source has it, so a report never shows two ways out at once.
- **A piper worker that crashed reports its exit status.** A worker can close its reply before its exit status can be collected (macOS CI hit this), so a crashed worker was sometimes reported as `died mid-reply`; one whose reply ended by EOF is now asked for its status through a bounded wait.
- **A repair finds the cached archive of every installed lane.** Rows keep an archive's digest without its `sha256:` prefix; the first version of the archive restore asked only for prefixed rows, so a lane that lost a shipped library was still told to re-install itself although its archive sat in the download cache (found by trying it on a live install). Verification, the repair and the archive lookup now share one reading of the recorded digest.
- **An update's regression gate always has the previous build to compare against.** With `keep_tags = 1` retention deleted the dethroned engine during registration, before the CLI's regression gate ran, so the gate skipped with nothing to compare against. Registration now spares the engine it dethrones; the retention pass after the gate applies the limit.
- **A re-probed lane keeps its row in the form the store keeps it in, and lane manifests are read through one decoder.** `blazar engine reprobe`, the boot backfill and the repair's re-probe resolved a lane's server path to the absolute path the probe runs and wrote that back into the row, so a re-probed row left the storage form (the path relative to the data dir) until the next daemon boot relativized it again. A refresh now runs the probe on the live path and writes the row back relative to the data dir. Every read of a lane manifest in the workspace goes through `Manifest::from_row` (the stored form) or `Manifest::anchored_from_row` (the form a spawn runs), and a test fails the build on a hand-rolled decode of a row.
- **`--help` value lists wrapped onto the next line are read whole.** The probe read `allowed values:` from one line, so a wrapped list was cut: llama.cpp b13718 prints `q5_0` and `q5_1` on the continuation row, and the stored capability list of that lane lacked both. The probe now follows wrapped rows for `--cache-type-k` and `--spec-type`; stored lanes re-probe once (probe version 6).
- **Debug logs are written now.** The log formatter kept a built-in INFO cap beneath the log filter, so a `debug` or `trace` line that the filter let through was dropped before it was written: `RUST_LOG=debug`, `log_level = "debug"` in the config and `-v` changed nothing. The filter alone decides now, and a test drives the real log stack with a `RUST_LOG` value to keep it so.
- **The Windows installer checks for the Visual C++ runtime.** The llama.cpp lanes for Windows link the Microsoft Visual C++ 2015-2022 Redistributable, which Windows does not ship. `scripts/install.ps1` now says whether it is present, and when it is missing names the redistributable (with its download link on x64) before the engine download is spent.
- **A mistral.rs model loads again on a card another process partly holds.** mistral.rs v0.9.5 renamed the memory flag to `--gpu-memory-utilization` and made the fraction a share of the memory other processes leave free, with the weights and about 1 GiB of load overhead paid from that limit first. Blazar still sized the share against the card total, so a 2.9 GB model landed at 0.48 - a 3771 MiB engine limit - and every spawn died at load with "runtime reservations need 287 MiB". The share is now sized against the free memory, weights and load overhead included, and rounds up instead of down. The older `--pa-memory-fraction` flag keeps its card-total math The profile also carries the limit it hands the engine as the lane's reserve, so the load-settle check no longer warns about a take the planner itself asked for.
- **An answer cut off by the token limit is re-asked without the data-analysis checklist.** The adaptive repair treated every cut-off answer as a failed draft and re-asked with the defect plus a "restate the given data as quantities" checklist. A small model read that checklist as the task and answered a definitional question with "no data was provided" - a complete sentence, so the repair replaced a correct cut-off answer with junk. A cut-off answer is now its own repair class: the re-ask goes back to the original question with an explicit word budget (half the caller's token cap), and a re-ask that talks about the cutoff instead of answering never replaces the first response.
- **`blazar stop` on a model that is not loaded says so.** The unload call answered `ok` whether or not a child was resident, and the CLI printed `unloaded <model>` either way. The daemon now reports how many instances it took down and the CLI prints `<model> is not loaded` when the answer is zero.
- **A cancelled `blazar stop` no longer blocks that model until a daemon restart.** The daemon noted "evict in progress" for a model and cleared the note only when the unload finished; a client that gave up first (the CLI waited 2 s) dropped the handler future, the note stayed, and every later request for that model was deferred until it hit the load timeout. The note now clears when the unload future is dropped, the unload itself runs to completion however the client behaves, and `blazar stop` waits for it (up to 5 min) and says so if the daemon is still busy.
- **A queued request wakes up as soon as an unload finishes or a child exits.** Admission waiters parked on the queue were woken only by finished streams, child swaps and engine changes. When a request's own admission had started unloading other models and then parked (capacity was still held during the teardown), nothing woke it after those models left - it sat the full 2 minutes and returned `all_slots_busy` on an idle box. An instance leaving residency (finished evict, child exit) now wakes the queue.
- **The load-settle warning no longer misfires on sglang.** The card-take estimate compared the measured free-VRAM delta against weights + KV only, leaving out the compute reserve the planner itself holds back for the lane, so a correct load on sglang warned about exceeding the estimate by more than 10%. The estimate now includes the lane's reserve and the message names the gap for what it is.
- **Every sglang spawn no longer dies on sglang 1.0 over a renamed tool-call parser.** The lane passed a hardcoded `--tool-call-parser qwen25` for qwen2-family models; sglang 1.0 replaced that name with `qwen` and rejects the old one at startup, so after `engine update` every safetensors model routed to sglang answered 502 `ENGINE_CRASHED`. The install probe now records the parser names the installed build admits (`tool_call_parsers` on the engine manifest; existing lanes are re-probed at daemon boot), and the argv builder picks the family's detector from that list - falling back to `auto`, which every sglang version accepts, so an upstream rename can never kill a spawn again.
- **A crash during model load leads with the engine's own error line.** When a child died mid-load the message carried only its last output - a screen of usage text with the one line that says why buried at the end. The message now starts with `engine error: <line>` (the last line naming an error) and keeps the raw tail after it.
- **`engine update` compares a new build against the engine it replaced when the tune record's engine is gone.** The decode-regression gate only benched against the engine named by the last tune run; once that build was pruned every later update skipped the comparison with a misleading "baseline engine ... pruned" line. The gate now falls back to the engine the update replaced (the rollback anchor `keep_tags = 2` keeps for exactly this) and says which baseline it used. With `keep_tags = 1` the replaced build is deleted at registration, so the skip line names that setting as the reason, and a never-tuned install prints why nothing was compared.
- **`engine update --all` no longer reinstalls a current speech lane.** The speech lane re-downloaded, re-probed and re-registered its installed release on every walk while every other lane reported "is current". A bare `engine update` now skips it the same way; an explicit tag still force-installs.
- **A pip lane no longer rolls back over a wrong digest inside a wheel's own `RECORD`.** Some wheels ship files whose recorded digest does not match the bytes in the wheel (`pynvvideocodec` 2.0.4 carries two such `.so` files), and the installer copies that RECORD into the venv verbatim. The after-install check read the RECORD as truth and failed a byte-faithful install. On a mismatch the install now compares the file with the installer's cached copy of the same wheel, corrects the wrong RECORD line when the two match (logged as a warning), and re-runs the strict check; with no cached copy the drift error stands unchanged, and `blazar engine verify` never corrects anything.
- **Lane predictions now use the same policy as the spawn.** With `engine_routing.workload_aware = true` the daemon spawns a model under the policy its own traffic derives, but `blazar list`, `/v1/models`, the admission gates and `/api/explain` predicted the lane under the configured policy, so a model with latency- or throughput-dominant traffic was listed on a lane it never spawned on. Every prediction now goes through the same derivation as the spawn (`serving_lane_for`), the explain card reports `engine.policy` (configured, effective, `source: workload|config`, reason), and the workload table is read only when the feature is on, for the model's own rows.
- **The CUDA overlay lane is offered again on current NVIDIA drivers.** `nvidia-smi` on driver 6xx prints `CUDA UMD Version:` in its banner and no plain `CUDA Version:`, so Blazar read no driver CUDA level, warned about a missing reboot and declined every prebuilt CUDA engine. Both banner generations are read (the newer field wins); the warning names both fields.
- **Pip-lane updates no longer roll back over a file two packages both ship.** The after-install venv check demanded every file match the one `RECORD` that lists it, but `flashinfer_python` and `torch_c_dlpack_ext` both ship a top-level `build_backend.py` and only one copy can exist, so every sglang and vllm update failed with "drifted from its RECORD". A shared path now passes when its bytes equal the digest any of its shippers published (logged as a packaging-overlap warning); a file matching none still fails, naming every distribution that lists it.
- **`/api/tokenize` resolves the model name before answering "not running".** The route matched the requested name against the live engine's instance name only, so a tag (`model:q4_k_m`) or a replica/projector lane (`m#2`, `m@vision`) got 503 while the model sat loaded and warm - clients fell back to a one-token-per-byte context ceiling. The route now resolves through the store ladder like a chat request (404 for an unknown name, 400 for a missing field), and the shared resident lookup also matches the display name, which restores the exact prompt-fit verdict for decorated lanes.
- **The cold-start prompt recheck uses the request's own context pin and fails closed.** A first request after a model load was re-checked against the admission context rather than the pin the engine was compiled at, and passed whenever no exact token count was available; with context shift off the engine then truncated the prompt silently. The pin is now the recheck limit, and when the exact count is unavailable the recheck refuses on the UTF-8 byte ceiling (no tokenizer emits more tokens than bytes) instead of guessing.
- **Prompt preflight can no longer wave a token-dense prompt past the exact count.** The cheap "fits" gate trusted the class-prior upper bound - a calibrated average of about four bytes per token that under-binds isolated digits, tables and formulas (near one token per character) - so such a prompt was admitted at a context it could not fill and the engine served a truncated window. The gate now decides on the byte ceiling of the body (every string plus the flat image figure): no byte-level tokenizer emits more tokens than bytes, so only a prompt that provably fits skips the count, and anything near the limit gets the live tokenizer's exact verdict or a `PROMPT_TOO_LONG` refusal. Ordinary prompts keep the cheap path.
- **A larger context pin reshapes a busy resident.** A request pinning more `num_ctx` than the resident's window was silently dropped while that resident was busy, and ran on the narrow child: the engine failed with `Context size has been exceeded` (HTTP 500 in a live research run with two callers pinning 8192/16384/32768). The gateway now waits up to 45 s (`CTX_RESHAPE_WAIT`) for the resident to go idle and respawns it at the pinned window; a request that outwaits that window queues the pin for the next spawn, and the prompt-fit recheck is clamped to the live window.
- **A request that outwaits its context reshape is re-checked against the window it runs on.** When a resident could not be reshaped to the request's pin (busy past the reshape wait, or an idle upgrade the post-evict budget would refuse), the request ran on the narrower window and the engine refused it with a bare 400 `exceed_context_size_error`, which callers do not retry. `apply_num_ctx` now reports that outcome, and the chat, generate and OpenAI handlers run the exact prompt-fit recheck against the live window, answering `PROMPT_TOO_LONG`.
- **A model whose weights are a vision projector is refused up front.** A store row had registered a projector blob as the model's weights, so every request paid the admission wait while the spawn died with `CLIP cannot be used as main model` and answered 502/503. The store now refuses such a row at upsert (GGUF architecture `clip`), and the gateway refuses a legacy row with 422 and the repair steps (`blazar pull` for the main weights, `blazar mmproj` for the sidecar).
- **An admission evict lets in-flight work finish.** The victim ladder only picks a resident whose in-flight count reads zero at that instant, so a request parked on the admission queue or admitted in the pick-to-teardown window still reached the dying child and failed with 503. An admission evict now holds new admissions for the victim (the same mark the adaptive drain uses), waits up to `admission_drain_secs` (default 30, 0 disables) for its in-flight requests to finish, then tears it down as before and wakes the parked waiters (`AdmissionHoldReleased`). Admission is never refused for the sake of the drain.
- **A child whose slots stopped advancing is evicted.** After a system suspend the engine child could keep reporting `is_processing` with the GPU idle, so the header-timeout probe believed a long generation was running and every request answered 504 / `ALL_SLOTS_BUSY` until someone evicted the model by hand. The probe now samples the per-slot counters (`id_task`, `n_prompt_tokens_processed`, `n_decoded`) and evicts a child whose busy slots did not advance across a whole window; the first sample is only the baseline, and an engine that reports no counters keeps the old waiting.
- **A unified-pool resident is no longer reshaped for a pin it already serves.** A child spawned with `--kv-unified` keeps one shared KV pool, but `ps()` reports one slot's share of it (the pool split over its slots); `apply_num_ctx` compared the request pin with that share, so every idle request pinned to the pool evicted and respawned a resident that already served the pin (43 evictions in 8 minutes in a live research run), each one dropping the prefix cache and releasing every waiting request onto a fresh child. The reshape decision now judges the pin against the window one request can actually use (`pin_outgrows_resident`: the pool for a unified child, one slot's context otherwise).
- **A unified-KV child admits only the requests its pool can hold.** A child spawned with `--kv-unified` keeps one shared KV pool, and the engine cancels a task with "Context size has been exceeded" when the prompts and outputs of the requests running together outgrow it (18 failed calls in one live research run, 21 more once the adaptive layer grew the child to four slots). The gateway now counts the exact prompt size plus an output reserve of every chat, generate and OpenAI request against that pool before sending it, holds a request until the running ones leave room (bounded wait, logged), and refuses with a teaching 503 when the wait runs out (`hold_kv_pool`, `kv_try_lease`).
- **A child with several slots no longer uses n-gram speculation.** The engine's self-drafting speculation (`--spec-type ngram-simple`) can throw inside a batch that holds more than one sequence (`speculative batch index N is not inside the current sub-batch`), which surfaced as bare HTTP 500 answers on two- and four-slot children during live research runs. The profile compiler now keeps that speculation for single-slot children only and names the reason in its warnings; the n-gram knobs and the lookup cache follow the same decision.
- **An answer with no output limit holds the whole shared KV pool.** A request that sets no `num_predict` (or a negative one) may generate until the pool is full, yet the pool lease reserved a fixed 2,048 tokens for its answer, so two such requests were admitted together and the engine cancelled both (12 failed calls in 12 minutes of a live research run, always in pairs that entered together). Such a request now takes the whole pool and runs alone; requests with an explicit output limit share the pool as before (`pool_need`).
- **An unparseable pidfile is taken over instead of stopping every start.** An unclean shutdown could leave the daemon's pidfile empty, and every later start refused to take the lock ("pidfile ... is unparseable (cannot parse integer from empty string)"), which systemd turned into a restart loop (135 restarts after one reboot). The lock now waits out the daemon's short startup write window and then removes a pidfile no live process wrote, taking the lock through the same re-create path a stale pidfile uses; a pid that appears inside the window is still liveness-checked, and a file that cannot be read at all still refuses.

## [0.35.1] - 2026-12-04

### Added
- **`blazar evals` scores model quality offline.** Ten seeded suites - arithmetic reasoning (thinking budget 8192), instruction-shape following, Python code against hidden tests, JSON schema, needle-in-haystack at 2k/8k chars, multilingual, refusal calibration, knowledge MCQ, tool-call JSON and multi-turn recall - drive a live daemon through `/v1/chat/completions` and write a per-task receipt (latency, prompt and response excerpts, checker verdict, transport causes when the lane faults) under the data dir. `--suites fast` runs the quick pair, `--json` emits the whole receipt, `evals list`/`evals show` inspect the seeded task set; scores are deterministic for a model+seed, and transport failures are never counted as model failures - the run names the fault instead of scoring it. The Python harness retries once on transient spawn/timeout classes so host load cannot fail a correct answer.
- **The speech.cpp catalog is pinned to engine v0.11.4 with nine recognition families.** `blazar speech --pull` serves Qwen3-ASR 0.6b/1.7b (29 languages), ReazonSpeech v2, the Parakeet ja and Haas ja fine-tunes (plus their dialogue variants) and Nemotron 3.5 ASR streaming (plus ja dialogue), every quant sha256-pinned from speech.cpp's own catalog; the engine itself rides `blazar engine update --kind speechcpp` and the 0.11.4 binary is live-proven (exact-match TTS-to-STT roundtrips on the parakeet default and the new Qwen3-ASR entry).
- **Kokoro's knob surface is emission-truth-registered.** The TTS shim's `--port` flag is pinned by a registry lane matched to the live spawn argv, so the coverage census reports the lane's one first-class flag instead of "no emission-truth registry entry".

### Fixed
- **The spawn guard charges the full staging window for SGLang.** A model whose default loader copies the whole weight file through host RAM (the granite-4.0-h-micro class, ~6.1 GiB plus ~1.5 GiB of interpreter/torch/CUDA host overhead) is now refused with a typed `INSUFFICIENT_MEMORY` that names the floor and the real levers, instead of passing the mmap-tuned half-weights estimate and dying to the kernel OOM-killer in a ~60 s load-crash loop. Refusals render the full teaching text; both the pass boundary and the refusal were field-proven.
- **The MLX lane accepts `mlx_lm`'s `reasoning` spelling** at every chat-choice ingest site, so thinking content from the MLX server is no longer misread.
- **The evals code-checker renders Python booleans as `True`/`False`.** The harness previously emitted Rust-style `true`/`false` into the generated test table, a bare-name error that killed the table before the try/except could catch it - exactly one spec (is_prime) carries boolean expectations, and it silently failed for every model that solved it.
- **Evals transport errors carry the gateway's own error body** - a `MODEL_NOT_FOUND` 404 names the model and hints `blazar list` instead of a bare status line.
- **`engine_coverage.py --refresh` renders the doc with the KV matrix** it had omitted, so the `--check` gate no longer flags the freshly-refreshed doc as stale.

### Changed
- **`blazar list` reports an honest inventory** - alias links, duplicate pulls, family grouping and real disk usage per row.
- The engine coverage census now certifies the speech.cpp transcription lane live (exact-match roundtrip receipt), snapshots the live store manifests (14 engines), and the docs carry the OpenVINO CPU-device receipt with the quantized-KV build class, the E3/C2-delta/A3 frontier-leftovers validation, the session-bank drain-time invariant, and the multi-axis competitive-landscape research note.

## [0.35.0] - 2026-12-03

### Added
- **Adaptive inference runs the chat ladder.** A `[adaptive]` section drives a staged controller on the OpenAI, Ollama and Anthropic lanes: a thinking re-ask for objective non-answers, map-reduce and agent decomposition for oversized or multi-part asks, a budgeted reasoning search, trusted deterministic checks, answer consensus, and one escalation to a warm bigger sibling. `mode = "auto"` is the default on local chat lanes; `off` restores the plain path, and the per-stage knobs (budgets, thresholds, `escalate_to`, `decompose_embedder`, `optimistic_stream`) are documented in `docs/config-code-paths.md` with their consumption sites.
- **Overflowing prompts decompose instead of refusing.** A prompt that exceeds the model's context routes into the decompose stage (chunked map-reduce with a budget-scaled extract and a retrieved-lines safety net that quotes the matching passages verbatim into the reduce call) rather than a bare refusal.
- **Budgeted reasoning search over partial states.** Deep asks route through a PUCT tree that expands partial reasoning states, backtracks exhausted branches, deduplicates transpositions with collision-safe keys, and stops on corroborated answers; the call budget scales with the request shape within hard ceilings. An optional calibrated HTTP process-reward model (`[reasoning_prm]`) scores branches, and an optional answer verifier (`[reasoning_verifier]`) judges finals - both with calibration-manifest identity and environment-held credentials.
- **Trusted checks judge computable answers deterministically.** Arithmetic and numeric-table verifiers gate candidate selection without a model call; the `[code_checker]` section runs the answer's fenced Python in a hardened child process (isolated interpreter, `timeout_ms`) as a trusted check.
- **Tool-call arguments are validated before the client can act on them.** The gateway checks tool-call arguments against the request's schemas and repairs or refuses malformed calls instead of passing them through; unconstrained lanes are seeded with the schema's root token.
- **Optimistic streaming holds the answer from its first token.** A trusted-checked streaming request starts the lane's live stream at once while the content is held, judged at stream end, then released verbatim or repaired in the tail; a stream that never answered gets one template-aware thinking-toggle repair instead of failing the turn.
- **Learned records make the ladder cheaper as it runs.** First-attempt reasoning length is learned per model and task family (a streamed reasoning that outruns its learned budget is cut before it stalls the answer); pair records are keyed on the resolved model file and reset when it changes; a cold pair arms from its model class's pooled record; and a consensus referee votes only for pairs whose votes measurably flip.
- **Adaptive stages are billed and observable.** Every stage's rounds are charged their time, tokens and engine time in the request receipt; `/metrics` exposes repair effectiveness; the adaptive stats endpoint reports the lane's learned state; LoRA stamps carry through adaptive rounds; and adaptive rounds correlate with client-disconnect recovery.
- **MTP draft speculation rides the GGUF.** A GGUF with a baked-in MTP head enables draft-mtp automatically (spec `auto`, n-max 1) - the profile line says so and `spec = "off"` disables it.
- **The config surface is fully mapped.** `docs/config-code-paths.md` documents every field with its consumption site (281 top-level and 14 adaptive fields, zero dead), kept in sync by `scripts/check_config_doc_drift.py` in CI.
- **Media capabilities state their deviations.** `GET /v1/audio/capabilities` carries a `deviations[]` list for transcription, speech synthesis and the realtime voice session (each entry names the surface, the field, the `OpenAI` behavior, the Blazar behavior and the reason), a `diarization` block (`modes: ["channel"]`, default `channel`) and the `realtime` session menu, which `GET /v1/realtime/capabilities` also serves on its own. `response_format=diarized_json` carries `diarization_mode: "channel"`, so a stereo channel index is never read as speaker identity. `/v1/images/capabilities` and `/v1/videos/capabilities` relay the diffusion child's catalog with every child key intact plus a `gateway.deviations[]` list, and with no live child answer a typed `BadRequest` whose `details` carry the same list; `diarized_json` omits `speaker` on a segment the engine cannot pin to one channel (it used to leak the engine's `?` placeholder).
- **Media lane faults are typed.** A transcription, speech or image lane that fails names its class in `blazar_code` and carries a recovery hint in `details`: a whisper, piper or kokoro child that dies at boot, mid-request or times out is 502 `ENGINE_CRASHED`; a boot config the gateway rejected, a refused whisper hot swap and a child transport failure are 502 `BAD_GATEWAY`; ffmpeg and image-child faults keep their statuses with typed codes. The async audio job payload and the transcription SSE `error` event carry `blazar_code` and `details` as well (the async path used to discard the class).

- **Audio uploads are inspected before an engine reads them.** A WAVE container whose chunk header claims more bytes than the file carries is 422 `UNPROCESSABLE` with a recovery hint in `error.details` - it used to be forwarded to the child unread. Non-WAVE uploads (mp3, flac, ogg) pass untouched. One RIFF/WAVE parser (`blazar_core::wav`) now serves the speech peak limiter, stream slicing and the upload guard. Word timings that whisper.cpp reports on its VAD pre-pass clock (#4046) are moved onto the segment they belong to. A reply that matches a known engine defect is announced instead of silently relayed: a child crash with the VAD pre-pass on names whisper.cpp #4191 and the knob to drop in `error.details`; a burst of ~0.1 s segments under `vad_simple` + `max_len` names whisper.cpp #4211 in `x-blazar-warnings` (and in `warnings[]` on the stream's `transcript.completed`).

- **The whisper VAD pre-pass is installable.** `blazar whisper --pull-vad` downloads the managed Silero VAD model (MIT; `ggml-org/whisper-vad`, sha256 verified against the hub's LFS pointer) into the whisper models dir, and `blazar whisper --list` reports it. `GET /v1/audio/capabilities` gains a `vad` block (managed `model`, `configured`, `install`) and names the `vad_simple` refusal among its deviations. The model is handed only to a whisper-server whose `--help` lists the VAD flags.
- **MiniMax-H3-Image is routable.** `Comfy-Org/MiniMax-H3-Image`-class repos now resolve to their own curated family (pruned single-file DiT, the image VAE - the video and P-H3 VAEs are incompatible with it - and the same leejet qwen3vl encoder the H3 video family shares), ordered before the video entry so `-image` repos never fall into the broader `minimax` token.
- **DGL scripts are gateway-reachable.** The diffusion child's script surface relays through `GET/POST /v1/images/dgl/scripts`, `GET /v1/images/dgl/script?name=`, `POST /v1/images/dgl/jobs` and `GET/POST /v1/images/dgl/jobs/{id}[/cancel]` - status, content type and bodies ride verbatim (a 404 on a script name is the child's answer), while the 202 job reply is rewritten so clients hold gateway addresses (`poll_url` plus an added `cancel_url`), never the child's own. The routes never boot a child: a live one is required (400 teaching otherwise), and DGL jobs live in the child's job store, not the durable ledger.
- **Media capabilities answer before a child exists.** `GET /v1/images/capabilities?model=NAME` (and the videos twin) serves a predicted tier from the store row alone - curated family, mode, features derived from the component layout, honestly empty for a chat row - so the contract is readable with no diffusion child booted; a live child's catalog keeps every child key and adds the `gateway` fragment (deviations plus the predicted tier resolved from the child's canonical name). `POST /api/fit` gains `media_lanes`: child presence, queued/running pressure and the typed fault codes the whisper, speech and images lanes render. The typed admission decisions behind this now live in one place (`media_route::route_single`), so the images gate and the router cannot drift apart.
- **Sharded checkpoints install as a set.** A diffusion family whose checkpoint ships as an index plus N safetensors shards (Wan 2.2 S2V DiT class - root-level `diffusion_pytorch_model.index.json` + sibling shards) now installs instead of failing with "a diffusers shard is not the standalone model": the pull downloads the index and every shard into one per-model directory under the models dir (single progress bar over the whole set, byte-exact files reused on re-pull, disk-gated on the total), cross-checks the shard names against the index's weight map, and records the row with the index as `path`, the set size as `bytes` and the shard count. The engine child receives the index path and resolves shards relative to it, exactly as stable-diffusion.cpp documents. Re-pull flips, prunes, removal and integrity checks all see the whole set (index + shards); the single-file form stays preferred when a repo hosts both.
- **Video content can answer as mp4.** `GET /v1/videos/{id}/content` gains `?format=source|mp4|mp4_h264`: `source` (the default) relays the container bytes exactly as before; `mp4` is a pure-Rust in-gateway remux of the engine's AVI/MJPEG output - the video frames are copied untouched and the PCM track rides as `sowt` (non-16-bit PCM drops audio with an `x-blazar-warnings` note; any other source is a teaching 400 pointing at `mp4_h264`); `mp4_h264` transcodes any container through the system ffmpeg (H.264/AAC, fragmented mp4 - 400 when no ffmpeg exists, 502 on failure, 504 after a 240 s timeout). Joint audio+video families' audio becomes playable through the gateway - the upstream WebM audio mux drops the track (stable-diffusion.cpp #2233). Two new core modules (`avi`, `mp4`), no new dependencies.
- **Streamed renders show their previews.** Every `"stream": true` progress event now carries the child's preview frame as `preview` (`pass`/`step`/`total_steps`/`b64_json`, verbatim - `null` while the child holds none): the native `preview` mode and `preview_interval` knobs already rode the generation dialect verbatim, so arming them is enough and the frames flow. `partial_images` still teaches 400, now pointing at those knobs instead of leaving the client nowhere. The video-upscale story is stated honestly: image upscale keeps the ESRGAN lane (`POST /v1/images/upscale`), video upscale is reachable through the DGL script surface (`POST /v1/images/dgl/jobs` with SeedVR2/RelayVSR weights) - upstream ships it as experimental DGL scripts, not a native route.
 - **The media bench harness measures the speechcpp transcription lane.** `scripts/bench_media.py transcriptions` ladders concurrent `POST /v1/audio/transcriptions` against the gateway's speech.cpp lane and against a directly-spawned `speech serve` child (same model, same WAV), recording p50/p95 latency, throughput, RTF and transcript length per arm - the paired receipts put a number on gateway overhead (measured at ~1% p50 at C=1, 5-8% at C=2/4, identical transcripts) instead of leaving the lane unmeasured. The direct arm resolves the engine binary and model from the store, so no paths are hardcoded.

 - **Realtime sessions can detect speech on their own.** `session.update` accepts `turn_detection: {type: "server_vad"}` - an energy gate (RMS with hysteresis over 20 ms frames; `threshold` maps to a -45..-15 dBFS gate, honestly documented as not a neural model) that emits `input_audio_buffer.speech_started`/`speech_stopped`/`speech_committed`, keeps the prefix padding, drains consumed audio and starts the response itself unless `create_response: false`; `interrupt_response: true` (the default) barge-in cancels a running response the moment speech starts, while `interrupt_response: false` lets the turn run to completion and queues the interrupting utterance for the next turn (its transcript is delivered either way). `input_audio_format` now decodes `g711_ulaw` and `g711_alaw` on arrival (the buffer always holds PCM16; these used to be read as raw PCM16). `response.cancel` cuts TTS at the next audio delta (it used to deliver the whole utterance), and `output_audio_buffer.clear` is accepted (`...cleared`) and stops further deltas. `semantic_vad` is a taught refusal and `idle_timeout_ms` is not honored - both stated in the capabilities deviations.
- **Parakeet-class ASR runs on speech.cpp.** A new lazy `speechcpp` engine lane serves the model class the whisper.cpp binary cannot load (verified: no parakeet loader in its server): `blazar speech --install` pulls the upstream prebuilt (v0.11.3, CPU/Vulkan/Metal/Windows assets, sha256-pinned download), `blazar speech --pull parakeet-tdt-0.6b-v3-q4_k` fetches the catalog-pinned GGUF (five quant sizes), and `POST /v1/audio/transcriptions` with a parakeet-class `model` boots one `speech serve` child (its own port, idle-reaped, respawned on model change) whose OpenAI-shaped answer relays verbatim. WAV input decodes from mp3/flac/ogg/vorbis/m4a/aiff in the gateway (the child reads WAV only); stream, async, word timings and speaker labels are refused with teaching (buffered-only lane). `GET /v1/audio/capabilities` states the `speechcpp` half (engine presence, models, child) and `/api/fit` lists the lane with its live child. Whisper sizes are untouched: the name still decides the lane.
 - **Realtime sessions can call MCP tools.** `session.update` accepts an `mcp` selector (`"all"`, a configured `[[mcp]]` server name, or `"none"`): the server's catalog is injected as `mcp__<server>__<tool>` function tools (replaced on swap, stripped on none), and when the model calls one the GATEWAY executes it against the live registry and feeds the output to the next chat call - bounded to 4 rounds, the exchange items persist into the conversation context, and the client observes the calls but never supplies MCP outputs (plain function calls keep the client round-trip contract unchanged).
 - **The TypeScript SDK speaks the media surface.** `speech()` (audio bytes + content type), `transcribe()` (multipart, text/JSON/SRT/VTT), `voices()` and `realtime()` (a zero-dependency RFC 6455 session: masked client frames, server-frame parser, `voiceTurn()` collecting transcript + reply + audio) join ChatMessage/Client in `sdk/ts` - the Python SDK's media parity, on Node. The realtime handshake verifies `Sec-WebSocket-Accept` case-insensitively on the header name and exactly on the value (hyper lowercases header names; the old check never matched and every realtime connect failed). `examples/media_smoke.ts` runs speech -> transcribe -> one voice turn against a live gateway.
 - **Realtime sessions can denoise their own audio.** `session.update` accepts `input_audio_noise_reduction: null | {"type": "near_field" | "far_field"}` (previously the field was ignored) - an RNNoise-lineage filter (`nnnoiseless`, BSD-3-Clause) runs at 48 kHz via `rubato` (MIT OR Apache-2.0) FFT resampling on every appended and binary frame, BEFORE the VAD and the buffer, so transcription reads denoised audio; both profiles run the same filter (the upstream near/far distinction is not modelled - stated in the capabilities deviations), measured 4-7 dB broadband attenuation (realization-dependent), a one-off 200 ms warm-up whose opening is held back and replayed through the settled model, a few tens of ms latency. DeepFilterNet was evaluated and REFUSED at the dependency gate (git-only, tensor-level API, no framed streaming protocol) - revisited if it publishes to crates.io.

 - **Streaming transcriptions speak OpenAI's event names.** `stream=true` now emits `transcript.text.delta` + `transcript.text.segment` events (segment-granular, stable `segment_id`, source-relative times) in front of the existing `chunk.completed`/`transcript.completed` frames, and the WAV splitter cuts at the end of a >= 100 ms silence run when the audio offers one (fixed grid fallback - never mid-speech). A new `whisper_dtw` config knob arms the engine's DTW head (`--dtw <size>` derived from the loaded model) for forced-alignment word timings, and a `diarization_mode` request field makes the mode explicit: `channel` (default) accepted, `speaker` refused with the license reason (Sortformer CC-BY-NC-4.0, pyannote gated).

**Non-WAVE audio streams and diarizes too.** The sample-reading whisper lanes (`stream=true`, `diarize`) decode mp3, flac, ogg/vorbis, m4a and aiff to PCM16 at the source rate and channels (symphonia, pure Rust, MPL-2.0, pinned to 0.5 - 0.6 redesigned its API) so non-WAVE uploads window and channel-label like WAV instead of collapsing to one opaque window; decoded PCM is capped at 256 MiB, corrupt frames are skipped, and webm/opus, undecodable bytes, WAVE input and the remote and engine lanes keep the previous byte-for-byte behavior.

**Engine speech knobs pass through.** the llama.cpp engine lane forwards `speaker_ref_text` (the reference-audio transcript used by Qwen3-TTS-class models), `n_predict` (a cap on generated audio frames) and `raw_prompt` (skip the TTS chat-template preprocessing) to the child's `/tts`, validated to a teaching 400 before any spawn; `instructions` is now lane-routed instead of globally refused - remote hosts (`name:model`) receive it verbatim while each local lane keeps its honest refusal (piper and kokoro voices are fixed personalities; the llama.cpp `/tts` surface has no steering parameter).
 - **Piper speaks through resident workers.** the piper lane no longer spawns a fresh CLI process per sentence: one worker process per voice+knob set (capped at 4, least-recently-used eviction) reads sentences from stdin and answers one WAV per line - only the first sentence loads the voice (~0.3 s cold, ~60 ms warm, measured on the reference install), interior newlines fold to spaces; a dead or hung worker is reported as the same typed fault as before and respawned on the next request, idle workers are reaped with the whisper and kokoro children, and gateway shutdown kills them all. Synthesis output is byte-identical to the one-shot CLI lane.

- **Speech knobs are honoured or refused, never dropped.** A non-numeric `speed`, `noise_scale`, `noise_w` or `sentence_silence` is a 400 naming the field (it used to synthesize at the engine default with a 200). The kokoro lane speaks a kokoro voice id passed as `voice` - `{"model":"kokoro","voice":"af_sarah"}` used to speak the default voice - refuses a `voice` that names a different voice than `model`, and reports a dropped `OpenAI` catalog name in an `x-blazar-warnings` header; the piper lane still ignores `voice` (the `model` field is the voice id) and advertises that under `speech.deviations`.

- **TLS listeners negotiate HTTP/2.** The rustls config offers ALPN `h2`/`http/1.1` and the axum-server acceptor sets `TCP_NODELAY`; an end-to-end SSE-over-TLS test pins the negotiated protocol.
- **Inbound `traceparent` continues into OTLP.** The gateway reads the W3C header on every request, continues the span in the existing exporter, and echoes it beside `x-blazar-trace-id` - no new dependency.
- **Optional mimalloc allocator.** `--features mimalloc` builds the daemon with mimalloc; the A/B saturation receipt left the gain inside run-to-run noise, so the default allocator is unchanged and the feature stays opt-in.
- **Exact admission at the slot boundary.** `/v1/tokenize` and `/v1/detokenize` answer exact token counts, and the admission gate near the slot boundary counts exactly instead of estimating.
- **Admission floors are evidence-led.** The admission memory floors follow measured saturation evidence rather than static guesses.
- **Opt-in request preemption.** `preemption` with `preempt_after_ms` (default off) lets a queued request of a higher tier cancel and replay an in-flight lower-tier request instead of waiting behind it.
- **Replica pools admit as one.** A replica set enforces a single admission ceiling across its members and pool cancellation reports the member it hit; the spill variant was reverted on the evidence.
- **Vendor-neutral GPU census.** A `gpu_census` module reads the accelerator inventory through one vendor-neutral path, and `--device` records the provenance of the accelerator a lane pinned.
- **Hardware receipt registry.** `hardware_receipts` plus per-lane receipts record what each lane actually exercised on a host; lanes with no matching hardware on this host (Apple Silicon MLX, ROCm, SYCL) ship code and fixtures and are flagged, never claimed.
- **Truthful ROCm/SYCL installer picks.** The llama.cpp installer picks the build the host can actually run and says so when the AMD or oneAPI runtime is absent.
- **NPU decision recorded.** OpenVINO joins the registry as an experimental lane with receipts, LiteRT-LM rides the CPU runtime, and `docs/research/2026-11-25-npu-decision.md` records the call.
- **SGLang Paged Experts.** `[sglang]` exposes the paged-experts knobs with a ladder that auto-engages them on capable builds, a host-memory floor for the geometry, and a GPTQ gate fix; the receipts show 2.8x KV capacity at temp-0 identical output.
- **vLLM speculative decoding and `n>1`.** `spec_method`/`spec_num_tokens` compile into the vLLM server argv (suffix decoding runs 4.6x decode at byte-identical temp-0 output), `n>1` completions are supported, and the llama.cpp currency battery moved the floor to b12756.
- **`blazar launch` agent presets.** Six presets exec agent CLIs with the gateway base-URL environment pre-wired; `--dry-run`, `--self-test`, `--list` and `--restore` (redacted state file) cover the lifecycle.
- **Gemini `generateContent` dialect behind a flag.** `POST /v1beta/models/{model}:generateContent` and `:streamGenerateContent` speak the Gemini shape on the same serving lane - `gemini.rs` translates both directions and preserves `candidateCount`/`topK` semantics.
- **Head-to-head receipts vs ollama 0.40.17.** The matched campaign (qwen2.5-0.5b Q4_K_M, warm and cold, a C=1..8 ladder, a temp-0 quality battery) plus the non-stream per-request overhead lane - gateway versus the matched direct engine, p50 delta in microseconds - ships as `scripts/bench_ollama_head_to_head.py` with receipts under `bench-artifacts/2026-11-23-sota-roadmap/`.
- **Licence notices travel with the model.** Pulls from the ollama registry capture the licence layer, pulls from Hugging Face capture the model card's `cardData.license`, and the row stores the text (schema v25). `/api/show` and `blazar show` print it - the old "see upstream model card" placeholder now appears only for rows that genuinely have no licence on record (imported and adopted models, pre-v25 pulls).
- **Pip-lane installs are verified and re-verifiable.** A pip lane (SGLang, vLLM, MLX, LiteRT, kokoro) finishes install by re-hashing every file its venv `RECORD` manifests list and stamps the engine row with `pip:<sha256>` - drift, missing files, or paths escaping the venv fail the install with the file named. `blazar engine verify <tag>` re-checks any recorded digest later: pip lanes re-walk the RECORDs, GitHub lanes re-hash the cached download archive, and a digest verified at install whose cache is gone is an honest skip, not a failure. `blazar engine verify` with no tag sweeps every installed lane at once - one report per engine - so drift on a quiet lane surfaces without naming tags by hand.
- **Split GGUFs import as one model.** `blazar import` on any shard of a `*-00001-of-00002.gguf` set imports the whole set: every leaf linked in, the row recording `shards: 2` and the first leaf's digest, serving identical to the unsplit file. An incomplete set is refused with the missing leaf named.
- **The web console is now a management surface.** `/ui` grew from a read-only dashboard into a full operations console: nine tabs (Dashboard, Models, Fabric, Routing, Config, Benchmarks, Jobs, Sessions, Keys) with live JSON polling on the active tab and a `/api/events` SSE strip. Actions run the same validated write planes the CLI and HTTP API expose - config set/unset/reload, warm/evict, job cancel, key add/rotate/remove, failover pin/unpin and pool member drain/pin - so the console can never bypass a validation gate.
- **File pins surfaced in the config GUI.** `GET /api/config` carries `pins`: every scalar pin the config file makes, as dotted keys in the same grammar `config set`/`unset` speak. The console's Config tab badges each row pinned-in-file vs built-in default - the same distinction `blazar config get` prints.
- **Event replay for reconnecting dashboards.** The EventBus keeps a bounded 256-event replay ring (recorded before broadcast, so a late subscriber never misses an event); `/api/events` prepends the backlog, oldest first, before the live tail. A browser refresh no longer reads as "nothing happened while I was away".
- **Sentinel counter families at `/metrics`** (`blazar_sentinel_*`) plus a reaper heartbeat that makes a silent log-sink outage provable instead of invisible: a 60 s INFO breadcrumb with resident/inflight counts keeps flowing even when request logging stalls.
- **Spawn-time effective-config snapshot on `/api/ps` rows** - each running child reports the resolved configuration it actually booted with.
- **Scheduled autotune spec-race loop with parity-gated adoption**: races speculative configurations on a schedule and adopts a winner only on evidence, an eligible lane and a servable spec pair; the parity gate deepened from three to six deterministic prompts.
- **Engine routing policy derived from the measured workload mix** - the policy order a model's traffic is served by comes from measured mix evidence, not a static pin.
- **Gateway saturation acceptance harness with CI verdicts** (`scripts/bench_saturation.py`, `ACCEPTANCE.md`): matched-argv concurrency ladders that fail when gateway overhead exceeds the acceptance band.
- **W1-W9 measurement campaigns**: honest gateway-overhead proof under matched concurrency, lane quality matrix, hardened tool-call battery with a direct-engine arm, force-length saturation verdicts, and the C=4 admission-pacing follow-up closed as not-a-defect. Receipts under `bench-artifacts/`.
- **2026-11-22 post-fix campaign receipts.** `BENCHMARK.md` is re-rendered from `bench-artifacts/2026-11-22-postfix-full/`, and the tool-call battery receipts are refreshed under `bench-artifacts/20261122-toolcall/` and `20261123-toolcall/`.
- **`scripts/bench_archive.py` keeps `bench-artifacts/` in step.** It prints which receipts are cited, `--check` fails when the tracked set drifts from the cited set, and `--apply` writes a reproducible archive tarball, untracks uncited reports and force-adds newly cited ones; CI runs its self-test and `--check`.
- **CI smoke-tests the Windows installer.** A `windows-latest` job parses `scripts/install.ps1` under Windows PowerShell 5.1 and PowerShell 7, then `tests/install_ps1_smoke.ps1` installs the current release, checks the binary, the PATH entry and the logon task, and checks that uninstall removes them.

### Changed
- **The realtime denoise warm-up keeps the session's opening.** The noise filter's 200 ms convergence window used to pass its unfiltered frames downstream as-is - with `near_field` armed, the first utterance's head could miss the VAD or transcribe from raw noise (observed live: a session on clean speech delivered only the tail, "This jumps over the lazy dog", and lost "The Quick Brown Fox"). The filter now stashes the warm-up frames, re-processes them through the settled model in order, and emits them once: the stream lags ~200 ms one time, nothing is dropped and nothing unfiltered reaches the VAD or the buffer (the `warmup_ms` capability and the capabilities deviations say so).
- **`interrupt_response: false` is honored mid-turn.** A second utterance starting while a turn ran used to raise the cancel flag unconditionally - the in-flight response was cut and its already-completed transcript was dropped at the next checkpoint, whatever the session knob said. The barge-in now follows the session's `interrupt_response` setting: `false` lets the running response finish and the new utterance waits as the next turn; `true` (the default) keeps the cut. A `response.cancel` from the client still cancels at once.
- **Realtime text turns end with `response.done`.** A completed text turn now emits `response.done` carrying the assistant message (previously only tool rounds had a terminal event - a client waiting on `response.done` hung forever; a turn whose TTS was cut by `output_audio_buffer.clear` still completes, only the audible tail was dropped, and a TTS-stage failure no longer swallows the terminal). The TTS delta loop yields per chunk, so a mid-synthesis `output_audio_buffer.clear` or `response.cancel` lands at the next delta instead of after the whole burst (measured: 197 stray deltas before, 2 after). `conversation.item.create` accepts content type `input_text` alongside `text`, so OpenAI-shaped realtime clients work drop-in.
- **Usage day keys were a year off in January and February.** The civil-date conversion behind usage/telemetry day keys missed the leap-day month adjustment (`y += m <= 2`), landing January and February usage a year in the past; the one shared implementation (`store::utc_day_key`) now carries it, the gateway delegates to it, and two tests whose hardcoded usage dates expired on 2026-12-02 (the 30-day window rolled past them) derive their dates from the clock instead.
- **Parakeet model names teach the missing engine.** A parakeet-class model on the local transcription lane answers 501 with the verified engine reality - whisper-server has no parakeet loader (the model runs only in the standalone whisper.cpp `parakeet-cli` example, no HTTP surface) - instead of a generic pull hint that could never satisfy the request. No parakeet engine lane was added: the separate NeMo-Speech.cpp runtime would be a whole new engine distribution for one 0.6 B ASR model.
- **A corrupt WAVE upload is refused.** 422 `UNPROCESSABLE` (was forwarded to the engine unread, which then decoded whatever the mismatched header pointed at).
- **`vad_simple` without a VAD model is refused.** 400 `BAD_REQUEST` with the pull command in `details` - it was a silent decode without the pre-pass that answered 200 (observed live: the engine ignores the field while it holds no VAD model). A running whisper child that predates the model is restarted so the request gets the pre-pass it asked for. A bare `whisper_vad_model` name now also resolves among the pulled whisper models (the teaching no longer claims the engine dir ships a ggml), and a VAD file in the models dir is no longer listed as a speech model.
- **Media lane fault statuses name their class.** A piper child that fails to start, dies or times out answers 502 `ENGINE_CRASHED` (was a 400 that blamed the caller's request); a kokoro lane failure answers 502 `ENGINE_CRASHED` or 502 `BAD_GATEWAY` (was 503 `UNAVAILABLE` on every failure); whisper, ffmpeg and image-lane statuses are unchanged - only the code gets specific. No compat shim.
- **Adaptive inference is armed by default on local chat lanes.** `mode = "auto"` (the manual off-vs-auto A/B receipts and the fourteen-axis quality batteries are banked under `bench-artifacts/`); `mode = "off"` and per-model `model_overrides` pins keep the plain path explicit.
- **Fit refusals name the binding knob.** A `PROMPT_TOO_LONG` refusal that is capped by the request's own context pin (Ollama `options.num_ctx`, OpenAI `x-blazar-num-ctx`) now says so - the model is configured wider, and raising or dropping the request's knob uses that window. A request pin takes precedence over the model's configured context at spawn.
- **Engine failures open a circuit and triage the lane.** Consecutive engine failures open the circuit instead of hammering a broken child; a lane whose child transport failed is triaged once before it is trusted again, and an unrevivable lane reports its typed fault rather than a bare 502.

- **The toolchain pin moves to 1.100.0.** `rust-toolchain.toml` now pins the
  current stable, adopted after the 1.100 clippy lints; the stable canary goes
  back to green and an existing target directory recompiles once under the new
  toolchain.
- **The toolchain pin is the whole story.** `rust-toolchain.toml` is what CI and the release builds actually run (a checkout's pin outranks the default toolchain the CI action sets); its header and `docs/7.SETUP.md` now say so instead of calling CI a stable canary.
- **A non-blocking stable canary job.** `ci.yml` runs the fmt, clippy and test gates on the current stable with `cargo +stable` and lets that job fail without failing the run, so toolchain drift is visible on every run instead of arriving all at once when the pin is bumped.
- **Text files check out with LF on every platform.** A root `.gitattributes` sets `* text=auto eol=lf` (and marks the two image assets binary), so a Windows checkout with `core.autocrlf` can no longer turn tracked docs and scripts into CRLF behind tests that compare them line for line. The index was already 100% LF, so the policy renormalizes nothing.
- **One overhead number, one place.** The gateway-overhead headline is stated once and linked from the other docs; the 1-3% and 5-6% claims carried in the October notes are reconciled to it.
- **Admission enforces a host-RAM ledger with pressure relief** - spawn admission now accounts host RAM across resident engines and relieves pressure instead of admitting into swap.
- **SGLang residency is planned in engine units with an adaptive think-default.** Related planner work: dense full residency is preferred over a legal-but-offloaded speculative plan; self-drafting spec lanes are charged the dense capture reserve; a registered-but-unfit spec lane degrades to dense instead of refusing; the dense per-slot reserve is recalibrated to a receipt-calibrated 100 MiB/slot; and the aggregate-throughput tradeoff of a slots=1 full-residency plan is taught explicitly.
- **`slot_cap` honors the manual overlay pin before the config default.**
- **Census totals carry the raw card identity**, not the CUDA-carved lister view.
- **Effective-engine-config verification extended to the SGLang and vLLM lanes**, not just llama.cpp.
- **Live validation hardened after the 2026-11-22 saturation campaign**: the spec-degrade contract is pinned as a live lane (a spec pair that cannot fit the card boots dense at full residency with a loud teaching, never a refusal and never a legal-but-offloaded spec spawn); four parallel chat streams must all complete with aggregate tok/s holding at least 0.9x the single-stream median; sentinel truncation QC expects `schema_violation` on the `/api/why` trace; and the benchqc gate asserts the post-spawn effective-config reconciliation line.
- **Live validation survives wedged children and host-state-dependent lanes.** CLI calls run in their own process group under a hard timeout (a child that ignores SIGKILL is abandoned, never awaited forever); the host-pressure eviction of an offloaded image lane and a live-RAM-clamped offload recipe record as host-state boundaries rather than product failures; the fleet adopt/join teaching legs run on freshly allocated UDP ports under an isolated XDG home; `phase_commands` covers `kv status/inspect/gc` and `engine card`; and the `/api/ps` golden carries the effective-config and host-charge columns.
- **Working notes are no longer published as product docs.** The docs site excludes `docs/research/` and `docs/issues/` (the notes stay in git for provenance) and drops its Research navigation section; the `B7-*` and `W4-FINDINGS` campaign notes leave the repo root.
- **`bench-artifacts/` tracks only what is cited.** `INDEX.md`, the charts `BENCHMARK.md` embeds and every receipt a registry, doc, README link or code comment cites stay in git; the other 99 report files and the retired root notes are archived on the bench-archive GitHub release. `scripts/engine_coverage.py --check` still fails in a fresh clone when a cited receipt is missing.
- **The hygiene gate rejects root-level working notes.** `scripts/check_hygiene.sh` fails CI when a root-level `*.md` other than `README.md`, `CHANGELOG.md` and `BENCHMARK.md` is tracked, so a campaign note can no longer land beside the product documents.
- **Engine-coverage proof links point at the published branch.** `scripts/engine_coverage.py` renders every receipt link in `docs/engine-coverage.md` as a GitHub URL, so the 31 proof links resolve on the docs site and on GitHub instead of 404.
- **CI's test step runs to the end.** nextest stopped after the first failure, hiding 469 (macOS) and 416 (Windows) not-yet-run tests behind a single panic; the step now passes `--no-fail-fast`, so a red run lists every failing test at once.
- **TLS PEM files are loaded through `rustls-pki-types`.** `rustls-pemfile` is unmaintained and is dropped as a dependency; the gateway now reads the certificate chain and the private key with the `PemObject` API that `rustls` already re-exports, and the two configuration errors keep their messages (`tls_cert contains no certificates`, `tls_key contains no private key`).
- **GitHub Actions are pinned to current releases.** `actions/checkout` v7.0.1 (was v4.4.0 on the deprecated Node 20 runtime, plus one unpinned `@v4`), `actions/upload-artifact` v7.0.2, `actions/download-artifact` v8.0.2, `actions/setup-python` v7.1.0 and `taiki-e/install-action` v2.90.8; the other five actions were already at their latest commits. The release workflows only run on a tag, so their pins are first exercised at the next release.
- **The blazar-core micro-benchmarks run on criterion 0.8.2.** `iai-callgrind` needs valgrind, so it could not run on Windows or macOS, and it was the only path into the unmaintained `bincode` 1 and `proc-macro-error2` crates. The harness is replaced by `criterion` trimmed to `cargo_bench_support`, so `cargo bench -p blazar-core --bench micro` runs everywhere and keeps a baseline to compare against. The four cases are unchanged, but it now reports wall-clock time, which is not comparable with the old instruction counts.
- **The installer asks before it installs an NVIDIA kernel driver.** `scripts/install.sh` runs the driver install only when `BLAZAR_AUTO_DRIVER=1` or the prompt gets a `y`; without a terminal it says so and prints the rerun command, and it uses `pacman -S` instead of the partial-upgrade `pacman -Sy`. A fresh install no longer starts the unit when no engine is active: the unit stays enabled and the installer prints the two commands that start it, instead of a 3-second crash loop.
- **The uninstaller keeps the registry signing key.** `scripts/uninstall.sh --purge` removes the config entries but leaves `registry/` under the config directory and says so; it stops only the invoking user's processes, checks that a pidfile PID is still blazar before signalling it, and targets the invoking user's systemd and launchd domains when run with sudo.
- **`scripts/push-export.sh` defaults to `main` and runs the CI gates.** It aborted by default since the branch rename (it expected `master`); it now runs clippy with `--all-features` and `cargo nextest run --workspace`, and `scripts/bootstrap.sh` uses `pacman -S` and points at the same commands.
- **The Windows installer touches only its own daemon and files.** `install.ps1` stops the daemon by executable path and a `serve` command line instead of every process named `blazar`; uninstall removes `blazar.exe` and keeps an install directory that holds other files; the user PATH is rewritten without expanding environment strings; TLS 1.2 is forced for Windows PowerShell.
- **`scripts/compat/compat_check.sh` builds request bodies as JSON.** Model names and response ids go through `json.dumps` instead of shell concatenation, curl reports transport errors, and every chat fixture also asserts that no error object came back.
- **`scripts/regen_config_code_paths.py` calls ripgrep without a shell.** The function name quoted in a doc citation is passed as an argv entry; `re.escape` is regex quoting, not shell quoting.
- **The Kokoro TTS server answers every failure as JSON.** `kokoro_server.py` returns 400 for a body that is not a JSON object, 413 over 1 MiB, 500 on a synthesis error, clips the audio before the int16 cast and serializes synthesis on the shared model.
- **The Python SDK narrows its error mapping and caps the handshake.** `blazar` maps only parse, attribute and I/O errors to `BlazarError`, the realtime handshake stops at 64 KiB of headers, and the WebSocket accept key uses `sha1(usedforsecurity=False)`.
- **`cargo audit` runs as a plain CI step.** The dependency audit job installs `cargo-audit` and runs it directly; the action it replaced failed twice in three runs while updating its own check run, so a clean scan could still turn the job red.

### Removed

- **The `domyn-edge` lane is retired from `registry/capability-lanes.json`.** Its `domynedge` architecture graduated into llama.cpp mainline (upstream PR 32559, merged 2026-11-20), which is exactly what the weekly registry check flags as drift; the registry is re-signed and `scripts/registry_sync.py --check` now reports 8 lanes and no drift.

### Fixed
- **A clipped first answer with thinking off is repaired, not re-fed.** The starved-think repair path re-asks instead of silently raising the think budget; a blank answer returns as an error, never as a success.
- **Equal-candidate selection is deterministic** (ties break stably instead of by map order), and search-state transposition keys are collision-safe and case-insensitive-normalized.
- **Host suspend surfaces in the heartbeat and slot-save churn is bounded**; the KV wake-versus-spawn figures reconcile as one shared math instead of two conflicting numbers.

- **Greedy determinism is measured, not asserted.** The receipts state what the direct engine matches (itself, 20/20) and what changes through the gateway (multi-slot batching numerics), replacing three contradictory notes.
- **The C=2 throughput dip is fixed.** Root-caused and fixed at the cause: the saturation ladder no longer shows the unexplained gateway-over-direct dip at C=2.
- **Store read failures are loud.** The call chains that turned a failed store read into a missing row (surfacing as "model not found" or "key absent") now propagate the error - a locked or corrupted store reports itself.
- **Log-sink liveness is observable.** The unreproducible all-sinks-dark freeze now has heartbeat counters and a detector, so a recurrence records itself instead of disappearing.
- **Spec-legal malformed tool-args history is repaired after an upstream 500** - a request whose tool-call round the engine failed mid-flight now gets a spec-legal repair instead of surfacing the engine error on every follow-up turn.
- **The installer pins the downloaded binary to the installer release version** - an upgrade can no longer leave a mixed-version install.
- **Silent log-sink outages are provable and recoverable**: the log tee recovers from lock poisoning with a one-time stderr marker, and the incident class is documented in `docs/issues/012-silent-log-freeze.md`.
- **Benchmark parity and variant deltas anchor on healthy default cells.** An errored gateway row no longer reads as a -100% parity outlier, a failed same-engine baseline surfaces its orphan speed instead of crashing the renderer, and the mistral.rs staged view is no longer dereferenced back into the shared models dir (stray projectors poisoned every v0.9.5 direct cell).
- **Tool-result grounding is not pinned to draw luck.** The tool-call battery's T6 case re-runs once when a tiny model re-emits the call instead of grounding on the first draw, and reports the attempt count.
- **Clippy backlog in the planner, autotune and gateway code** - let-else/let-chain collapses, `&Path` signatures, a sync `autotune_schedule_tick` (it held no await point) and a needless `unsafe` block removed from the autotune integration test. No behavior change.
- **Ruff backlog in the scripts** - `subprocess.run` calls without `check`, a `try/except/pass` replaced by `contextlib.suppress`, an ambiguous `l` loop variable, an unclosed file handle in the effective-config reconciliation check and an unused unpack target. No behavior change.
- **The compat check accepts the tagless model echo.** `scripts/compat/compat_check.sh` expected `/api/chat` to echo the requested `name:tag`, but Ollama answers with the model's Modelfile name; a run against a live daemon now passes 15 of 15.
- **The Windows installer no longer crashes under strict mode on unset variables.** Reading an unset `$env:` entry throws under `Set-StrictMode`, so the x64 host check, the optional token and the optional install knobs now go through `[Environment]::GetEnvironmentVariable`; the new Windows CI job caught both this and the uninstall message that could not parse.
- **The Windows installer is ASCII-only.** Windows PowerShell 5.1 reads a BOM-less script as the ANSI code page, where an em dash decodes to a quote character and shifts every string after it; the six em dashes are gone and the Windows CI job now rejects non-ASCII bytes in the PowerShell files.
- **The installer's pidfile stop verifies the process identity.** `scripts/install.sh` signals a pidfile PID only when `ps` reports it as blazar, so a stale pidfile cannot terminate an unrelated process; the asset lookup parses only the `assets` array of the release JSON and uses `mktemp`; `GITHUB_TOKEN` travels to curl on stdin (it raises the API rate limit; the private-repo claim was removed); health polling matches the exact `ok` body; source builds use `--locked`; a failed `chown` of the cargo and rustup directories now warns.
- **`scripts/package-deb.sh` ships no empty completions and carries a copyright file.** A binary that cannot run on the build host (cross-arch) warns and drops the completion file instead of shipping it empty, and `/usr/share/doc/blazar/copyright` follows the Debian format.
- **Clippy is clean workspace-wide under `-D warnings`.** The config editor marks its 23 pure parsers `#[must_use]` and its named tests carry the suite's non-snake-case allowance; the gateway config API fixes a doc list item, a duplicated doc sentence and an underscore-named lock guard, and keeps the HTTP response as the `ConfigFileIo` error type behind a reasoned allow; the CLI `config set`/`unset` arms import before their first statement; the events backlog stops cloning a `Copy` closure. No behavior change.
- **`url` is updated to 2.5.9** (RUSTSEC-2026-0592): `Url::origin()` could overflow the stack on nested `blob:` URLs. The advisory was failing `cargo audit`, which is clean again; `form_urlencoded` moves to 1.2.3 as its requirement.
- **The process-group RSS test only runs where `/proc` exists.** `pgid_rss_mib` answers `None` off Linux by design, but its test read `/proc/self/stat` unconditionally, so the workspace tests failed on macOS and Windows; the Linux assertion is now gated and a non-Linux test pins the `None` contract.

- **Windows imports install the file.** `blazar import` linked the model only on unix: the link sat behind a unix-only `cfg` with no other-platform branch, so on Windows it wrote a row over a file that never existed and still printed "zero extra disk used". The install helper now reports kept, linked or copied on every platform (unix keeps the hard link and its symlink fallback; elsewhere a refused hard link falls back to a copy and says so), and the zero-disk line prints only when nothing was copied, which also stops it from lying under `--copy`.
- **Platform-gated hardening no longer vanishes silently.** An audit of every unix-only `cfg` site in product code: the registry signing-key permission gate now says on other platforms that the key went unchecked (naming the file and the ACL that stands in for the check) instead of passing in silence; the config-dir and api-key owner-only permission bits carry a note that Windows leans on the ACLs those directories hand down; and the generation REPLs print under their banner that Ctrl-C exits there, because the Ctrl-C nudge handler is unix-only.
- **CI is green on every platform again.** The Windows and macOS clippy jobs flagged a unix-only telemetry static and a Linux-only test import, and behind that the Windows test run had never been seen: the doc-table test read a CRLF checkout byte for byte, and the TLS stream tests timed a cold engine spawn inside their first-chunk window (0.7 s on Linux, 1.27 s on Windows, against a 1200 ms bound). Each is fixed at its cause; no assertion was loosened.

## [0.34.3] - 2026-11-21

### Fixed

- **The sglang spawn path now prepares a boot instead of refusing it.** Three planner gaps, found live when `blazar run qwen3-8b-awq` on an 8 GiB card went 507 → 400 → 502 under the model's own pins, are closed:
  - A speculative-algorithm pin the installed lane's probed vocabulary does not list (e.g. `spec = "dspine"` against a stock sglang lane) is no longer a hard `MODEL_UNSUPPORTED_ENGINE` refusal - the spawn falls back dense with a warning that names the missing algorithm and the plugin lane that carries it. Speculation is a speed knob, not a capability gate.
  - A pinned `cpu_offload_gb` larger than live RAM can carry is trimmed to what `MemAvailable` actually holds (J3 floor math), with a warning naming the original and applied values - instead of a 507 at the spawn memory guard. The supervisor's offload accounting uses the same clamp, so the guard and the emitted argv can no longer disagree.
  - The fit tiers gated on a 92% budget while the mem-fraction governance ceiling capped the static pool lower - a window where "Tier A fits" still spawned a child that died with zero KV memory. The tier budget is now capped at the ceiling pool (one authority for both), weights carry a 512 MiB device-overhead charge (CUDA context + quant-kernel workspaces, receipt-calibrated on the live AWQ crash where 5816 MiB of file bytes consumed ~6314 MiB), and a pinned `mem_fraction_static` that cannot cover weights+KV is raised to the demand fraction (with a warning) or refused with teaching when even the ceiling cannot cover it - never spawned doomed.
  - The spawn memory guard's refusal text now says the planner already trims offload to live RAM, so reaching it means the box is truly starved.

## [0.34.2] - 2026-11-21

### Fixed

- **The crates.io page rendered without the README banner.** crates.io renders the packaged README standalone, so the repo-relative banner path introduced by the self-contained-banner rewrite resolved against crates.io and returned 404. The banner (and 43 repo-relative document links with the same defect) now use absolute github.com URLs, matching the form that already worked for v0.33.0. No code changes.

## [0.34.1] - 2026-11-21

### Fixed

- **Ollama-compat workload counters used the swapped surfaces.** The ollama embeddings bridge tagged its requests with the rerank surface and the rerank bridge tagged embeddings, so `blazar_workload_requests_total{kind}` mislabeled both lanes (each request incremented the other lane's counter). Both bridges now classify with their own surface; counter cardinality and names are unchanged.
- **The v0.34.0 tag could not build `--locked`.** The release bump changed the workspace Cargo.toml versions but left Cargo.lock at 0.33.0, so the tag's release workflow failed at the first `cargo build --locked` and no v0.34.0 binaries were ever published. The lockfile now travels inside the release commit itself (this release proves the path: the lock in this very commit is 0.34.1).
- CI gate fixes ridden by main since v0.34.0: clippy `cast_possible_wrap`/`map_unwrap_or_else` in the CLI planner lane (all three OS lanes were red), machine-specific paths in bench receipts and one kv test fixture (hygiene gate), and two undocumented config rows (`mcp_max_request_secs`, `mcp_access`) flagged by the config-doc drift gate.

### Added

- **Installer engine-lane census.** `install.sh` and `install.ps1` engine menus now name all ten serving lanes - the piper, kokoro and LiteRT-LM rows were missing from both, so a fresh install only advertised six of the nine installable engine kinds. `uninstall.sh` sweeps the piper `voices/` directory with the other regenerable state (voices are re-pullable engine-class assets, not models). The `engine_coverage.py` census gate now enforces every surface names all ten lanes.
- **kokoro speech bench lane.** `bench_media.py speech --lane-speech kokoro` drives the gateway's lazy kokoro lane, and `--direct` runs the standalone shim server side by side in the same invocation (true A/B on identical machine state - the shim speaks the same `kokoro-server --port` contract the gateway's lazy runtime spawns).

### Docs

- README gains a self-contained banner and a tightened overview; `docs/benchmarks.md` documents the global-flags-before-subcommand invocation shape with a kokoro A/B example; `docs/config-code-paths.md` gains the `mcp_max_request_secs` and `mcp_access` rows; the probes campaign matrix render and portable-path bench receipts landed on main.

## [0.34.0] - 2026-11-20

### Changed
- **Curated capability-lane rescue is on by default.** `capability_lane_auto_install` now defaults to `true`: an unknown-architecture GGUF load failure builds the matching active curated registry lane in the background (still registry-only, immutable-SHA, architecture-verified before CMake, one build at a time, additive registration). Set `capability_lane_auto_install = false` to opt out - the build compiles third-party source and can consume substantial CPU, disk, and time on first rescue.

### Added
- **Derived engine capability cards.** `blazar engine card [tag|--kind]` and `GET /api/engines` render one consolidated, versioned capability statement per engine lane: the kind-level contract (serving class, modalities, formats the routing table lets the lane decode, slot-bank support, serving tier) joined with the installed row's install-time probes (build identity, spec/cache/quant vocabularies, flag count, GPU census, parallelism flags) and the KV connector caps under the live `[kv.lmcache]` truth. Every field derives from the predicates and routing tables the runtime already enforces (new `EngineKind::lane_capabilities()` in core), so the card can never claim a capability the router or supervisor would refuse - and an uninstalled `--kind` still renders its lane contract with the build/probe sections honestly absent.
- **Workflow-affinity headers.** Optional `x-blazar-workflow-id` (+ `x-blazar-workflow-turn`, telemetry-only) request headers on the five pool-aware lanes: consecutive requests carrying the same sanitized id steer to one pool member across opener changes, riding the existing affinity map/TTL/hysteresis and its `pools_affinity_hits` telemetry (no new metric labels - the id never becomes a Prometheus label; audit lines carry id+turn as skip-if-none fields). Header absent = byte-identical prior behavior (the opener-hash affinity path is untouched). The same change stamps `x-blazar-effective-model` on the remote-forward pool branches (chat/completions/responses), which previously returned without the member-attribution header - pool traffic through a remote peer now attributes its member exactly like local traffic.
- **Capacity advisor extensions.** `/api/fit` now answers with four additive advisory keys: `confidence` (`measured` when an admission-calibration sample exists for the model, `estimated` when only the GPU census backs the math, `unavailable` without a census), `media_jobs` (running/queued image-video-audio jobs contending for VRAM, so a fit verdict can be read against known media pressure), `parallelism` (the flag-verified parallelism axes of the model's serving lane plus `viable_tp` shard counts under an explicit even-split approximation - `null` for lanes whose probed flags carry no parallelism axis), and `pd_advisory` (a multi-GPU + sglang + long-context prefill/decode disaggregation candidate pointing at `sglang.disagg_pair` - advisory only, never per-request routing).
- **KV lifecycle inventory.** `blazar kv status`, `blazar kv inspect <model>`, and `blazar kv gc` (new `kv::inventory` scan/orphan-scan in the runtime): a read-side picture of every model's session-bank state - current-layout banks with ctx/slot/bytes plus legacy-layout banks, per-bank identity manifests (engine tag/sha, model sha, adapter set), the mlx prompt-cache stage and sglang hicache page tiers for HF models, and an orphan report that names unowned session directories (e.g. after a store edit), empty live directories, and interrupted-save manifests-without-banks with their reclaimable bytes. `kv gc --dry-run` reports without touching anything; `kv gc --apply` moves the listed orphans into a timestamped `sessions/.gc-trash/` backup directory (atomic same-filesystem renames, the scanner is blind to the dot-dir, live-model banks are never touched) - reclaiming the space stays a human decision: remove the trash dir once the reasons check out. The command never hard-deletes.
- **Reliability sweep across the KV lanes.** `blazar import` now content-hashes the installed file, so imported GGUFs carry the sha256 the session-bank identity gate refuses to restore without (local files previously landed with a NULL hash and only a manual store edit could unblock banking - found live during the cross-engine proofs). vLLM's offload connector crash-leaks its 2-GiB `/dev/shm` mmaps; the supervisor now sweeps orphaned `vllm_offload_*` files (only ones no live process holds open, verified through `/proc/*/fd`) before every vllm spawn and at shutdown, so one crashed child can no longer brick the next spawn with `Insufficient space`. Late-binding children (the mlx lane class) refused the warm-peg's first dial and got marked failed while still booting - the first request then respawned a duplicate child into occupied VRAM; the peg now redials connect-refused TCP endpoints against a 60s deadline so Ready means the child answers (unix endpoints keep the fast-fail contract). `blazar doctor`'s `kv import` group lists per-model interchange readiness - which HF models have an mlx prompt-cache stage staged and how many sglang hicache pages sit in the storage dir - and child-side blazar tooling receipts (like the mlx preload line) now surface at info level instead of debug.
- **sglang HiCache L3 codec - hash-addressed page import/export (`--from-sglang` / `--to-sglang`, `[kv.translation]`).** The sglang lane's hierarchical-cache file store joins the interchange: every 64-token page is stored as one file named by sglang's own radix page-hash chain - `SHA-256(parent digest || page tokens u32-LE)`, first page unparented, chained per page - suffixed with the model path and topology, holding the raw page-unified object (per head-group, per layer, K then V, per token, per head). Blazar replicates the chain byte-exactly: the hash implementation is pinned by golden vectors generated through sglang 0.5.23's own native hashing extension, and the file grammar and payload layout are pinned from its installed sources. Import floors to full pages, stops at the first missing page, and refuses geometry or dtype drift; export writes atomically (`.part` + rename) into the storage directory the sglang lane reads (`hicache_storage_extra_config` `file_storage_path`, or `<data_dir>/kv/sglang`). Honest cap: this round-trip is format-verified, not live-verified - upstream 0.5.23 reserves a hard 10 GiB of host RAM for hierarchical cache (`HICACHE_HOST_MEMORY_RESERVE_BYTES`, not overridable, applies even in `buffer_only` mode with an explicit `--hicache-size`), so this 13.7 GiB host cannot boot a hicache-enabled sglang to run the engine leg; the live proof needs a host with roughly 14+ GiB free RAM. Blazar's own hicache RAM gate matches that upstream constant and stays.
- **vLLM -> MLX staged preload - warm-starting the mlx lane from the vllm fs tier (`blazar kv import --stage-mlx`, gated on `[kv.translation]`).** The interchange now writes mlx-lm's own prompt-cache file format: token-major separate-K/V rows are scattered back into `[1, heads, capacity, head_dim]` tensors with the exact metadata schema `load_prompt_cache` reconstructs from (model path provenance, per-layer class names, the i32 used-offset scalars), capacity rounded to mlx-lm's 256-token allocation step, and f16 tier bytes converted to the cache dtype the model weights pin (bf16 round-to-nearest-even, overflow-guarded in the pure-integer bit domain). The staged file is not served - it is *pre-loaded*: a `mlx-server-preload` wrapper (materialized beside the engine shim, engaged only when a stage directory exists for the model) subclasses the server's `LRUPromptCache` and inserts the cache under the server's own model-key tuple as the stickiest `system` entry before serving, so the first same-prefix request on the mlx lane starts from the staged KV (the load is deferred into the server's generation thread - mlx GPU arrays are stream-affine to the thread that creates them, and an import-time load kills the generation loop on its first eval). Verified live end-to-end: the staged 320-token entry served as `cached_tokens: 352` of 353 prompt tokens on the first same-prefix request through the gateway. The stage persists across spawns (remove the directory to disarm) and a stale stage can never break a spawn - the wrapper no-ops without the env the supervisor sets. Token ids ride with the stage because the tier is content-addressed and stores none.
- **mlx-lm cache export codec (`blazar kv import --cache-file`, gated on `[kv.translation]`).** An official mlx-lm prompt cache (`mlx_lm.cache_prompt --prompt-cache-file`, safetensors) now imports into the vLLM FS tier through the interchange carrier, so a prefix computed by mlx warms the vLLM lane for the same model directory. The reader speaks the pinned format exactly: per-layer `{i}.0`/`{i}.1` K/V tensors (`[1, n_kv_heads, capacity, head_dim]`, capacity grown in 256-token chunks), `{i}.2` I32 used-offset scalars that must agree across layers, and the `0.model` metadata string, which doubles as free provenance - the import refuses unless it equals the target model's path. mlx caches store weights-native bf16 rows while the vLLM tier bytes are f16 (pinned by decoding engine-written block files: f16 reads plausible post-RoPE magnitudes, bf16 reads garbage), so the codec converts numerically - a pure-integer round-to-nearest-even bf16->f16 reduction pinned by IEEE boundary unit tests (ties, subnormals, overflow refusal) rather than a bit copy. Variant cache classes (Rotating/Quantized) and mismatched token counts refuse with teachings; the file carries no token ids, so the CLI takes `--tokens` alongside `--cache-file` and the pair floors to full 64-token blocks with the tail reported.
- **Benchmark provenance linkage.** The README performance snapshot's receipt citation now resolves inside the repo (the 2026-10-31 audit's committed `report.md` for methodology and the pre-fix ladder, the research note for the post-serialization-fix ladder and fix commit), and `BENCHMARK.md` carries a provenance-and-publication note: the render label identifies the last rendered campaign rather than the newest one, receipts and versions are catalogued per campaign under `bench-artifacts/` (`INDEX.md` rows for matrix-rendered campaigns, `report.md` for audit sessions), and the standing rule is that no README-quoted performance number ships without a committed receipt path or a BENCHMARK.md row.
- **Ed25519-signed capability registry (`blazar registry keygen/sign/verify`).** The capability-lane registry now ships with a detached ed25519 signature (`registry/capability-lanes.json.sig`, verified against a compiled-in anchor or a `capability_registry_pubkey` pin), and every automatic install requires a `Verified` fetch: the pairing offer and the spawned background build each verify independently (no fetch-once-trust-forever window), an unsigned or tampered registry downgrades to a loud teaching - `automatic install is refused; manual install with blazar engine install --lane <id> still works` - and manual installs warn-but-proceed on unverified fetches (informed consent, not a lockout). `blazar registry keygen` mints the canonical key pair (the PKCS8 form ring signs with; openssl-generated keys are rejected with the fix in the message), `sign` refuses to sign a registry that does not parse, and `verify` checks any copy against its `.sig` (exit 1 on mismatch - CI runs it via `scripts/registry_sync.py --verify` before probing). Self-hosted registries pin their own key and keep auto-install; the shipped registry's private key never leaves the release machine.
- **vllm -> llama.cpp reverse codec + the KV interchange carrier (`[kv.translation]`).** The shipped llama.cpp -> vllm import now routes through a canonical `KvCarrier` (tokens + geometry + flat K/V rows + layout descriptor) with a codec-pair registry gated by the existing knob - the first step of the all-engine reuse plan where each lane costs one codec instead of a converter per direction pair. On top of it, the reverse direction works: `blazar kv import --from <hf-model> --to <gguf-model> --tokens ids.json` walks vLLM's persistent FS tier with the same chain hashes the forward path writes, stops at the first missing block (partial prefixes import honestly, never-offloaded prefixes refuse with a teaching), repacks whole blocks back into a llama.cpp slot-save bank - server_tokens envelope included, the n_rot fields the engine writes as zero on this lane - and writes it into the session-bank layout with a hand-built restore identity (pinned slot configs are mirrored exactly, per-slot ctx division included; auto slot sizing is refused with a teaching because no offline identity can predict a VRAM-resolved spawn; an existing bank is never clobbered). The next spawn of the GGUF model on the llama.cpp lane restores the bank through the ordinary session-bank path - verified live end-to-end: the engine accepts the imported bank and injects the full 320-token prefix into slot KV (`restored banked session ... (320 tokens into slot KV)`). Whether the serving path then prefix-matches restored state is upstream's call: on both llama.cpp builds installed here even engine-native save/restore re-prefills the prompt (the restored-then-empty bug class the restore truth-check already guards for), so the import ships as data-plane-correct with the warm-start payoff pending upstream - exactly like the forward direction's cached_tokens win, which needed vLLM's own loader to cooperate.
- **llama.cpp -> vllm bank import - the first wired KV data plane (`blazar kv import`, gated on `[kv.translation]`).** A llama.cpp slot-bank file (the same `_auto` session banks the supervisor already writes) can now be repacked into vLLM's native persistent FS offload tier, so a prefix computed on the GGUF lane is served from cache on the HF-dir lane - observed live as `cached_tokens` on the first same-prefix request through the real gateway. The import is a strict, offline, teach-on-refuse pipeline. Provenance gates first: the GGUF must be a lossless container (`file_type` F16/BF16 - Q4/Q8 twins are numerically different weights and refuse), `general.base_model_id` must name the HF repo (normalized for case/separator spelling, but org-prefix-strict - an ambiguous basename recombination never passes; the refusal teaches the `gguf-set-metadata` fix), the RoPE fingerprint must match, tensor geometry must match, and the PR4 translation verdict must admit the `sep-kv-token-major -> fused-kv-block-major` pair as `defuse+repage`. The bank parser speaks llama.cpp's slot-save grammar as validated EOF-exact against a real on-disk bank: magic/version/token header, per-stream cell metadata with an automatic cell-ext retry for DSA-class layouts, per-layer F16 tensor rows (`v_trans` column-major regrouped honestly), and the server's `SCKP` checkpoint appendix is skipped without reading. The writer is a byte-exact replica of vLLM 0.34.0's FS tier: the pickle-protocol-5 SHA-256 chain hashes vLLM itself uses for block addressing (framing, opcode boundaries and the `vllm-none-hash` seed pinned by golden vectors generated through vLLM's own hashing path), the 12-hex digest rank directory with its `config.json` (write-if-absent, conflict-refusing), `.part`+rename block files under `<data_dir>/kv/vllm`. Imports floor to full blocks and report dropped tail tokens - vLLM stores whole blocks only. `blazar doctor` gains `kv import` rows that name importable GGUF/HF twin pairs and whether a bank exists yet. Nothing touches the serving path: the files sit exactly where the vllm connector already looks, and deleting the rank directory is a complete rollback.
- **KV translation framework, opt-in (`[kv.translation]`).** The policy layer that decides whether KV cached under one lane's layout may be reused under another: typed built-in converters (`defuse` = K|V split/fuse, `repage` = block-granularity repack) compose depth-first into chains like `defuse+repage`, and eligibility is decided against hard blocks that no converter may bridge - tensor geometry (layers/KV-heads/head_dim), dtype casts (value-changing), and parallel reshuffles (tp/pb, unverified semantics). Off by default: the compatibility verdict stays Exact-only and teaches the opt-in; `allow = []` admits every built-in, a list narrows it, unknown ids refuse at config load with the known set in the message. Model identity for cross-lane verdicts is honest by construction: HF dirs pin model/tokenizer/config digests plus a rope fingerprint (`rope_theta` + scaling); GGUF rows carry `gguf-embedded:<file-sha>` markers rather than fabricated sub-digests, and any missing leg degrades to Exact-only with a teaching instead of a partial guess. `blazar doctor` now prints a per-model cross-lane verdict table (sglang vs vllm today): `Exact`, `Transformable via defuse+repage - no bridge is wired for this converter yet, transfers stay engine-internal`, or the precise reason a pair is incompatible. The framework is deliberately gate-complete without a data plane: the live-proven corruption pair (sglang token-major separate-KV vs vllm block-major fused-KV, lmcache 0.5.8rc1) composes to `defuse+repage` and is reported as transformable-but-unbridged, so the eventual data-plane converter (banked as the next wave) inherits its eligibility contract unchanged.
- **Persistent shared KV via a standalone LMCache daemon (`[kv.lmcache]`).** One supervised `lmcache server` child owns a shared CPU KV pool: a prefix computed by one sglang instance restores into any later instance of the same lane (same model identity) through LMCache's multiprocess transport - verified live as `cached_tokens` in usage after an evict-and-respawn cycle. SGLang opts in per lane (`sglang.lmcache.enabled` -> `--enable-lmcache --lmcache-config-file` with a generated `{mp_host, mp_port}` client YAML). The runtime supervises the daemon lazily - spawned only when a lane's argv dials it, respawned on config fingerprint drift, healthchecked over its loopback HTTP frontend, idled out with the reaper when zero consumers remain, and parent-death-tied so it can never outlive the supervisor. Gates that would otherwise die at engine boot refuse at compile/parse time with the fix in the message: the lane opt-in requires `[kv.lmcache] enabled`, LMCache is exclusive with sglang HiCache/speculative decoding/data parallelism. Cross-engine reuse (sglang <-> vllm) is refused with a teaching error - live verification on lmcache 0.5.8rc1 + vllm 0.34.0 showed the daemon has no cross-layout converter (a sglang-stored prefix restores into vllm as garbage blocks; vllm-side stores are eviction-triggered), so `[vllm.kv_offload] connector = "lmcache"` stays rejected until upstream ships one - the built-in `offload` connector remains that lane's persistent tier. Blazar never installs lmcache for you - a missing binary teaches the `uv pip install` line into any lane venv. The connector registry reports the lane honestly: daemon-mediated persistent reuse yes, gateway-commanded transfers no.
- **Session banks bind the attached LoRA adapter set (schema v23).** `loras` rows now carry the adapter file's `sha256` (digested at `lora add` time - an unreadable adapter aborts the attach), and session-bank identity manifests record the full adapter set as `(path, sha256)` bindings, path-sorted. The strict restore gate compares the sets: a swapped adapter file under an unchanged path, an added/removed adapter, or a legacy unknown digest (NULL, pre-v23 row or old manifest) all refuse the restore with a named teaching and fall back to cold prefill - foreign adapter state never rides a bank silently. Legacy manifests with no adapters still restore against adapter-less models (both-empty passes).
- **vLLM persistent KV offload, opt-in (`[vllm.kv_offload]`).** With `enabled = true` the vllm profile compiler emits vLLM's OffloadingConnector config: completed KV blocks tier into a pinned CPU buffer (`cpu_bytes_gib`, default 2) plus a content-addressed filesystem store (default root `<data_dir>/kv/vllm`), so a restarted child reloads matching prompt prefixes instead of recomputing them - observed live as `cached_tokens` in usage and the gateway's warm/cold TTFT split. The store digest binds model + layout, so a mismatched configuration reads nothing back (fail-cold). The connector registry reports the lane honestly: persistent prefix reuse yes, gateway-commanded transfers no. New `KvRouteScore` (core) scores a route's cached-prefix coverage (`ratio()`, `should_use_cached_route(min_ratio)`) - identity-incompatible caches never route on. `--enable-prompt-tokens-details` now rides every vllm spawn so reuse is always observable.
- **vLLM engine lane (`--kind vllm`).** Tenth engine: throughput-first OpenAI-native serving of HF safetensors directories via a pip-venv install (Linux + NVIDIA, ~6-8 GiB with torch). Wins the Throughput format preference (ahead of SGLang/mistral.rs; Quality and Latency keep SGLang/mistral.rs first). The install pins the JIT compiler trio to torch's CUDA (the shipped nvcc floats ahead of the headers flashinfer's serve-time JIT needs) and the `vllm-server` shim execs `vllm serve` with a scoped CUDA/toolkit environment. The profile compiler owns `--max-model-len` (ctx-clamped), `--gpu-memory-utilization` (always emitted; default 0.85 because upstream's 0.9 starves co-tenants; `[vllm]`/model-override pins win) and `--max-num-seqs` (when a `slots` pin exists), teaches on reserved/unknown `extra_args`, and refuses GGUF. Probed flag surface via `vllm serve --help=all` (428 flags; bare `--help` prints only a group index). Tool calling and LoRA live-attach are the incremental-certification lane.
- **Engine-neutral KV connector contract (kv module).** `blazar-core::kv` defines the sharing contract (model identity, memory layout, compatibility verdict, capabilities) and `blazar-runtime::kv` dispatches it: the llama.cpp slot-bank protocol both save and restore have always spoken now rides a real connector, every other engine kind reports `Unsupported` - a capability statement, never a simulated transfer. The strict compatibility policy (model/tokenizer/adapter/config/RoPE digests, layout converters) gates future cross-engine sharing; prefix-affinity routing is untouched.
- **`blazar why --prom` + affinity purge on cold members.** The sentinel observations now expose a Prometheus text lane (`records/flagged/degraded` totals, per-code occurrences, live engine-degrade count) matching `pool status --prom`; and pool scoring purges cache-affinity entries whose local member lost its engine process (crash, external unload, idle recycle), so the steering discount never points at a prefix KV that no longer exists.
- **`pool status --prom` + affinity eviction on unload.** The fleet card can emit Prometheus text exposition (pool/member gauges, steering counters, breaker retry, engine residency) for scrape pipelines; and when a local model unloads (evict API, idle recycle, keep-alive-0, router unload), the pool affinity map drops openers steered toward that model's members so routing stops preferring a now-cold replica within the TTL window.

- **Steering windows survive graceful restart (schema v22).** `pools_window_events` snapshots the rolling request/hit windows at graceful shutdown and restores them on boot (same `pools_ops_persist` opt-in), so trend history and rolling hit rates cross a restart; a crash starts windows blank - telemetry, not correctness state.
- **`pool status` alerts headline.** One line on the fleet card summarizing breaker-down, drained and pinned members fleet-wide with the soonest retry/return countdowns - omitted entirely while every pool is healthy, so silence is the all-clear.
- **Per-member steering trends + pressure-aware watch refresh.** Steering-hit events now carry the member they steered to: each pool member with in-window traffic exposes `hit_history` (same 15x20s buckets) and `blazar pool status` appends volume-scaled per-member `trend` lines under the pool trend - which replica the conversations landed on, at a glance. `pool status --watch` drops to a 1s refresh while any request is in flight or any member is down/drained, returning to the configured interval on an idle healthy fleet (effective rate shown on every redrawn card).

- **Steering sparkline + status snapshot stamp.** The route table's affinity block now carries `history` - the rolling steering window sliced into 15 equal 20-second buckets (`history_bucket_secs` declares the span), and `blazar pool status` renders it as a `trend` sparkline per pool (quiet buckets show a gap dot, never a fake zero bar). `blazar pool status --json` stamps `generated_unix` so scripted scrapers can tell a fresh fleet snapshot from a stale one.
- **Rolling steering rate + breaker countdown.** `hit_rate_pct` in pool route tables is now computed over a 5-minute rolling window (`hit_rate_window_secs` declares it; lifetime request totals stay alongside), so an old steering burst stops pinning the percentage. Members a peer breaker has marked down surface `retry_in_secs` in the route table and `down (retry Ns)` in the `blazar pool` STATE column.
- **`pool status --watch` + steering hit-rate.** The fleet status card keeps refreshing with `--watch [--interval-secs N]` (same clear-screen loop as `pool watch`, over the whole fleet view), and pool routing telemetry gains `hit_rate_pct` - steering hits over every routed request for the pool (one decimal, session counters), surfaced in the route/pools JSON and on the status card's affinity line.
- **`blazar pool status` + affinity-hit steering telemetry.** One-glance fleet card: every pool's live decision, member states (drained/pinned/down, warm/cold mix), affinity steering totals, and local engine residency. The route table gains per-member `affinity_hits` - a session counter of requests steered to the member already holding their conversation opener's prefix KV, quantifying how much KV-warm routing is actually happening.
- **Affinity map persists alongside operator overrides.** With `pools_ops_persist` enabled, the live cache-affinity map is written through to a new `pools_affinity` store table (schema v21; only on new opener or member change, so steady traffic adds no writes) and rehydrated at boot - conversations in flight across a restart keep steering to the replica already holding their prefix KV. Rows for removed pools and rows older than the 120 s affinity TTL self-clear at boot.
- **Permanent `drain --all` confirmation.** Draining every member of a pool with no TTL is the one verb that can silently idle a whole service, so the CLI now prompts for confirmation on an interactive terminal (naming the member count); non-interactive callers must pass `--yes` or scope the drain with `--ttl-secs`.
- **`drain --dry-run` + boot GC for persisted overrides.** A dry run (`--dry-run`, body `{"dry_run": true}`) previews the exact stagger plan a drain would apply - per-member return schedule in the response - without touching the live overrides or the store; and when `pools_ops_persist` is on, boot now drops persisted rows whose pool no longer exists in config (they were inert, but no longer linger).
- **Opt-in persistence for pool operator overrides (`pools_ops_persist`).** Drains and pins live in memory by default (a restart clears them); with `pools_ops_persist = true` under `[gateway]` every override writes through to a new `pools_ops` store table (schema v20, additive) and reloads at boot - wall-clock TTL deadlines convert back to live ones and expired drains clean themselves out of the store. A row that was drained AND pinned keeps only the drain on reload (drain-beats-pin, same as at write).
- **Rolling-maintenance drain `--all` with staggered return windows.** `POST /api/pools/{pool}/drain` now accepts `{"all": true, "ttl_secs": N, "stagger_secs": M}` - every member drains now and returns in declaration order spaced by the stagger (thundering-herd-proof re-warm), `undrain --all` aborts the window, and the route table reports each member's remaining window as `drained_for_secs`. CLI: `blazar pool drain <pool> --all --ttl-secs N --stagger-secs M`.
- **Pool member drain/pin operator overrides + `blazar pool watch`.** `POST /api/pools/{pool}/{drain|undrain|pin|unpin}` steers routing at runtime without a config edit or restart: drain skips a member while an alternative exists (optional `ttl_secs` maintenance window self-restores it), pin holds one member above the strategy while it stays healthy - even for `ordered`, where the operator is deliberately the reorder. Drained members cannot be pinned; if every member is down or drained the pool still serves through the least-bad one. All overrides are in-memory (restart clears) and admin-plane, and surface as `drained`/`pinned` flags in the member tables. The `blazar pool` command grew subcommands (`pool list --json`, `pool watch` live-refresh, and the four verbs) - `blazar pool --json` from earlier today reads as `blazar pool list --json` now.
- **`GET /api/pools` + `blazar pool`.** Every configured model pool in one admin read: per-pool member table (tier, measured/default wait and service estimates, live cache-affinity keys, breaker state) and the decision each strategy would take right now - the fleet rollup of `/api/route/{pool}`.
- **Affinity-aware `warm_first` + down-safe scoring.** The cache-affinity discount now reaches `warm_first` (within a warm tier, the member holding this opener's prefix KV wins ties and closes wait gaps up to the discount), and a peer marked down can no longer win `warm_first` on a stale score - the same down-safety `least_wait` received. `ordered` deliberately stays pure declaration order: determinism is that strategy's contract.
- **Measured local TTFT lane for pool wait estimates.** The usage tap now folds time-to-first-token into a per-model EWMA (stamped under both the requested alias and the effective member, the same double-row identity usage attribution uses). Pool scoring multiplies local members' queue waves by this measured TTFT instead of the fixed default - mirroring how remote members already scale by their per-peer TTFT EWMA - with the same 5-minute staleness decay toward the declared default.
- **Affinity-aware `least_wait`.** The cache-affinity discount (the member that recently served the same opener likely holds its KV) now applies to `least_wait` too, not only `adaptive`; a peer marked down also no longer wins on a stale-low wait estimate.
- **Pool member attribution in usage + route affinity observability.** Pool-aliased responses now carry `x-blazar-effective-model` naming the member that actually served (all five pool-aware lanes), and the usage meter records the request under both the requested alias and the serving member - `blazar diagnose <member>` and `/api/usage` see real per-model rows (totalling all rows double-counts pool traffic; filter by exact model). `GET /api/route/<pool>` and `blazar route <pool>` additionally show the live cache-affinity keys per member with the freshest age, making the `adaptive` opener steering observable.
- **Service-EWMA staleness decay.** Service-time EWMA observations (local per-model and remote per-peer) now carry a timestamp and blend linearly back toward the declared default over 5 minutes of silence; a fully stale observation reads as unmeasured, restoring the `adaptive` == `warm_first` no-signal parity for idle members whose engines have likely been idle-sleep-evicted.
- **`blazar keys show <name>`.** One key in detail: redacted secret, model scope, rate/token/concurrency limits, scheduling weight, MCP server/tool grants, and today's live usage - the CLI twin of the console Keys tab. Unknown names teach back the configured key list.
- MCP grant visibility: `blazar keys` lists per-key `mcp_servers`/`mcp_tools` scopes and the `/ui` console gains a Keys tab (paste an unscoped admin key per tab session to list keys, scopes and usage).

- **Local per-model service-time EWMA.** Completed local chat round
  trips (ollama chat/generate, OpenAI chat + Responses, Anthropic
  messages - streaming and buffered, budgeted and keyless) now fold
  their request-to-completion duration into a per-model EWMA. Pool
  `adaptive` scoring consumes it for local members exactly as it does
  the per-peer EWMA for remote members, so a measured local member
  competes on real numbers instead of the declared default; the route
  table (`GET /api/route/<pool>`, `blazar route`) reports
  `service_measured` per member. Federation route ranking is
  untouched.
- **PID-reuse-proof orphan signalling (Linux).** The boot-time orphan
  reclaim, the SIGKILL escalation, and the pidfile sweep now signal
  through a `pidfd` pinned BEFORE the identity check: a PID that exits
  and is recycled between verification and the signal can never receive
  our TERM/KILL. Kernels without pidfd (pre-5.3) fall back to the
  existing re-read + `kill` path unchanged. The non-Linux reclaim stub
  now documents the full platform matrix, including why Windows Job
  Objects are deliberately deferred (spawn-path rework + a Windows API
  dependency with no crash-recovery incident justifying it yet).
- **Service-time telemetry + distinct `adaptive` pool strategy.** Remote
  streams that drain cleanly to EOF now fold their admission-to-completion
  duration into a per-peer service-time EWMA (same 0.3 smoothing as the
  TTFT lane; errored/aborted streams never sample). Pool strategy
  `adaptive` is now least-expected-completion: estimated wait + service
  time, warm tier as tie-break, with a 10 s / 10% sticky window so
  estimate noise cannot flip-flop members request to request. Members
  without a measured sample fall back to a declared default and
  `adaptive` still equals `warm_first` until at least one member carries
  a real measurement. Federation route ranking is untouched - the new
  signal is consumed by pools only.
- **Per-key MCP tool allowlists (`mcp_tools`).** API keys accept a
  `mcp_tools` array of `<server>:<tool>` selectors (either side may end
  in `*`; a bare entry names every tool of that server; empty = every
  tool of the servers the key already permits via `mcp_servers`).
  Unadmitted tools are filtered out of the injected tool catalog - the
  model never sees them - and a model-emitted call naming one is refused
  before execution. A selector list that admits none of a resolved
  catalog yields a teaching 403 naming the `mcp_tools` lane.
- **Model pools (`[[model_pools]]`).** A pool publishes one logical
  service name over local and remote replicas of the same model; each
  request naming the pool is mapped to one member by the pool's strategy
  and served by that member's existing lane (local engine, or forwarding
  to the `[[remotes]]` peer). Strategies: `ordered` (default, first
  healthy member), `least_wait` (lowest estimated queue wait),
  `warm_first` / `adaptive` (already-loaded members first; adaptive
  stays at warm-first until service-time telemetry lands). Scoring
  reuses the federation signals (warm/cold tier, resident slots,
  in-flight, remote TTFT EWMA); an all-down pool serves its least-bad
  member rather than failing. Members may be failover aliases
  (pool pick, then chain escalation). Key model scopes are checked
  against the expanded member name; `GET /api/route/<pool>` (or
  `blazar route <pool>`) shows every member score plus the current
  decision; the `/v1/messages` translate lane serves local members only
  (a remote pick answers 400 naming pool and member); multipart and
  non-JSON bodies skip expansion. Boot validates unique pool names,
  non-empty members, peer references against `[[remotes]]`, and refuses
  collisions with local model rows.
- **VRAM telemetry lane for `optimize --run` (Memory objective
  unlocked).** Each measurement arm (baseline and candidate) now runs a
  background sampler polling `nvidia-smi memory.used` every 250 ms from
  before the warm-up request (the model-load allocation is the peak
  that matters) through the last rep, tracking the lifetime peak plus
  per-rep peaks. The `memory` objective adopts only on measured peaks:
  candidate must save more than max(min-gain % of baseline, observed
  per-rep noise) MiB. Hosts without `nvidia-smi` (or where every poll
  fails) produce no reading and the objective stays honestly
  ineligible - never an estimate. Peak VRAM appears in the `--run`
  report lines and the serialized ledger row; rows written before the
  lane existed deserialize with no reading (serde default).
- **Strict token-budget reservation lane (`reserve_budgets`).** Opt-in
  gateway flag: with it on, every chat-family request (OpenAI
  chat/completions, completions, Responses - buffered and streaming,
  Ollama chat/generate, Anthropic messages) holds its declared
  completion ceiling (`options.num_predict`/`num_predict`/
  `max_tokens`/`max_completion_tokens`/`max_output_tokens`, else
  `reserve_default_tokens`, multiplied by the best-of fan count where
  applicable) against the key's `tpm` and `daily_tokens` at admission
  and is refused 429 *before* any generation when the reservation
  cannot fit. The hold is released and replaced by measured usage when
  the response settles (stream end, buffered completion, or client
  abort), so concurrent bursts can no longer overshoot a quota between
  the last settled charge and the next admission check. Ollama unload
  pings (`keep_alive: 0` with no messages) are exempt. Default remains
  the advisory charge-on-measurement lane (`reserve_budgets = false`).
- **Token-frame fallback for usage-less streams.** Streaming responses
  that never carry a usage payload (no `stream_options.include_usage`,
  engines that do not report usage) now settle key token budgets and
  the `/api/usage` meter from the observed token frames - one
  line-framed record (`"delta"` / `"message"` / `"response"`) per
  generated token across OpenAI SSE, ollama chat NDJSON and ollama
  generate NDJSON. An exact usage payload always wins; the frame count
  is a lower-bound completion charge (prompt side stays uncounted at
  this layer); JSON bodies never frame-count. Armed per lane from the
  response content-type.
- **Remote occupancy tracked to stream completion.** A remote peer's
  in-flight lease now rides the response body to EOF (or client-abort
  drop) instead of releasing at response-headers, so the
  capacity-aware peer scorer no longer advertises capacity a
  streaming remote does not have. Time-to-first-byte EWMA stays
  header-time (that is the queue signal). Error-class responses
  release the slot eagerly.

### Security

- **Per-key MCP server allowlists + redirect refusal + schema-checked
  tool arguments.** API keys accept an `mcp_servers` list (exact or
  trailing-`*` patterns, same semantics as `models`; empty = all
  servers): unlisted servers' tools are never injected into the prompt,
  a named `mcp` selector outside the allowlist is refused 403 BEFORE
  the server process spawns, and a model-emitted call naming an
  unlisted server is refused before any transport fires. HTTP MCP
  endpoints answering 3xx are reported with a teaching error instead of
  silently following the redirect (session headers must not travel to
  an unvetted destination); opt back in per server with
  `follow_redirects = true`. `tools/call` arguments are validated
  against the tool's advertised `inputSchema` (type, required,
  properties, enum, items - positively-detected violations refuse the
  call, unknown schema keywords pass through) before execution; disable
  per server with `validate_args = false` for servers that advertise
  broken schemas.
- **Strict tenancy for legacy ownerless records.** New
  `legacy_open_records` config flag (default `true` preserves the
  documented legacy-sharing posture where ownerless durable rows -
  pre-scope jobs, batches, responses, audio/video jobs - stay visible
  to every caller). Setting `false` quarantines them: an ownerless row
  answers as unknown to every keyed caller, so tenants separated after
  the fact never see pre-tenant history. Operators can flip the flag
  back to `true` to view, export or re-create legacy rows under a key
  before re-enabling strict mode.

### Fixed
- **Session-bank restores are fail-closed.** Checkpoint identity now binds to the actual serving instance (engine kind + build, canonical model digest, effective context and slot count) instead of the global active engine and replica-suffixed instance keys; a missing manifest or unavailable current identity rejects the restore (previously an empty mismatch list let it proceed), legacy manifests without engine-kind identity cold-start, and router-mode PD synthetic instances no longer bank at all.
- Pool strategies `ordered`, `warm_first` and `adaptive` previously returned no member when every member was down (only `least_wait` had a fallback); all strategies now degrade to the least-bad member so the request surfaces the peer's real error instead of a not-found on the pool name.

- **OpenAI remote lane now charges key token budgets.** Requests to
  `<remote>:<model>` on the `/v1` chat lane previously returned the
  forwarded response without any token accounting (rpm admission ran,
  tokens never charged). The lane now settles budgets from the
  forwarded body - usage payload when present, token frames otherwise -
  and participates in the strict `reserve_budgets` reservation lane
  with the same completion-ceiling estimate as the local lanes.
- **Anthropic lane now charges key token budgets.** `/v1/messages`
  forwarded through its own reqwest path and never reached the shared
  usage-sniffer charging sites: a key with `tpm`/`daily_tokens` saw
  only its rpm counted on this lane while every other dialect charged
  tokens. Both the streaming and buffered paths now sniff child bytes
  for usage (or settle a `reserve_budgets` hold) and charge the key's
  measured `prompt_tokens + completion_tokens` like every other
  chat-family route.
- **OTLP spans now end at stream completion, not response headers.**
  The exported request span previously closed when the handler returned
  its response - for streaming generation that is header time, so a
  dashboard reading span duration saw time-to-first-byte rather than
  the request's true lifetime while decode continued in the body. The
  span is now finished when the last body chunk leaves the gateway
  (EOF, error, or client disconnect each finish exactly once). The
  access/audit log line keeps its header-time duration deliberately
  (nginx convention). **Migration note:** dashboards that treated OTLP
  span duration as time-to-headers will now see real end-to-end stream
  durations for streaming routes - longer values are the corrected
  measurement, not a regression.

### Security

- **Model-scope and admin-tier enforcement on the information plane.**
  Five read/diagnostic surfaces now honor key scoping instead of
  answering any authenticated caller: `POST /api/model-doctor` probes
  and `GET /api/model-doctor/{model}` certificates are model-scoped
  (a scoped key gets 403 outside its models), `GET /api/usage` filters
  rows to the caller's scope (`filtered_to_key_scope` in the response),
  and `GET /api/route/{model}` + `GET /api/mcp` are admin-tier
  (fleet topology and MCP server configuration require an unscoped key
  when keys are configured). Keyless open gateways are unchanged.
  Migration note: scoped keys that relied on reading fleet routes, the
  MCP listing, foreign models' usage, or foreign certificates lose that
  access by design - grant an unscoped admin key for operations.

- **MCP execution hardening: scrubbed child environments by default,
  bounded HTTP response bodies, and argument validation.** Stdio MCP
  children now start from an empty environment by default
  (`env_clear = true`): the child sees only the server's `env` entries
  and any `allowed_env` re-inherits such as `["PATH", "HOME"]`.
  Migration note: servers that genuinely relied on inheriting the
  daemon's full environment must set `env_clear = false` (the legacy
  behavior) or list what they need in `allowed_env`. Remote
  Streamable-HTTP MCP bodies - success and error paths alike - are read
  under a hard byte budget (`max_output_bytes`, previously stdio-only,
  now caps both transports; a built-in 64 MiB ceiling applies when
  unset), enforced chunk-wise so a lying or absent content-length
  cannot smuggle an unbounded read. And malformed tool-call arguments
  (missing, non-string, or unparseable JSON) are now REJECTED with a
  teaching error instead of silently executing the tool with `{}` -
  a defaulted call would run a different external action than the
  model asked for.

### Added

- **Serve-time guard: a keyless gateway refuses non-loopback binds.**
  Binding a host other than loopback (e.g. `0.0.0.0` or a LAN address)
  with no `[[keys]]` configured used to start a gateway where every
  route answered unauthenticated. `serve` now refuses that boot with a
  teaching error naming both fixes: add a key, or - only for a keyless
  fleet node whose exposure is the self-gated join routes - set
  `allow_unauthenticated_remote = true` in `config.toml` to accept the
  risk explicitly. **Migration note:** existing deployments that
  deliberately served keyless on a non-loopback host must add that one
  line after upgrading. `doctor` exposure reporting now names the same
  knob, and the validate harness pins both directions (refusal with
  teaching; override boots).

## [0.33.0] - 2026-11-16

### Added

- **Forced `tool_choice` on the llamacpp lane is now observably
  advisory.** llama-server binds `tool_choice: "required"` (or a
  `{"type": "function"}` object) only when the model's chat template
  emits the forcing directives - templates without them answer prose at
  HTTP 200 with zero `tool_calls` and the client never learns the
  constraint was ignored. Unlike the mlx lane (which never honors it and
  hard-refuses) a binding template works, so llamacpp requests go
  through and the response now carries an `x-blazar-tool-choice` header
  (plus one warn line) teaching the template dependency. Voluntary
  (`auto`/absent) requests carry no header, and other lanes are
  untouched (sglang enforces upstream, mlx keeps its 400 gate). The
  forced-shape detector is shared between the mlx gate and the new note.

### Fixed

- **PD-disagg pairs now admit (or refuse) as one unit instead of
  ping-ponging.** On a card that cannot hold both roles resident
  (2x bf16 weights + two CUDA contexts vs an 8 GiB card, live receipt
  2026-11-14), each role spawn used to admission-block and evict its own
  sibling in a ~26-30s loop forever - children co-resident under 60ms,
  gateway 503s all the way down. The first role of a pair is now charged
  for BOTH roles at admission, and an unfit pair refuses immediately with
  the numbers ("admission floor X GiB (prefill+decode pair - both roles
  resident) exceeds every GPU budget ... or drop sglang.disagg_pair for a
  single instance") instead of ever starting half a topology. Fitting
  pairs admit exactly as before (a resident sibling's bytes already sit
  in the resident ledger). Pair members are also no longer eligible
  capacity-eviction victims for unrelated spawns - `ensure_pd` owns the
  whole-topology teardown - and the gateway's PD 503 now relays the
  supervision verdict (fit numbers, mem-guard teaching) in the body so
  clients can act without reading the daemon log. Refuse-fast verdicts
  are also classified before any bystander eviction, so a physically
  impossible spawn no longer evicts innocent residents on its way to the
  same refusal.

## [0.32.0] — 2026-11-13

### Added

- **llama.cpp gap-knob wave: 19 upstream server flags promoted to first-class
  knobs.** Child WebUI hardening (`child_webui = false` emits `--no-webui` on
  every spawn - the gateway is the front door; `true` restores the engine
  default), CPU affinity matrix completion (`cpu_mask` / `cpu_mask_batch` hex
  masks, `cpu_range_batch`, `cpu_strict_batch`, plus `spec_draft_cpu_mask` /
  `spec_draft_cpu_mask_batch` for the draft process - range/mask pairs are
  XOR-validated so an ambiguous pin refuses at load with a teaching error),
  `spec_draft_n_min` (minimum draft tokens, ceiling 1024), tri-state
  `cache_prompt` / `prefill_assistant` / `skip_chat_parsing` (`None` rides the
  engine default, `Some(false)` emits the `--no-*` negation),
  `media_path` (local media dir for `file://` relative refs, existence-checked
  at load), `spec_default` (bare `--spec-default` preset; refused unless
  `spec = "off"`), `logit_bias` (repeatable `TOKEN_ID(+/-)BIAS` entries,
  format-validated) and `ignore_eos`. Model overrides gain the launch-global
  constraint family `grammar` / `grammar_file` / `json_schema` /
  `json_schema_file` (inline-vs-file XOR per family, grammar-vs-json mutex,
  file existence and JSON-parse checks at load). Verified upstream
  interactions (llama-server b12360) are guarded: `ignore_eos` refuses to
  pair with a launch-global constraint (the grammar terminates by emitting
  EOS - the combination dead-ends every request), and arming a constraint
  teaches that the child's OpenAI chat route rejects requests on current
  engine builds - constrained generation rides `/completion`, chat-side
  structured output keeps per-request `response_format`. All
  flag-presence-gated via
  the engine manifest so older builds warn-and-skip with teaching text;
  llamacpp first-class lane grows 75 -> 94 flags.
- **Constraint-pinned chat failures now teach the way out.** When a model
  pins a launch-global `grammar`/`json_schema` override and the engine's
  chat route answers "Failed to initialize samplers" (the known llama.cpp
  issue above), every gateway surface (OpenAI chat, Responses, Ollama,
  Anthropic) appends the cause and both remedies to the engine error
  instead of relaying it bare.
- **`config set` teaches TOML quoting when a bare scalar hits a string
  knob.** `blazar config set cpu_mask 0xff` fails because `0xff` parses as
  a TOML integer; the rejection now prints the exact working command
  (`blazar config set cpu_mask "0xff"`), verified against the real config
  schema before the hint is shown - an unfixable value never gets a
  misleading hint.
- **SGLang CP companions, PD-decode sub-knobs, CUDA-graph decode backend.**
  `cp_strategy` (`zigzag`/`interleave`) and `enable_prefill_cp` ride
  `cp_size`; `dcp_comm_backend` (`ag_rs`/`a2a`/`fi_a2a`) rides `dcp_size`;
  `cuda_graph_backend_decode` (`breakable`/`full`/`disabled`) joins the
  pre-existing prefill backend (whose retired `tc_piecewise` choice is now
  rejected - upstream dropped it); the PD decode role gains
  `disagg_decode_offload_kvcache` / `disagg_decode_extra_slots` /
  `disagg_decode_polling_interval`. All flag-presence-gated with
  dependency validation and older-lane warn-skip teaching.
- **SGLang context-parallelism knobs + fused-kernel plugin lanes (0.5.23+).**
  `cp_size` / `attn_cp_size` / `dcp_size` (context / attention-context /
  decode-context parallelism for 128K+ prompts; validated >= 1, emitted only
  when > 1) join `attn_dp_size` in the parallel-size family.
  `megakernel_enable` (NVIDIA `sgl-nvidia-mega`) and `monokernel_enable`
  (AMD `sgl-amd-mono`) expose the experimental fused-kernel plugin stacks -
  mutually exclusive, flag-presence-gated so lanes without the flags
  warn-and-skip. Also: tensor split across mismatched GPUs now warns that the
  fit math assumes an even split (verified equivalent to per-GPU budgeting on
  homogeneous cards - code-traced, no behavior change). TTFT receipt:
  `chunked_prefill_size = 2048` cuts uncached-prefill TTFT 24.7% on a 10K-token
  prompt with zero quality loss
  (bench-artifacts/20261112-ttft-chunked-prefill/).

- **Native sglang `/generate` route.** `POST /generate?model=<name>`
  forwards sglang-native generate bodies verbatim (stream relay) for any lane - and when
  the model runs a PD pair (`sglang.disagg_pair = true`) it forwards to the supervised
  `sgl-router` child like every other surface (the router owns room allocation; see the
  PD pair entry below). First request after a cold spawn can relay the router's own 503
  `server_selection_failed` while it discovers the pair workers - the next request
  succeeds. Mooncake wheel note:
  `mooncake-transfer-engine==0.3.11` runs on CUDA 12.0-class hosts; >=0.3.13 wheels need
  CUDA >=12.8 symbols.
- **SGLang PDMux collocation knobs (`pdmux_enable` + `pdmux_config_path`).** Single-process
  prefill+decode on greenctx SM partitions (upstream `PDMuxConfig` YAML: `sm_group_num`
  >=3, `manual_divisions` rows `[prefill_sm, decode_sm, decode_bs_threshold]`). Mutually
  exclusive with the disaggregation family - one topology per lane. Requires a
  greenctx-capable driver; untested live on this box (honest boundary).
- **SGLang prefill/decode disaggregation pair with a supervised `sgl-router`.**
  `sglang.disagg_pair = true` spawns the full PD topology behind one model: two role
  children keyed `model#pd-pre` / `model#pd-dec` (decode-first lifecycle - the slow
  loader starts first so the idle reaper cannot strand the pair; prefill hosts the
  bootstrap server, default port 8998) plus a daemon-managed `sglang-router` child
  (`model#pd-router`, `venv/bin/sglang-router launch --pd-disaggregation --prefill ...
  --decode ...`) that owns room allocation and KV-transfer coordination. Both
  `/v1/chat/completions` and `/generate` forward to it verbatim, so REAL prefill-to-decode
  KV transfer completes over the configured backend (2026-11-12 live receipts on
  mooncake_tcp loopback: native generate 200 in 0.39s, chat 200 with exact-answer
  compliance, cached_tokens 0). Tuning knobs: `disagg_transfer_backend`
  (`mooncake`/`nixl`/`ascend`/`fake`/`mori`/`mooncake_tcp`), `disagg_bootstrap_port`,
  `disagg_decode_allocation_policy` (`early`/`prefill_complete`),
  `disagg_decode_radix_cache` (refused under the `fake` backend; the decode role
  auto-emits `--disaggregation-decode-retraction-backup none` on RAM classes below the
  HiCache floor, where the host-pool default cannot auto-size). Boundaries: `sglang-router`
  must be installed in the lane venv (`uv pip install --python <venv>/bin/python
  sglang-router`; 0.3.2 verified live against sglang 0.5.23); `fake` moves no KV (decode
  re-prefills - wiring proof only); single-role `disagg_mode` stays available for
  hand-built topologies; the PD lane bypasses queue/single-flight admission in v1
  (per-key admission still runs).
- **SGLang HiCache L3 storage tier (sglang >= 0.5.23).** The hierarchical cache grew a
  persistent/remote layer below host RAM: `hicache_storage_backend` (upstream's full
  choice list - `file`, `mooncake`, `hf3fs`, ... - validated at config time),
  `hicache_write_policy` (`write_back` requires a storage backend),
  `hicache_io_backend` (`direct`/`kernel`/`kernel_ascend`),
  `hicache_host_memory_mode` (`buffer_only` requires a storage backend) and
  `hicache_storage_extra_config` (a JSON-object string forwarded verbatim to the
  backend factory). All five emit through the manifest-presence gate, so lanes that
  predate the flags (0.5.19/0.5.21) warn-and-skip instead of spawning a dead flag.
- **llama.cpp FP8 KV cache (`cache_type = "f8_e4m3"`, pin-only).** Upstream's OCP-FP8 KV
  support (PR #28392) is now a first-class typed grade: accepted in the `cache_type`
  vocabulary, modeled as 1 byte/element in the memory planner (`kv_grade_rational`,
  `scale_kv_pair`), and gated twice at compile time - MLA/DeepSeek-class models drop the
  pin with a teaching warning (upstream excludes fp8 caches on that class), and engines
  whose probed `--cache-type-k` vocabulary lacks the grade drop it with an upgrade hint
  (manifest probe v4 mines the `allowed values:` row at registration; empty = fail-open).
  The automatic fit ladder never selects it until perplexity receipts land in
  `registry/kv-quant-quality.json` (turbo-grade precedent).
- **Tensor-split launch validation.** `split_mode = "tensor"` now refuses to compile with
  flash-attn off (upstream hard-errors `SPLIT_MODE_TENSOR requires flash_attn` at context
  init; FA "auto" does not self-promote for tensor mode) and promotes auto to on with a
  warning, before any child is spawned. Layer mode and the supervisor's auto tensor-split
  planning (layer-based) are untouched.
- **MLA-class KV symmetry gates.** Models carrying attention latents (qwen3.5's
  `key_length`/`value_length`, DeepSeek archs) get upstream's `type_k == type_v`
  requirement enforced at compile time: mixed K/V pins reconcile to the byte-heavier
  grade (or fall back to f16 with flash-attn off), and the fit ladder's differential
  q8_0/q4_0 rung is skipped in favor of symmetric quantization, each with a teaching
  warning - instead of the crash-at-context-init the raw flags would produce.
- **SGLang DSpark speculation.** `sglang.spec_algorithm = "dspark"` joins dflash/dspine
  as a draft-required typed lane (`--speculative-algorithm DSPARK` + draft path, steps
  and draft-token knobs); the lane capability probe gates it against the runtime's
  algorithm registry as usual. Single-process spawns - DSpark's disaggregated/context-
  parallel execution stays an upstream-only topology for now.

### Changed

- **Engine installs default to latest, no silent pins.** Unversioned `engine install` /
  `engine update` for the pip lanes (sglang, mlx, openaihost/litert, kokoro-onnx) now
  resolve PyPI's latest at install time, falling back to the lane's last-verified release
  only when the registry is unreachable or answers with an un-installable tag (warned,
  never silent). The version constants were renamed to `*_FALLBACK_VERSION` to say what
  they are; explicit `engine install <TAG>` pins are unchanged, and the boot smoke still
  verifies whatever arrived.

## [0.31.0] - 2026-11-10

### Added

- Kokoro lane scripts retrofit at spawn time: the lane-carried `kokoro_server.py` is
  compared against the embedded payload before every spawn and rewritten on drift,
  so binary upgrades fix stale lanes without a reinstall.
- Typed `CONFLICT` (409) error code + `generic_error_response` preserving the exact
  caller status for raw router paths - duplicate-key adds (and every 409) now answer
  with the typed body instead of collapsing to 500.
- Polish-audit sweep (36 findings, two read-only deep audits): kokoro lane hardening
  (speed guard 400s with named value, shared HTTP client, last_used refresh so the idle
  reaper cannot kill a child mid-synthesis, store-cached lane lookup off the TTS hot path,
  capabilities entry, graceful-shutdown reap), error-shape single-sourcing
  (lib.rs delegates to error_codes; images job rows nested), silent-failure sweeps
  (evict/pid-file/bus-publish/dir-ensure now warn or propagate), fail-closed piper
  voice-format guard for non-string versions, malformed-GGUF field reads return errors
  instead of panicking, `--slo-ms`/`--max` clap validation, fleet-join port validation,
  changelog installed-anchor tiebreak, spawn_blocking for batch file I/O, and a full
  regeneration of the fn-anchored config-code-paths doc refs (849 refs).

- `tune --spec-race --slo-ms <MS>`: SLO receipts next to tok/s in the spec-race lanes (llamacpp + sglang) - per-mode goodput (SLO-met req/s), attainment %, and p95/p99 request wall ms, from per-request latency tracking in the race driver. Measurement-only, adopts nothing; without the flag the race output is byte-identical to before.
- CI canary step: `SpeculativeAlgorithm` enum drift watch on sglang main (20-name snapshot) - files a deduped issue the moment upstream gains a speculative algorithm, with the adoption runbook (probe auto-discovers on lane update; user-drivable algos need a knob arm + catalog pair + spec-race receipts).
- **`blazar engine changelog --kind <lane>` advises before you update.** A read-only release-notes advisor: it fetches the GitHub releases between the lane's installed tag and upstream newest and prints each one's notes (tag, date, up to 8 trimmed lines), so an `engine update --check` "update available" can be judged before anything downloads. Lanes whose versions come from PyPI (sglang, mlx, openaihost) teach that instead - they have no GH release notes; llama.cpp's b-tags ship without notes, so a notes-less gap collapses to one summary line naming the build count and pointing at `--check`. Dual-tag lanes are handled honestly: whisper.cpp ships a `vX.Y.Z` marker beside the asset-bearing `bNNNN` of the same drop, and zero-asset marker releases are skipped - the advisor only counts releases an update could actually install (verified live against whisper.cpp's feed: `v1.9.5`/`b5454` are the same Oct-6 drop, and the b-tag walker was already picking the newest installable - the v-tags have carried no assets since v1.9.3).
- **Anthropic prompt-cache markers are a validated, documented contract.** `/v1/messages` and `/v1/messages/count_tokens` now validate `cache_control` hints at the plane edge: `{"type": "ephemeral"}` with optional `"ttl"` of `"5m"`/`"1h"` on system blocks, message content blocks, nested `tool_result` blocks, and tool definitions is accepted (local engines prefix-cache automatically, so the marker is a no-op whose effect already surfaces as `cache_read_input_tokens` in usage), while malformed markers fail with a `400` naming the offending JSON path - the same shape the upstream API returns - instead of being silently dropped by block translation. The OpenAI side's `prompt_cache_key` pass-through and the cached-token accounting (`prompt_tokens_details.cached_tokens`, per-model/key `cached_tokens` metrics) are now specified in one "Prompt caching" section in the API spec.
- **Piper voice pulls are pinned to a known-good voices-repo revision, with a fail-fast format guard.** Upstream retrained its entire voice corpus in place on 2026-11-09 (rhasspy/piper-voices commit `cf910fb59f1d`, "Retrain voices from the rdh and hifi_tts_92 bases"): the regenerated models speak piper 1.5.0's phoneme id map (166 entries + `vowel_clusters`), and the pinned 2023.11.14 engine aborts on them at the first sentence (`SIGABRT: Phonemes must be one codepoint` - caught live by a validation run whose fresh voice pull died mid-suite). Voice downloads now fetch from the last pre-retrain commit (`e7229f7d33a1`, byte-identical to every voice the engine was built against), making pulls deterministic against future corpus regens; and even if an incompatible voice slips through a stale mirror, the pull itself now reads `piper_version` from the config half and refuses with the engine-compatibility teaching instead of letting synthesis crash at request time. Only 1.0.x and 0.x configs pass (missing field = legacy = fine); anything unparsable fails closed. Voices contributed after the pin list in search but 404 on pull; the pin moves when the engine lane reaches a piper that speaks the 1.5 map (the active piper-tts rewrite tracks it).
- **Kokoro neural voices join the speech lane (`--kind kokoro`).** Kokoro-82M speech synthesis rides the same `/v1/audio/speech` surface as piper: a kokoro-onnx venv lane (pure pip - onnxruntime + bundled espeak-ng, CPU, cross-platform, ~0.4 GiB) plus the official ONNX voice model from thewh1teagle/kokoro-onnx releases (digest-verified, pinned `1.0` -> `model-files-v1.1`), installed with `blazar engine install 1.0 --kind kokoro` and managed like any lane (update/currency/doctor arms included; piper untouched). Voice names ARE the model field: `"model": "af_sarah"` synthesizes when the lane is installed (`af_*`/`am_*` grammar disambiguates from piper's `en_US-amy-medium` shape and store rows), `"model": "kokoro"` picks the `af_heart` default, and `/v1/audio/voices` grows a kokoro section enumerating the ~54-voice pack once a child is resident. The gateway owns the child lifecycle exactly like whisper: lazy spawn on first synthesis (model-resident HTTP shim, 24 kHz int16 WAV out), shared idle reaper under `whisper_idle_secs`, respawn on demand. Kokoro voices speak buffered WAV - streaming and mp3/opus/aac/flac requests are refused with a pointer at the piper voices that carry those formats, unknown voices teach the voices endpoint, and piper-only knobs (`speaker`, `noise_*`, `sentence_silence`) name their lane.
- **The model catalog tracks the late-2026 open-weight families.** Pull shortcuts for GLM-5.3 (+Flash), Kimi K3, DeepSeek V4.1-Flash-1017, the Gemma 4 band (12B/E4B/E2B/26B-A4B), and Qwen3.8-27B join the embedded catalog (all repos verified live on HF), and the speculative catalog gains two verified draft-simple pairs: gpt-oss-120b <- gpt-oss-20b and gemma-4-12b <- gemma-4-e2b (same family, same tokenizer - the same shape as the existing qwen3-8b <- qwen3-0.6b pairing). Auto spec-decode resolution stays first-match-wins, so the new pairs cannot hijack existing defaults; DFlash2 and MTP drafts stay out until an engine actually advertises them.
- **Tune probes refuse in under a second when a resident model holds the card.** The live tune surfaces (`--search` grid, `--slots`, `--ngram`, `--spec-race`, `--load`, `--cache-reuse`, `--moe-cache`, and the two-copy `--replicas` search) spawn real engine children; when another holder (a daemon's resident child, a foreign tenant) has already eaten the VRAM they need, those probes used to burn minutes inside readiness timeouts or deep OOM dumps with no hint of why - a full validate run hit exactly this when a concurrent sanity-check child held 5.8 GiB and the replica search spent its whole 180 s budget before bailing. A pre-flight now measures free VRAM, computes the per-child floor (weights + 1.5 GiB overhead for llama-server children, 2 GiB for the heavier sglang race lane - Blazar's own dense budget plus its minimum KV pool), multiplies by the co-resident child count (two for the replica run B), and fails fast with the numbers and the remedy (`blazar ps` lists holders; `blazar stop` or wait for the idle evict). Receipt-display flags (`--ctx`/`--spec` alone) spawn nothing and skip the guard; unmeasurable GPUs (AMD/Metal/CPU boxes) never refuse, and unknown model size fails open - same contract as the engine-update gate's pre-flight this mirrors.
- **A weekly CI canary watches for DSpine reaching upstream sglang.** `.github/workflows/sglang-upstream-watch.yml` fetches sglang main's `SpeculativeAlgorithm` registry every Monday: the day DSPINE appears there, it files a deduped issue carrying the zero-change story (the stock lane probe already discovers native algorithms; drop the plugin-lane docs once a release ships it), and a second check files an issue when Tencent/DSpine's own sglang pin moves past the documented 0.5.22 plugin lane (the venv-per-tag lanes rebase independently, no migration). Silent and green when nothing changed.
- **DSPINE on quantized targets teaches its `lm_head` requirement before the crash.** The DSpine drafter reads the target's output head directly and only accepts an unquantized bf16 row-contiguous head; a quantized target whose `quantization_config.modules_to_not_convert` omits `lm_head` dies at engine load with a bare ValueError. The profile compiler now reads the target's config at spawn time and teaches the exact remedy (add `"lm_head"` to `modules_to_not_convert`, force `--dtype bfloat16`) whenever a DSPINE engagement pairs with such a target - silent when the head is already excluded, the target is unquantized, or the config is unreadable (fail-open; the engine gate stays the loud backstop).
- **The sglang fit ladder's dense reserve is spec-aware, calibrated by direct-engine A/B.** A flat 2000 MiB dynamic-side reserve forced every spawn - dense ones included - below the engine's own viability floor on 8 GiB cards: a pinned dense qwen3-8b-awq clamped to 0.743, the engine refused ("minimum viable 0.772"), and the ladder's only escape was CPU offload (measured cost: 5.0 tok/s at 1 GiB offload, 2.33 at 5 GiB, versus 47 tok/s fully resident). Direct-engine runs on the same card bracketed the true dense dynamic floor (mem-fraction 0.80 with 1638 MiB dynamic served green, 0.85 with 1228 MiB OOM'd), so dense spawns now reserve 1750 MiB (8 GiB ceiling ~0.78, inside the proven viable window [0.772, 0.83]) while speculative spawns keep the original 2000 MiB + 256 MiB verify-chain posture untouched. The derive also charges a 256 MiB minimum KV pool now: the ctx-scaled estimate could promise a static side the engine refuses to boot with. Receipt: the same 8 GiB box serves dense qwen3-8b-awq through the gateway at 47.7 tok/s, zero offload - parity with the direct engine.

- **DSpine speculative decoding is a first-class mode, upstream-ready.** `spec = "dspine"` (and the `sglang.spec_algorithm = "dspine"` knob with `spec_draft_path`) now compiles to sglang's `--speculative-algorithm DSPINE` on every serving dialect, paired through the catalog with the `tencent/Qwen3-8B-DSpine-b16` drafter (`blazar pull` arms it; llamacpp lanes refuse the mode with a teaching lane-move error - DSpine drafts are safetensors, no GGUF engine serves them). Capability is probed, not assumed: sglang engine installs record the lane's live speculative vocabulary (`SpeculativeAlgorithm` enum + plugin-registry names) into the manifest's `spec_types`, and the profile compiler hard-errors when the requested algorithm is not registered on that lane - naming what the lane does support and how to get DSPINE - while empty vocabularies (legacy rows, healed at boot by the probe-version bump) keep the old flag-presence gating. Until upstream merges DSpine, a temporary plugin lane bridges the gap: `blazar engine install 0.5.22 --kind sglang --with "sglang-dspine @ git+https://github.com/tencent/dspine.git"` layers the plugin onto its own venv after the CUDA-compiler pin, with the bundled toolkit's nvcc on PATH so its kernels compile at install; `--with` is generic (any pip spec), sglang-lane-only, and drops away the day DSPINE ships natively - the same install without `--with` then serves it with zero Blazar changes.
- **Engine manifests self-heal their probe vocabulary.** Every stored manifest now carries a `probe_version` stamp, and the daemon boot refreshes rows captured by an older probe parser (detached, non-blocking) so a parser upgrade - like the dotted-flags fix - can never leave a real flag falsely refused by the strict argv gate. `blazar doctor` reports the state under `manifest vocab`; `blazar engine reprobe` remains the on-demand lane.
- **Voices cache is bounded.** The engine-voices listing cache now reclaims entries whose TTL lapsed (each fill prunes under the same write lock), so the map tracks only recently-served speech models instead of every model ever queried.
- **A model named like a piper voice no longer shadows it.** `/v1/audio/speech` refuses the collision with a teaching error (rename the row or pull under a different name) instead of silently routing the voice request to a same-named llama.cpp model.
- **`tune --moe-cache` failures carry the engine's own words.** A search arm that never became ready appends the last error lines from the child's stderr log ("engine said: ..."), so GPU preconditions and load failures are visible at the CLI instead of hidden in a log file.
- **Framework rejections speak the blazar error envelope.** Axum's own 405/415 replies (empty bodies, no teaching) are now enriched by a response layer: a 405 with an empty body gets the `METHOD_NOT_ALLOWED` envelope with the `Allow` header preserved, and a 415 replying as non-JSON gets `UNSUPPORTED_MEDIA_TYPE` with a send-JSON teaching line. Handler-produced JSON errors pass through untouched, and auth still answers before method/content-type checks (401 precedes 405/415 by design). The stable error catalog gains `FORBIDDEN` (generic 403s no longer collapse to `INTERNAL`), plus the two new codes above - `docs/error-codes.md` updated in lockstep (drift-pinned by test).
- **Honest timings on venv lanes, honest end on killed streams.** Non-stream chats through engines that emit no timing fields (litert, sglang) now report a wall-clock `total_duration` instead of a bare 0 (child-reported sums still win; a zero-seeded field is treated as unset; cache hits stay 0 because no child ran). When a stream dies mid-flight, the final NDJSON frame now says `done_reason: "error"` after the `stream_truncated` sentinel instead of a lying `stop`.
- **Queue admission race closed.** A permit granted in the same microsecond as a waiter's timeout no longer times out - the timeout path re-checks the admission channel before giving up (100-iteration statistical pin).
- **`blazar tune <model> --moe-cache` measures the llama.cpp #30966 cache grid live.** The probe spawns the real llama-server once per grid point - a no-cache baseline, then every `--moe-cache-mib` x `--moe-cache-cpu-share` combination - and reports single-client decode tok/s in an upstream-style table. A winner is adopted as per-model `moe_cache_mib` + `moe_cache_cpu_share` overrides only when it beats the no-cache baseline by more than 5% (the same noise gate the spec-race probe uses); otherwise the cache stays off with a clear keep-off line. Guards refuse before any spawn: an engine without both flags gets an update hint, and dense models (`expert_count` absent or 1) get a teaching bail - the cache only routes MoE experts. `blazar doctor` gains a matching "moe cache" row (knobs set but engine lacks the flags / model looks dense / untuned MoE models get a one-line pointer at the probe), and the `moe_cache_cpu_share` doc now points at `LLAMA_MOE_CACHE_TRACE` under `[engine_env]` for the upstream offline simulator.
- **RPC fleet is now automatic end to end.** A Wi-Fi box running blazar can join another daemon's serving fleet with zero manual steps: `fleet_contribute_join = "http://gateway:port"` in config makes `blazar serve` spawn and supervise its own `rpc worker --join` child at boot (respawn with capped backoff, dies with the daemon, token inherited from `BLAZAR_FLEET_TOKEN`); the worker auto-binds `0.0.0.0` when the joined gateway is on another machine (loopback stays the default for local/standalone use, an explicit `--host` always wins) and announces its LAN-reachable address; `blazar rpc install --join <base>` wraps the join in a systemd user unit (host/device/port pinned into the unit). Dedicated llamacpp spawns now merge announced fleet workers only when they are needed - configured via `rpc_servers` or when the model does not fit the local budget - so a joined fleet never adds per-token LAN hops to models that fit at home; router mode keeps merging unconditionally (its capacity IS the fleet). Peers that announce without a fleet token to a non-loopback gateway are refused with a teaching error (`fleet_token` on the gateway or `BLAZAR_FLEET_TOKEN` on the worker).

### Fixed

- **The completeness gates' own registry caught up with the fleet, MoE, and tune surfaces.** The validation harness's bidirectional completeness gates (command leaves, knob manifests, flag maps) were added after the fleet and MoE-cache waves landed, and correctly refused to pass: `rpc install` had no command-registry row, `moe_cache_cpu_share` was missing from the knob manifest (poisoning the shared manifest verdict that 120 knob-coverage rows ride on), and `tune --moe-cache` had no flag-map entry. All three rows landed: `rpc.install` carries a real refusal lane (an unreachable join base must teach "no daemon", not write a unit - the unit text itself stays pinned Rust-side), the MoE CPU-share knob joins the manifest and the full-manifest boot with a benign 0.5, and the tune flag maps to a documented boundary row (the grid probe is spawn-heavy and MoE-gated by design; adopted-knob argv is pinned in the knobs_argv phase).
- **Dotted flag names survive the help probe, and stale manifests heal in place.** The manifest probe's charset accepted only `[a-z0-9_-]`, so real advertised flags with dots in the name - llama.cpp's `--fim-qwen-1.5b-default` - were silently dropped from the stored vocabulary while `-----` help separators were captured as flags (strip two dashes, the rest passes the old charset). The strict extra_args gate then refused a flag the engine actually ships ("does not support: --fim-qwen-1.5b-default"). The charset now keeps dots, rejects all-dash tokens, and `blazar engine reprobe [tag]` re-probes stored manifest(s) in place (flags/spec-types/devices only - provenance, trust and architectures preserved) so existing installs heal without a re-download; restart the daemon afterwards so the live gate sees the refreshed vocabulary. Probed on a live store: both llamacpp lanes gained the dotted flag and dropped the separator noise, and a 17-binary sweep confirmed no other lane was affected.
- **4xx responses now leave a teaching excerpt in the access log.** The gateway logged request identity and outcome but never the body, so a refusing gate's explanatory message (the very text that teaches the fix) existed only on the wire. Small non-2xx bodies (size-hint-announced, ≤ 8 KiB) are buffered once, a 300-char excerpt rides the log line as an `err` field, and the response is rebuilt from the same bytes - clients see byte-identical bodies; unknown-size or over-cap streams and every 2xx pass through untouched. `scripts/validate.py` mirrors this on the harness side: the last 4xx body is kept and printed with any failed check, so a full-run flake now names its own refusing gate instead of surfacing as a bare timeout.
- **`validate.py` waits for a crashed engine the way the daemon recovers it.** `wait_loaded` polled the roster passively, but the daemon respawns a crashed engine child lazily on the next request - so a crash mid-validation burned the whole timeout waiting for a respawn that never came. The wait now sends a 1-token probe request every 10s (first probe at +10s, so healthy loads never pay it) to trigger the respawn, keeping failure diagnosis inside the run that caused it.

- **sd.cpp channel walk reaches the host-compatible release behind any builder-distro episode.** The walk capped itself at 12 releases (`SDCPP_WALKBACK_DEPTH`), sized when upstream's gated run was 9 long - then upstream moved its Linux prebuilts to Ubuntu 26.04 and shipped 16 consecutive gated releases in six days, leaving the host-compatible master-1043 (built on 24.04, six days old) permanently one step beyond the cap while the gap grew with every release. The anti-stale bound is now an AGE, not a count: releases younger than `SDCPP_WALKBACK_MAX_AGE_SECS` (180 days) are examined newest-first (defensively capped at 100 examined releases), timestamp-less listing rows stay eligible, and the listing fetch grew to `per_page=100` so the window cannot outgrow the fetched page. The no-install error now teaches the real bound ("within the last 180 days of releases") instead of an internal depth.
- **llamacpp update no longer announces an install it is about to skip.** The CLI printed its "installing upstream engine bNNNN" heads-up before the runtime's same-build idempotency check ran, so a current install reported "installing upstream engine b12202" one line above "already active - nothing new installed". The heads-up now prints only when a download will actually happen (explicit tag pins keep it - a same-tag pin means "reinstall"), the build-number compare (`same_build`) matches the runtime's lane-suffix handling (`b12202-cuda` vs `b12202`), and the "(see the warning above for lane options)" pointer is scoped to the path that actually warns (a skipped different target).
- **Installs re-resolve their release through the per-tag API before downloading.** The paginated GitHub listing has served asset lists that contradicted the per-tag endpoint (observed live 2026-11-08 during the sd.cpp builder-distro diagnosis: stale mirror rows vs authoritative per-tag answers), and an install eats whatever asset list it is handed. The llama.cpp Latest channel and the sd.cpp channel walk - the two lanes that installed straight from listing data - now re-resolve their chosen tag per-tag before the download (the shape the whisper, piper, and llama.cpp Stable lanes already used); verdict/read paths stay on the cheap listing, a failed re-resolve degrades to the listing row with a warning (download + digest + probe still validate), and an sd.cpp candidate whose authoritative assets no longer clear the host gate is demoted with a teaching line while the walk continues instead of dying on one stale row.
- **`engine update all` walks every installed lane.** The walk list hardcoded six engine kinds while the dispatcher had arms for all eight, so installed piper and openaihost lanes were silently skipped and the summary reported `6 lane(s) walked, 0 failed` as if nothing was amiss. The list now derives from a new exhaustive `EngineKind::ALL` const (declaration order, unit-pinned for no-duplicates and `as_str` agreement, sorted lazy lanes last), so a future engine kind is a compile error in the walk instead of a silent omission.
- **`doctor versions` reconciles each lane against its own upstream.** The installed-row dispatcher routed every kind without an explicit arm into the llama.cpp b-build reconciler, so the litert row reported `update available: b12189` (a llama.cpp tag) while `engine update --kind openaihost` correctly said `litert-lm 0.19.1 is current` - and piper had the same wrong-channel warn. Two lane-honest probes join the sglang/mlx shape: `live_litert_currency` (PyPI latest + version-tuple ordering, with an honest unparsable-version branch) and `live_piper_currency` (asset-gated latest release + piper tag ordering). Doctor and the update lane now agree on every kind.
- **sd.cpp skip teaching is one line, and stops growing.** Upstream's prebuilts moved to a newer Ubuntu than many hosts can load, and the channel walk taught one line per skipped release - nine lines per run on an Ubuntu-24.04-generation host, gaining one more per upstream release, forever. The walk now rolls consecutive same-distro gated releases into a single entry (`master-1053-5a1ba5d + 8 more releases: prebuilts target Ubuntu 26.04 (newer than this host)`); differing distro sets and no-prebuilt releases keep their own lines, and every consumer (update lane, doctor, engine-list hints) inherits the rollup from the single producer.
- **Engine-kind enumerations stopped drifting in user-facing docs.** `engine use --kind` offered three kinds while the handler accepted all eight; README and the engines guide said "seven engines" with no LiteRT-LM row. The help text, no-args error, README table, and engines guide now cover all eight lanes, including the `.litertlm` bundle clause for `engine use`.
- **Serving succession covers the venv text lanes it was written for.** The boot-time active-engine heal ranked llama.cpp first, mistral.rs/sglang second, and everything else never - a tier list authored when the kind set was five, silently inherited by the two text-serving venv lanes that joined later (mlx, litert): on a box whose llama.cpp/mistral.rs/sglang rows were pruned, the heal refused to promote a perfectly good litert or mlx engine, leaving the box with no active serving row. The tier now rests on a named, compile-forced predicate (`EngineKind::is_venv_serving_lane`, unit-pinned against the kind list): native llama.cpp lane first, then every venv text lane newest-wins, non-text lanes (whisper, piper, sd.cpp) never. The v14 migration's repair keeps mirroring the same tier, and an active litert/mlx row was already a healthy slot-holder - only succession was drifted. Alongside, the unauthenticated-child warning stops prescribing `engine update` for the litert lane (an update can never add an auth flag litert-lm does not ship) and teaches the loopback-only truth, mirroring the sd.cpp wording.

### Fixed

- **SGLang lane admission is measured from the installed lane, not a snapshot in the source.** A torchao-quantized safetensors dir was refused with a message claiming the lane was "0.5.21" (the hardcoded const vintage) supporting 28 methods, advising a re-quantization (`blazar fit`) that command cannot perform - while the installed 0.5.23 lane actually registers 29 methods at runtime (its registry appends entries beyond the source literal, so even a fresh source read of the engine drifts). The lane probe now records the live registry: `probe_sglang` asks the venv's own `BASE_QUANTIZATION_METHODS` (strict third probe - junk, non-list, or empty output fails the probe like the zero-flags check) and persists it as `Manifest.quant_methods` (serde-defaulted, so older manifests fall back to the refreshed const snapshot). The admission gate, the explain card, and the pull-time warning all read those `SglangLaneFacts` (version + methods), so the refusal names the real version, the real method list, and an honest remedy - pull a quant the lane reads (`blazar fit <repo>` previews the repo's variants) or serve on a lane that reads the format. Alongside, three honesty gaps in the same chain: the REPL banner states an admission refusal before the first keystroke (the explain card's new `admission.load` verdict, instead of discarding the warm probe's verdict until the first turn 400s), a pulled safetensors dir no installed SGLang lane can load warns in the pull banner (mirroring the GGUF health-warning plumbing; silent when any lane loads it, when no SGLang lane is installed, and for MLX repos), and safetensors rows stopped storing two lies - `quant: "BF16"` for torchao dirs whose bits sit deeper than the config reader looks (the label now names the quant method) and `params: Some(0.0)` when the estimate yields zero (absent, not zero-billion).
- **Existing SGLang lanes adopt the probed registry on boot.** The manifest probe only runs at install time, so a lane installed before the probe existed would carry no `quant_methods` forever - its admission gate reading the const snapshot exactly when the snapshot is oldest. `blazar serve` now spawns a detached backfill (bounded to SGLang rows whose manifest lacks the field): it reuses the install-time probe against the lane's own venv and rewrites the manifest in place, leaving loadable lanes untouched and degrading to a warning (gate stays on the const snapshot) when the probe fails.
- **A pull's quant tag means what the user typed.** `parse_pull_target` default-filled an absent tag with `Q4_K_M`, so the safetensors gate could not tell `Qwen/Qwen3-8B-AWQ` (plain pull, gate correctly silent) from `Qwen/Qwen3-8B-AWQ:Q4_K_M` (an explicit ask for a quant that safetensors repo does not ship) - the explicit ask slipped past the gate. `PullTarget.quant` is now `Option<String>`: only an explicitly typed `:TAG` is judged (the GGUF lane applies its default where a slot is genuinely required, so plain GGUF pulls are unchanged), and the refusal names the GGUF mirror repo that carries the quant.
- **Load-failures cached by the spawn dedup keep their error class.** The load-dedup cache stringified `SupervisionError`s into the shared wait-result (`Result<EngineRef, String>`), so the second waiter's `clone_load_result` re-wrapped every cached failure as `Internal` - an admission refusal that correctly 400'd the first request answered the coalesced second request as a 500 with a bogus `(from <model>)` suffix. The cache now stores `Arc<SupervisionError>` (new exhaustive `clone_err` keeps every variant pickable, so a future variant is a compile error here), `clone_load_result` preserves the variant - only genuine `Internal` failures keep the waiter attribution - and a dropped loader future reports "load cancelled before completion" as the Internal it is.

### Added

- **The openaihost lane is registered, certified, and benchmarked like every other lane.** The knob registry gains an `openaihost` lane (`--host`/`--port`), pinned by a unit test against the live `OpenAiHostEngine::build_argv` emission for the supervisor's real spawn shape so the registry cannot drift from the launch grammar; `scripts/first_class_flags.json` is regenerated from that emission. `scripts/engine_coverage.py` certifies the lane - the fixture matches the stored litert manifest, the four child-only flags (`--config`, `--cors-origin`, `--verbose`, `--help`) each carry a not-applicable reason, and `--host`/`--port` ride the composed argv - rendering into `docs/engine-coverage.md`. `scripts/bench_matrix.py` runs the lane end to end (direct venv `litert-lm serve` on a free port, gateway cells through the shared `_openaihost` child, honest feature caps) and `bench_charts.py` labels it LiteRT-LM.
- **Benchmark harness honesty for mixed-format stores.** `.litertlm` rows no longer leak into the GGUF model pool (a third bundle pool feeds openaihost sweeps, and a GGUF-less box defaults to it); piper media cells stamp the real store tag instead of a literal `piper`, and the lane gains a `load_engines` branch so it counts as benchable; the engine inventory stamps at end-of-campaign from the lanes that actually ran, with per-lane notes explaining format sweeps (a `.litertlm` campaign names the GGUF/safetensors lanes and how to rerun them); and every generated `benchmark.md` gains an Engine coverage table.
- **Doctor warns when stray vision projectors sit beside text GGUFs.** Raw `mistralrs serve` (v0.9.5+) scans the model directory and auto-pairs any `mmproj*.gguf` sidecar with a text GGUF, then refuses the pairing (`multimodal GGUF architecture ... not supported by the native multimodal loader`) - so one stray projector file breaks every direct mistral.rs run against the models in that directory. The new `mmproj pairing` check aggregates the strays into a single warn with the fix (move the sidecar; serving through Blazar is unaffected because the gateway stages models in isolation) and stays silent when the sidecar is the row's own intended vision pair or no mistral.rs lane is installed.

### Changed

- **Engine-kind catch-all matches are compile-forced.** Three shipped bugs shared one root cause: a `match` over `EngineKind` whose `_` arm silently aliased one specific lane's behavior, so newer kinds rode the wrong reconciler. Every such site (the doctor installed-row dispatcher, the not-installed latest-tag probe, the lazy-lane pin command, the audio-lane surface hint) now enumerates all kinds explicitly - genuinely-unreachable arms carry `unreachable!` with the invariant named - so adding an engine kind is a compile error at exactly the places where it previously shipped silently wrong. Matches whose `_` is a real shared default (draft-lane grouping, serving-rank closures, probe-status ceilings) keep their grouping with the contract documented.

## [0.30.1] - 2026-11-07

### Fixed

- **sysinfo rides 0.40 again - the glibc floor was a feature problem, not a version problem.** The 0.39 pin existed because sysinfo 0.40 calls `statx` (glibc >= 2.28), which the aarch64-linux-gnu release lane's cross image (glibc 2.23 baseline) cannot link. Root cause: that `statx` ref lives in sysinfo's `gpu` feature - a default feature Blazar never asked for (it reads only the memory/cpu snapshot and the mount table). The dependency is now declared `default-features = false, features = ["system", "disk"]`, the pin is gone, and the call sites return to the honest 0.40 fallible shapes (memory guard and disk probes answer `None` on a refused snapshot, the hardware census degrades to conservative defaults with a warning). Link-floor proof before release: an `nm -u` audit of the feature-trimmed 0.40.1 aarch64 rlib shows zero `statx` refs and a plain-C undefined-symbol delta vs 0.39.6 of exactly `memcpy`, `open`, `openat`, `readlinkat` - all glibc-ancient - so the old-distro compatibility floor is preserved by construction, not by pin.

## [0.30.0] - 2026-11-06

### Added

- **`blazar pull --max-download-mbps`: a one-shot download cap.** Surfaces the existing `download_speed_limit_mb` machinery (config key, `BLAZAR_DOWNLOAD_SPEED_LIMIT_MB` env, chunk-loop throttle shared across parallel connections - and across engine downloads) at the pull command itself: pass a cap for this invocation only, `0` lifts it, the flag beats the config value, and every connection the pull opens is paced. Invalid values teach (`must be a finite number >= 0 (0 = unlimited)`) before any network traffic; the log names the cap when it engages (`download speed-capped ... limit_mb=1`). Live pacing receipt on a 28 MiB pull: 31.6 s capped at 1 MB/s vs 4.6 s uncapped (receipts: `bench-artifacts/20261102-universal-coverage/wc-download-cap-receipts.json`).
- **SigLIP rides the in-process candle lane.** `SiglipModel` rows (for example `blazar pull google/siglip-base-patch16-224`, newly cataloged under the `clip` class) embed images through `/v1/embeddings` exactly like CLIP rows: the config reader translates HF's sparse `config.json` - google's ships only `patch_size` and a few dims - leaning on candle's serde defaults (which mirror HF's), with every `hidden_act` spelling mapped to candle's lowercase serde names and unknown activations refused rather than silently swapped. Preprocessing reuses the CLIP path (SigLIP's mean 0.5 / std 0.5 processor is exactly the `[-1,1]` affine). Dispatch is model-aware end to end: named SigLIP rows take the siglip lane, named CLIP rows keep theirs, model-less requests prefer a sole CLIP row and fall back to a sole SigLIP row, and the spawn gate now teaches `SigLIP image-embedding model - no chat engine serves it` instead of letting a chat engine crash on the weights (live receipt: text-part request was a 502 sglang crash, is now a 400 with the pull command). Live on b12072: 768-d unit-norm image embeddings through the gateway; CLIP 512-d regression unchanged; receipts in `bench-artifacts/20261102-universal-coverage/wd-siglip-live-receipts.json`.
- **Media-lane performance receipts: the first measured envelope for every non-text lane.** `scripts/bench_media.py` (stdlib-only harness: warmup before timing, concurrency ladders, VRAM watermark sampling, append-only JSONL receipts + per-lane CSV, direct-engine baselines wired from each store row's own component set) banks nine batteries in `bench-artifacts/20261103-media-lanes/` with a full REPORT.md: bert text embeddings through the gateway 80.7 req/s at C=1 scaling to 126.4 at C=8 where a bare llama-server flatlines near 71 (gateway overhead within noise); the in-process candle CLIP CPU lane's honest serialized ceiling at 0.556 req/s; child-served multimodal embeddings (qwen3vl, content-array shape) at 6.68 req/s; piper speech at 12.0x realtime; engine speech at 38.7x realtime (vs 9.8x for a CPU-pinned direct baseline - a placement-policy receipt, asymmetry documented); qwen-image-2.1 renders seed-deterministic across 15 gateway reps (byte-identical PNGs), 46.0 s mean vs 39.7 s direct (+16%, the cost of the conservative offload profile on an 8 GiB card, not proxy overhead); wan2.1 1 s clips at ~35 s. Two harness lessons encoded: image `--direct` runs exclusive after diagnosing silent child death when two 11.6 GiB diffusion children co-reside, and every failed run stays in the receipts with its environment block.
- **`blazar engine delta`: the post-update absorption checklist.** After `engine update`, one read answers "what did the new build bring?": architectures gained or dropped, new server flags, new speculative-decoding types - a set-diff of the two rows' mined manifests (pure store lookup, no binary probing). Defaults to the active llama.cpp row vs the newest other installed llama.cpp row; an explicit tag compares that row; `--json` emits one object. Honest teachings instead of guesses: single-row installs, unknown tags, and tags that belong to other engine lanes (the kind is named). Live receipts: `bench-artifacts/20261102-universal-coverage/wa2-engine-delta-receipts.json`. Catalog grows two verified entries alongside: `clover-35b-a3b` (Clover MoE, landed upstream in b12069+; Diffuspace mirror is the only ungated Q4_K_M hosting) and `embeddinggemma-2` (class embeddings; multimodal gemma-embedding2 arch + mmproj - text rides the child embeddings lane, images the content-array path).
- **Engine voice packs surface: `/v1/audio/voices` lists what resident speech children actually offer.** Speech-capable llama.cpp children that bake predefined voices into their mmproj (kyutai pocket-tts per upstream #31429) now appear in a new `engines[]` section of `/v1/audio/voices`: the gateway asks each resident child's `GET /props` for its `voices` list (600 s TTL cache, sdcpp-capabilities pattern), normalizes defensively (string arrays and `{id,name}` objects), boots nothing, and answers an honest empty list when no speech child is up - probe failures log and retry on the next warmed call. The engine speech-lane teaching in `/v1/audio/capabilities` now points voice selection at the voices endpoint. Companion engine-fit fix: `pockettts` joins `speech_generation_arch`, so a pocket-tts `@vision` spawn never emits the `--embeddings` parity arm that segfaults speech-generation models. Validated live on the current engine through the gateway with a self-converted pocket-tts pair (159 MB model + 53 MB mmproj carrying all 27 English voices): default and named-voice synthesis, the 27-voice `engines[]` listing, cache-hit path, piper list regression, and the honest-empty pre-boot state (receipts: `bench-artifacts/20261102-universal-coverage/wa1-live-receipts.json`, `wa1-default.wav`, `wa1-giovanni.wav`). No llama.cpp-format pocket-tts GGUF is hosted anywhere yet - the conversion recipe (two `convert_hf_to_gguf.py` runs, second with `--mmproj` and a distinct `--outfile`) is recorded in the multi-axis research doc until a hosted artifact exists.
- **Multimodal embeddings live end to end: the OpenRouter content-array shape is first-class.** With the engine update past b12020, image parts on `/v1/embeddings` work through the gateway - in the shape llama-server actually accepts (`input: [{"content": [parts]}]`, the OpenRouter form; the direct `{type: image_url}` element remains an honest child 400). One real gap hid behind that shape: the gateway's vision scanners read `input` elements directly, so a content-array embedding request spawned the child without its mmproj and the child refused the very request that asked for vision. All three body scanners now unwrap `input[i].content` - `body_needs_vision` (projector-aware spawn), `req_has_image_input` (routing signal), and the candle CLIP item parser (which gains a clear text-part teaching alongside the existing string teaching). Live receipts on the current engine: VLM image embedding 200 at dim 4096 unit-norm (6.3 s cold spawn, 0.1 s warm), mixed text+image 200, CLIP candle serves both shapes at 512-d, bert text 384-d unchanged (receipts: `bench-artifacts/20261102-universal-coverage/g2b-live-receipts.json`).
- **Remaining-family curation: 24 -> 39 diffusion families, every sd.cpp class pull-and-boot.** Fifteen families enter the FAMILIES table, each paired from its upstream `docs/<family>.md` command and verified file-by-file against the HF repo listing: Anima (first sub-1B-LLM pairing, Qwen3-0.6B encoder), Boogu-Image, ERNIE-Image, LLaDA-Image (first `--embeddings-connectors` component + lowercase GGUF quant tokens), LongCat-Image, LTX-2.3 and LTX-2.5 (Vid with stereo audio VAEs; 2.5 pairs a gated safetensors gemma-4 encoder with embedded projection), Mage-Flow, MiniT2I (first encoder-only family: pixel-space DiT + exact-path flan-t5-large, no VAE), Ovis-Image, Z-Image L2P (pixel-space, no VAE), HunyuanVideo 1.5 (canonical Comfy repackaged repo; qwen2.5-vl fp8 encoder + ByT5 GlyphXL on the t5xxl flag), Lingbot Video (dense 1.3B + byte-reused wan VAE/Qwen3-VL-4B set), SSD-1B and Segmind Vega (A1111 full checkpoints, zero components). The sdcpp spawn gate was root-cause-fixed alongside: it mandated a `--vae`/`--model` flag per component set, which falsely refused the encoder-only and pixel-space shapes - it now accepts any non-empty family shape and keeps only the empty-set refusal and per-file existence checks. Deferred with evidence: PiD (`.pth` + value-taking `--vae-format` flag, not expressible as a flag+file component), SeFi (org-gated family + no ungated hosting for its qwen3-vl-2b encoder), SenseNova (8-shard + tokenizer-directory contract), tiny-SD class (need offline diffusers prep; concedo sdxs GGUFs remain exact-file pullable). Live-validated end to end on 8 GB VRAM: `blazar pull MiniT2I/MiniT2I` rendered a 512x512 PNG in 7 s through `/v1/images/generations`, `blazar pull robbyant/lingbot-video-dense-1.3b` rendered a 256x256 webm in 33 s through `/v1/videos/generations` (overcommit lever taught by the VRAM gate first) - receipts: `bench-artifacts/20261102-universal-coverage/g3c-live-receipts.json`.
- **Ollama-export rename steering: `glmocr`/`ggmlc` pulls land bootable models.** Those two arch tokens exist only in ollama's export tooling - the official GGUFs export under native arches llama-server already loads (range-request probes: ggml-org/GLM-OCR-GGUF is `glm4` + a standard clip mmproj; ggml-org/Laya-GGUF is `modern-bert`). Both pull lanes now steer at their choke points, on the already-present arm as well as the fresh-download arm: a rename pull aborts with teaching naming the official repo (`blazar pull glm-ocr` / `blazar pull laya`), downloaded files are cleaned up, and no dead row lands; the registry lane unlinks its ollama-store hardlink without touching the original blob. The catalog carries `glm-ocr -> ggml-org/GLM-OCR-GGUF`, whose happy-path pull lands arch `glm4` (Q8_0) with the mmproj auto-attached. Live-validated on all four steering arms plus the gateway OCR receipt - exact transcript of a rendered-text PNG through `/v1/chat/completions` in 2.5 s on the 8 GB card (receipts: `bench-artifacts/20261102-universal-coverage/g4-steering-live-receipts.json`, `g4-ocr-gateway-receipt.json`).
- **Config-driven CLIP lane: any CLIP tower loads from its own `config.json`.** The in-process candle image-embedding lane no longer hardcodes the ViT-B/32 layout: each row's `vision_config`/`text_config` are translated into candle's `ClipConfig`, so ViT-B/16, ViT-L/14 and any other CLIP size load through the same code path and preprocess at the model's own `image_size` (224/336/...). Rows without a `config.json` (legacy stubs) fall back to the ViT-B/32 preset with the assumption named in any load error, so a mismatch is never mis-attributed to the weights; `hidden_act` values candle's CLIP tower cannot compute (anything but `quick_gelu`) refuse with teaching instead of silently loading a different gelu. SigLIP remains a separate architecture and rides the multimodal child-forwarding path. Live-validated: `openai/clip-vit-large-patch14` pulled (1.6 GiB F32) and served a 768-d unit-norm image embedding through `/v1/embeddings` in 21.7 s CPU cold - previously "expected ViT-B/32 layout" - with the ViT-B/32 regression unchanged at 512-d (receipts: `bench-artifacts/20261102-universal-coverage/g6-live-receipts.json`).
- **Engine speech lane: llama.cpp native `/tts` on `/v1/audio/speech`.** A request whose `model` resolves to a store row on the llamacpp lane now synthesizes through the child's native `/tts` endpoint (Qwen3-TTS class checkpoints with their audio-codec mmproj sidecar auto-attached at pull), while piper voice-ids keep the existing piper paths unchanged. The engine lane reuses the speech egress family end to end - `wav` (default), `pcm`/`pcm16` (raw s16le + `x-blazar-pcm-format` header), `mp3`/`opus`/`aac`/`flac` (ffmpeg transcode) - with -1 dBFS peak limiting, child-response RIFF validation, and honest teachings for `stream` (piper-only), piper-native knobs (`speed`/`speaker`/`noise_*`/`sentence_silence`), non-speech rows (audio-codec sidecar teaching), and modality-cache misses. `/v1/audio/capabilities` advertises both lanes. Live-validated on qwen3-tts-12hz-1.7b-base Q4_K_M (receipts: `bench-artifacts/20261102-universal-coverage/`).
- **Engine ASR lane: llama.cpp native `/v1/audio/transcriptions` on audio-tower rows.** A transcription/translation request whose `model` field resolves to a store row on the llamacpp lane now rides the child's own `/v1/audio/transcriptions` endpoint (mtmd audio tower): the gateway rebuilds the multipart from the whitelisted field set, spawns the sidecar-attached `@vision` instance (the mmproj is the audio tower), and normalizes the child's buffered `{"type":"transcript.text.done"}` event to the OpenAI `{"text": ...}` shape - a body that already carries `text` passes through byte-unchanged. Buffered-only by engine design: `stream`/`async`, `timestamp_granularities`, and diarization teach with both remedies (engine lane vs the whisper.cpp lane), and rows without a sidecar get the `blazar mmproj` teaching. Transcript quality is a model+tower property, honestly so: conversational audio towers answer conversationally on this endpoint (observed live with Voxtral-Mini Q4_K_M), whisper-encoder-class towers are its designed target - in the same live battery the whisper.cpp lane transcribed the identical WAV exactly. Remote intent and the whisper.cpp local lane are untouched (whisper size names never resolve to store rows). Live receipts: `bench-artifacts/20261102-universal-coverage/g5-live-receipts.json`.
- **Multimodal embeddings dispatch is model-aware.** `/v1/embeddings` requests carrying image (or audio) parts now route by target row: dedicated CLIPModel rows keep the in-process candle lane (512-d fast path, unchanged), while every other row - VLM checkpoints with an mmproj projector, embedding bert rows, unresolvable names, remote intents - falls through to the proxy path with its vision-aware admission and byte-faithful child forwarding. Previously the gateway refused any non-CLIP target on image input ("no CLIP model named ..."); now VLM rows reach the child's own `/v1/embeddings` surface (honest projector teachings, honest engine answers). Live-validated on qwen3vl-8b-instruct with mmproj: the gateway spawns the @vision lane and forwards image/audio parts; llama.cpp b12020 itself rejects multimodal input parts on embeddings (a master-branch feature), so the child's 400 passes through verbatim until an engine rev ships it - zero gateway changes needed then. Receipts: `bench-artifacts/20261102-universal-coverage/`.
- **Deferred-family curation: Wan 2.2 and PixArt land; 20 -> 24 families.** The three families held back from the first curation wave are now pull-and-boot, using the GGUF ecosystem instead of new pull machinery. Wan 2.2 TI2V-5B enters as a single-DiT GGUF lane (root one-file-per-quant repo, `Wan2.2_VAE` + umt5 byte-reuse); Wan 2.2 T2V-A14B enters as the first dual-DiT MoE family - the LowNoise expert is pinned as the standalone main (the Low/HighNoise directories ship byte-identical per-quant sizes, so largest-wins could never choose a role) with the HighNoise expert attached as an exact-path `--high-noise-diffusion-model` component, deliberately without a quant fallback; `blazar pull QuantStack/Wan2.2-T2V-A14B-GGUF` (bare) resolves the whole Q2_K pair plus VAE plus byte-reused umt5 in one command. PixArt-Sigma and PixArt-alpha pair their 2.4 GiB DiT with the GGUF T5-XXL encoder already used by the FLUX.1 lane - the upstream 19 GiB sharded safetensors text encoder is sidestepped - and each carries its own VAE (the docs warn the latent spaces differ). Ideogram4 stays uncurated with sharpened evidence: its upstream recipe requires an offline fp8->bf16 python conversion of two transformers before any engine sees the weights. Live-validated end to end on 8 GB VRAM: TI2V-5B rendered a 320x320 webm through `/v1/videos/generations` in 213 s, A14B (overcommit + offload) a 256x256 webm in 146 s, PixArt-Sigma a 512x512 PNG through `/v1/images/generations` in 23 s - the GGUF-T5 pairing assumption is proven, not assumed (receipts: `bench-artifacts/20261102-universal-coverage/g3b-live-receipts.json`).
- **Diffusion family curation: 8 -> 20 families, with a standalone/GGUF housing split.** The FAMILIES table gains twelve upstream sd.cpp families, each paired from its upstream `docs/<family>.md` command and verified file-by-file against the HF repo listing: Qwen-Image-Edit (own entry, rides the v1 VAE/LLM bytes plus an optional mmproj for the edit surface), SD 3.5 (large+medium standalone checkpoints + clip_g/clip_l/t5xxl from the ungated fp8 text-encoder repo), FLUX.3 Klein (GGUF DiT + ungated FLUX.2 VAE copy + Qwen3-VL-4B), MiniMax-H3 (first Vid family with a stereo `--audio-vae` component), MOSS-Image (5B DiT + FLUX.2 VAE + Qwen3.5-9B LLM + `--tokenizer`), Krea 2, Iris 3B (pixel-space, no VAE), Lens (gpt-oss-20b text encoder), Fibo 2.0, Ming-Image (safetensors LLM encoder), HiDream-O1 (pure standalone). Family tokens that would mis-match stay excluded: PixArt (sharded T5 encoder), Wan 2.2 (dual-DiT MoE contract), Ideogram4 (manual fp8 conversion) - pulled with the existing teaching warning naming the supported set. Pulls also now classify standalone-capable families by housing: a repo hosting the pinned checkpoint rides the standalone lane as before, while DiT GGUF mirrors of the same family (MOSS-Image, SD 3.5) fall through to the GGUF lane where the identical component set attaches - previously such mirrors were rejected as "hosts none of the checkpoint files". Live-validated end to end: `blazar pull leejet/MOSS-Image-Base-GGUF:Q4_K` fetched the DiT plus `--vae`/`--llm`/`--tokenizer` components (Q4_K_M fallback on the LLM) and rendered a 512x512 PNG through `/v1/images/generations` in 37 s (receipt: `bench-artifacts/20261102-universal-coverage/g3-moss-image-render.png`).
- **Catalog spans every model class, not just chat LLMs.** The embedded catalog gains ten non-LLM entries with live pull receipts or freeze-time HF verification: embeddings (`bge-small-en`), reranking (`bge-reranker-v2-m3`), decisions/classify (`laya`), CLIP image embeddings (`clip-vit-base-patch32`), speech generation (`qwen3-tts-1.7b`), transcription (`whisper-base`), and four diffusion families (`moss-image`, `flux-3-klein`, `qwen-image-edit`, `wan2.1-t2v`) - so `blazar pull <short-name>` and the `blazar install` census now discover them. Catalog entries can pin a git revision (`revision` field): CLIP's safetensors conversion only exists on `refs/pr/15`, and the entry pins it so the bare short name pulls correctly; an explicit `--revision` always wins. Live-validated end to end: bare `blazar pull clip-vit-base-patch32` planned from `refs/pr/15` and landed the 581 MiB safetensors row; `blazar pull bge-small-en` served `/v1/embeddings` (384-d) and the pulled CLIP row served the candle image lane (512-d). Freeze verification receipt: `bench-artifacts/20261102-universal-coverage/g7-freeze-verification.json`.
- **`blazar doctor` reports modality coverage with per-class pull commands.** A new `modality coverage` check (MODELS group) censuses the installed rows across the seven serving classes - text, vision (mmproj sidecars), embeddings (bert-family/t5/embedding arches), clip, speech (speech-gen arches, piper rows and voices), asr (whisper/voxtral arches and ggml whisper assets), diffusion (attached component sets and family-token repos) - and, for every catalog-fillable class that is absent, names the exact `blazar pull <short-name>` command(s). Vision stays report-only (the honest teaching there is `blazar mmproj`, not a repo suggestion). Catalog entries carry the `class` tag driving the suggestions. Live receipt on a fully-loaded store: `7/7 classes: asr 2, clip 1, diffusion 2, embeddings 4, speech 2, text 23, vision 3` (`bench-artifacts/20261102-universal-coverage/doctor-modality-receipt.json`).

### Changed

- **Dependencies swept to latest across the workspace.** Fifty-five direct dependencies audited against crates.io: sixty-nine semver-compatible lockfile moves (`cargo update`, incl. tokio/hyper/axum-adjacent stack, icu, zip) plus six manifest bumps - getrandom 0.3 -> 0.4, libc unpinned to 0.2, rusqlite 0.40 -> 0.41 (newer bundled SQLite), rustyline 18 -> 19, jsonschema 0.58 -> 0.60, parking_lot 0.12 -> 0.13. sysinfo stays pinned at 0.39.6: 0.40 began calling `statx` (needs glibc >= 2.28), which the aarch64-linux-gnu release lane's cross image (glibc 2.23 baseline) cannot link; the pin preserves that artifact's old-distro compatibility floor and moves with a newer release image. The memory-guard / hardware-census / disk-probe call sites keep their honest-degradation shape (`Option` returns, conservative defaults), so the eventual 0.40 bump is a version-only change. The two remaining transitive pins (generic-array, matchit) are constrained by their parents. Verified: full workspace suite 2400/2400 and a live daemon boot + real `/v1/chat/completions` round-trip (gemma3-270m, 3.7 s cold spawn) on the updated tree. candle stays at 0.11.1 (latest release; the config-deserialization patch rides upstream PR #4087 and gets picked up here the day it merges).

### Fixed

- **Workspace is clippy-clean under `-D warnings` (all + pedantic).** Every gate-blocking warning cleared at the root: CLIP/Sig-LIP config parsing now goes through checked `TryFrom` dimension reads that fail fast on out-of-range values instead of silent `as` truncation, hex token minting writes through `fmt::Write` instead of `format!`-collect strings, the fleet token gates take `Option<&str>`, leaf commands that never await dropped their lying `async`, and u128/u64 millisecond conversions saturate instead of truncating. Where a lint fights a deliberate shape (long dispatcher functions, the `unit__scenario__expected` test-name convention rustc 1.98 flags) the fix is a scoped `#[allow]` with a why-comment, not a rewrite.
- **Python tooling is ruff-clean under the pinned 0.16 profile.** `bench_media.py`, `check_glyphs.py` and `validate.py` cleared their 27 findings with no behavior change: subprocess calls state `check=False` explicitly where exit status is inspected afterwards, log files close via `with` blocks, ignored exceptions use `contextlib.suppress`, and unused unpack slots go to underscore names.
- **No machine-specific scratch paths in shipped docs.** The universal-architecture research note now carries its throwaway-dir commands behind a portable `$SCRATCH` placeholder instead of a literal agent sandbox path, and the worker-unit test fixture moved to an allowlisted portable home (gate pattern extended accordingly) so `check_hygiene` stays green without weakening its gates.
- **sd.cpp update lane survives upstream builder-distro moves instead of failing with a misleading probe error.** leejet/stable-diffusion.cpp switched its Linux x86_64 prebuilts from Ubuntu-24.04 to Ubuntu-26.04 builders (master-1044 onward, GLIBC_2.43), so `blazar engine update` on an Ubuntu-24.04-generation host downloaded a binary the loader refused - and the failure surfaced as `sd-server --help parsed to zero flags (output format changed upstream?)` with an empty tail because the probe never looked at exit status or stderr. Three-layer root-cause fix: (1) probe honesty - `--help` probes for sd.cpp/whisper/piper now gate on exit status and surface the loader's stderr verbatim (`GLIBC_2.43 not found (required by libstable-diffusion.so)`) plus a teaching that names the real problem (prebuilt targets a newer libc); the format-change message survives only for exit-0 unparseable output. (2) resolver gating - asset names carrying an `Ubuntu-<major>.<minor>` token are compared against the host's Ubuntu base (read from `/etc/os-release`, falling back to `/etc/upstream-release/lsb-release` so Mint/Pop!_OS-style derivatives report their Ubuntu base, not their own version); presumed-newer assets are skipped with a per-asset reason, and an unknown host distro disables the gate (never a false skip). (3) channel walk-back - `update`/`--check` walk the newest 12 releases for the newest host-installable one and teach every skipped tag (`master-1052: 2 prebuilts target Ubuntu 26.04 (newer than this host)`), so the lane reports `sd.cpp master-1043 is current` instead of failing; currency verdict and install decision share one walk and can never disagree. Explicit tag pins stay loud: the pin pre-warns (both entry points, `engine update <tag>` and `engine install <tag>`), then attempts the full install and fails honestly with a clean rollback. Live-validated on Linux Mint 22.3 (Ubuntu 24.04 base, glibc 2.39): channel update exit 0 with all 8 gated releases taught, `--check` dry-run, pin of master-1050 pre-warned then failed with the verbatim loader error and rolled back, `engine update all` 6/6 lanes 0 failed. The same host-gated walk now drives every currency surface, so no command can teach an update the lane would refuse: `engine list` carries a diffusion-lane hint line (`sdcpp master-1043 is the newest host-installable build (upstream newest master-1052 + 7 more skipped: prebuilts target a newer distro than this host)`), `doctor`'s versions row reads current-with-reason instead of nagging `update available` for a gated release, and `engine update --help` documents the explicit-pin escape hatch.
- **Candle CLIP embedding responses now carry `application/json`.** The in-process lane serialized its JSON body through a `String` response, so strict OpenAI SDKs (and any content-type-fussy client) received `text/plain` and failed to parse embeddings that were actually correct. Root-caused live by the W-B bench harness; `clip_embeddings` now returns `axum::Json` like every other JSON lane.
- **`spec = "auto"` no longer gambles a child on unproven MTP arches.** glm4/GLM-OCR carries a baked-in MTP head, and llama.cpp b12020 fails its draft context init (`unordered_map::at`) - the child exits at load. Live-bisected: the identical argv without the spec flags serves chat and OCR fine. Embedded-MTP auto-selection is now gated by `mtp_arch_proven` (qwen family carries the decode receipts); other arches get a teaching warning and fall back to the catalog draft-pair path, and an explicit `spec = "mtp"` still forces it.
- **llama-server segfault on speech checkpoints spawned as embedders.** The embed-any-model parity arm emitted `--embeddings --pooling last` for every generative checkpoint; on a `qwen3tts` child that combination segfaults inside `process_tts_slots()` at the first POST `/tts` (live-bisected: same argv without the embedding flags serves fine; `-np`, spec-draft, and CUDA exonerated). Profile compilation now skips every embedding arm for speech-generation architectures (`speech_generation_arch`, exact-match list); VLM and embedding rows keep the flags.

## [0.29.0] - 2026-11-01

### Added

- **Per-request visibility for engine performance degrades.** An engine child that logs a silent performance degrade - the llama.cpp flash-attention class of issue (upstream #28455: quantized KV pairs without a compiled GPU FA kernel quietly convert through f16, or on older builds move attention to the CPU at ~35x slower prefill) - now surfaces on every request it serves instead of drowning in child stderr: a runtime degrade registry (`blazar_runtime::degrades`, endpoint-keyed so a respawned child starts clean) fed by the child-log classifier, a sentinel `engine_slow_attn` detection stamped on each affected record plus the `x-blazar-warnings` response header (with remedy: prefer f16/q8_0/q4_0 cache pairs, rebuild with `GGML_CUDA_FA_QUANTS`, or `blazar tune`), a live model-resolved `engine_degrades[]` array on `/api/why`, and CLI `blazar why` rendering of the same. E2e-pinned: real gateway chat carries header + detection + why entry.
- **KV-cache/flash-attention quant audit receipt.** The cheaptokens article on slow prompt processing with quantized KV caches was deep-checked against primary sources and live hardware: official ggml CUDA release binaries Blazar installs measure full-speed GPU flash-attention on ALL cache quant pairs (pp512 22.0-22.8k tok/s vs f16's 19.8k; zero conversion warnings, including the article's own q5_1/q5_1 case) - the article's q4_0 claim is corrected by the upstream issue's root cause (only q4_1/q5_0/q5_1 lacked default kernels, fixed by b12015's per-pair `GGML_CUDA_FA_QUANTS`). Blazar's KV capacity ladder (q8_0 -> q8_0/q4_0 -> q4_0) and always-on `--flash-attn` are validated fast; the degrade relay above guards custom/older engine builds and non-CUDA backends. Receipt: `bench-artifacts/20261031-kv-fa-quant-audit/`.
- **Lane-aware speculative draft pairing.** Draft resolution for spec=auto now knows the lane's draft format: GGUF drafts pair only with llamacpp/mistral.rs, safetensors dirs only with sglang/mlx, self-pairs (catalog draft resolving to the main model file itself) are excluded with a teaching warning, and the spec-race CLI prints the skip reason instead of racing an arm that cannot spawn. Previously a GGUF draft armed the sglang lane and died at spawn with a lane-incompatible error.
- **Tuner hygiene trio:** the spec-race ngram arm now races the tuned ngram shape when `ngram_*` knobs are set (and prints a notice naming `blazar tune --ngram` when racing engine defaults), `blazar bench` pins the profile-resolved thread count instead of the harness default (receipts no longer mix 8-thread benches against 16-thread serving), and `blazar doctor` warns when a model's bench receipts predate the active engine tag.

### Changed

- **Singleflight coalescing is OFF by default.** The duplicate-request gate (identical non-stream chat bodies within 5 s) serialized concurrent identical bodies behind the leader's full generation - on parallel-slot children that collapsed concurrency to ~1 and cost a measured 23-45% of throughput at C2-C8 versus the direct engine (ladder receipt: `bench-artifacts/20261031-benchmark-audit/gateway-overhead-ladder-after-fix.json`, C8 ratio 0.547 -> 0.986 after the flip). Enable `singleflight = true` only for prefill-dominated stampede loads with identical short prompts on single-slot children. Config flip takes effect on daemon restart.
- **Batch API server-fault bodies type as `server_error`.** The batches surface's error helper hardcoded `invalid_request_error`, so 500-class faults (e.g. an unreadable batch index) posed as the caller's mistake; typing is now status-aware (>= 500 -> `server_error`, 4xx unchanged).

### Fixed

- **Silent-fallback audit wave (full-repo, line-level).** Six proven violations fixed and live-validated (report: `docs/research/2026-10-31-silent-fallback-audit.md` §10): MCP and whisper inference body-read failures returned the child's success status with an empty 200 body (now 502 with the child status); `blazar doctor` lane advice masked unreadable configs/stores/engine indexes and computed advice against defaults (now fail rows naming the unreadable path); batch admission counted an unreadable batch index as zero active batches - a fail-open quota (now fail-closed: unreadable index refuses admission with 500, torn/unparseable batch metas count as active, and the retention sweep garbage-collects expired torn metas so the quota cannot wedge); a GitHub feed fetch failure read as "release has no assets" and misdiagnosed engine upgrades (now "assets unknown" + a systemic all-feeds-failed error). Plus a warn-once log when the persisted store reads as absent mid-run (44 call sites previously conflated store errors with "not found" in silence).
- **Audit-flagged posture wave (§11):** an unparseable daemon pidfile refuses with a remedy naming the file (was: guess stale, take over a possibly-live peer's lock); a poisoned failover registry lock recovers via `into_inner` instead of silently serving the base model; the think-template capability cache no longer poisons `supports=false` on read failures (unknown stays uncached; readable-but-templateless still caches); the validate harness's GPU probe reports unknown (None + WARN) on failure instead of misclassifying as CPU-only; the sdcpp upscale old-engine gate's documented fail-open posture is now stated explicitly in-code.
- **validate.py harness:** the engines-phase mistral.rs pin resolves dynamically (newest tag that is not the 503-on-every-inference v0.9.5, with a documented boundary + remedy when only v0.9.5 is installed - upstream #2502/#2503) and the adaptive-decode-gate fixture rows match the real config surface; full battery 382 checks green on a clean box after the fixes.

## [0.28.0] - 2026-10-21

### Added

- **Chatml turn-forgery neutralization on the gateway render.** Message text carrying the exact `<|im_start|>`/`<|im_end|>` spellings used to splice into gateway-rendered prompts as forged turn boundaries (llama.cpp tokenizes raw-completion prompts with special-token parsing) - pasted transcripts silently corrupted turns and poisoned stop sequences, and on the OpenAI surface the engine-owned template lane had the same exposure. The recipe layer now rewrites those exact spellings to fullwidth-bar lookalikes (U+FF5C, the inverse of DeepSeek's own vocab design) at every splice site - message text, assistant tool-call history, tool descriptors - with a prefilter keeping clean renders byte-identical (live A/B: clean 13/13 prompt + 16/16 eval tokens identical; forged 47->72 tokens = pure neutralized-text tokenization, and the pre-fix binary continued the forged conversation while the fixed one does not). Default-on, no knob; exhaustive split-boundary sweeps pin the streaming paths.
- **The pinned recipe lane now serves `/v1/chat/completions`.** The neutralized renderer was ollama-dialect-only; the OpenAI surface forwarded to engine-owned templates, re-opening the injection seam and (on mlx) dropping tool calls. Same gate as the ollama lane (pin, or mlx with tools; images stay native): gateway-rendered chatml speaks the child's raw `/v1/completions` surface, responses adapt back with a stamped chat completion identity on every frame (id/object/model/created; the ollama lane keeps its unstamped bytes exactly). n>1 and MCP selectors teach instead of degrading; child error bodies pass through verbatim (status + text), and an unparseable success body fails closed rather than leaking raw dialect. Root-caused en route: the child-request mutation pass re-serialized from the caller's chat parse, so the mlx model stamp silently replaced the rendered body on the wire - the recipe lane now treats the forwarded bytes as the mutation source of truth.
- **`blazar doctor` audits prompt-recipe posture.** Pinned models list as ok rows naming both served surfaces; unpinned mlx checkpoint dirs warn that the engine-owned template drops tool calls, with the pin as the fix.
- **New engine tuning knobs from the b11785 flag surface:** `offline` (default true - llamacpp children run network-isolated by guarantee, `--offline` visible in serving child argv; per-model opt-out; silently skipped on engines predating the flag), `moe_cache_mib` (`--moe-cache-mib` stages hot MoE experts on the GPU while weights stay in CPU RAM), and `spec_draft_n_ubatch` (VRAM-sparing draft-context ceiling; live receipt: `--spec-type draft-mtp` + `--spec-draft-n-ubatch 256` on a real 9B MTP model).

### Changed

- llama.cpp engine channel at **b11785** (spec-draft placement family incl. `--spec-draft-n-ubatch`, router propagates client disconnects, native `/v1/responses` - shadowed by the gateway's uniform cross-engine emulation, slot restorable-state saves, ngram cache persistence); mistral.rs at **v0.9.5**, sglang at **0.5.22**, mlx-lm at **0.32.2**, sdcpp at **master-982** - full utilization audit and per-engine verdicts in `docs/research/2026-10-21-engine-currency-audit.md`.

### Fixed

- **mistral.rs v0.9.5 lane compatibility trio.** (1) v0.9.5 renamed `--pa-memory-fraction` to `--gpu-memory-utilization`; the knob now follows the manifest (live: fraction 0.85 -> the new flag in the serving child's argv; an over-tight fraction produces a clean fit-refusal passthrough). (2) The rename fallout had reserved `--kv-cache` in `extra_args`, killing the only workaround lane for upstream #2502 (v0.9.5's automatic KV sizing starves forward admission on 8 GB cards - filed standalone); the flag is un-reserved with a regression pin. (3) The profile's paged-execution envelope (`max_num_seqs` 32, `max_num_batched_tokens` 16384) was VRAM-blind, inflating v0.9.5's activation reservation until any explicit KV cache failed fit on 8 GB cards while engine defaults served fine; the envelope now scales by card VRAM (<=8 GB class: 4096/16; 12-20 GB: 8192; explicit KV pin tightens one rung further). Live receipt: mistral-7b Q4_K_M with a 1 GiB KV pin completes through the gateway on the RTX 4070.

### Added

- **DFLASH speculative decoding on the sglang lane.** `sglang.spec_algorithm = "dflash"` now engages a real draft model: the new `sglang.spec_draft_path` knob names the safetensors draft dir (required - sglang hard-requires `--speculative-draft-model-path`; config validation rejects a bare dflash at load with the live receipt cited), `sglang.speculative_dflash_block_size` rides the engaged arm, and every refusal path (missing draft, GGUF draft, engine without the flag) teaches and stays dense. The depth knobs (`spec_num_steps`, `spec_num_draft_tokens`) moved into the shared engaged-arms emitter, fixing the EAGLE3 pair lane to honor them as its doc always claimed. Live-validated end to end 2026-10-16 (Qwen3-4B + z-lab DFlash-b16 draft: draft runner up, verify CUDA graph captured, coherent greedy completion) after root-causing the flashinfer JIT toolchain mismatch that had blocked the verify kernels - see the Fixed entry on the CUDA compiler pin and `docs/research/2026-10-13-dflash-score-latest-engines.md`.
- **`/v1/score` and `/v1/decisions` gateway routes** (sglang-native, 0.5.21+): byte-stream passthrough with model-affinity routing for the scoring API (query/items, CausalLM `label_token_ids`) and the decisions API (typed choice/score/yes-no questions answered by single-token label scoring, no generation). Live round-trip receipts: score 200 with correct ordering, decisions 200 with 0.9999983 on the right option.

### Changed

- llama.cpp engine channel at **b11588** (flag surface unchanged, 331 -> 331 vs b11580).

### Fixed

- **flashinfer's JIT cache no longer escapes to `~/.cache/flashinfer`.** sglang only `setdefault`s `FLASHINFER_WORKSPACE_BASE` inside `redirect_third_party_caches()`, whose own docstring admits the redirect "silently does nothing if FlashInfer was imported - it resolves its workspace at import time"; flashinfer freezes its cache root (`$BASE/.cache/flashinfer`) as a module-level constant, so any import order touching flashinfer first wrote compiled kernels to `~/.cache/flashinfer` where `engine rm` cannot reclaim them (live: kernels landed in both dirs during the same Oct-2026 runs). The sglang-server wrapper now exports `FLASHINFER_WORKSPACE_BASE` (engine cache dir, `:-` user-override semantics) before exec - closing every import order; the install template grew a pure `wrapper_script()` pinned by unit test, the boot smoke mirrors the env, and the stale comment claiming SGLANG_CACHE_DIR scoped flashinfer is corrected. Live: child `/proc/environ` carries the var and zero new files escaped across the validation runs.
- **The ngram greedy-only constraint is retired.** `spec_algorithm = "ngram"` carried a greedy (temperature 0) only caveat plus an `attention_backend = "triton"` pairing, both arising from the CUDA compiler-trio JIT mismatch fixed above. Live revalidation on the fixed toolchain (qwen3-1.7b, NGRAM engaged per the engine's own `/get_server_info`): temperature 0.7-1.0 requests complete with coherent sampled output on the default pytorch sampling backend AND under an explicit `sampling_backend = "flashinfer"` pin (the exact path that previously died with "Ninja build failed"); flashinfer attention backends work when pinned, triton remains the toolchain-less portability default. Docs updated (`config.rs`, `docs/7.SETUP.md`); receipts in `bench-artifacts/20261017-ngram-revalidation/`.
- **sglang spec lanes size memory for what speculation actually costs.** Three interlocking defects made an engaged DFLASH spawn OOM through blazar while the same posture booted by hand: (1) the CUDA-graph capture ceiling used the dense per-size slope, so a spec lane could derive ceiling 201 whose verify graphs (x8-9 per size) and prewarm sampling chain (`(rows, vocab)` fp32 tensors scaled by that ceiling) needed ~2.9 GiB of dynamic VRAM against ~2.38 GiB available - the spawn died at `prewarm_sampling`; the ceiling now pays the verify multiplier and the ladder bounds Tier A+spec spawns it previously left at upstream's unbounded 256. (2) The spec dynamic reserve was charged into the mem-fraction NUMERATOR, which grows the static pool and starves the dynamic side it claims to protect - the reserve now LOWERS THE CEILING (`frac <= (vram - reserves)/vram`), the only direction that guarantees the dynamic remainder. (3) The draft model's weights never entered the static derive, so the emitted fraction landed below the engine's own minimum-viable floor and the spawn died at `alloc_memory_pool` (derive 0.605 vs floor 0.6076) - draft-dir bytes are now charged into `mem-fraction-static` exactly as sglang counts them pre-load. The reserve is 256 MiB by two independent receipts: the engine's live floor budget admits `2000 MiB activations + ~300` as viable, converging with the activation reserve + 256, and the ladder-bounded ceilings shrink the prewarm tail to a few hundred MiB (1024 - an earlier calibration - over-corrected, pushing the ceiling below the engine floor on tight cards: an infeasible-by-construction emit). Also fixed: a double `--cpu-offload-gb` emission when a pin met the Tier C derive. Live-validated through-blazar 2026-10-16: Qwen3-4B + DFlash-b16 draft with a 4 GiB offload pin spawns, reports `spec_algorithm: DFLASH` from the engine's own `/get_server_info`, and answers coherently; receipts in `bench-artifacts/20261016-dflash-engaged/`.
- **sglang engine installs pin the CUDA compiler trio to torch's CUDA line.** The sglang wheels float `nvidia-cuda-nvcc`/`nvidia-nvvm`/`nvidia-cuda-crt`, so pip resolves them to the newest CUDA release while the torch wheel fixes its bundled headers to one exact line (live: nvcc/nvvm/crt 13.4.92 vs torch 2.13+cu130 and 13.0.96 runtime headers). Every flashinfer JIT compile then dies twice: the cccl header guard raises `#error "CUDA compiler and CUDA toolkit headers are incompatible"`, and past that the 13.4 cicc (shipped by the separate `nvidia-nvvm` dist) emits PTX `.version 9.4` that the 13.0 ptxas rejects - the defect that blocked DFLASH and ngram speculative verify kernels. Installs now read `torch.version.cuda` from the fresh venv and re-resolve the trio onto that exact line (`==13.0.*` style); the previously installed engine was repaired in place and DFLASH engagement live-validated (verify graph captured, coherent output). `nvidia-cuda-nvdisasm` is deliberately unpinned (no wheels on older lines, off the compile path).
- **Fractional `sglang.cpu_offload_gb` pins no longer poison the spawn.** The knob was emitted verbatim, but the engine's `--cpu-offload-gb` is integer-only (0.5.21 argparse: `invalid int value: '5.5'`) - a 2.5 pin killed the child at argv parse. Pins now round UP to whole GB with a teaching warning (under-offloading would OOM the spawn the pin exists to save), and the Tier C fit ladder derives its headroom from the same quantized value the engine receives.
- **sglang admission counts the real spawn posture: offload subtracted, draft pair charged.** The admission floor was weights + projector + standing charges with no knowledge of the host offload or the spec pair, failing in both directions: a `cpu_offload_gb` pin was ignored, so Qwen3-4B (7.5 GiB weights) with a 4 GiB pin was refused as an 8.7 GiB `ModelTooLarge` "impossible floor" though its actual VRAM demand is ~6 GiB - the through-blazar DFLASH spawn could never queue; and the engaged draft model's weights loaded completely uncounted (oversubscribe risk). The sglang lane now computes demand as standing floor + measured draft dir bytes + spec verify reserve (256 MiB) - the effective offload, where the offload is derived by a shared pure function (`sglang_effective_offload_bytes`) that mirrors the argv emission exactly (pin ceil-quantized, else Tier C deficit vs the largest card) - gate and emitted argv can no longer disagree. The unpinned derive carries a structural guarantee: `floor - ceil(floor - budget) <= budget`, so an unpinned spawn can never false-refuse on a single card. The J3 host-RAM guard now counts the offload (offloaded weights live resident in RAM - a pin sized against total rather than available RAM OOM'd the dev box mid-load on 2026-10-16), the J3 VRAM warn judges the on-GPU weights instead of raw weights, and the refusal message teaches the offload it already applied.
- **Installer uninstall honors its redirection knobs.** `install.sh --uninstall` resolved the systemd unit path and `systemctl` binary independently of `BLAZAR_UNIT_PATH`/`BLAZAR_SYSTEMCTL`, so a knob-redirected (test/mirror) uninstall could disable and stop the host's real blazar service; both now resolve once and are honored by install and uninstall alike (matches `scripts/uninstall.sh`, which already did). Regression-covered in `tests/install_e2e.sh` (9h).
- **Installer health poll proves daemon ownership.** `poll_healthz` treated any process answering `:PORT/healthz` as this install's daemon; on a box where another blazar instance already owns the port, a fresh install whose daemon exited (bind conflict / engine check) still reported "service active; blazar healthy". The poll now witnesses this install's daemon pid (pidfile, soaked 2 s to outrun the start race) and warns loudly when a foreign process owns the port.
- README install snippets pinned **v0.24.0** while the latest release is v0.27.0; both curl and irm snippets now pin v0.27.0.

## [0.27.0] - 2026-10-13

### Added

- **`blazar import --scan` (with `--json`)** - the discovery half of
  zero-redownload. Lists models already on disk from other runtimes -
  an ollama store, the Hugging Face hub cache, or an LM Studio install
  - with source, id, size, and the pull command that would adopt each
  one. Discovery is read-only (sizes from manifests or `fs::metadata`,
  nothing hashed or opened for write); adoption at pull/import time is
  still gated by the pull lanes' byte-exact verification
  (`size + sha256`, then hardlink). The local-store planner carries
  projector (mmproj) blobs through the same checks. `--json` emits one
  JSONL object per model. Registry hits are unit-pinned (verified
  store, missing manifest, pin mismatch, size mismatch, sha mismatch,
  missing projector, verified projector).
- **Engine-download fallback for rate-limited GitHub.** When
  api.github.com answers 403/429 (IP-budget exhaustion, not a repo
  problem), release and asset resolution falls back to github.com's
  web surfaces - the `releases.atom` feed and the
  `releases/expanded_assets/{tag}` HTML table - which ride a separate,
  far more generous budget. Prerelease flags are synthesized from tag
  shape (llama.cpp `bNNNNN` = prerelease, matching API truth). Mirrors
  and tests override the base with `BLAZAR_ATOM_BASE`, the same knob
  class as `BLAZAR_GH_BASE`.
- **Model modalities cache (store schema v16).** New
  `model_modalities` table persists engine-advertised output
  modalities per model (e.g. llama-server's `architecture` object
  marking native decision models): the child is the source of truth,
  the store is a cache overwritten on every child confirmation, and
  `/v1/models` serves the cached set. Migration replays a
  CREATE-TABLE-IF-NOT-EXISTS batch - no data rewrite.
- **`doctor` daemon-skew check**: the running daemon's version is
  compared against the current binary, surfacing stale-daemon states
  that otherwise look like phantom bugs.

### Changed

- **Two byte-identical relay/mutation fast paths, from the 2026-10-12
  e2e perf audit** (`docs/research/2026-10-12-e2e-perf-audit.md`).
  Profiling attributed the remaining single-stream overhead and found
  two code-level slices that could be removed without touching a
  single output byte: the SSE think-suppression filter now skips its
  full parse for line-complete, marker-free chunks (a raw-byte scan
  for `<t`/`</`/`<"`/`\u` gates it; a real 384-token dump contained
  none), and the request-mutation stage no longer deep-clones JSON
  bodies that no mutator would touch - four read-only predicates
  pre-check the borrowed value, each conservative in the "needed"
  direction. Effect: the relay-side parse cluster disappears from the
  profile (`SseThinkFilter::feed` 1.48% -> 0.37%) and non-mutating
  requests skip a clone+serialize round trip. Verified by seven new
  unit pins (byte-exact passthrough, marker-after-skip, bare-`<`
  tails, `\u003c` escapes, cross-chunk reassembly, no-op-body corpus,
  predicate==mutator corpus), 2146/2146 workspace tests, and an A/B
  campaign where every gateway cell stayed inside the run-to-run band
  the direct control lane itself moved in, with greedy
  gateway-transparency unchanged at 14/20 exact (ratio 0.941).
- **Honest `blazar stop`.** A 10-second grace budget polls the port -
  not the pid - while a draining daemon finishes in-flight work (image
  generations run minutes); the pidfile is re-read after the window
  because whoever still owns the port has usually re-stamped it, and
  the outcome is classified (stopped / already-stopped-stale / failed)
  instead of unconditionally reporting success.
- **Non-stream relay fast path, proven byte-exact.** A suppress-only,
  marker-free non-stream body now ships the engine's bytes untouched:
  one parse, and the re-serialize step is skipped when nothing changed
  (`suppress_raw_think_response` reports whether it mutated;
  `finalize_buffered_body` takes the zero-parse path), while
  `LineBuffer::feed` decodes chunks in place instead of cloning. Proven
  live by a 4-way byte-parity probe (gateway x2 vs direct child x2,
  only per-request-volatile timings masked): all four bodies
  byte-identical - any gateway re-serialization would have reordered
  keys and diverged. Full audit:
  `docs/research/2026-10-13-e2e-perf-audit-r2.md` (streaming profile
  flat at 96.8 us/token daemon CPU, gateway overhead -6.8% unchanged,
  C8 ITL p99 2x better than direct, greedy transparency in band,
  validate battery 396/396).

## [0.26.0] - 2026-10-10

### Added

- **Emission-truth capability registry for every engine lane.** Each
  lane's first-class flag set is now derived from the arguments Blazar
  actually emits - compile fixtures run through the real profile
  compiler and the spawn-time argv builders - instead of
  literal-string scans of two source files. The registry lives in
  `scripts/first_class_flags.json` (generated by `cargo run -p
  blazar-runtime --example knob_registry`), covers all seven lanes
  including whisper (decode/VAD knobs) and piper (synthesis options,
  both output dialects), and is pinned in both directions by an
  integration test: emission added without regenerating the file, or a
  hand-edited file without matching emission, both fail.
- **Capability auditor as a CI gate.** `scripts/engine_coverage.py`
  was rewritten around explicit dispositions - first-class, passthrough
  (reachable via `extra_args`), intentionally-unsupported
  (gateway-owned, refused), and unverified (no verified path, e.g. a
  non-first-class flag on a lane without `extra_args`) - fed by the
  emission registry plus manifest fixtures refreshed from a live store
  (`--refresh`). `--check` regenerates `docs/engine-coverage.md` and
  demands byte-identical output in CI. The stale "mlx has no knobs"
  inventory is dead: the lane now audits 18 first-class flags.
  Upstream-parity scope decisions are documented per lane (SGLang
  router/disaggregated tier = launch-path integration, flags
  passthrough-reachable; stable-diffusion.cpp component settings =
  compile-layer certified, model-level certification pending).
- **MLX memory and context observability.** The lane's profile now
  reports the model's `max_position_embeddings` as the context ceiling
  (0 when metadata is absent - an honest unknown, never a guess) and
  stamps itself `runtime-managed` in `ps` output
  (`blazar_capacity`), distinguishing "engine owns memory" from
  "capacity unknown". `kv_est_bytes` stays absent by design: MLX
  admission is settle-based bytes measurement, not a static KV
  estimate. Admission needs no fallback guess anymore - the ceiling
  flows through the same `ctx` path every other lane uses.

### Fixed

- **Session/KV banking is engine-capability-gated.** `bank_save` and
  `bank_restore_sync` used the llama-compatible `/slots/{id}`
  checkpoint API on every lane, burning up to 2 s per slot of the 8 s
  evict budget on engines that lack the endpoint. Both paths now check
  `EngineKind::supports_slot_banks()` (llama.cpp only today) and skip
  with a debug teach line otherwise; wiremock tests prove zero dials
  on unsupported kinds and both save and restore behavior on the
  supported one.

## [0.25.0] - 2026-10-10

### Fixed

- **Validation harness: registry tracks the new mlx/whisper/spec-race
  surface.** A full sweep on the tree (mlx tuning table, whisper
  diarize knobs, `tune --spec-race` lane) failed 9 checks that were all
  registry drift, not product bugs: the knob table, fresh-list gate,
  and full-manifest boot now carry `mlx`/`whisper_diarize`/
  `whisper_tinydiarize` with honest coverage rows; `--spec-race` maps
  to the spec-lane evidence; the four shell-completion and fresh-keys
  goldens are regenerated against the new CLI surface (diff verified to
  be exactly the added keys/flags); and per-lane argv soft-pairs accept
  surface-spelling alternatives so the sglang battery honors
  `cuda_graph_max_bs` on both the legacy `--cuda-graph-max-bs` and the
  split `--cuda-graph-max-bs-decode` surface. Re-validated: gates 7/7,
  golds 19/19, all engine batteries 0 fail.
- **Validation harness: argv-shape phases pin a llamacpp fixture.** Pinning
  `BLAZAR_VALIDATE_MODEL` to a safetensors-dir row (mlx/sglang lanes) used
  to cascade 19 FAILs through every llama-server argv battery - those
  phases trusted the pinned row to route llamacpp. The config-flow,
  wave, parity, and spec-decoding batteries now resolve their own GGUF
  chat fixture (`llama_fixture()`, honoring the pin whenever the pinned
  row is itself a GGUF, smallest non-embedder otherwise) for chat,
  model-overlay keys, pidfile/ps lookups, and daemon floor; lane-neutral
  phases keep riding the pinned row. A startup note names the split when
  the pin rides a non-llamacpp lane, and a missing GGUF row registers an
  honest boundary instead of a fail cascade. Live-proven: the mlx-dir pin
  that failed 19 checks now runs the config matrix clean (20 pass,
  0 fail) on the fixture.
- **`blazar engine update all` walks every lane instead of hunting a
  phantom release.** The positional slot is a tag, so the bare word
  `all` rode the llamacpp lane into a GitHub release lookup and died
  with "release all not found" - the update-everything intent lives
  behind `--all`, which nobody remembers mid-command. The positional
  `all` is now accepted as the same intent (no engine tag is ever the
  bare word `all`), with the flag-plus-pinned-tag conflict still an
  error and a decision-fn unit test pinning all four shapes.
- **Daemon restart reclaims orphaned engine children.** A daemon that
  died without teardown (session `blazar serve` killed, crash, closed
  terminal) left engine children holding GPU memory and ports - the
  preflight sweeps only SIGTERM'd and walked away, and the nvidia-smi
  guard compared the symlink-resolved `/proc/<pid>/exe`, never matching
  venv engines. `serve()` now stamps children with a
  `BLAZAR_DAEMON_DATA_DIR` exec-env marker (inherited by subprocess
  trees, immune to setproctitle renames) and reclaims every marked
  stray at boot after the daemon lock: SIGTERM, a bounded 10 s grace,
  then SIGKILL, identity re-verified before each irreversible signal.
  The legacy pidfile sweep gains the same TERM->grace->KILL ladder and
  the GPU-sweep pid guard reads `cmdline` argv[0] so venv engines
  become visible. Linux-only marker scan (PDEATHSIG parity), live
  proven on the production binary: a TERM-immune marked decoy is
  SIGKILLed at exactly the 10 s grace, and a warm sglang orphan plus
  its scheduler grandchild are reclaimed within 2 s of unit start with
  the GPU returned to idle.
- **sglang cold start: derived prefill CUDA-graph buckets.** Upstream 0.5.21's
  breakable prefill graphs capture 35+ aggregate-token buckets by default -
  7-17 s of capture per spawn that a single-user 8 GB card never rides on, and
  the old planner capped nothing on a comfortable fit (Tier A). All VRAM tiers
  now derive `--cuda-graph-bs-prefill <chunk/8> <chunk/2> <chunk>` from the
  effective chunked-prefill size (2048 -> [256, 1024, 2048], pinning
  `--chunked-prefill-size` when unset): ~5 s off every spawn, with the
  controlled A/B proving the graph-flag axis temp-0-output-neutral (identical
  quality sha, prefill latency, and decode tps across six configurations).
  User pins win - `extra_args` or tuning knobs holding any graph-shape flag
  suppress derived emission - and engines on the legacy 0.5.19 flag surface
  keep byte-identical argv (knob mapping on the split surface:
  `cuda_graph_bs`->`--cuda-graph-bs-decode`, `cuda_graph_max_bs`->
  `--cuda-graph-max-bs-decode`).
- **REPL pre-spawns the model at banner time.** `blazar run <model>` now
  fire-and-forgets a low-priority `/api/warm` the moment the banner prints, so
  the engine loads while the user is still typing; the first real turn
  coalesces onto the in-flight load instead of paying it. Silent on error -
  the first message surfaces any teaching that matters.
- **Warm-peg probes the surface the child actually serves.** The post-spawn
  warmup peg assumed `/v1/chat/completions` everywhere, so embedding,
  reranking, and classifier children answered 500/404 and re-warned every few
  minutes (and mlx children 404'd harder: the flat model name was treated as a
  hub repo id and fetched live -> 401). The peg now reads the spawned argv:
  `--reranking` children are probed on `/rerank`, other `--embeddings`
  children on `/v1/embeddings` then `/v1/systemone`, and the served-model
  stamp is echoed so routed children resolve the model locally. mlx children
  additionally get `HF_HUB_OFFLINE=1` pinned into their env (a user-set value
  survives): a bare-name request now fails fast (~50 ms, local cache-miss
  message) instead of reaching out to the hub.
- **Child-auth refuses the pretend argv key.** Engines with only `--api-key`
  (sglang 0.5.21) no longer mint a per-child key: `/proc/<pid>/cmdline` is
  world-readable, so the argv lane guarded nothing while publishing the
  `plm_` secret to every local process. Such children now run with no key
  and one INFO line naming the real boundary (loopback bind + random port +
  residency-bounded - same posture as the auth-less mlx/freetoken lanes).
  The llamacpp `--api-key-file` lane (0600 keyfile, path-only argv) is
  unchanged, and a future engine gaining the file flag flips to it with no
  blazar-side change.
- **sglang children sleep when idle.** The sglang scheduler busy-polled at
  ~1 core while resident-and-idle (measured on a laptop 4070: 101% of one
  core, continuous). `--sleep-on-idle` (ZMQ blocking sleep) is now
  default-on for engines whose manifest carries it, silently skipped
  elsewhere; `sleep_on_idle = false` opts out and an `extra_args` pin wins.
  Idle CPU after: 1% of one core; first-token latency after idle unchanged
  (47-63 ms band, temp-0 output identical across the sleep boundary).
- **sglang LoRA variants ride the base child, with the adapter actually
  applied.** A `model+adapter` request used to spawn a dedicated child (a
  second full copy of the base weights in VRAM) whose body carried the `+`
  spelling - a form sglang's per-request adapter selection never matches
  (it reads the colon syntax `base:adapter` alone), so the child silently
  answered with base weights. Variant lanes now alias onto the base
  instance (one child, one warm KV cache, shared loading coalescing; the
  stem is validated through the same lane-resolution teachings, stale
  adapter-less residents are evicted), and   the gateway stamps the
  child-visible model as `base:<adapter>` so the engine selects the
  weights the caller asked for - proven live on one child at temp 0
  (identical prompt: colon-stamped body answers with adapter behavior,
  plain body with base). `blazar lora add/rm` additionally hot-attach and
  detach adapters on a resident, adapter-capable child through the engine's
  own admin endpoints (no respawn, ~20-40 ms; everything else defers to the
  next spawn and says so). llamacpp/mistralrs keep their dedicated variant
  children - their adapters are baked into spawn argv.
- **Warm-peg probes are greedy.** The warm-peg chat body carried no
  `temperature`, so engines sampled at their default (non-greedy) -
  invisible on dense paths, but a speculating engine's verify path
  JIT-compiles sampling kernels on first non-greedy request, and on the
  sglang 0.5.21 bundle that JIT build fails and takes the child down
  before any user traffic. The probe now pins `temperature: 0.0`
  (greedy decode never touches the verify-sampling path), so a speculating
  child warms exactly like a dense one.

### Added

- **sglang speculation knobs (opt-in).** `[sglang]` gains
  `spec_algorithm = "ngram"` plus `spec_num_steps` /
  `spec_num_draft_tokens`: draft-free prompt-lookup speculation on the
  sglang lane, emitted only when the engine's parsed manifest advertises
  the flags. An explicit pin overrides the resolved EAGLE3 draft pair
  (warning says so); engaging speculation adds a conservative verify-KV /
  graph memory reserve to the VRAM fit ladder so admission stays honest;
  dense spawns are byte-identical to before. DFLASH is deliberately not
  offered as a knob - sglang 0.5.21 hard-requires a draft-model path for
  it (live receipt), keeping it in the draft-pair lane. Defaults stay
  off: measured live (qwen3-1.7b, RTX 4070), ngram lost to dense at
  every concurrency (-16% C1, -44% C8 aggregate, +12 s cold) with
  perfect temp-0 output parity - receipts in
  `bench-artifacts/20261009-sglang-spec/`. Bundle constraint while the
  flashinfer JIT defect stands: greedy requests only, and pair with
  `attention_backend = "triton"`.
- **`blazar tune <model> --spec-race`.** Races dense vs ngram vs dflash
  on real llama-server spawns (single-stream wall tok/s) and adopts a
  mode only when it beats dense by >5% - measured adoption, never
  assumed. On qwen3.5-9b (Q4_K_M) dense won (36.7 vs 35.5 vs 23.9
  tok/s) and the race correctly changed nothing. The shared spec-flag
  stripping (endpoint + spec axis) is factored into one place so the
  n-gram refine lane and the mode race can never cross-contaminate a
  measurement. Safetensors dirs now have a tune path too: they race
  dense vs NGRAM on their own `sglang-server` spawns at the daemon's
  compiled argv (previously `tune` died cryptically trying to read a
  directory as GGUF; MLX dirs teach that their lane has no tune
  surface). The sglang race never auto-adopts - the per-model
  `[sglang]` overlay replaces the whole tuning struct, so it prints
  the exact `config set` commands instead. Live receipts:
  qwen3-1.7b +7% ngram on repetitive search prompts but -16% @C1 on
  diverse probes and -44% @C8 aggregate (see
  `bench-artifacts/20261009-sglang-spec/`) - the gain is
  workload-dependent, which is exactly why adoption is measured and
  manual on that lane.
- **Full-utilization knob wave across the engine lanes** (all opt-in,
  defaults emit nothing - dense argv byte-identical; every flag is
  manifest-gated: an engine that lacks it gets a warn-and-skip, never
  an invented flag):
  - **`[mlx]` tuning table** - the mlx-lm lane had zero first-class
    knobs; it now exposes `draft_model` + `num_draft_tokens`
    (speculative decoding), `kv_bits`/`kv_group_size`/
    `quantized_kv_start` (KV quantization; upstream disables batching
    with kv-bits set), `prefill_step_size`, `prompt_cache_size`/
    `prompt_cache_bytes`, `decode_concurrency`/`prompt_concurrency`,
    chat-template knobs, `trust_remote_code`, `adapter_path` - per-model
    via `model_overrides.<name>.mlx`. Validation floors match the
    installed mlx_lm 0.32.0 source (e.g. `quantized_kv_start` is a
    token position - 0 is valid; `num_draft_tokens` 0 = drafting off).
  - **`[sglang]` depth knobs** - `grammar_backend` (validated but
    previously never emitted - dead knob, now wired),
    `mm_attention_backend`, `retraction_policy` (with its
    engine-required companion `enable_priority_scheduling`, enforced
    at config-validate from a live spawn receipt),
    `enable_two_batch_overlap`, `enable_tf32_matmul`, and the
    speculative depth family `speculative_eagle_topk` +
    `speculative_accept_threshold_single`/`_acc` (emitted only when a
    spec arm engages - dense spawns stay clean).
  - **`[mistralrs]` v0.9.4 additions** - `pa_memory_mb` (absolute
    paged-KV MiB; both `--pa-memory-fraction` emission sites yield to
    it - upstream refuses the pair on one command line, live-proven)
    and `chat_template`. Translator lists re-verified flag-by-flag
    against the live v0.9.4 serve surface: nothing stale.
  - **Second wave - remaining lanes.** whisper: first-class decode/VAD
    knobs (`whisper_beam_size`/`best_of`/`entropy_thold`/
    `logprob_thold`/`word_thold`, `whisper_diarize`/`tinydiarize`,
    `whisper_vad_threshold` + min-speech/min-silence ms - VAD tuning
    requires `whisper_vad_model`, enforced at validate); knobs ride
    spawn argv after the VAD block, surface-gated per engine, and
    double-setting one via `whisper_extra_args` is refused with
    teaching (unpinned knob flags stay legal there). Live-proven:
    piper-TTS wav in, `--beam-size 5` child, exact transcript out.
    sdcpp: 14 component knobs (`sdcpp_control_net`, `sdcpp_ip_adapter`
    + required `sdcpp_clip_vision` pair (config-enforced),
    `sdcpp_motion_module` AnimateDiff video, `sdcpp_photo_maker`,
    `sdcpp_pulid_weights`, `sdcpp_upscale_model` Real-ESRGAN, dir
    knobs `sdcpp_lora_model_dir`/`hires_upscalers_dir`/`embd_dir`,
    `sdcpp_audio_encoder` Wan2.2 S2V, Ideogram4 CFG pair, per-module
    `sdcpp_backend` placement) - manifest-gated, assets never
    auto-pulled. mistralrs: ISQ family `isq`/`imatrix`/
    `calibration_file`/`isq_organization` (load-time quantization;
    admission stays checkpoint-based = conservative) - live-proven
    `--isq q8_0` child answering at temp 0.
  Live spawn proofs for the lanes (argv read from `/proc/<pid>/
  cmdline` or daemon.log, temp-0 completions): `bench-artifacts/20261010-engine-utilization/`.

## [0.24.0] - 2026-10-09

### Fixed

- **Live device census for `tune` fit verdicts** - the daemon-less tune path read
  `free_mib` from the stored engine manifest (a snapshot frozen at probe time), so a
  pin like `--ctx 4096` could be refused against long-gone VRAM pressure ("exceeds
  the 940 MiB VRAM" on an idle card). Tune now takes the same live
  `--list-devices` census precedence the daemon serves with (live engine census,
  manifest snapshot only as fallback), shared through one helper so the two paths
  cannot drift.
- **Markdown-fence normalization for structured output** - lanes without decoder-level JSON
  grammar (mlx, mistralrs native, the recipe raw lane) still decorated their output with a
  ```` ```json ```` fence under a strict `response_format` demand; the gateway now strips the
  whole-content fence (every choice's `message.content`) on both serving cores before the
  response reaches the client, so the "content parses as JSON" contract holds on every lane.
  Plain-chat fences are preserved - the demand is what licenses the strip.

- **`ollama_compat` recipe now recognizes marker-less JSON tool calls.** Weak-template models on lanes without grammar enforcement (mlx-lm has no GBNF, so the rendered prompt's `<tool_call>` teaching is only a suggestion) answer with the bare call object - `{"name": ..., "arguments": {...}}` - which the recipe passed through as prose, so `model-doctor` certified the model tools-incapable and tool traffic never saw a structured call. When the request declared tools and the whole generation parses as a call object naming one of THOSE tools, it is lifted into a structured `tool_calls` (enveloped calls always win; streaming holds a generation that starts with `{` back until stream end so a call is never delivered twice - as prose and as a call). A plain-chat answer that merely looks like a call object never lifts: the gate is the request's own declared tool names.
- **`model-doctor` capability probes retry stochastic elicitation.** The tools and JSON verdicts drew once; a single prose draw certified a capable model as `tools=FAIL`, and the certificate gate then 400-blocked working tool traffic (`CAPABILITY_VERIFIED_FAILED`). Probes now draw up to 3 times - the first non-FAIL settles it (existence, not reliability: a PASS on any draw means the capability exists), and only repeated FAILs certify FAIL.
- **sglang tool-call detector is now derived from the model's architecture.** The lane used to pass `--tool-call-parser auto`, but upstream 0.5.21's template sniff only recognizes qwen templates carrying an `enable_thinking` toggle (qwen3-style) - qwen2-family templates matched no rule, the parser resolved to disabled, and a tool-calling model's `<tool_call>` markers were served as plain prose (HTTP 200, `tool_calls` never populated). The detector is now named per family the way upstream's own detection table maps it (`qwen3*` -> `qwen`, `qwen3*coder` -> `qwen3_coder`, `qwen2*` -> `qwen25`), unknown families keep `auto`. Pinned by a new `tests/sglang.rs` argv battery.
- **`model_overrides.<model>.extra_args` no longer silently drops flags the argv builder owns but does not emit.** The mistral.rs forwarding loop skipped a static owned-flag list unconditionally, while `--tok-model-id` is only emitted in the multimodal branch - so a compile-validated user pair for a text GGUF (the escape hatch for the mistral.rs sliding-window-attention refusal) was accepted by validation and then discarded at spawn. The skip-list is now derived from what the builder actually emitted: builder-emitted flags still win (a derived multimodal id beats the user pair, exactly once), and owned-but-not-emitted flags ride through as the intended escape hatch.

### Added

- **Weights-manifest admission teaching.** Spawn admission now reads `model.safetensors.index.json`, not just `config.json` declarations: tensors named `*.packed` mark a custom quant code store (PolarQuant/EOQ-style research formats that only the repo's own Python loader can dequantize), which is refused on every engine lane with the evidence and levers named instead of an opaque weight-load death. A vision-tower config without `preprocessor_config.json` now distinguishes a genuinely incomplete multimodal pull (re-pull advice) from a text-only quant of a multimodal base - a vestigial tower declaration where re-pulling the same repo can never produce the artifact (export-as-text-only or serve-an-official-build advice).

## [0.23.0] - 2026-10-08

### Added

- **RPC fleet lane: one daemon, many machines.** Any spare box can now join the serving fleet. `blazar rpc worker` proxies a stateless llama.cpp RPC worker (the engine binary speaks the ggml RPC protocol; the worker owns process lifecycle and shuts down cleanly on INT 130 / TERM 143 / HUP 129), and `blazar rpc status` introspects the whole fleet over the same wire protocol - backend version, reachability, and per-device host + VRAM totals, not just a ping. Fit verdicts (the admission belt, the impossible-floor refusal, and the J3 free-VRAM preflight) now count reachable workers' device totals into the machine's capacity budget, with a 10 s reachability cap; unreachable workers warn and skip instead of failing the check. Because the engine maps its device indices onto the RPC-first order, automatic tensor-split emission is suppressed whenever `rpc_servers` is configured (a manual split still rides through). `blazar doctor` gains a fleet check that cross-links `rpc status` output for triage. Config: global `rpc_servers` and per-model `model_overrides.<model>.rpc_servers`.
- **Per-model `tensor_split` overlay.** `model_overrides.<model>.tensor_split` now overrides the global `tensor_split` ratios for that one model (empty value inherits the global, mirroring the rest of the overlay family; validation is shared). Emission stays behind the lane's `--tensor-split` capability gate, and the planner gates - manual-split-spanning, parallel-pins-unset, and the auto-planner stand-down - read the effective pin, so a model-scoped split gets exactly the treatment a global one always had. The F2 rpc battery proves the overlay reaches the child argv (`--tensor-split 3,1` alongside `--rpc`).
- **`blazar certify` and Passport v1.** One command refreshes stale evidence (benchmarks and model-doctor runs via the autopilot staleness core; tuning is noted, never auto-run), then assembles a Passport v1 JSON document - identity, engine, hardware, profile, measured performance, capabilities, and verification chains - with absent axes as explicit nulls rather than missing keys. The human-readable card is a projection of the same JSON, so the two cannot drift; progress streams to stderr so `--json` output stays machine-clean.
- **Evidence axes on every benchmark row (schema v13).** `model_caps`, `bench_results`, and `bench_history` gain nullable quant, hardware-fingerprint, workload, and profile-hash columns, making every row self-contained evidence you can GROUP BY directly in SQL. Rows written by older binaries simply carry empty axes.
- **Decode-throughput prediction from measured bandwidth.** When `blazar plan` meets a model with no measurement of its own, it calibrates effective bandwidth as the median of `tps x model_bytes` over the relevant bench history and predicts decode t/s as bandwidth / target-bytes - stating the sample count and lane basis next to the number, and clamping to [0.05x, 20x] of the fastest sample so a stale or mismatched history cannot run away.
- **TypeScript SDK.** `sdk/ts` ships a zero-dependency `blazar-sdk` covering the chat, streaming, and ops surfaces - the same API coverage as the Python SDK for Node and browser clients.
- **Scorecard as a per-axis execution vector.** The scorecard composes bench and capability evidence into a per-axis execution vector instead of a scalar, so a high aggregate cannot hide a weak leg. `blazar plan` decision axes are labeled with their evidence class, and model-doctor evidence counts now accumulate across certificate runs.
- **Four-dialect conformance suite + proptest tier.** One semantic request is driven through OpenAI chat, Anthropic messages, Ollama chat, and Ollama generate and must return the same text and the same token accounting (`usage.prompt_tokens`, `usage.input_tokens`, `prompt_eval_count` are translation, not divergence) - streaming deltas included; the Responses surface is held to shape + status smoke. Below it, a proptest tier (proptest 1.11) pins the GGUF parser and image-URL translation invariants.
- **Stable error codes + `GET /api/errors` catalog.** Every gateway-rendered OpenAI-shaped error now carries a `blazar_code` string (`MODEL_NOT_FOUND`, `ENGINE_CIRCUIT_OPEN`, `INSUFFICIENT_MEMORY`, ...) that is additive-only and never renames or renumbers, alongside the existing `message`/`type`/`code` fields (numeric `code` stays the HTTP status). Typed choke points (supervision lifecycle, admission/preflight teaching refusals, auth and key-budget middleware, host guard) emit precise codes; all other `openai_error` sites derive a generic-but-stable code from the status, so the field is present on every path. `GET /api/errors` serves the machine-readable versioned catalog, and `docs/error-codes.md` mirrors it behind a drift-pin unit test. Engine-child errors forwarded verbatim and the Ollama-dialect lane keep their own shapes.
- **MCP stdio sandbox options.** `[[mcp]]` servers can now declare `env_clear` (start the child from an empty environment instead of inheriting the daemon's), `allowed_env` (the only parent variables it may re-inherit), `cwd` (pin the working directory), and `max_output_bytes` (cap on one stdout protocol message, minimum 1024). Invalid combinations are refused at boot with teaching errors (e.g. `allowed_env` without `env_clear`, sandbox options on a url server). stdio children's stderr is now piped and logged at `warn` with a hard bound (first 32 KiB per server) instead of being discarded. Existing configurations behave exactly as before: every option is opt-in and defaults off.
- **Grouped config sections (optional spelling).** `config.toml` may group related flat keys under `[gateway]`, `[routing]`, `[resources]`, `[speculative]`, `[diffusion]`, `[whisper]`, `[vision]`, `[yarn]`, `[reasoning]` or `[observability]`; the loader hoists them onto the same flat keys before parsing. Root-plus-section double-spelling and keys placed in the wrong group are refused with teaching errors; unknown groups remain hard errors; the flat form stays canonical for every tool.

### Fixed

- **Whisper 501 check no longer fails a live lane.** The teaching contract (501 + install/pull hint) is only observable when the whisper engine or a model is missing - on a box with both present the lane transcribes (200) and the live-validation check misfired as a hard failure. The engine-tag scan is hoisted to module scope (`whisper_tags`) and guarded by `whisper_lane_live()`, so the live-box case boundary-skips with a named reason. Live-proven: wave phase 32 pass / 2 boundary / 0 fail (was failing status=200).
- **Python SDK default port.** The SDK defaulted to Ollama's 11434; it now points at Blazar's 11435 out of the box, so a fresh install talks to the daemon without configuration.
- **Windows clippy gate.** The non-Unix branch of `rpc_worker_shutdown` tripped `clippy::map_unwrap_or` on the 1.98 Windows toolchain (both lints fire on the `map(..).unwrap_or(..)` chain). The ctrl_c await now discards its result and the handler returns the conventional 130 (128 + SIGINT) directly, matching the Unix branch.

### Changed

- **Schema-level one-active-engine invariant.** The `engines` table now carries a partial unique index (`one_active_engine` on `active WHERE active = 1`), so overlapping active flags are rejected by SQLite itself, not only by transaction discipline in `set_active_engine`. Legacy stores that somehow accumulated double-active rows are repaired at migration (keeper picked by the same lane preference `heal_active_engine` uses; all-lazy actives land at zero-active). Upserting an engine row with `active = true` now demotes any other active row in the same transaction - production paths already activated exclusively through `set_active_engine`, so observable behavior is unchanged. Declared foreign keys stay deliberately out: model-keyed evidence tables (bench history, capability certs, results, profiles) must outlive model deletion, and `job_events` already cascades manually in the correct order. Schema note: the evidence-axes migration lands as `user_version` 13 and this one as 14 on the integrated tree.
- **Release assets now carry SLSA provenance + CycloneDX SBOM attestations.** The release workflow attests every binary with GitHub artifact attestations (SLSA build provenance via `attest-build-provenance`, plus a CycloneDX 1.5 SBOM), so consumers can verify what was built and from which sources.
- **Install lanes and crates.io presentation.** `cargo binstall blazar` is documented as the prebuilt-binary lane alongside `cargo install`; README assets moved to absolute URLs so the crate page renders them; the crate readme points at the repository root; docs adopt a local-first framing across identity surfaces.
- **Gateway-overhead campaign receipts.** The 2026-10-07 overhead campaign's raw cells, plots, and run receipts are committed under `bench-artifacts/2026-10-07-overhead/` alongside the curated report, so the numbers can be re-analyzed without re-running the campaign.

## [0.22.0] - 2026-10-07

### Added

- **Python SDK on PyPI as `blazar-sdk`.** `pip install blazar-sdk` now installs the zero-dependency client (the import package stays `blazar`; PyPI's `blazar` belongs to the unrelated OpenStack reservation service). Packaging fixed along the way: the distribution was still declared `blazar` at version 0.1.0 while the code was 0.3.1 - the version is now single-sourced from `blazar/__version__` so packaging can never drift from code again. A dedicated `sdk-v*` tag lane (own version line, independent of the Rust workspace releases) builds the wheel, import-smokes it on a clean interpreter, publishes via PyPI trusted publishing (OIDC - no tokens stored anywhere), and verifies the public PyPI JSON API serves the tagged version before going green.
- **RoPE frequency and checkpoint-spacing knobs.** `rope_freq_base`, `rope_freq_scale` and `checkpoint_min_step` are first-class config keys (global and per-model overlay), pushed to llama.cpp lanes via the gated flags `--rope-freq-base`, `--rope-freq-scale` and `--checkpoint-min-step`. `None` (the default) keeps the values baked into the checkpoint. `validate.py` covers the new knobs with fixtures.
- **Checkpoint-declared quantization in the CLI.** `blazar model list/show/json` for safetensors checkpoints now read `quant_method` from the model's config.json (top-level or `quantization_config` nesting; torchao/awq/gptq) instead of guessing from the directory name - the name-derived column reported torchao int4 checkpoints as BF16. GGUF and MLX models are unaffected.
- **Config documentation drift gate.** `scripts/check_config_doc_drift.py` parses the `Config` struct fields (brace-depth, comment-aware) and fails CI when `docs/config-code-paths.md` (now 205 fields) falls out of sync with the code.
- **Remote URL scheme ladder.** `[[remotes]]` URLs are classified at boot: `https://` accepted everywhere; cleartext HTTP accepted on loopback, warned on private/LAN addresses, and refused for public hosts or hostnames (hostname != `localhost` counts as public - no DNS at validation). Per-remote `allow_insecure_http = true` downgrades the refusal to a loud warning for labs that must reach a legacy cleartext endpoint.

### Fixed

- **mmproj VRAM no longer double-charges the offload envelope.** The auto GPU-offload solver reserved projector bytes even when the vision projector was deliberately held back for lazy attach, pushing real 8 GiB-card demand into the under-offload band (a 5878 MiB model profile landed as ~999 layers-off). `resolve_gpu_offload` now charges mmproj bytes only when the projector actually rides the spawn (explicit `-mm`, `mmproj_force`, Attach policy, or engine flag), keeping the 85% pin envelope honest. Pinned by `unit__gpu_layers_pin_ignores_held_back_mmproj`.
- **mistral.rs lane: hard guard + grammar + vocab teaching.** Multi-ordinal `device_layers` on a single-GPU machine now fails at profile compile with an actionable message (the engine previously died at load with none). `pa_cache_type` is validated against the installed mistral.rs grammar (`auto`, `f8e4m3`) at config-write time. Llama.cpp-only knobs set on mistral.rs/MLX/SGLang models are now taught via `llama_vocab_knobs_set()` vocabulary teaching instead of silently no-oping, and the MLX profile carries the resulting warnings.

### Changed

- **Public cleartext-HTTP remotes are refused at boot.** A `[[remotes]]` entry pointing at a non-private `http://` host previously booted silently with its bearer key exposed on the network path; the scheme ladder now refuses it with a teaching error (escape hatch: that remote's `allow_insecure_http = true`, or use `https://` / an IP literal). Loopback and LAN HTTP remotes keep booting - LAN gains a warning line in the daemon log. Note for downgrade: an older binary reading a config that sets `allow_insecure_http` fails on the unknown field - remove the key when rolling back.
- **Slot adoption cap raised 8 -> 16.** The supervisor's adopt cap is a scheduling policy, not a VRAM guard; at 8 it was the binding constraint under 16-stream load. Tests rescaled to the new cap.
- **Benchmark suite refresh.** Chart/matrix/selftest pipeline rework; two new Oct 6 campaigns (`20261006-matched-conc`, `20261006-perf-lanes`) with full reproducibility receipts; regenerated plots and reports for prior campaigns; INDEX/BENCHMARK/README tables refreshed (1.4% gateway overhead, ITL p99 25.8 ms vs 75 ms for Ollama, 96.3 t/s at C8 matched-slots).

### Removed

- **Dead helpers `effective_lazy_mode` / `effective_spec`.** Both lost their last callers (verified by repo-wide search); their unit tests went with them.

## [0.21.1] - 2026-10-06

### Fixed

- **Concurrent config writes on Windows.** `persist_config` could fail one writer with a Windows sharing violation in two ways: two writers inside the same millisecond collided on one backup path (`config.toml.bak-<ms>`), and the copy/rename pair had no tolerance for a file being briefly held open by antivirus, the search indexer, or a concurrent writer - Windows, unlike POSIX rename, refuses the replace while that lasts. Backup names are now unique per writer (pid + per-writer counter), and copy/rename retry `ERROR_SHARING_VIOLATION` a bounded 8 times with linear backoff before surfacing the error unchanged. POSIX paths are untouched (the retry check only matches on Windows). Pinned by the concurrent-writers test, green on Linux, macOS, and Windows CI.
- **Release pipeline: draft-release healing.** Re-pushing a tag (delete + re-create) makes GitHub drop the existing release to a draft, and the asset-upload path never re-published it - v0.21.0 sat invisible with v0.20.0 still marked Latest until it was healed by hand. `release.yml` now clears the draft flag after every upload/create and claims `latest` when the tag is the repository's newest.

## [0.21.0] - 2026-10-06

### Added

- **Bare rerank alias routes + census truth (audit 2026-10-06).** llama-server documents `POST /reranking` as canonical with `/rerank` as its alias; upstream-native clients calling the bare (no `/v1`) spellings got a 404. Both are now mounted on the same passthrough lane as the prefixed forms (one endpoint, four spellings - pinned end-to-end by a compat test against the live forwarding path). The inventory drift guard got teeth: `aliases` entries in `docs/upstream-api-inventory.json` were display-only - `scripts/validate.py --phase=inventory` now fails when a listed alias is not a mounted route. The `/api/version` endpoint census also lagged the router: `POST /v1/chat/completions/{id}` (chat-completion update) was routed since the OpenAI-parity wave but never advertised; the census now carries it alongside the bare rerank spellings.
- **Native llama-server surface parity (audit 2026-10-05).** Two upstream routes were unrouted and one dialect bug fixed. `POST /completion` (native prompt completion, no `/v1` prefix) and `POST /embeddings` (native token-level batch dialect, `pooling=none`) are now mounted on the OpenAI forwarding lane - llama-server clients work against Blazar unmodified. Bug fix: `openai_proxy` hard-400'd model-less bodies, but upstream bodies on `/infill`, `/v1/systemone`, `/completion`, and `/embeddings` carry no `model` field (router-mode-only there) - direct-server clients posting them bare got rejected where direct llama-server accepts them. These native paths now resolve their target with the same chain as the engine-scoped surfaces (`X-Blazar-Model` > `?model=` > single hot child, extracted into shared helpers); OpenAI-dialect paths keep the hard 400 - silence there would route a typo to the wrong lane. The `/api/version` endpoint census carries the two new routes. To keep the surface from drifting piecemeal again, `docs/upstream-api-inventory.json` pins the upstream llama-server endpoint set (source + date) and `scripts/validate.py --phase=inventory` fails on any pinned endpoint that is neither mounted in the router nor explicitly exempted with a reason (38 checks green; exemptions: router-mode `/models*` management, legacy `/embedding` alias, upstream web UI).
- **Engine boot-flags: `sdcpp_extra_args` + `whisper_extra_args`.** Two config keys (and `BLAZAR_SDCPP_EXTRA_ARGS` / `BLAZAR_WHISPER_EXTRA_ARGS` env overrides, comma-separated) append extra boot flags to the sd-server and whisper-server children. The sdcpp tier rides ahead of per-model `extra_args` - engine last-wins, so a duplicate flag resolves to the model override with a compile warning naming the duplicate - and is the first-class lever for boot-time model addons (`--control-net`, `--ip-adapter`, `--photo-maker`, `--motion-module`, `--upscale-model`, `--lora-model-dir`, `--hires-upscalers-dir`, `--audio-vae`/`--audio-encoder`, ...). Both tiers pass the same reserved-pin and probed-manifest gates as the overlay. A `--backend` in the config tier owns device posture (the auto weight-split stands down - pinned live via `/proc/<child>/cmdline`: `--backend cpu` present exactly once, no `diffusion=` split token). The whisper tier appends after the pinned loopback/port/model/VAD argv and gate-checks every flag against the child's own `--help` surface at compile - a misspelling fails fast with a teaching error instead of a silently dead child; `--host`/`--port`/`--model`/`--vad`/`--vad-model` are reserved. Unset keys reproduce today's argv byte-for-byte.
- **Streaming lossy TTS.** `"stream": true` on `/v1/audio/speech` with a lossy `response_format` (`mp3`/`opus`/`aac`/`flac`) now streams live: each sentence is synthesized raw from piper (`--output_raw` at the voice's own sample rate, read from its voice json) and fed into a single persistent ffmpeg pipe (s16le -> codec -> muxer), so encoded bytes flow as they are produced - first audio arrives with the first sentence (~1 s on the rig) instead of after the whole clip transcodes. `wav` + stream teaches 400 (a WAV header needs total lengths up front - `pcm` is the raw streaming format), `pcm`/`pcm16` stream exactly as before, and the default without `stream` remains a fully-buffered byte-identical body. Client hangup kills the ffmpeg child (kill-on-drop); zero lingering piper/ffmpeg processes verified after every run. Live receipts for all four streaming formats (ID3 mp3, OggS opus, fLaC, ADTS aac magics) in `bench-artifacts/20261005-tts-stt-video-sota/` alongside a 10-cycle stream/stream/buffered hammer (30/30 clean).
- **Crash-window closure on the image/video job planes.** If an async image or video job's engine child dies mid-flight (admission eviction, crash, restart), the row used to wedge forever in `queued`/`in_progress` while `GET /v1/images/jobs/{id}` answered a misleading 404 ("no live diffusion child serves jobs") for a job that existed. Now the lane pollers and the Sora views (`GET /v1/videos/{id}`) close the orphan on first poll: the row flips to `failed` with a "child is gone - resubmit" hint, terminal rows keep serving from the durable ledger with no live child, and cancel works against the ledger when no child is alive. Live-pinned all three ways on a rig (admission-evicted image row, `kill -9` mid-generating video row, terminal row with no child).
- **Video mid-run previews: probed-negative.** The Sora `partial_images`/mid-render-preview surface stays a teaching 400, now with a probe receipt instead of an assumption: polled a live sd-server child mid-`vid_gen` - the job object carries `status`/queue position only (no progress fraction, no preview bytes), `/sdapi/v1/progress` and `/health` answer 404 on this build. `GET /v1/videos/{id}` therefore reports `progress` as 0-while-queued/100-at-completion only, and the API spec says so. Re-probe when an engine build grows a progress surface.
- **Operator switch: `BLAZAR_VRAM_OVERCOMMIT=0`.** The per-request `"vram_overcommit": true` escape hatch on video generation can now be disabled centrally: with the env set to `0`/`false`/`off`/`no`, requests pulling the lever get a teaching 400 naming the remaining levers, and the VRAM scratch refusal stops suggesting the disabled lever (an unset or unrecognized value leaves it enabled - posture never flips silently). Live-receipted both ways on a rig daemon: lever request -> 400 teach, over-budget request without the lever -> refusal ending "the vram_overcommit lever is operator-disabled".
- **Job-prune artifact cleanup.** `prune_jobs` (the 7-day terminal-row retention sweep at boot) now returns the spilled artifact paths of the rows it deletes, and the boot sweep removes those files best-effort (logged on failure, never fatal) - a pruned row's multi-MB render no longer lingers as an unreachable orphan in the jobs spill dir. Live probe artifacts for the whisper tdrz follow-up also landed: on a real tdrz model (`ggml-small.en-tdrz`), `tinydiarize` and `dtw` as per-request form fields show no observable effect on this engine build - both stay un-whitelisted as probed-negative (receipts `stt-tdrz-probe-*.json`).
- **STT diarization: `response_format=diarized_json`.** Stereo input (one voice per channel) now returns the OpenAI diarized shape `{duration, text, segments[].{id, start, end, text, speaker}}`: the gateway forces the child into verbose_json + `diarize=true`, strips the engine's `(speaker N)` text prefixes, rebuilds the joined `text`, and passes each segment's `speaker` through verbatim. If the child returns nothing mappable the route answers a teaching 502 - never a wrong shape under the diarized_json name. The stream lane teaches 400 (SSE carries no speaker labels). Live-probed on the whisper child: `diarize=true` and `no_language_probabilities=true` are accepted form fields (both now whitelisted - the latter drops `language_probabilities` from verbose_json), while `tinydiarize`/`dtw` showed no observable effect on this model and stay unlisted. `transcriptions`/`translations` treat `diarized_json` as a first-class format, async jobs replay the mapped body, and `/v1/audio/capabilities` documents the new format and shape.
- **Python SDK 0.3.1 - `Client.transcribe`.** Zero-dependency multipart transcription: `transcribe(path, model=..., response_format=..., **knobs)` uploads any local audio file, sends list kwargs (e.g. `timestamp_granularities`) per-value OpenAI-style, returns a dict for the JSON family (verified live: two-speaker `diarized_json`, word-timed `verbose_json`) or the raw string for `text`/`srt`/`vtt`. TTS `opus`/`aac` transcodes verified live alongside (`audio/ogg` + OggS magic, `audio/aac` + ADTS magic), completing the lossy-family receipts.
- **`/v1/audio/speech` full format family + `/v1/audio/voices`.** TTS now speaks the OpenAI format surface: `wav` stays the default (documented deviation - OpenAI defaults to mp3), `pcm`/`pcm16` stream as before, and `mp3`/`opus`/`aac`/`flac` are transcoded through optional system `ffmpeg` - argv built gateway-side from a fixed enum (client strings never reach the process), 60 s budget -> 504, ffmpeg failure -> 502 with the stderr tail, absent binary -> teaching 400 naming wav/pcm and the install hint. Native piper knobs (`speaker`, `noise_scale` 0..2, `noise_w` 0..2, `sentence_silence` 0..10 s) ride the request alongside `speed`; `instructions` gets an honest teaching 400 (voices are fixed personalities). New `GET /v1/audio/voices` lists installed voices (`{id, language, name, quality, installed}`) and `?search=` adds a HuggingFace voice search - URL-encoded, length-capped, 20 s budget, results capped at 50 with a `truncated` flag; a failed or timed-out search still returns the installed list with a `search_error` note.
- **STT word timestamps + engine-knob surface.** `/v1/audio/transcriptions` and `/translations` honor `timestamp_granularities[]` (`word`/`segment`, array or comma form): it forces `verbose_json` (an explicit different format is a teaching 400) and `word` switches the child into token-timestamp mode - the gateway derives per-segment `words[]` from token timings with SentencePiece-aware grouping, omitting untimed words rather than interpolating; the `x-blazar-word-timestamps: derived|unavailable` header states which happened. The forwarded-field whitelist grows by ten binary-verified engine knobs: `token_timestamps`, `suppress_non_speech`, `suppress_nst`, `vad_simple`, `vad_threshold`, `vad_min_speech_duration_ms`, `vad_min_silence_duration_ms`, `vad_max_speech_duration_s`, `vad_speech_pad_ms`, `vad_samples_overlap`. Cloud-only fields (`include`, `keywords`, `response_format=diarized_json`) teach 400 with the local menu. Async jobs record the request granularities and replay the enriched body; srt/vtt/text stay byte-verbatim relays.
- **Images: `quality`/`style`/`output_format` + `/v1/images/variations`.** OpenAI `quality` (`low`/`medium`/`high`/`xhigh`/`max`/`auto` plus `standard`/`hd` synonyms) scales `sample_steps` relative to the family's own default - fetched live from the child's capabilities and cached 10 min, never a hardcoded step count; explicit `steps` + `quality` is a teaching 400 (two dials for one knob). `style` (`vivid`/`natural`) presets `guidance.txt_cfg` for curated families and teaches elsewhere with the native knob named. `output_format` (`png`/`jpeg`/`webp`) validates per lane and passes through; `response_format: url` teaches `b64_json` (no asset hosting); `moderation`/`partial_images`/`background`/`input_fidelity` teach 400 honestly. New `POST /v1/images/variations`: the multipart `image` becomes a native img2img call (`init_image`, random seed, optional prompt with digit prompts preserved as strings), typed fields coerced (`n`, `seed`, `strength`, `output_format`, ...), stray file parts steered to `/v1/images/edits`, and the same admission/teaching/`async`/`stream` job modes as generations.
- **Sora verbs on `/v1/videos`.** `POST /v1/videos` accepts `seconds` (`"4"`/`"8"`/`"12"` or int - Sora's spelling) alongside native fields: frames = seconds x effective fps, fps taken from the child's vid_gen capabilities default when the client leaves it unset, normalized to the engine's 4n+1 cadence (the completed result's `frame_count` is the truth and feeds the echoed `seconds`). `GET /v1/videos` lists the durable video-job plane Sora-shaped (`object: "list"`, `first_id`/`last_id`/`has_more`); `GET /v1/videos/{id}` serves the Sora video object (status vocabulary mapped, `progress` when the live child reports it); `GET /v1/videos/{id}/content` returns the finished container bytes under the job's own mime (`video/webm`, animated `image/webp`, `video/x-msvideo`) - 404 until completed, 410 when pruned; `DELETE /v1/videos/{id}` cancels (best-effort on the live child, ledger marked) and answers `{object: "video.deleted", deleted: true}` idempotently. `remixed_from_video_id` teaches - no local I2V-from-video. Every Sora verb rides the existing durable jobs ledger; no parallel subsystem.
- **Realtime v2 events.** `/v1/realtime` grows: `session.update` (voice/stt_model/instructions validated, applied from the NEXT turn, `session.updated` echo), `input_audio_buffer.clear` (`...cleared` confirmation), `response.create` (force a turn on the buffered audio), `response.cancel` (silent flag honored between pipeline stages - the in-flight chat stream itself is not mid-cancellable, documented; both checkpoint outcomes emit `response.cancelled` with a `transcript_delivered` marker when text already shipped), `conversation.item.create` (text items feed later turns as context, bounded 16 items / 8192 chars oldest-evict, `conversation.item.created` echo with server-assigned id), and structured `input_audio_transcription.failed` alongside the legacy error event. The original six-event contract stays byte-stable; out-of-band events during a running turn get a teaching error instead of being dropped.
- **Python SDK 0.3.0 - media methods.** `Client.voices(search=None)` lists installed (+ remotely searched) TTS voices; `Client.speech(voice, text, response_format=..., **native)` returns `(content_type, audio_bytes)` covering the full wav/pcm/pcm16/mp3/opus/aac/flac family with the native piper knobs passing through as keywords. Still zero-dependency (stdlib only).
- **Measured KV-quant receipts in `/api/explain` + `--ppl-kv-rungs`.** The `kv_advisory` block now carries a `measured` array when the exact checkpoint has perplexity receipts: `crates/blazar-gateway/registry/kv-quant-quality.json` is compiled into the gateway and matched per model (basename, case-insensitive), one receipt per measured context window, each stamped with engine tag, corpus, ctx, and the bench-artifact source - `null` when the model was never measured, never a borrowed number. First receipts (Qwen3.5-9B Q4_K_M, identical corpus/chunks): at ctx 2048 (b11393-cuda) f16 5.374+/-0.224, q8_0/q8_0 5.362+/-0.223, q4_0/q4_0 5.371+/-0.223 - all three rungs ppl-equivalent within error bars; at ctx 32768 (b11417-cuda, f16 does not fit the 8 GiB card at that window) q8_0/q8_0 3.547+/-0.037 vs q4_0/q4_0 3.530+/-0.037 - the 0.017 delta is inside the bars. The capacity-forced `q4_0/q4_0` choice is quality-free at both measured windows; cross-window ppl values are not comparable and the registry notes say so. The harness grows `--ppl-kv-rungs f16,q8_0/q8_0,q4_0/q4_0` to reproduce the A/B through `llama-perplexity` (`--cache-type-k/-v` per rung, same corpus and ctx; the f16 rung keys identically to historical cells so resumed campaigns stay compatible).
- **Quality-lane status is stamped everywhere, not inferred.** `bench_matrix` writes `quality-status.json` beside `campaign_cmd.txt`, prints the lane verdict in `benchmark.md` (header bullet), the publication report (quality section line), and `summary.txt` (footer) - `ran (n cells, suites)`, `skipped (--skip-quality ...)`, `error (ran, no scored rows ...)`, or `not-measured`, each with its reason. A report whose speed numbers carry no checker-verified quality receipts now says so at the top instead of leaving an empty table to interpret.
- **MCP Streamable HTTP transport (`[[mcp]]` url).** Servers can now be
  remote endpoints (`url = "http://host/mcp"`) alongside local stdio
  commands - exactly one of `command`/`url` per server, validated at
  boot. The gateway speaks the MCP 2025-06-18 Streamable HTTP transport:
  POST with `Accept: application/json, text/event-stream`, single-JSON or
  SSE-framed replies (interleaved server notifications skipped),
  `Mcp-Session-Id` captured at initialize and carried on every subsequent
  request, `MCP-Protocol-Version` echoed back, best-effort session
  `DELETE` on daemon shutdown. A dead/expired HTTP session (404,
  transport error) re-initializes on the next call. `/api/mcp` shows the
  transport (`stdio`/`http`) per server.
- **Mixed-turn MCP mediation is protocol-complete.** When a model turn
  mixes caller-owned tool calls with `mcp__` calls, the gateway executes
  its namespaced calls and answers the caller-owned ones with an explicit
  placeholder result (naming the tool and who runs it) instead of
  dropping them - no dangling `tool_call` reaches the next round.
- **Config-wide MCP default (`mcp_default`).** `"all"`, a server name, or
  `"none"` - applied when a request carries no `mcp` field and no
  `x-blazar-mcp` header, so stock OpenAI/Anthropic/Ollama clients use the
  `[[mcp]]` tool catalog with zero MCP knowledge. Request-level selection
  always wins; `"none"` opts a single request out. Validated at boot
  against the configured server names. README gains the integration
  guide ("MCP tool calling for any client").

- **Gateway MCP tool catalog (`[[mcp]]`).** Configured stdio MCP servers contribute tools to any dialect lane, per request: body field `"mcp": "all" | "<server>"` or header `x-blazar-mcp` (header wins; the field is stripped before forwarding). The gateway injects the namespaced tools (`mcp__<server>__<tool>`, collision-proof against caller tools), runs the model -> tool-call -> result loop against the child itself, executes MCP calls over stdio (initialize -> tools/list with cursor pagination -> tools/call, per the MCP 2025-06-18 spec), and stamps `x-blazar-mcp: rounds=N` on the response. Every engine gets tool use with zero child-side MCP support. Bounds: max 4 tool rounds per request, per-server `timeout_secs` (default 30) on every call, streaming requests refused with a teaching 400 (the loop is buffered by design in this release). The `/api/mcp` status plane lists configured servers report-only (never spawns). Lifecycle wired: sessions shut down beside engine children on daemon stop (stdin close -> wait -> SIGTERM).
- **Sleep state surfaced in `/api/ps`.** llama.cpp children rest under `--sleep-idle-seconds` (VRAM released, next request pays the wake) - `ps` rows now carry `blazar_sleeping: true|false`, probed from each child's `/props` through the engine-level fetch list with per-child auth, concurrently under a tight cap so `ps` stays fast. The field is absent when the child reports no sleeping state (non-llama engine, probe failure) - absence means unknown, never guessed.
- **First-party Python SDK (`sdk/python`).** Zero-dependency (stdlib `urllib` only) client speaking the native OpenAI-compatible surface plus the operational endpoints: `chat()` (with `tools`, `best_of`, `mcp`), streaming generator over SSE, `ollama_chat()`, `models()`, `ps()`, `explain()`, `failover()`, `mcp_servers()`. Errors raise `BlazarError` carrying the gateway's teaching message verbatim. `PYTHONPATH=sdk/python python3 examples/demo.py` runs it against a live gateway.
- **SDK 0.2.0 - realtime voice, batches, metadata.** `Client.realtime(model)` opens a `/v1/realtime` session over a raw-socket RFC 6455 WebSocket (still zero dependencies); `RealtimeSession.voice_turn(pcm)` returns transcript, reply text, and spoken PCM in one call. `anthropic_batch_create/_get/_results/_cancel/_delete` wrap the Anthropic Batch API (JSONL rows parsed), and `metadata_update(completion_id, metadata)` edits completion cards. The MCP-mediated lane now carries the same `x-blazar-structured-output` receipt and persists metadata cards as the proxy lane (parity fix found live).
- **Failover chains (`[[failover]]`).** Ordered local-or-remote targets behind one alias: a request naming the alias resolves sticky-but-ordered - first healthy target serves, a failing one (5xx, 404, or a blazar-shaped admission error like fit refusal) benches for `min_residence_secs` (default 30, the anti-flap guard) and the next target takes over inline; when every target is benched the sticky one keeps serving (availability over purity). Chains compose existing primitives only - local targets rewrite to the bare model, remote ones to the existing `remote:model` routing lane - and all three dialect lanes participate (OpenAI, ollama, Anthropic; the Anthropic lane is local-targets-only by design and teaches why). Every attempt and switch is observable: `x-blazar-failover` + `x-blazar-served-model` response headers, `failover_switched` events on `/api/events`, and an admin plane at `/api/failover` (list, `/{chain}` detail, `/{chain}/pin` + `/unpin` to force or release a target). Keys admission re-charges per retry attempt - each attempt is real work.
- **`/v1/realtime` - WebSocket voice turns, no external service.** One connection, one protocol: `session.created`, `input_audio_buffer.append` (base64 PCM16 mono; binary frames accepted raw), `input_audio_buffer.commit` -> `input_audio_transcription.completed` (local whisper lane) -> `response.audio_transcript.delta`/`.done` (any chat model) -> `response.audio.delta` chunks + `response.audio.done` (piper voice, `?voice=` selects). Query params pick the chat `?model=`, the voice, and `?stt_model=`; the same bearer-key middleware guards the upgrade; buffers are capped (20 MiB) and sessions bounded (120 s idle, 600 s hard). Every failure teaches (`transcription_failed` names the pull command, `model_failed` carries a body excerpt); a TTS failure degrades to text-only with an explicit error event instead of a silent stall.
- **Anthropic Batch API (`/v1/messages/batches`).** The full upstream shape on a local daemon: create with up to 100 000 `{custom_id, params}` requests (charset-validated `^[a-zA-Z0-9_-]{1,64}$`), poll `processing_status` through `in_progress` -> `ended` (or `canceling`), fetch `/results` as jsonl rows (`message` / `errored` with typed errors / `canceled`), list, cancel (between items - remaining rows come back canceled), and archive via DELETE. Items replay through the live `/v1/messages` translation lane so every wave-A accounting benefit (cached-token fields included) applies; retention is 24 h like upstream; the OpenAI batch surface keeps its own routes and the two dialects refuse each other's rows with a teaching 404.
- **Completion metadata cards + `POST /v1/chat/completions/{id}`.** A non-stream chat completion created with a `metadata` object (<=16 string keys, <=512 chars each - validated at create with teaching 400s) persists a slim card (store schema v12, additive migration, capped at 4096 cards); the update route edits the metadata post-hoc OpenAI-style and returns the card. Unknown ids, streamed creations, and aged-out cards get an honest teaching 404 instead of a fabricated row.
- **Structured-output receipt header (`x-blazar-structured-output`).** Every constrained generation now self-identifies on the response - `json_schema`, `json_object` (from either `response_format` or the ollama `format` field), or `gbnf` (raw grammar passthrough) - so clients and receipts can prove the constraint was active instead of trusting the body shape. Absent when the request is unconstrained; stamped on both the OpenAI passthrough lane and the ollama translated lane.
- **`/api/explain` KV-quant advisory.** The routing card's cache block gains `kv_advisory`: what the model runs today (`f16 (engine auto ladder)` when unset), the next concrete step (`cache_type q8_0` at >=32 k ctx, then q4_0 with its accuracy caveat), and why - derived from the same kv/ctx facts the card already shows, never invented byte counts; mlx layouts say `applies: false`.
- **Anthropic usage carries cache accounting.** `/v1/messages` responses and streams now include `cache_read_input_tokens` (and a zero `cache_creation_input_tokens` placeholder) - non-stream from the child's `cached_tokens`, streams corrected on the final `message_delta` exactly like the existing F49 input-token fix, `message_start` carrying the honest zero.
- **ollama `tool_name` on tool results.** ollama-dialect tool-result messages may carry `tool_name` (the api.md field that tells the model which tool produced the result); the inbound translation maps it onto the OpenAI `name` slot children understand, explicit `name` wins, and replays round-trip.
- **`/props` served through the scoped proxy.** llama-server's `POST /props` (full `default_generation_settings` card) is reachable when the engine supports the flag - the spawn emits `--props` (manifest-gated; older engines get the usual teaching warning + `blazar engine update` escape) and the route rides the same model-scoped child proxy as `/slots`.
- **`blazar plan <model>` - the pre-run decision preview.** One read-only card assembled from what Blazar already knows: store identity (repo, quant, size, params, arch, train context), the daemon's live `/api/explain` routing card when it is up (engine, effective context with its source, KV ladder, speculation, warm state), the measured profile (`pp`/`tg` means + score, dated), the capability certificate (dated), and NEXT actions that only fill real gaps. Never pulls, never probes, never boots a daemon; a target that is not local but parses as a pull target falls through to the upstream fit preview plus a pull hint.
- **`blazar run` ready-card.** Interactive single-shot and REPL sessions now print one line of the daemon's real decision (engine, context + source, KV, spec mode, warm/cold) before the first token - taken from the same card `plan` shows in full, never re-derived client-side. Piped single-shot output stays byte-identical for scripts and receipts.
- **`blazar run --intent <class>`.** One word instead of a dozen knobs: `agent`/`coding` -> high queue priority for the whole session, `batch` -> low (yields to interactive traffic), `reasoning` -> `think=true` on every turn including single-shots, `vision` -> projector-sidecar preflight that refuses with the fix command instead of a mid-chat 500. The mapping is thin and printed; explicit flags still win; media lanes say so instead of ignoring the flag.
- **`blazar config preset <balanced|fast|quality|agent|max-throughput>`.** Five one-word postures over a handful of root config knobs (speculation policy, adaptive batching, slots, cache types, deterministic decode, tool-call recipe), each applied as a sequence of validated writes with old->new printed per knob and a single atomic persist - a rejected posture can never write a partial file. Bare `config preset` lists the postures; repeated applies are idempotent.
- **`blazar scorecard <model>`.** One-page, dated card assembled purely from stored records: identity, measured performance per bench test with the engine tag, and verified capability probes from the model-doctor certificate. Missing records print honest gap rows naming the command that fills them; nothing is ever re-run.
- **`blazar doctor --fix`.** The safe heal set on demand: legacy whisper/piper tree adoption, stalled-install debris sweep, and model-row reconciliation - the same idempotent fixes `serve` runs at boot. Disk-moving fixes are skipped with a note while the daemon is up; per-fix outcomes print before the normal report (JSON variant included).
- **`blazar connect` timestamped backups.** Every client-config write (create or merge) first copies the existing file to `<name>.blazar-bak-<timestamp>` - generations never overwrite each other - and the report prints the backup path plus the exact restore command. An existing-but-unreadable target is now backed up before being written instead of silently clobbered.
- **Capability certificates gate admission.** A chat request whose strict needs (non-empty `tools`/`functions`, image parts, JSON `response_format`/`format`) hits a VERIFIED-FAILED probe on the model's certificate - same engine kind still serving - is refused with a teaching 400 naming the probe, the verification date, sibling guidance, and `blazar model-doctor <model>` to refresh. Fail-open everywhere else: absent probes, `N/A` verdicts, missing certificates, and certificates whose engine kind can no longer be resolved (pruned build, lane switch) all pass, and the live sentinel keeps watching responses. Wired into both the OpenAI and ollama chat lanes.
- **`blazar autopilot` - observe -> recommend -> (with `--apply`) act.** Reads every local model's stored records (bench stamp, tuned-profile stamp, certificate stamp) and recommends only real work in onboarding order: bench when unmeasured, tune when the bench is newer than the adopted profile, model-doctor when the certificate is missing or older than 30 days. Every rec cites its stored datum; diffusion/video lanes get certificate work only (no chat-pp/tg busywork); `--apply` runs the list sequentially through the same commands, continuing past failures. Zero daemon mutation - the analysis is read-only by construction.
- **`blazar storage` per-model tiers.** The storage report gains a MODEL TIERS section: each local model's place in the hierarchy (VRAM resident vs cold, disk size), the remote-peer count with a pointer to `blazar route` for live peer checks, and a daemon-down note when the resident list is stale. `--json` carries the same rows (`tiers.models[].vram_resident/disk_bytes`, `tiers.remote_peers`).
- **`blazar connect opencode` and `blazar connect pi`.** Two agent-harness lanes on top of the OpenAI-compatible endpoint, with config shapes verified against opencode's published schema and pi-mono's official docs: `opencode` merges a `provider.blazar` block (`@ai-sdk/openai-compatible`) into `opencode.json` (XDG-aware; JSONC-commented files fall back to a printed snippet instead of a destructive rewrite), `pi`/oh-my-pi merge a `providers.blazar` entry into `~/.pi/agent/models.json` (`api: openai-completions`). Both carry capability-driven model metadata - tool-call, reasoning, and vision flags plus the training-context limit - straight from the model-doctor certificate, and both get the same backup + test-request + rollback treatment as the other clients.
- **`blazar bench` results are durable.** Plain `bench` used to print and forget; only `tune` persisted. Bench now upserts its measured rows into a new `bench_results` store table (schema v11, additive migration), and `scorecard`/`plan` MEASURED fall back to it when no tuned profile exists - labeled honestly as `(blazar bench)` vs `(tuned profile, blazar tune)`, score line only for tuned runs. Re-benching the same model+lane is no longer necessary to keep the card filled.
- **`POST /v1/classify` + `blazar classify` - classification as a first-class lane.** Decision models (modern-bert classifiers, Laya-class system-one scorers) answer with a calibrated label distribution, not prose: `{model, input, labels[]}` in, sorted `{label, probability}` + `top` + `confidence` out, translated onto the child's `/v1/systemone` surface through the proven admission/routing pipeline. model-doctor certifies a `classify` probe for decision-class rows and the scorecard renders it; non-classifier models get an honest N/A. Certificate reads now resolve the LATEST verification across engine lanes (both caps getters order by `tested_at`).
- **`blazar connect --all-models` + a capability-tiered default.** The default connect model is no longer "whatever `/api/tags` lists first" - it is picked by a three-state capability ladder (chat+tools PASS > chat PASS > text-lane uncertified; certified-FAIL and non-chat models never lead the menu), and `--all-models` lists every tiered candidate in one write instead of one `--model` invocation per entry. Repeated writes accumulate menu entries instead of replacing them.
- **Web console at `/ui`.** The daemon now serves a zero-dependency, offline console page (`include_str!`-embedded HTML, vanilla JS, dark theme): dashboard (TTFT/TPOT p50/p95/p99 with warm/cold split, prompt/semantic-cache counters, live engine table), models with warm/cold state, engine inventory, compute (GPU census with per-device tenants, external GPU processes, and remote peers), stored benchmarks, jobs, and sessions. The page only composes existing read-only endpoints - it cannot mutate state - and every section renders an honest error row instead of hiding when an endpoint is unavailable.
- **`GET /api/fabric` - the ComputeFabric read-model.** One JSON inventory of everything compute-ish the daemon can see: CPU cores/RAM, GPUs from a live `nvidia-smi` census (falling back to the engine manifest's device list, then to an empty list with a note - never a guess), resident models joined to their device by census key with per-process VRAM, external GPU processes, installed engines with the active one flagged, and federated peers from the capacity cache. A read model by design: placement stays with the spawn planner and the one-active-engine invariant.
- **`GET /api/quantiles` and `GET /api/benchmarks`.** `/api/quantiles` exposes the latency histograms as p50/p95/p99 blocks in milliseconds (TTFT, TPOT, warm/cold TTFT) plus prompt-cache and semantic-cache counters - zero-observation blocks render `null`, never a misleading `0`. `/api/benchmarks` lists every stored benchmark and tuning record (model, lane, measured date, test names, tune score + date when present) from two single-query store inventories - nothing re-runs.

### Fixed

- **`engine update` no longer reports failure when the gate baseline went stale - and the install now names the stable release it carries.** Two defects one symptom: (1) the F7 regression gate hard-errored (`gate: baseline engine ... pruned` / `gate baseline model ... no longer pulled`) after retention (default `keep_tags=1`) removed the engines the last bench row referenced - the update HAD installed and activated, but the propagated error skipped prune/summary/daemon-restart and read as a broken update. Stale baseline references now skip with a dim teaching line, honoring the gate's own skip-when-nothing-to-compare contract (a real >10% decode regression still rolls back and errors). (2) Engine tags are b-dialect while users track vX.Y.Z names: nothing on the Latest channel ever said "v0.6.0" even when the active build WAS the v0.6.0 build (upstream's stable marker `nightly-tag.txt` says `b11429`). `engine update` (check + install), the `engine list` header hint, and doctor's engine-currency row now dereference upstream's stable marker and annotate: `up to date: b11429-cuda active (stable v0.6.0)`, `installing upstream engine b11429 (stable v0.6.0)`, newer builds read `newer than stable v0.6.0`. Marker fetch is advisory (offline/rate-limited degrades to plain wording, dim note on error); pinned by wiremock (marker deref + non-v latest -> none) and unit pins for the alias folding and both gate-skip paths.
- **Buffered long-generation requests no longer evict a healthy engine.** The header-phase bound (`child_header_timeout_secs`, default 120 s) defends against a wedged child - but a buffered (non-stream) request emits response headers only when the full body is computed, so a legitimate >120 s generation looked identical to a wedge: the request 504'd, the whole child was synchronously evicted, and every sibling in-flight stream on a multi-slot instance died with it. Neither peer server does this (vLLM caps no generation - its timeouts cover shutdown/health; ollama's famous timeout is model *load*, ollama/ollama#5081). On expiry the gateway now probes the child's `/slots` first: any slot actively generating means a healthy child mid-generation - no eviction, and a teaching 504 that names both remedies (`"stream": true`, or raise/zero the knob) while the child keeps serving others; all slots idle or the probe failing falls through to the original wedged-child eviction, unchanged. Pinned end-to-end both ways on the stub child: a busy-slot park returns the teaching 504 with the child still resident and serving the next request, and the classic wedge still evicts, retries once, and reports itself. Mechanics, norms citations, and the parked live repro (reason-suite ruminator prompt preserved) live in `bench-artifacts/20261005-header-timeout-504/`.
- **Reasoning quality suite actually enables thinking.** The harness's reasoning tasks (seeded multi-step arithmetic, `checker: "numeric"`) ran through the checker-agnostic branch - `max_tokens 200`, thinking off - so a thinking-class model answered instantly and wrong: reason scored 0/12 while the same tasks passed by hand through `/v1` with thinking on. The suite now gates on `numeric` (the actual checker value), sends `think: true` with an 8192-token budget and a 600 s task timeout, and the concurrency probe does the same per-worker so a conc delta measures batching, not mode. First honest receipt on flagship defaults (r5, seed 1337): **reason 7/12 serial** (7 convergers exact-correct in 15-44 s; 5 failures are honest 8192-cap ruminations, not transport errors) and **conc 17/18 at C=4 with zero errors** - concurrent batching costs one task, none of the previous 6/18. Gateway-side finding recorded in the campaign: buffered (non-stream) long-reasoning requests can trip `child_header_timeout_secs` (default 120 s) because headers wait for the full body - raise the knob for reasoning workloads; streaming never trips it.
- **Predictive preload learns from unused respawns instead of churning forever.** A predicted model that spawned, never served a request, and idle-evicted used to be re-preloaded on the next reaper tick for as long as the edge count held (a ~30 s respawn loop under test timings, ~every `idle_timeout_secs` in production - full spawn + VRAM churn + RAM repage each cycle, with backoff only ever arming on spawn *failure*). The transition graph now gets negative feedback: a served request clears the awaiting-use flag (the prediction came true), while an evict-without-use halves the incoming edge counts for that target (dropping zero edges) and logs `predictive preload unused: transitions decayed`. One stale target converges to silence in ⌈log₂(edges)⌉ evictions; live-verified end-to-end on a two-model rig (count 6 -> preload -> decay to 3 -> preload -> below the 3-edge floor -> permanent silence, source model untouched).
- **Vision requests against a projector-less model teach instead of 500-ing.** A chat-family request carrying images to a model with no mmproj sidecar attached used to reach the engine and die as a buried `500 ... hint: mmproj`. The row already knows - admission now answers `400` with the exact fix (`blazar mmproj <model> <mmproj.gguf path>`, attach while stopped) before any spawn; plain text chat is untouched, and the media lanes (whose vision encoder rides argv) never trip the gate.
- **mlx tool calls route through the gateway-rendered lane.** mlx-lm 0.32.0 reports `finish_reason: "tool_calls"` but drops `message.tool_calls` at serialization (verified against the raw child: the model emitted the call, the server discarded it). Tool-bearing requests on the mlx lane now ride the gateway's own tool grammar on the raw-completion lane even under the default `child` recipe; image requests keep the native multimodal lane. A model that still echoes instructions instead of calling (the 0.5B on mlx) keeps its honest tools=FAIL certificate and the gate keeps teaching.
- **`model-doctor` can re-certify a failed model.** The capability gate 400'd the doctor's own probes against a stored FAIL certificate - a failed model could never re-measure itself (the probes measured the gate, not the model). Prober requests now carry `x-blazar-model-doctor` and the gate stands down for them; re-certification records true verdicts again.
- **`/api/evict` resolves `name:quant` forms through the canonical ladder.** Evicting by the exact string `/api/tags` renders used to no-op `200` while the model kept serving; instance keys hold bare store names, so the call now resolves through the shared ladder (exact -> colon-swap -> bare stem -> prefix).
- **Console Jobs tab reads the real `/v1/jobs` shape.** The endpoint returns `{count, data}`; the renderer probed two other shapes and always rendered an empty table.
- **Encoder-class models teach instead of stalling `bench`/`tune`/`autopilot`.** bert/modern-bert/nomic-bert/t5encoder/xlm-roberta checkpoints cannot produce llama-bench's generative decode columns - llama-bench aborts after long CUDA init (hours-class on some). `bench`, `tune`, and the autopilot recommender now refuse the class up front with the honest alternatives (embedding speed is per-request in `/metrics`; capabilities via `model-doctor`), so autopilot no longer recommends unsatisfiable work.
- **`--help`-visible one-word UX surfaces joined the validation harness.** `plan`, `scorecard`, `autopilot`, `config preset`, `doctor --fix`, and `run --intent` have live no-mock phase coverage (`wave13`), their manifest rows, and flag mappings; command-completeness enforcement moved to the end of the run where all evidence has landed.
- **Agent harnesses can send system messages mid-conversation.** OpenAI-dialect requests place `system` blocks after user turns (opencode does); Qwen3-class chat templates hard-fail those with a Jinja `System message must be at the beginning` 500. The gateway's single-parse child-mutation pipeline now hoists every plain-string system block to the head and merges them into one leading system message (blank-line joined, original order kept) at the engine boundary - every dialect (OpenAI, ollama, Anthropic-translated) benefits. Structured multi-part system content is left untouched (fail-open to the child's own error). Verified live: the exact payload that 500'd on qwen3.5-9b now answers, and `opencode run` + `pi -p` complete full chat and tool-read sessions against blazar.

## [0.20.0] - 2026-10-03

### Security

- **Loopback gateway hardened against browser-borne attacks (DNS rebinding + cross-origin).** When bound to a loopback address the gateway now validates the `Host` header (localhost names, local/private/link-local IP literals, `*.localhost`/`*.local`/`*.internal`, machine hostname; anything else gets a 403, preflights and `/health` stay open) - the same defense ollama shipped for CVE-2024-28224 - and the CORS default flipped from deny-all to a local-origin allowlist: `localhost`, `127.0.0.1`, `[::1]`, `0.0.0.0` on any port plus desktop-webview schemes (`app://`, `file://`, `tauri://`, `vscode-webview://`, `vscode-file://`) are always allowed, `cors_origins` entries are added on top, and `"*"` restores any-origin. Non-browser clients (SDKs, curl, AI CLIs) are untouched: they send no `Origin` and their `Host` is a local literal. Non-loopback binds keep their pre-guard semantics deliberately.

### Added
- **Reranker-class checkpoints are served, not just stored.** bge-reranker-style GGUFs (pooling_type = rank, or the bert architecture) now spawn their llama-server child with `--embeddings --reranking` - `POST /v1/rerank`, the `/v1/reranking` alias, and ollama-style `/api/rerank` return live relevance scores end-to-end. The detection follows upstream semantics exactly: rank-pooling KV or `arch = bert` (exact match - modern-bert is deliberately excluded: its classifier head core-dumps upstream under rank pooling, verified live), no `--pooling` flag is ever sent on this arm (an explicit pooling value neutralizes `--reranking` upstream - 501), and engines whose manifest lacks the flag get a teaching warning with the `blazar engine update` escape instead of a broken boot.
- **Detached daemon auto-boot survives port races.** `ensure_daemon` now watches the spawned child process: a spawn that loses the bind race (another daemon mid-drain, a foreign listener) exits within milliseconds and is retried - bounded at 3 attempts with backoff and a healthy-recheck between attempts - instead of stalling the full 30s budget on a dead process. A respawn happens only after an observed exit, so two daemons can never stack; a live-but-slow child keeps the whole budget. Auto-boot also yields early (~5s instead of 15s) when a systemd unit is up but serving a different port.

### Fixed
- **Anthropic/OpenAI request fidelity through the gateway (single-parse pipeline).** Three body mutators (include_usage forcing, child-model rewrite, per-engine think management) each re-serialized from the original parsed body, silently dropping their predecessors' edits - every default-shaped mistral.rs chat 400'd with "model not found" and sglang/mlx/mistral.rs streams lost the usage flag. All mutations now apply to one parsed value with a single serialization, byte-identical passthrough when nothing changes; responses (buffered and SSE, frame-preserving) re-stamp the model name to the caller's exact spelling so child-internal ids never leak.
- **`config get/set/unset` understand bare section keys.** Unpinned settable leaves answered "unknown config key" (get), `unset ttl_secs` claimed "not pinned" while the pin stayed (unset), and section parents (`config set sglang x`) died in a raw TOML parse error. All three arms now share one key classifier - root knob, section parent (teaching with the leaf list), single-section leaf, or ambiguity - so bare and dotted forms behave consistently, and a root-key write can no longer clobber a same-named pin inside `[engine_env]`.
- **Video scratch gate prices the documented request dialect.** `width`/`height` numeric fields were invisible to the VRAM gate (only the `size` "WxH" string was read), so a 320x320 request was priced as the 512x512 default and over-rejected on 8 GiB cards the calibration says fit. Both dialects now feed the gate.
- **mlx context metadata (ctx = 0) is treated as unknown, not a zero ceiling.** Requests through the mlx lane no longer emit spurious "hit the context ceiling (0)" / near-limit warnings; truncation and near-limit logic skip absent windows.
- **Empty-string `mmproj_path` (legacy/hand-edited stores) reads as no projector.** A `""` dialect could classify a text model as multimodal, silently skipping cache_reuse and forcing projector-offload flags.
- **`model-doctor` renders the TESTED timestamp.** The certificate table printed "TESTED unknown" for numeric epochs; it now renders `YYYY-MM-DD HH:MM:SS UTC` (dependency-free civil-calendar conversion).
- **Diffusion child narrowing accepts store aliases.** `?model=` on the capabilities and job routes matched only the child's canonical registered name, so the alias a caller actually uses (e.g. `wan_2.1` vs `wan_2.1_comfyui_repackaged`) missed its own family with "no live diffusion child"; both spellings now resolve through the same model resolution the spawn path uses.

### Changed
- **Workspace upgraded to Rust edition 2024; sysinfo 0.33 -> 0.39; dependency lockstep refresh.** All four crates compile under the 2024 edition (MSRV now 1.95, declared via `rust-version`) with clippy pedantic green under the edition-gated lints - the machine-applied let-chain migration collapsed `if let { if }` nests into `&& let` chains workspace-wide (semantics identical, compiler-verified). Edition 2024 makes `std::env::set_var`/`remove_var` unsafe: the test suite's 27 env-knob sites now go through audited `set_env`/`remove_env` wrappers whose single `unsafe` block documents the nextest process-isolation safety argument, and the one production mutation site - engine probing under `engine_env` in `register_local` - no longer touches the gateway's own process environment at all: `probe_with_env`/`run_list_devices_with_env` apply the pairs to the probe children via `Command::envs`, closing a real race where a concurrently spawned serving child could inherit the probe's transient env. The probe children's visible environment is byte-identical to before (keys already present in the parent env keep the parent's value). sysinfo 0.39.6 carries six minor releases of upstream fixes (disk-size computation, network numbers, CPU-usage updates, macOS builds, a Unix soundness fix in group retrieval - a path blazar never calls); its `physical_core_count` became an associated function and the single call site moved. tokio 1.53.2, cc 1.6.0, mio 1.2.4 and jsonschema 0.58.5 ride along via `cargo update`.
- Engine update channels, validation harness, and goldens hardened during the comprehensive all-surface validation pass (226-check full-mode suite, 12 lanes end-to-end): the shipped `scripts/validate.py` runs every command leaf path and config knob flow with evidence, sandboxes fully rebase store paths so destructive probes can never touch real blobs, and the regenerated goldens reflect the current command/knob surface.

## [0.19.0] - 2026-10-03

### Added
- **Piper joins the engines lane - full parity with the other engine kinds.** `blazar engine install --kind piper`, `blazar engine update [--kind piper|--all] --check`, `blazar versions piper`, doctor ENGINES rows, and engine telemetry (EngineUpdated events, manifest probes, sha256-verified downloads, sibling pruning) all cover the TTS lane now; the pin file (`tts --pin`) stays lane-agnostic and validates against both the engines table and any legacy `data/piper` install. Legacy `data/piper` tag dirs are adopted into the engines lane crash-safe at the same three moments whisper adoption runs (doctor, serve preflight, engine prune) - probe-first, idempotent, never claiming the serving throne. `tts --install` is the engines-lane installer in CLI clothing (same UX incl. `--tag` install+pin); a bare `tts --install` no longer clears an existing pin.
### Fixed
- **`engine use` on a lazy audio row no longer wedges the daemon.** `use <whisper-tag>` (or any piper row) used to flip the serving-active flag onto an audio lane - `serve` then booted no text adapter, and every later update dance resolved against the llamacpp channel and failed with "release not found". Lazy lanes now refuse `use` with their own pin command (`blazar whisper --pin <tag>` / `blazar tts --install --tag <tag>`), and `heal_active_engine` demotes any legacy lazy-active row it finds before picking a real text lane (an audio-only box rests at zero-active - its pre-lane state - while `/v1/audio` serving, which never read the flag, keeps working).
- **`engine rm` reconciles lazy-lane pins.** Removing a whisper/piper row whose tag the lane's pin file names used to leave a dangling pin warned about on every synthesis/transcription; the pin is cleared with the removal, while pins naming other tags ride through untouched.

- **Block-diffusion LLM guard: route-time refusal with teaching.** `llada`/`llada-moe` GGUFs load in llama-server today (the arches are mainline in llama.cpp's loader) but nothing in the server runs the diffusion decode loop - the autoregressive loop would emit garbage while the child stays healthy, so the unknown-architecture rescue never fires. Blazar now refuses such models at the route decision (single arch set in blazar-core: `llada`, `llada-moe`, plus pre-carried `llada2` and `diffusion-gemma` so upstream merge days need no code change) with a teaching error naming the paradigm, the tracking PRs (24423/17454), and the fork-lane escape hatch. `blazar list`'s ENGINE column mirrors the check (footer teaching + additive `engine_unservable` JSON key), and only a FORK lane advertising the arch (a diffusion-capable fork, when one ships) bypasses the guard - mainstream manifests mine loader-level support for 150+ arches including llada, and loader support is exactly the hazard, so their advertisement is deliberately ignored. Design review + streaming-tolerance checklist for the eventual serving day: `docs/research/2026-10-03-diffusion-llm-readiness.md`.
- **Standalone image upscale: `POST /v1/images/upscale`** (sd-server >= master-929, upstream PR2026). Sync ESRGAN upscale over HTTP with no diffusion model load - upscaler weights come from the engine's `--hires-upscalers-dir`. Body: `{image (base64/data-URL, required), upscaler, repeats 1-4, tile_size, output_format, output_compression}`; serves from a live diffusion child or boots one via `?model=NAME`. Older engines get a teaching 400 (`blazar engine update`) instead of the child's cryptic 404.
- **Silero VAD for transcription: `whisper_vad_model` config knob.** Boots the whisper-server child with `--vad --vad-model` - silence/noise segments are skipped before decode (faster long-audio runs, fewer hallucinated spans). Bare names resolve in the whisper engine dir; a configured-but-missing file is a teaching error (never silently skipped, never auto-pulled).
- **Qwen-Image-2.1 prefix-cache knob: `sdcpp_qwen_prefix_cache_type`** (upstream PR2045, master-929+). Sets the `qwen_image_2_1_prefix_cache_type` model-arg (`auto` or a type name) enabling early prefix-cache scheduling - a large VRAM win on repeated compositions. Composes into `sdcpp_model_args`; an explicit user entry for the same key wins with a warning.
- **Adaptive MTP pre-wired: `spec = "mtp-adaptive"`** (llama.cpp PR27210, open upstream). Engages `--spec-type draft-mtp-adaptive --spec-draft-n-max` (recommended 8, clamped to the embedded head depth) once an engine advertises the type; today it teaches ("run: blazar engine update once shipped upstream") and stays dense on headless GGUFs - ready the day the PR lands.

### Changed
- whisper.cpp org rename sweep: stale `ggerganov/whisper.cpp` references updated to `ggml-org/whisper.cpp` in comments and help text where they point at the GitHub source repo - the engine lane already pointed at ggml-org. The Hugging Face model catalog stays `ggerganov/whisper.cpp` on purpose: HF repos did not move with the GitHub migration, `ggml-org/whisper.cpp` does not exist on HF (verified live - `blazar whisper --pull` 401s against it), so `--list/--search/--pull` keep their working anonymous source.
- **Thinking is managed per engine dialect; raw `<think>` blocks no longer leak.** Two gaps closed on every chat surface (OpenAI, Ollama, Anthropic routes): mistral.rs engines speak top-level `enable_thinking`/`reasoning_effort` and default thinking ON - the gateway now injects `enable_thinking: false` for control-free chat requests on that lane (fast answers by default, mirroring the qwen3 stance), aligns top-level with `chat_template_kwargs` when both are present, and maps OpenAI effort names (`minimal`->`off`, `max`->`xhigh`); and responses that would leak raw `<think>...</think>` text when the request did not ask for thinking are cleaned - buffered bodies rewritten, SSE streams filtered frame-by-frame with held-back partial markers flushed at `[DONE]` - while explicitly requested reasoning (`think: true`, `enable_thinking`, `chat_template_kwargs.enable_thinking`, non-off `reasoning_effort`) ships intact. Suppression is fail-open (unparseable -> untouched) and non-mistral.rs lanes receive byte-identical request bodies. `/v1/responses` keeps passing `reasoning` through untranslated (documented).
- **REPL banner and `/model` switches show the engine lane.** `blazar run <model>` opens with `blazar REPL - qwen3.5-9b via llamacpp (b11349-cuda) - /help for commands`, mirroring the ENGINE column `blazar list` computes (same routing rules: policy, active pin, rescue lane). Every `/model` switch re-resolves and prints the new lane so a session never carries a stale advertisement; unpulled names say `not pulled - engine lane resolves on first send` and a missing engine prints the `blazar engine install --kind <kind>` teaching string instead of a tag.
- **Doctor ENGINES section lists every engine kind with install + update versions.** New `versions <kind>` rows (llamacpp / mistral.rs / sglang / sdcpp / mlx; whisper keeps its dedicated currency row) show the kind's newest installed tag (`+N older` retained rows, `[active]` mark), reconcile it against the lane's live upstream (llama.cpp prefers the daemon's fresh channel-matched survey marker, else a live probe), and always carry the exact command - `upgrade available: b11349 (active: b100-cuda, channel: latest) - run: blazar engine update`. Not-installed kinds resolve the latest version anyway so the row teaches a concrete target: `none installed - latest 0.5.21 - run: blazar engine install --kind sglang`. Replaces the scattered active-lane currency tail + non-active sweep (which never showed a kind whose lane another kind was active); mlx joins the inventory listing and the previously SYSTEM-misrouted `engine backend` / `engine devices` / `inventory sdcpp|whisper|mlx` rows now group under ENGINES.

## [0.18.0] - 2026-10-02

### Added
- **mlx engine lane**: `blazar engine install --kind mlx` - mlx-lm pip venv (dual pin `mlx-lm==0.32.0` + `mlx[cuda12]==0.32.2` on Linux/NVIDIA, plain `mlx-lm` on Apple Silicon) serving MLX quant dirs (mlx-community) through the gateway; boot-smoke gated install, doctor PyPI currency, `engine update --all` coverage, MlxUnserved teaching when the lane is absent.
- **Disk intelligence** - `blazar fit` shows required vs available disk (model + 64 MiB slack) with FIT/TIGHT/NO verdict; pulls refuse to start without enough disk (teaching error points at `blazar storage` / `blazar prune`); `blazar storage` reports models/engines/sessions/caches + reclaim candidates (orphan files, stale partials, hardlink twins, unused >30d); `blazar prune --orphans/--unused` reclaims (dry-run by default, `--yes` executes); model usage tracking (schema v9 `last_used_at`, stamped on cold spawn, backfilled from `pulled_at`).
- **`blazar connect`** - one-command client integration for Codex, Claude Code, Continue, Cline, Open WebUI: detects install, prints the plan (default), `--write` applies with backup + automatic rollback when the test request fails.
- **Responses depth** - `background: true` mode (requires `store: true`, non-stream) returns 202 and runs durably as a job (poll `GET /v1/responses/{id}`); named `conversation` threads group responses (inherited through `previous_response_id`) with `GET`/`DELETE /v1/conversations/{id}`; cloud-builtin tool types (`web_search`, `file_search`, `computer_use`, `code_interpreter`, `image_generation`, `mcp`, `tool_search`...) get a teaching 400 explaining the local-gateway contract (schema v10: `conversation`, `body_json`, conversation index).

## [0.17.0] - 2026-10-02

Theme: **federation completion** - the control plane gets verbs: warm,
replicate, route.

### Added

- `POST /api/warm` gained `"wait": true` - synchronous warm through admission with a resident-state report (default stays the detached pull-notify contract). CLI: `blazar warm <model>`.
- `POST /api/replicate` + `blazar replicate <model> [--peers a,b] [--timeout-secs N]` - remote replication: concurrent warm fan-out to peers with verbatim per-peer outcomes; Blazar peers only (non-Blazar peers are named as such).
- `GET /api/route/{model}` + `blazar route <model>` - cross-node scheduling explainer: local residency, per-peer tier / wait estimate / free VRAM / breaker state, and the decision the gateway would take.

## [0.16.0] - 2026-10-02


Theme: **capacity-aware federation** - peers selected by measurement, not
guesswork.

### Added
- Peer capacity signals: Blazar remotes now answer a cached
  `GET /api/capacity` snapshot (devices, residents, queue depth) fetched
  alongside presence - capacity never blocks presence, non-Blazar peers
  degrade silently to plain remotes.
- Time-to-first-token EWMA per remote (`RemoteHealth.ttft_ewma_ms`),
  fed from real forwards (ok requests only, measured to response head).
- Tiered peer ranking everywhere a non-sticky pick happens:
  warm (model resident, capacity known) > unknown-capacity > catalog-cold,
  then estimated queue wait (leases + peer `in_flight` over slots, times
  the TTFT EWMA or a 750ms neutral default), then most free VRAM.
  Sticky conversation affinity and the failure circuit are unchanged.
- `/api/ps` remotes carry the cached `capacity` summary (absent field =
  no snapshot).

## [0.15.1] - 2026-10-02

Patch release - defects found by live validation of 0.15.0, fixed on main.

### Fixed

- **Model doctor: streaming probe now accepts both stream dialects.** The judge required `text/event-stream`, but the Ollama lane streams `application/x-ndjson`, so every real stream probe on that lane FAILed against a working stream. Both dialects pass; a buffered `application/json` response still fails.
- **Durable jobs: zombie `running` rows can no longer outlive the grace window.** A job whose gateway died less than 5 s before the next boot fell outside the one-time boot sweep and stayed `running` forever. The sweep now takes an absolute cutoff and a delayed second pass reaps any row last updated before this daemon started - live work in the current process is never touched.
- **`scripts/compat/compat_check.sh`: summary line printed a literal `s`** instead of the pass count (printf format-string bug).
- **Workspace `cargo fmt` + `clippy -D warnings` clean** across all new 0.15.0 surfaces (the 0.15.0 tag was cut before CI enforced this on the new code).

## [0.15.0] - 2026-10-02
- feat(gateway): OpenAI `n` choices - strict 1..=8 validation (400 before admission), passthrough, non-stream count-verify (teaching 502 when a lane ignores `n`), per-key token charge multiplied by `n` on llamacpp lanes
- fix(cli+runtime): `engine update --check` verdict uses the CUDA asset walk-back target (channel release without a driver-runnable ubuntu-cuda asset no longer prints a phantom 'update available')
- fix(runtime): `engine use <unknown-tag>` teaches instead of surfacing the raw store error - names the three nearest installed tags (edit-distance ranked) plus the full lane list and a `engine list` hint
- feat(gateway): `n` choices are checked against the serving lane's own ceiling before admission (llama.cpp lane = 2, live-probed b11339+b11344; unprobed lanes keep 8) - the engine's raw "Value must be between 1 <= value <= 2" no longer leaks to API callers
- fix(runtime+core): orphan scan shard-sibling reconstruction missed the `-` separator (every sharded GGUF shard 2+ read as orphan - prune bait); fresh-DB `last_used_at` backfill now applies in upsert (was migration-only); disk-verdict and unused-rows test constants corrected

Theme: **the reliability layer** - local AI that behaves like infrastructure.
Jobs, requests, responses, and capability certificates survive restarts;
every effective config value states where it came from; generation can be
observed and stopped from another connection; the GPU tells the truth about
itself. No new inference engines; depth over breadth.

### Added

- **Durable job runtime - the unified `/v1/jobs` plane.** Async audio, image, and video jobs now write through to a SQLite ledger (store schema v8: `jobs`, `job_events`, `responses`, `model_caps`). `GET /v1/jobs` (filters `state`/`kind`/`limit`), `GET /v1/jobs/{id}`, `POST /v1/jobs/{id}/cancel`, `GET /v1/jobs/{id}/events` (per-probe / per-transition audit trail), `GET /v1/jobs/{id}/artifact` (input files <= 64 MiB and oversized results served from disk; results <= 1 MiB inline). Restart honesty instead of restart theater: a boot sweep marks rows that were in-flight when the gateway died as `abandoned` with a teaching error ("resubmit to rerun; completed artifacts were kept") after a 5 s grace window, terminal jobs prune after 7 days, and job state transitions are one-way (a cancelled row can never be resurrected by a late racer). The legacy `/v1/audio/jobs/{id}` and `/v1/images|videos/jobs/{id}` surfaces keep working and now read through the same ledger - their 404s point at `/v1/jobs`. Live receipt: audio job submitted, daemon restarted mid-lifecycle, `GET /v1/jobs/{id}` returns the completed record from SQLite (previously: "jobs die with the gateway process").
- **Durable Responses - `previous_response_id` survives restarts.** The Responses registry keeps its hot 256-entry/24 h LRU but writes through to the same SQLite ledger; a chaining request that misses memory promotes the row from disk (TTL re-checked, expired rows are misses, not stale serves) and re-warms the LRU. Live receipt: response stored -> daemon restarted -> chain resolved instead of the teaching 404.
- **Request lifecycle API - `/v1/requests`.** Every generation route (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/responses`, `/v1/messages`, `/api/chat`, `/api/generate`) now registers a live request card: `{id, trace_id, model, engine, state, tokens_generated, queue_time, compute_time, partial (bounded 64 KiB), status}`. `POST /v1/requests/{id}/cancel` and `/v1/interrupt` stop a running generation from ANOTHER connection (interrupt keeps the partial output and ends the stream with a clean dialect terminal frame; cancel discards) - the primitives IDE agents need against runaway reasoning. Responses carry `x-blazar-request-id`. Cards are API-key-scoped when keys are enabled; terminal cards live in a bounded 256-entry per-boot ring; client disconnects are detected (drop-guard marks `disconnected`) - the card plane tells the truth the client already knows. `blazar_requests_inflight` gauge in `/metrics`.
- **Per-GPU capacity observability - `GET /api/capacity`.** Live nvidia-smi census (per-device total/free VRAM, utilization) joined with the supervisor's resident table and `--query-compute-apps`: each Blazar child reports its held VRAM, foreign compute processes are listed as `external` with a note, CPU-only hosts get an honest census-empty note instead of fabricated zeros. Weights/KV/compute splits stay inside engine children and are labeled as not-estimated rather than guessed.
- **`blazar explain` + `GET /api/explain/{model}` - the effective-config card with provenance.** One command answers "why is Blazar doing this?": model facts, engine lane and the routing reason that fired, requested vs effective context WITH ITS SOURCE (live child argv when resident, `model_overrides.<m>.ctx` / config default otherwise, honest "config estimate - the spawn-time planner may shrink it" when cold), slots (live vs sized-at-spawn), speculation mode + draft, KV cache types, semantic-cache scope, admission counters, and the full resident list with warnings. Every value either names its source or prints `unknown` - never a blank that looks authoritative. Resolves `name:quant` display forms through the same canonical ladder as `/api/chat`.
- **Model doctor - `blazar model-doctor <model>` + `POST /api/model-doctor`.** A capability certificate built from REAL probes through the full gateway path (admission -> translate -> child -> sentinel): chat (implicitly load/tokenize/template/generate), streaming SSE, strict JSON schema, tool-call elicitation (a prose answer is a FAIL, not a PASS), embeddings (a teaching refusal from the lane is an honest N/A), plus static vision (mmproj pulled?) and think (template carries a thinking block?) caps. Probes are bounded (300 s cold-load first probe, 120 s others, 10 min overall -> remaining marked FAIL-timeout, partial cert still stored), run as a durable `/v1/jobs` job (cancel between probes honored), and the certificate lands in the store (`GET /api/model-doctor/{model}`) for routing decisions. Suite receipts: stub engines produce honest FAIL verdicts with receipts, real qwen3-1.7b run produces a full PASS certificate.
- **Semantic-cache tool-result gate.** Requests carrying `role=tool` messages bypass the semantic cache in BOTH directions: tool outputs are not part of the serving fingerprint, so a prompt-similarity hit could serve an answer computed against different tool results. Tool-free turns of the same conversation still cache. New `blazar_semantic_cache_tool_bypasses_total` counter in `/metrics`.
- **Client-compat matrix runner (`scripts/compat/`)** - wire-shape fixtures for the OpenAI SDK, Codex-style Responses chaining, Anthropic SDK, ollama CLI, and Continue/Cline tool-call shapes, asserting response contracts against a live daemon; plus GitHub issue templates (bug / workload / feature) so demand data lands in the repo instead of staying anecdotal.
- **Download speed cap - `download_speed_limit_mb` (0 = unlimited).** One knob throttles every pull lane: model pulls (parallel chunk and classic streams), ollama-registry pulls, TTS/whisper voice fetches, and engine-binary asset downloads. A shared token bucket (1 s burst allowance) paces reads after write/hash accounting, progress bars name the active cap (`pull x (cap 12 MB/s)`), and the registry lane inherits the HF lane's cap so no path bypasses the contract. Env: `BLAZAR_DOWNLOAD_SPEED_LIMIT_MB`. Negative/NaN values fail config validation with a teaching error. Ollama parity: complaint #2006 (104 upvotes).
- **Doctor warns on EVERY stale engine lane, not just the active one.** Engine-currency rows now cover all installed lanes: each non-active lane (llamacpp / mistral.rs / sglang / sdcpp) gets the same live warn-only upstream probe as the active lane, judged on the kind's newest install so retained rollback rows never nag; the sdcpp lane (previously an unconditional ok with no upstream comparison) now compares against the newest master-tagged stable-diffusion.cpp release. Observed before the fix: sglang 0.5.20 installed with 0.5.21 on PyPI and doctor all-green. After: `engine currency warn 0.5.21 available on PyPI (active: sglang-0.5.20) - run: blazar engine update --kind sglang 0.5.21`. Whisper stays covered by its dedicated currency row regardless of the active lane.
- **Whisper streaming transcriptions - `stream=true` on `/v1/audio/transcriptions` + `/translations`.** Progressive SSE decoding: the uploaded WAV is split at PCM frame boundaries into `whisper_stream_chunk_ms` windows (default 30 s, 1-120 s) and transcribed in order on the same lazy child; `chunk.completed` events carry rebased segments while later audio is still decoding, `transcript.completed` closes with the merged transcript. `stream` + `async` on one body is a 400 request-shape error; window-shaping fields that would corrupt per-chunk decode are dropped; client hangup stops at the next chunk boundary. Upstream whisper.cpp has no streaming surface (batch /inference only) - the community's headline ask. Audit F6.
- **Windows: whisper model paths pass through a short-path (8.3) guard** before reaching the child argv - upstream aborts (0xC0000409) on non-ASCII model paths; best-effort `GetShortPathNameW`, identity off-Windows. Audit W1.
- **`blazar engine update --all` - one-shot update across every installed lane.** Walks llamacpp / mistralrs / sglang / sdcpp / whisper in a fixed order: absent lanes are skipped (install stays an explicit decision), lanes already at their channel target no-op, and a failing lane is named in the summary while the rest of the walk continues (non-zero exit if any lane failed). Mutually exclusive with a pinned tag; composes with `--check` (per-lane dry-run) and `--no-gate`.

### Fixed

- **`/api/explain` and `/api/model-doctor` model resolution.** Both used the raw colon-swap resolver, so the `name:quant` display form `/api/tags` emits 404ed while `/api/chat` resolved it fine; both now use the canonical ladder (exact -> colon-swap -> colonless strip -> unique prefix -> Levenshtein-3 suggestion) and surface its teaching errors, with store-unavailable as a distinct 500.

### Migration notes

- Store schema v7 -> v8 (additive; `jobs`/`job_events`/`responses`/`model_caps` created on first boot, old tables untouched).

## [0.14.0] - 2026-09-30

### Added

- **Request-level admission on every API surface.** The ollama-compat routes (`/api/chat`, `/api/generate`, `/api/embeddings`, `/api/embed`, `/api/rerank`) now admit through the same gate the OpenAI surface always used: slot-ceiling parking with the fair queue and a bounded 2-minute wait, then an honest 503 - unbounded admission that ballooned TTFT under load is gone. Request accounting also survives the cold-spawn window (`prenatal_load`): requests that arrive before the instance exists are counted against admission, closing an over-admission race the e2e suite had been silently missing. The adaptive slot governor's pressure gauge now latches the window peak, so a parking dip between request-granular samples no longer resets the adoption streak (live receipt: slots 4->8 adopted mid-load, 49->63 t/s, zero failed requests).
- **Posture-aware slot sizing and KV charge.** Auto-slots credit the emitted KV posture: when the unified pool relocates to host RAM (`--kv-unified` + spillable cache), the slot count binds by host budget instead of charging full-f16 VRAM per slot (receipt: `-np 4` ctx 65536 on an 8 GiB card, 67.5->105 t/s concurrent). The supervisor's KV VRAM charge for co-residency and tensor-split planning uses the same relocation floor (512 MiB) instead of the full device charge, matching measured device truth.
- **`warm_on_pull` - pre-spawn at intent time (default off).** When a model finishes pulling and the knob is on (global or per-model), the supervisor spawns it in the background under the standard admission belts plus an AC-power gate (skips on battery where detectable, fail-open otherwise). Daemon-side pulls fire the existing bus event; CLI pulls (which run in the CLI process) notify `POST /api/warm` and the handler spawns detached. Receipts: first request 1740 ms cold -> 102 ms pre-warmed (llamacpp), 31-33 s -> 188 ms (sglang).
- **`deterministic_isolate` - exclusive admission for reproducible runs.** Temp-0 requests carrying a seed are admitted exclusively while the knob is on: other requests for the same model park until the seeded holder finishes (bounded by the same 2-minute admission budget). Live A/B receipt: isolated output on a 4-slot child is byte-identical to the slots=1 child, 20/20 repeats.
- **sglang governance and parity wave.** `mem_fraction_static` pins clamp under an activation-reserve ceiling (graph capture crashed upstream at 0.90 on 8 GiB); HiCache refuses with a teaching 400 when the upstream fixed 10 GiB host reserve cannot fit; the launch wrapper's venv CUDA libraries are prepended to `LD_LIBRARY_PATH` (scheduler subprocesses linked `libcudart` directly and died with exit 127); `--reasoning-parser` defaults to `auto` template detection so thinking templates split reasoning from content (was: literal `<think>` streamed into content); `sglang.is_embedding` spawns a dedicated embeddings child; GGUF draft refs are refused dense with a teaching warning (EAGLE drafts on the sglang lane must be safetensors dirs).
- **Embeddings on generative models (llamacpp lane).** `--embeddings --pooling last` rides the spawn when the engine supports it: chat and `/api/embed` co-serve on one child (receipt: qwen2.5-0.5b-instruct -> 896-dim vectors in 1.8 s, previously a relayed 501).
- **Think parity on the OpenAI surface.** `chat_template_kwargs {"thinking": false, "enable_thinking": false}` is injected for think-capable templates unless the request steers `reasoning_effort` - the same default-off gate the ollama surface had, now template-detected for HF safetensors dirs as well as GGUF metadata.
- **Pull streams never end silently.** If the daemon shuts down mid-pull, the NDJSON stream emits a terminal error frame ("event bus closed before terminal status...") instead of a clean EOF at a partial percentage.
- **Doctor wave.** Width-aware check tables (detail wraps in its own column, hard-breaks long paths, honest when piped); a systemd unit-file integrity tripwire; live upstream currency probes at 10 s; the bench lane routes to a llamacpp engine when the active row is another kind and records history under the real llama-bench test names; the installer's unit emission validates before install and lands atomically (root cause of the recurring corrupted-unit incidents: a backtick command substitution inside the unquoted heredoc executed `journalctl` mid-read - fixed at the source).

### Fixed

- **Config defaults on minimal files.** Plain field-level `serde(default)` silently zero-filled 13 documented defaults (notably `adaptive_slots` true->false) on any config that omitted them; user TOML now deep-merges over documented defaults at parse time.
- **Bench harness v4.** Every lane pins its engine via `model_overrides` and asserts the spawned child binary matches the cell's engine kind (the 2026-09-28 campaign silently measured llama-server behind every "mistral.rs" gateway cell); the /proc scanner knows all engine kinds including the sglang python module child; reshape polling reads slot shape from `/api/ps` and fails loud on a measurement void; the publication renders pure ASCII and can append a sibling campaign (different model format) as a clearly-caveated chapter.
- **Safetensors metadata depth.** HF configs parse nested `text_config` blocks with flat-key priority, and root safetensors listings carry verified weight bytes (sglang LoRA-Nimble wave receipts).

## [0.13.0] - 2026-09-27

### Added

- Adaptive prefill shaping (`ubatch_auto`, default off): two consecutive saturated 60 s windows raise a model's prefill micro-batch ceiling one rung (`--ubatch-size` 1024 -> 2048, capped there - larger compute buffers OOM small cards); a sustained quiet streak steps back down one rung at a time. Reshapes ride the drain-safe queue; a config `ubatch_size` pin or the router child is exempt; gauge `blazar_ubatch_governor{model,tier}`; env `BLAZAR_UBATCH_AUTO`. Llamacpp lanes (mistral.rs riders tune its own `max_prefill_chunk_tokens`).
- **Agentic cascade routing (`cascade` request knob, judged escalation).** One opt-in knob on `/api/chat`: a `cascade: ["small", "big"]` body field or `X-Blazar-Cascade: small, big` header (header wins and pins the order). Candidates are tried in order, each answer judged on the same deterministic ladder best-of-N uses (2xx + requested-schema validity + clean finish), and the first pass is served - later candidates are never sent, so a request the small model answers costs exactly one small-model call (the AgentRouter-lineage win: most agentic steps route to the smaller model). When the body names the chain and at least two candidates carry measured decode rates, the chain is tried cheapest-first via the A2 `route_cost` estimate. Responses carry `X-Blazar-Cascade: tried=... served=... reason=first-pass|escalated|none-passed` with token usage summed across every attempted candidate; a nobody-passed chain serves the last (strongest) candidate's answer with the honest marker. Streaming requests get a teaching 400 (a winner cannot be judged before completion), as do chains over 4 models, empty lists, and bodies over 1 MiB. Each candidate re-enters the full per-model path - admission, translation, session cache - so per-model semantics survive the chain. New counters `blazar_cascade_runs_total` / `blazar_cascade_escalations_total` in `/metrics`.

- **Per-model decode-throughput hints and a routing cost estimate (A2).** Every non-streaming completion now blends its observed decode rate (completion tokens over child-send wall time, 0.7/0.3 EWMA) into a per-model hint - no cross-model fallback, so a 0.5b rate never sizes a 9b estimate. The new gauge `blazar_model_decode_tokens_per_second{model}` exposes it, and the pure `route_cost` estimate (queue wait + starved-slot penalty + uncached prefill at rate*4 + decode, neutral 50 tok/s for unmeasured models) turns the B2/C1 telemetry into a comparable seconds-per-candidate number for routing decisions. Measured lanes: `/api/chat` + `/api/generate`, `/v1/messages`, and the stored `/v1/responses` branch.
- **Best-of-N request fan-out (`best_of`, 2-4 candidates, judged winner).** One opt-in knob per request: `best_of` body field (OpenAI/Ollama dialects) or `X-Blazar-Best-Of` header (every dialect, wins on conflict, disagreement is a 400). The gateway sends the translated child body N times in parallel, judges the completed candidates on a deterministic ladder (schema-valid when the request carries a schema > `finish_reason: stop` > candidate index), and returns the winner through each dialect's unchanged response path with usage summed across all candidates (every candidate generated and is billed - the `X-Blazar-Best-Of: asked=N used=M usage=prompt:X completion:Y` response header itemizes the split). Non-streaming only (`stream: true` + best-of is a teaching 400 - a winner cannot be picked before completion). The fan-out never pushes real traffic back: any queued work collapses it to 1, the model's free decode slots bound it, oversize bodies (> 1 MiB) skip it, and a first-copy transport failure falls back to the single-send path so the existing respawn-retry contract owns crash recovery. Live lanes: `/api/chat`, `/api/generate`, `/v1/messages`, and the stored `/v1/responses` branch; `/v1/chat/completions` (byte-faithful passthrough) rejects the knob with a teaching 400 naming the working lanes. New counters `blazar_bestof_fanouts_total` / `blazar_bestof_degraded_total` in `/metrics`.

- **Config-level flash-attention override (`flash_attention`, default unset).** The GGML lane's FA state came only from the profile's auto heuristic (`TuningOverrides.fa` existed but no production site fed it), so config could not pin FA even though the engine flag did everything else. The new `flash_attention = true|false` knob rides the existing override path at both supervisor construction sites (spawn and router preset); absent keeps the auto heuristic, other lanes keep their own switches (`sdcpp_flash_attention`, mistralrs paged-attn). Live-proven via the sandboxed gateway with /proc child-argv receipts: `true` boots `--flash-attn on`, `false` boots `--flash-attn off`, absent leaves the flag in auto form - the previously impossible gateway-level FA A/B is now a bench axis.

- **Bench: gateway config-knob A/B matrix, concurrency-lane scheduler axis, and a golden-QC drift gate.** `scripts/bench_matrix.py` now measures 26 config axes (llama/mistralrs/sglang lanes) on/off through the sandboxed gateway against a same-engine default control cell, adds a burst-load axis (8 streams x 2 rounds) for scheduler knobs that single-stream cells cannot see (`adaptive_slots`, `poll`), and fingerprints every config cell's greedy completion (`qc_sha256`); the report gains "Gateway config knobs" and "Gateway scheduler knobs" tables with decode/TTFT/VRAM deltas plus an output-drift column, and `--qc-strict` fails the campaign when a knob changes greedy output outside the `KNOWN_DRIFT` allowlist (`cache_q8` - quant drift is the knob, not a bug). Cells resume via the existing cells.jsonl receipts; all knob keys are audited against `deny_unknown_fields` so no cell can fail boot on an unknown key.

- **Per-model spec governor (`spec_auto_manage`, default off).** Speculation can measurably hurt: under queue saturation the draft overhead feeds the very queue it is trying to speed up, and when draft acceptance collapses (< 0.15) the overhead is pure waste. The governor watches each model's 60 s telemetry windows and parks speculation (respawns the child dense through the existing reshape queue, so live streams finish first and the KV bank carries conversations across) after two consecutive bad windows - queue saturation on that model only (derived from the supervisor's own admission-pressure gauge and slot counts, never the box-wide queue depth) or acceptance collapse. A sustained fully-quiet streak (10 windows) restores it; the hysteresis is asymmetric on purpose. Per-request `options.spec` and overlay pins always win, the router child is exempt, and a global `spec = "off"` config disables governing outright. The default tier at spawn becomes per-request > overlay > governor > config. New `blazar_spec_governor{model,state}` gauge and `spec_governor_off` / `spec_governor_recovered` events; env `BLAZAR_SPEC_AUTO_MANAGE`.

- **Per-model cache and spec-acceptance hints.** The gateway's 60 s telemetry poll merged every child's counters into one global EWMA, so a busy chat model and an idle code model shared a single cache-hit number - and spawn-time decisions (the adaptive `--cache-ram` clamp) read that blended figure for every model. The poller now keys counters per model (replicas share one entry), keeps independent per-model EWMAs, and spawn sites resolve `cache_hint_for(model)` with fallback to the global hint when a model has no measurements yet. Router children keep the merged global hint by design. New labeled gauge families `blazar_prefix_cache_hit_rate_per_model{model}` and `blazar_spec_accept_rate_per_model{model}` expose the per-model view (emitted only when at least one model is measured); the existing unlabeled global gauges are unchanged. Windows with no new tokens (idle or dense decode) report nothing for that model and keep its last value, so pauses never reset learned hints.

- **`spec=auto` falls back to n-gram lookup speculation when no draft pair is usable.** Auto used to silently run dense whenever the catalog had no pair for the model (or the pair failed the capacity gate, or was never pulled) - the common case for every small or out-of-catalog model, exactly the traffic that benefits most from self-speculation. Auto now degrades to `--spec-type ngram-simple` with the existing persisted lookup cache (zero extra VRAM, warm across restarts, all `ngram_*` tuning knobs apply) and logs a teaching warning naming `spec = "off"` / `spec_auto_ngram = false` as the opt-outs; the knob defaults to `true` and is bench-backed (qwen2.5-0.5b on CUDA: +92% eval tok/s on patterned JSON-lines continuation, -3% on fresh prose - receipt in bench-artifacts/20260927-spec-ngram-default), overridable via config or `BLAZAR_SPEC_AUTO_NGRAM`. Typed lanes (`mtp`, `eagle3`, ...) and explicit `spec = "ngram"` behavior are unchanged.

- **Per-phase K/V differential KV quantization (`cache_type_k` / `cache_type_v`, plus the auto-ladder differential rung).** K precision dominates attention retrieval quality while V tolerates a heavier grade, so `q8_0` K + `q4_0` V (3/8 of f16 KV bytes) recovers capacity at better quality than symmetric `q4_0` (SnapKV/PyramidKV lineage). The knobs exist globally and per-model (`model_overrides`); a set side wins over the legacy `cache_type` for that side, a lone set side mirrors, and the capacity ladder gains the differential rung between its symmetric `q8_0` and `q4_0` grades with a teaching warning. Emission, the unified-KV fit verdict, the gateway ctx preflight, and `kv_est_bytes` all share one rational math (`scale_kv_pair`), so argv, shrink math, and the VRAM ledger can no longer disagree; session manifests compose a differential pair as `"q8_0/q4_0"` - old manifests verify unchanged and cross-quant restores are refused in both directions.

- **Startup preload list (`preload`) and idle-to-RAM page-cache warm (`idle_ram_warm`).** `preload = ["model-a", "model-b"]` spawns each listed model right after the listener binds - one at a time, through the normal spawn admission path, warn-not-fail (an unknown name teaches `blazar pull`, a model that cannot fit teaches the planner's verdict, and neither ever blocks the daemon; healthz answers while loading). Already-live models are skipped, and the list is re-runnable. `idle_ram_warm` (on by default) closes the loop on the other side of the ladder: after the idle timeout evicts a child, a detached single-flight sequential re-read of its weights (plus mmproj, 4 MiB chunks) refreshes the kernel page cache - the RAM tier between VRAM and disk - so a re-spawn faults from memory instead of storage. It holds no VRAM, skips `load_mode = "direct-io"` (which exists to bypass the page cache) and missing files, and is keyed per path so concurrent evictions never double-read. Env: `BLAZAR_PRELOAD` (comma-separated) and `BLAZAR_IDLE_RAM_WARM`.

### Fixed

- **Multi-GiB pulls survive CDN throttle bursts.** A chunk that failed three times in ~10 s of backoff aborted the whole parallel download, so an HF throttling window of a few minutes killed the pull until it was re-run by hand. Chunk retries now span ~100 s (six attempts, backoff capped at 30 s) and honor a seconds-form `Retry-After` response header (clamped to 1-120 s), riding out bursts at the server's own pace. Chunk-accurate resume is unchanged.

- **The sglang pip lane boots on CUDA-13-generation wheels.** The bundled-nvcc discovery only knew the legacy `nvidia/cuda_nvcc` layout; torch 2.13 / cu13 wheels land the toolkit at `nvidia/cu13`, so the shim shipped without a toolchain PATH or `CUDA_HOME` and every sglang spawn died in JIT (deep_ep's `cuda_home is None`, then the link failing on `-lcudart`). Discovery is now generation-agnostic (any `cuNN` or legacy root carrying `bin/nvcc`), the shim exports `CUDA_HOME` at the bundled root, and a dev-layout bridge symlinks `lib64 -> lib` and `libcudart.so -> libcudart.so.N` so sglang's link line resolves against runtime-only wheels. Installs also gate on importing `sglang.srt.entrypoints.engine` - the `--version` probe exits before the deep imports, so an unbootable venv used to activate cleanly.

- **Engine rows written by a newer binary no longer brick the daemon at startup.** One engines-table row whose `kind` text the running binary does not know (a lane that shipped after it) failed the SQL conversion and errored the entire roster read - serve died at store-open and `Restart=always` crash-looped until the newer binary took over (live incident 2026-09-27: a newer lane's engine row against the 0.13.0 binary, 518 scheduled restarts). Roster reads now quarantine such rows with a loud warning: `list_engines` skips them, an unknown-kind row squatting on the active flag reads as absent so start-up healing re-activates the newest known serving lane, and `blazar doctor` surfaces the quarantined tags with the upgrade hint. Nothing is deleted or rewritten - the rows parse again the moment a binary that knows the kind runs.

- **`blazar doctor`'s engine-binary smoke is lane-aware.** The smoke row ran `--version` on the active engine's server path unconditionally - correct for the native lanes, but a healthy SGLang venv install answered with the shim's argparse error (exit 2, `--model-path` required) and a whisper row would have failed the same way (no `--version` flag exists there), so doctor told users to reinstall a perfectly good engine (live 2026-09-28: sglang-0.5.19 active and serving, smoke row warn). The probe - binary, argv, budget - is now one shared spec (`engine::smoke_probe`) used by both doctor's smoke row and the supervisor's post-update verify gate, so the two can never disagree on what healthy means: venv lanes read package metadata through their venv python, whisper answers `--help`, native lanes keep `--version`.

- **The shutdown bank saves and restores every cached slot, not just slot 0.** `bank_save` posted a single `/slots/0?action=save` - with a multi-slot child (`-np N`, or `slots = "auto"` resolving above 1) the conversation lands on a nondeterministic slot, so the bank missed it and the sessions dir stayed empty after shutdown despite `session_bank = true` (live incident: the 2026-09-27 prod sweep SIGTERM'd a warm slots-auto child and the per-model bank dir came back empty; the same daemon minutes later, pinned to one slot, banked fine). The sweep now covers every slot the child actually runs (parsed from its argv, `config.slots` as fallback), bounded at 2 s per slot inside an 8 s total budget so a wide `-np` child cannot hold shutdown hostage; each save keeps its own `_auto-<ctx>-s<id>` checkpoint (slot 0 keeps the legacy name, so old banks and every existing consumer see the same files), slots that report `n_saved: 0` are dropped rather than hoarded, and the whole set honors the existing 512 MiB hoard cap and #20 identity manifests. Restore is symmetric: spawn rebuilds the set from disk and restores each member into its own slot id - a `-np N` child wakes with ALL banked conversations warm - with the same 5 s per-slot bound, warn-continue on a child that has since shrunk its slot count, and identity mismatch skipping the set. The truth indicator is the save/restore response itself (`n_saved`/`n_restored`), not the `/slots` listing, whose `n_prompt_tokens_cache` reads 0 on idle slots even when hundreds of tokens are banked (live-probed on b11202).

- **Best-of-N fan-out degrades are now client-visible and self-healing.** When the saturation guard collapses a fan-out (queued work, no free decode slot) or the 1 MiB body cap skips it, the response now carries `X-Blazar-Best-Of: asked=N used=1 reason=queue|headroom|body-cap` instead of silently answering as if the knob were ignored. A `headroom` degrade on an idle child also records slot pressure, so adaptive slots (`adaptive_slots = true`) reshape the child to more decode slots and later fan-outs run for real.

- **The resolved spec mode now reaches profile compilation - governor parking, per-request `options.spec`, and REPL `--no-draft` were silently ignored.** The supervisor resolves the spec decision through a tier order (per-request > overlay > governor > config) but only ever used the result to pick the draft path and label the instance; `profile::compile` then independently re-derived `overlay.spec ?? config.spec` and built the child argv from that. Every tier below overlay was therefore cosmetic (live incident: the governor parked speculation with `spec_governor_off` + a parked gauge, the reshape respawned the child... with `--spec-type ngram-simple` still on the command line). The bug predates the governor - per-request `options.spec = "off"` and the REPL's `--no-draft` were equally dead - but stayed masked because `spec = "auto"` with no draft pair used to degrade to dense, which is accidentally what "off" wanted; the n-gram auto-fallback un-masked it. `ProfileInput` now carries the resolved `spec_mode` from its only authority (the supervisor; bench/tools mirror the old compile derivation), and compile no longer re-derives. Pinned bidirectionally: a resolved `off` beats an `auto` config (no spec flags emitted - the incident shape) and a resolved `ngram` beats an `off` config (flags engaged).

- **Conversation-affinity and preload-transition tables no longer self-deadlock at capacity.** Both cap-gated inserts (`prefix_affinity` at 512 conversations, `transitions` at 1024 edges) picked their eviction victim with an if-let binding over a `DashMap` iterator - an if-let keeps the iterator's shard read-lock alive through the body, and removing an entry from that same shard needs its write lock, so the very first request that crossed the cap wedged every tokio worker in `ensure_routed_opts` (live incident: a 16-thread bench with ~600 distinct conversations deadlocked the daemon at conversation 512; healthz hung until the process was killed). DashMap locks are runtime shard locks the borrow checker cannot see, which is why the shape compiled at all - std-collection sites with the same look (session registry, semantic cache, heat map, verdict cache) are mutex-guarded std maps where the compiler itself enforces the discipline, and were verified safe. Both sites now bind the victim to an owned value (dropping the iterator guard) before removing; pinned by regression tests that fill each table past its cap on a worker thread and fail if the eviction call does not return.

- **Managed-dir deletion can no longer escape the data root through a symlink.** Every engine/piper/whisper tree-removal path (`engine rm`, retention pruning, orphan sweeps, install rollback) called `remove_dir_all` on a path derived from a directory entry - if the engines dir (or any engine subdir) was a symlink into somewhere else, the sweep deleted the *target's* contents (live incident: a scratch XDG root with a symlinked `engines/` and an empty scratch store booted the daemon, classified all five real engine dirs as orphans, and deleted ~13 GiB of installed engines through the link). All tree removals now go through one guarded primitive in `blazar-core::fs_safety`: the path is canonicalized and must sit inside the data root before `remove_dir_all` runs; a final-component symlink is unlinked as a link (never followed), and anything that resolves outside the anchor is refused with a warning that names both paths. Refusals fail safe per site: `engine rm` errors with a teaching message and keeps the row, retention pruning keeps the row (the engine list stays truthful), orphan/aside sweeps skip the dir, and piper/whisper replace-sites refuse the reinstall outright (replace-don't-merge cannot be honored through a link). Model rows keep their long-standing behavior of deleting user-recorded external dirs on explicit `blazar rm` - that is the user's own path, recorded as such. Pinned by integration tests replaying the incident shape: a symlinked engines root with a populated target survives an orphan sweep with an empty store, a prune-eligible engine behind a link keeps its row and its files, and `remove_engine_row_and_tree` refuses with the teaching error.

## [0.12.0] - 2026-09-26

### Fixed

- **Registration-time engine retention is scoped to the lane that changed.** The per-kind retention counter still walked every row in the table, and the global active flag protects a row only while it sits on it - so a mistral.rs install (which activates its own row) could retire a perfectly healthy CUDA llama.cpp build at the instant that build's only protection lived on the mistral.rs row (live incident: `engine install` of a mistral.rs tag printed `pruned old engine b11193-cuda` and deleted the active CUDA engine). An automatic prune after a registration now counts retention within the changed engine's kind only; a manual `blazar engine prune` keeps the full-table sweep it always had.

- **`engine rollback` steps to the next-older engine of the same kind.** Rollback used to walk the installed-at ordering across every engine row, so it could land the daemon on a whisper voice-lane row (live incident: an llamacpp rollback printed `rolled back to: b5130` - the whisper binary lane) or any other cross-kind row that merely happened to be older. Candidates are now filtered to the active engine's kind; when no same-kind older row exists the command refuses with a teaching error instead of guessing.

- **`whisper --pin` is honored on both serving lanes.** The pin wrote only the legacy tree's pin file while the serving resolution preferred the engines-table lane whenever a whisper row existed - a pin that printed success but changed nothing. Pinning now marks the matching engines row active (and writes the legacy pin, so the old tree obeys it too), `--pin none` clears both, a tag that exists in neither place is refused with the list of valid tags, and `whisper --list` shows the `(pinned)` marker on a tag match regardless of which lane serves it. A dangling pin (tag uninstalled since) falls through to the newest lane with a warning instead of failing transcription.

- **`quantize`, `imatrix`, and `perplexity` find their binaries in nested and suffixed engine layouts.** The probe hand-built `engines/<tag>/llama-<tag>/<tool>` and missed real layouts - the CUDA overlay tag `b11193-cuda` unpacks to an inner `llama-b11193` directory, so every tool invocation died with `no llama-quantize found` while the binary sat one directory away. All three now share the engine walk the bench binary already used (active-first, symlink-safe, shallowest match wins).

- **The boot orphan sweep never kills a user-run `ggml-rpc-server`.** Any GPU process whose binary lived in the engines dir but was not a daemon descendant was classified orphaned and SIGTERMed at boot - including the one engines-dir binary users deliberately run themselves for RPC weight offload (killing it took down every `--rpc` model with `endpoint(s) unreachable`). That process is now classified a foreign co-tenant: never swept, advisory in `blazar doctor` only.

- **Long media generations no longer truncate at a 600 s ceiling.** Both the CLI's media client and the gateway's forward to the engine child capped requests at 10 minutes - a 1024² qwen-image render on offloaded hardware easily outlives that, so the client ate a timeout while the child kept rendering (wasted GPU, and a retry doubled the waste). The gateway now uses a deadline-free media client for image/video forwards (liveness comes from the loopback socket and the lane-aware child header/evict ceilings) and the CLI gives media requests an honest 2-hour bound that exists only to catch a dead remote daemon, not to police render time.

- **The video VRAM gate prices an unspecified frame count at the calibrated horizon, not 1.** A bare video request (no frames/duration) used to be priced for a single frame while the child's own multi-frame default rendered far more - an under-priced estimate can OOM mid-render on small cards. Absent frame specs now price at the 33-frame calibration horizon; explicit counts (including 1) still price exactly as asked.

- **Media job polling survives transient hiccups and names its budget.** A single dropped poll request used to kill a healthy minute-25 generation (immediate 502 + reap); three consecutive transport failures (~3 s) are now required before the child is declared dead, and a 404 stays terminal as before. The gateway-side wait for sync/stream media jobs is capped by a new `media_job_wait_secs` knob (default 900, `0` = uncapped, else 5..=86400) - on expiry the client gets an error naming the knob and the async-handle alternative instead of a silent close, and async job handles were never capped and still are not. Expiry now also cancels the still-rendering child job (best-effort) on both the await and stream paths - a timed-out client no longer leaves the GPU rendering for nobody; live-verified against the child's job table (cancelled, then reset).

- **Abandoning a streaming generation cancels the child job.** A client disconnect on an `stream: true` image/video generation used to leave the engine rendering to completion for nobody; the gateway now fires the child's cancel endpoint (best-effort) on the disconnect path. Stream-end error paths (budget exceeded, job vanished, child death) now emit proper `event: error` SSE frames instead of just closing.

- **REPL media knobs: `/seed`, `/negative`, `/frames`.** Image and video REPLs only exposed `/size` (`/steps` on image, `/duration` on video); seed, negative prompt, and frame count existed only in the API's rich dialect. All three are now REPL knobs (`/seed -1` re-rolls per request, bare `/negative` clears), and requests that omit them stay byte-identical to the plain compat dialect.

- **sdcpp children generate nondeterministically and at family-correct quality.** Every sd-server spawn inherited the engine's SD1.5-era defaults: seed 42 (two identical requests returned byte-identical images - live receipt: 0/262144 pixels differ), cfg 7.0 with the `euler_a` sampler at 512x512, which washes out flow-matching DiTs like qwen-image (native 1024, `true_cfg` 4.0). The launch line now carries `--seed -1` on every spawn (upstream: negative seed re-rolls per request) and, when the component set marks the qwen-image family (`--llm` encoder), its documented posture: `--cfg-scale 4.0 --sampling-method euler --flow-shift 3.0 --width 1024 --height 1024`. Wan video and flux keep their engine model-type defaults (seed only). Every flag rides the probed-manifest gate (an older engine degrades with a warning, never a dead child), user `extra_args` land after the defaults so sd-server's last-one-wins parsing takes the user's value, and explicit request parameters still override both dialects. Also fixed en route: threads tuning emitted the short `-t` spelling the long-flag-only manifest gate always refused, so `threads` never reached the launch line (live child argv carried no flag at all); it now emits `--threads`, and `--threads`/`-t` are reserved launch pins in `extra_args`.

- **Diffusion lanes stop being evicted mid-generation by the text-lane header ceiling.** A diffusion child sends its first response byte only when the whole frame is computed, so time-to-headers IS generation time - minutes at 1024px on offloaded hardware, longer for video. The shared `child_header_timeout_secs` ceiling (120 s, sized for text prefill) therefore killed healthy generations live: a qwen-image tour was evicted 120 s in and the client ate a 502 after the in-band retry re-ran the same race. The header bound is now lane-aware - `sdcpp_child_header_timeout_secs` (default 900, `0` off or `5..=3600`, same evict-and-retry-once semantics) applies to sdcpp children while text lanes keep their knob - and the eviction warning names which ceiling fired.

- **Routed-adapter spawns anchor relative engine rows again.** The routed-adapter decode site (a model whose stored engine kind differs from the serving lane, e.g. a diffusion model registered under llamacpp) still re-rooted the manifest's server path the legacy way - correct for absolute rows, a no-op for the data-dir-relative rows the boot pass now writes - so a freshly migrated row exec'd `engines/<tag>/sd-server` raw and every routed spawn died ENOENT with a 500. The site now anchors through the same primitive the boot path uses (relative rows join the live data dir; legacy absolute rows keep the re-root heal), and routed spawns behave exactly like daemon-booted ones again.

### Added

- **GitHub engine downloads ride the parallel byte-range lane.** Release assets - llama.cpp binaries, mistral.rs tarballs, sdcpp, CUDA runtime companions (0.1-1.1 GiB) - downloaded single-stream before: no parallelism, no resume, a killed install restarted from byte zero. Assets with a known size now probe the host with a strict `Range: bytes=0-0` request and, when the CDN answers a clean 206, download through the same chunked machinery model pulls use: 8 connections on 8 MiB chunks, a per-chunk resume ledger (an interrupted install continues where it stopped), full sha256 verification against the release digest, and atomic finalize. The release-API size is enforced after the transfer - a CDN that under-delivers or metadata that lies fails loudly with no partial file surviving. Range-incapable hosts and small assets fall back to the classic single stream, byte-identical to before. Pinned by wire-shape tests: probe-plus-chunks on the wire, 200-only fallback, and the lying-metadata guard.

- **First-class sdcpp tuning knobs: cache mode, flash attention, VAE tiling, RPC offload.** sd-server ships major levers - DiT step-caching accelerators (`--cache-mode` easycache/ucache/dbcache/taylorseer/cache-dit/spectrum), flash attention (`--fa`), tiled VAE decode for small VRAM, and RPC weight offload (`--rpc-servers`, matching the llama.cpp lane's `--rpc` parity) - but they were reachable only through per-model `extra_args`, undiscoverable. Four config fields now expose them globally: `sdcpp_cache_mode` (validated against the six upstream modes), `sdcpp_flash_attention`, `sdcpp_vae_tiling`, and `sdcpp_rpc_servers` (host:port list). Emission rides the probed-manifest gate (an engine lacking a flag degrades with a warning, never a dead child), and user `extra_args` land after them so sd-server's last-one-wins parsing keeps the user's value final. Flash attention ships **on by default** - a seeded A/B on qwen-image (1024², 20 steps) measured 25% faster renders (301s -> 224s) at statistically identical output (five-metric stats within ~1%, mean pixel delta 0.46% of range) - while cache mode, VAE tiling, and RPC stay opt-in (cache mode measurably trades detail for speed: 2.2x with -34% gradient energy). Live receipt: the flags verifiably present in the spawned child's argv, and `easycache` + `--fa` cut a seeded render from 319 s to 141 s (>2.2x) including cold weight load.

- **Updates restart a running daemon so the change is live immediately.** A CLI upgrade, engine update/build/use/local registration, or `blazar tune` adoption used to end with "restart the daemon to apply" - the daemon kept serving the old binary, old engine, old tuning until a manual stop. Every such command now restarts the daemon itself when one is provably running, through the narrowest lane available: `systemctl restart` when the unit is active, `launchctl kickstart -k` on macOS, and a privilege-free stop-and-respawn (SIGTERM, wait out the graceful drain - including minutes-long in-flight image generations holding the daemon lock - then relaunch through the same auto-start path) everywhere else. A restart that cannot land is a warning naming the manual remedy, never a failed update; no command grows a daemon-start side effect; re-selecting the same active engine is a no-op. Pinned end to end: the systemd lane is exercised by a hermetic shim (PATH-fronted `systemctl` whose verdicts pick the lane) against a stub healthz server, and the drain-wait by owner-alive/exit unit pins; the stop lane's spawn races the drain by design and now waits for process exit instead of the listener alone.

- **Adaptive reshape drains gracefully instead of starving under sustained load.** The reshape used to wait for a global idle that continuous traffic never produces (live receipt: 20260924-all-engines, flat 39 t/s at C=8 for a whole campaign - the drain skipped every tick). Now a busy drain tick marks the model `reshaping` (the admission gate parks new requests on that mark and feeds the pressure gauge), and the first idle tick evicts, respawns at the adopted shape, clears the mark, and publishes `SlotsReshaped` - the gateway's wake task releases every parked waiter on that event (and on engine updates), so queued demand lands on the fresh slots immediately. A failed evict keeps the queue entry for retry; a failed respawn holds the mark one more tick instead of thrashing. Pinned by the drain-holds-while-busy unit test, which runs the real respawn path (store row, GGUF metadata, profile validation, FakeEngine child) end to end.

- **`serve` self-heals a zero-active engine store.** An engine update interrupted before its activation step used to leave every installed engine behind one stale `active` flag - installed but unusable until a manual `engine use`. On boot, when no row holds the active flag, serve activates the best candidate (llama.cpp preferred, then mistral.rs/sglang, newest install wins; lazy lanes - whisper, sdcpp - never claim the slot) and says so on stdout.

- **Engine rows store data-dir-relative server paths.** Manifests recorded the absolute binary path at install time, which made rows non-relocatable (a moved/copied data dir needed a re-root workaround on every load) and baked machine-specific paths into the db. Rows now persist `engines/<tag>/...` relative to the data dir (the out-of-tree `local` lane keeps its user-given path), anchored back to an absolute live path at every decode - spawns, probes, and the orphan sweep see the same absolute paths as before, and the boot pass migrates legacy absolute rows in place.

- **`validate.py --smoke`: a fast pre-commit subset of the E2E harness.** The full 227-check run is the release receipt (~10-15 min with model loads); day-to-day commits only need the signal that the common breakage classes survived - binary boots, daemon spawns and serves chat, config surface, CLI surface, golden drift. `--smoke` runs exactly those six phases (~2-4 min, one 0.5B load; latest receipt: 117 checks, 0 failed) and deliberately skips the coverage-ledger phases, which redden when the rows they audit never ran. An explicit `--phase=` still wins over the preset.

- **The daemon owns a durable log file under every launcher.** `blazar serve` now tees its tracing output to `run/daemon.log` directly (rotated at 10 MiB to `daemon.log.1`), not only when auto-started by the CLI wrapper - under systemd the journald stream was the sole sink and a journal rotation stranded it, leaving zero daemon logs for post-mortems. Non-serve commands keep stderr-only logging.

- **`blazar doctor` names ghost engine rows.** A db row whose engine dir was deleted underneath it (manual removal, disk cleanup) previously passed every doctor check while spawn/verify silently couldn't see the binary. Doctor now lists each ghost row with its anchored path and the heal command (`blazar engine update --kind <kind>`; whisper rows note the legacy tree still serves transcription; the `local` lane teaches the `BLAZAR_ENGINE_PATH` remedy).

- **engine-check.json writes are atomic.** The currency marker is now written via tmp+rename; a plain write racing a reader (or a second daemon generation during restart) once left two concatenated JSON objects in the file.

- **Children can serve over Unix-domain sockets (`child_transport = "unix"`).** Every llama-lane child spawns on a deterministic `run/<name>.sock` in the daemon's run directory instead of an ephemeral loopback port, and every gateway->child hop (proxy hot path, metrics scrape, warmup peg, session-bank save/restore, tokenization and embedding probes, images and batch lanes) dials the socket through a bounded per-path client pool. Sockets are swept for stale files at boot and unlinked on eviction; a path that would blow the OS `sun_path` budget fails fast with a teaching error naming the component. `tcp` stays the default and is byte-identical to before; `unix` is rejected at config validation on non-unix platforms.

- **Anthropic image blocks reach the engine.** `translate_message` used to collapse every `image` block into a `[image: ..., N bytes]` text marker - the vision model never saw the picture. Base64 sources now re-serialize as data-URL `image_url` parts (format-sniffed: png/jpeg/gif/webp), URL sources pass verbatim, tool-result images become `role:"tool"` content parts (upstream accepts image parts there), and a malformed source is a 400 `invalid_request_error` instead of a silent marker.

- **Vision routing covers video and tool-image parts.** `body_needs_vision` now recognizes `input_video`/`video_url` parts (llama.cpp >= b11147 surface) and media nested inside responses-lane `function_call_output.output[]` items, so those requests land on projector-bearing replicas instead of failing child-side.

- **RPC worker handshake failures teach the fix.** A child whose `--rpc` worker answers TCP but runs a mismatched ggml build (version-mismatch abort, handshake failure, connect abort in the dying log tail) surfaces an `EngineCrashed` payload that names the engine build, the stale worker address(es), and the remedy (restart workers from the same-era build or drop them from `rpc_servers`) - classified only when the spawn's argv actually dialed `--rpc`.

- **Whisper models and piper voices are searchable before pulling.** `blazar whisper --search [substr]` lists every ggml size the upstream `ggerganov/whisper.cpp` repo ships (tiny..large-v3-turbo, `.en` variants, q5/q8 builds - 33 models today) with DISK bytes and a `pulled` marker on what is local; `blazar tts --search <substr>` does the same for the `rhasspy/piper-voices` catalog - search by language (`en`), locale (`en_GB`), or name (`amy`), top 40 rows with a showing-N-of-M note. Both ride the Hub tree API with cursor pagination (the siblings listing the old code path used truncates this repo at ~3300 files, hiding most voices), a language-prefix query narrows the walk to that language subtree, and any other substring walks all languages in parallel. Every row resolves through the same id grammar `--pull` accepts, so nothing listed can dead-end.

- **Multimodal GGUFs boot on the mistral.rs lane instead of refusing at config time.** A GGUF that carries a projector (mmproj) but not its original `config.json` - the standard shape of lmstudio-community repacks - made a raw mistral.rs child abort at startup with `multimodal GGUF requires its original config.json ... pass --tok-model-id`, even though the base model exists on the Hub under a name derivable from the file's own metadata. The launcher now derives that id (`general.basename` `Org_Model` + `general.size_label` -> `Org/Model-<size>`, exactly how the packagers name the source repo) and passes `--tok-model-id` on the spawn line whenever the installed engine advertises the flag - live-proven on Qwen3.5-9B: config refusal gone, server healthy, chat 200. GGUFs whose metadata can't name a Hub repo (single-segment basenames) keep the engine's teaching error instead of a guessed download. The gateway's architecture routing is unchanged - GGUFs still prefer the llama.cpp lane; this unblocks the mistral.rs lane when it is the one serving (no llama.cpp engine installed, or an explicit engine override).

### Changed

- **Zero-cost operator protections now ship on by default: `audit_log` and `pii_scrub`.** Both were opt-in since introduction even though enabling them costs nothing measurable (one append-per-generation JSONL with 16 MiB rotation; regex redaction of secrets/PII at the logging boundary) - fresh installs now get both, and an explicit `= false` in the config is still honored exactly as written. Live-verified from a minimal config: the very first generation produces exactly one audit line with trace id, status, and latency. Defaults are pinned by a test so the measured-or-free knobs stay on and the costly ones (`sdcpp_cache_mode`, `sdcpp_sage_attn`) stay off.

- **`sdcpp_sage_attn` documentation corrected: the flag is fatal off-CUDA, not a fallback.** Live benchmarking on this box's Vulkan sd-server build killed the child at load - `SageAttention is unavailable on Vulkan1; it requires patched GGML, CUDA Toolkit 12.0 or newer, and SM80 or newer kernels` - so the docs no longer claim silent fallback to flash/default kernels: the option hard-requires a patched CUDA SM80+ engine build and stays default-off, and its config doc says exactly when it is safe to enable.

### Removed

- **The REPL no longer renders or plays media inline.** Image loops stopped drawing previews in the terminal (`/preview` and the viuer-based inline render are gone - every turn still writes the artifact and prints its path), and speech loops stopped auto-playing clips (`/play`, the detached WAV-player probe, and `blazar tts --no-play` are gone - every turn still writes the WAV and prints its path). Generation routing by model kind is untouched: image, video, speech, and text loops all behave as before, and the server-side speech peak limiter is unchanged. The `viuer` and `image` dependencies left the CLI with the feature.

## [0.11.0] - 2026-09-23

### Added

- **`--color {auto,always,never}` flags the whole CLI.** A global option that governs every ANSI accent: `auto` (default) keeps the terminal probe - color only on an interactive TTY that honors `NO_COLOR` and `TERM=dumb`; `always` forces accents on and deliberately beats `NO_COLOR` (an explicit flag is a stronger ask than an ambient variable); `never` emits plain bytes for scripted consumption and diffable logs.

- **The benchmark harness covers every engine lane, not just text.** `scripts/bench_matrix.py` grew four media families through the same sandboxed gateway as the text lanes: image (`sdcpp`, cold spawn + steps axis, PNG dims read from the IHDR header), video (`frames` axis with EBML container ground truth - lacing-aware SimpleBlock count, never an API field - plus the VRAM gate probe: an over-budget request that must be rejected in milliseconds with the teaching error), TTS (buffered WAV vs streamed PCM: TTFB to first body byte, RTF from the RIFF data chunk, and the TTFB speedup), and whisper (transcribes a WAV the piper lane just synthesized - the input provably comes from the voice under test, no fixture files). Media cells do not fake a quiet GPU: each row stamps `gpu_busy_mib` / `ram_avail_mib` / loadavg instead of asserting idle, cold is labeled `cold_request_s` (spawn + first request), and every lane keeps the argv stamping + cell-key dedup the text lanes already had. Rows land in the `### Media lanes` table with dynamic findings (PCM speedup, gate latency, frame-count mismatches flagged loudly). `--media-only` runs just those lanes (clears the provider sweep, sets every text-lane skip flag - the shorthand for a media-focused session), the image lane stamps PIL-gated perceptual metrics (RMS contrast, luma entropy, sampled unique colors; honestly skip-stamped when PIL is absent, with one audit PNG saved beside the cells), and a TTS concurrency probe fires N parallel streamed-PCM requests at one gateway to record wall-vs-sum parallel efficiency - the scalability receipt for the audio lane (measured: 3.9-of-4 on this box).

### Changed

- **CLI tables render through one adaptive-width engine, and doctor tells the truth.** `blazar show` no longer leaks Rust `Some(24)`/`None` for optional GGUF metadata (a value or `-`, key column sized to the longest key), `engine list` gains a real header with aligned columns instead of fixed-width guesses, and `search` drops the hardcoded ARCH width that let `xlm-roberta` bleed into CTX - sizes right-align with the numerics, missing values share one `-` placeholder, and no row carries trailing blanks (byte-clean for scripts). `doctor` status words go lowercase with terminal-only color (`NO_COLOR`/`TERM=dumb` safe, piped output byte-stable), the MODELS mega-line splits into `models` / `unmanaged files` / `model types` so each concern teaches its own remedy, and the footer counts honestly (`32 ok, 4 warning(s) - no failures`) instead of pairing `all checks pass` with warnings. Consistency sweep: `warning:` prefix everywhere, `Ctrl+D`, labeled `ms=` on request lines, unquoted model in drafts, humanized `MiB` progress on voice/whisper pulls.

- **Serve logs carry one timestamp under systemd.** When `JOURNAL_STREAM` marks journald-attached stdio, tracing drops its RFC3339 UTC stamp - journald already stamps every line in local time, so each entry carried two timestamps in two timezones. Foreground terminals keep the tracing stamp. The daemon-lock error also names the holder pid and prints the pidfile remedy exactly once instead of twice (context + CLI both appended it).

- **Unknown routes answer in the standard error envelope.** A request no router arm matches now returns the gateway's `{type: blazar_error, code, message}` JSON envelope - naming the method and the exact unmatched path - instead of axum's empty 404 body, and the message points at `GET /.well-known/blazar`, the always-fresh census of every mounted route. The fallback sits inside the layer stack, so auth, CORS, and access logging observe 404s exactly like any other response.

### Fixed

- **Wedged children can no longer poison in-band retries.** When a child misses the header window (`child_header_timeout_secs`), `child_send` now evicts it synchronously before surfacing the error, and every text lane (ollama chat non-stream + stream, `/v1/responses` buffered, the generic proxy) retries exactly once on the respawned child instead of hitting the same dead port. Previously the ollama lanes returned a bare 504 after one window with no recovery, and the generic proxy's eviction signal was asynchronous - the retry could land on the very child it had just asked to die.

- **Prompt preflight now bounds against the live compiled slot context.** All four text lanes (ollama chat + generate, OpenAI, Anthropic) resolve the admission context through `preflight::admission_ctx`: when a model is resident, the per-slot context the profile actually compiled (which auto-fit may have traded down - 16K total becomes 4x4096) is the ceiling a prompt must fit; only cold requests fall back to the configured context. Previously every lane compared against the configured total, so a prompt could pass preflight and then not fit the slot it would actually run in.

- **The semantic cache keys on the full generation equivalence class.** Cache identity now includes a fingerprint of the serving shape - sampling options, tools schema, tool choice, thinking directive, system prompt, and the resolved model - folded before the embedding similarity check. Two requests that differ only in message text still hit when semantically similar; two requests with different temperature, tools, or think mode never see each other's responses no matter how similar the prompts. The message payload itself stays out of the fingerprint (that is what the embedding compares).

- **Identical concurrent requests no longer occupy admission slots while waiting.** Single-flight coalescing moved ahead of slot admission on the OpenAI chat routes: the leader takes the in-flight slot and executes; duplicates wait on the single-flight mutex holding no capacity, then proceed warm on release. Previously N duplicates each held an in-flight slot for the whole leader window, starving unrelated requests while only one actually generated.

- **GPU admission is per-device with a reservation ledger.** The supervisor now tracks placement per card (keyed on the census backend device id) and holds an RAII reservation for the spawn window - reserved bytes count against the chosen card from pick to settle, so two concurrent cold loads cannot both pass admission on the same card and collide; the reservation converts to resident weight at settle and releases on spawn failure. Admission checks the candidate cards (manual pin or auto-pick) instead of the summed pool: the two-models-collide-on-one-card case the aggregate used to wave through is now refused. Tensor-split and unknown placements keep the aggregate belt; the spawn-time free-VRAM probe remains the final guard.

- **Embedding probes for the semantic cache load captive.** The embedding model spawned for a cache lookup now refuses (503 with teaching text) when loading it would require evicting resident generation models, instead of silently evicting the hot model the lookup was supposed to serve. Captive loads never queue on admission.

- **Observed streams stopped copying every chunk for the sentinel.** `SentinelFeed` carries refcounted `Bytes` into the analyzer channel - the per-chunk `Vec` allocation on the token hot path is gone; analysis sees the same bytes through a clone of the handle.

- **`/v1/responses` buffered requests share the crash-recovery contract.** The non-stream + `store` arm sends through `child_send` with one respawn-and-retry: a child killed mid-request no longer surfaces a bare 502 but completes on the respawned child (response id and stored round-trip preserved).

- **Every eviction is attributable in serve logs.** Two info lines now name the mechanics: the admission loop says which victim it is evicting for which incoming spawn (`admission evict: making room for the blocked spawn`), and `evict()` itself logs the model and pid it terminated - whichever path pulled the trigger (admission capacity, header-timeout wedge, idle ladder, user stop), a resident that vanished can always be traced.

- **`/api/ps` rows name the census device id.** Each row now carries `blazar_device_id` (the probe backend's identifier, e.g. `CUDA0`) alongside the existing human-readable `blazar_device` label - the exact key the per-device VRAM ledger accounts by, so operators can correlate admission decisions with `nvidia-smi` output.

- **Diffusion spawns split modules across the card instead of blanket-offloading.** When the full qwen-image set (Q4 DiT + 8B text encoder) overruns the 75% VRAM ladder but the DiT+VAE pair alone fits, the planner now emits sd-server's per-module `--backend diffusion=<card>,vae=<card>,te=cpu` - the token resolved from the engine's own registration census (`--list-devices`, `Vulkan1`-style, discrete-card policy) - instead of `--offload-to-cpu` streaming every weight from RAM. Live on the 8 GiB box: warm generation 60s -> 51s with the pair GPU-resident and the text encoder streaming one-shot per prompt. The split covers every external text-encoder family: `--llm` (Qwen-image, live-verified) and `--t5xxl`/`--clip_l`/`--clip_g` (flux/SD3) - upstream maps its old `--clip-on-cpu` flag to `--backend te=cpu`, proving `te` is the universal text-encoder module (source-verified in `examples/common/common.cpp`). Fences: an explicit `extra_args --backend` owns the posture outright (nothing stacks underneath), engines without the flag degrade to the blanket posture via the manifest gate, and standalone checkpoints keep the ladder.

- **sglang no longer mistakes an Ollama quant tag for a LoRA adapter.** sglang parses `model:suffix` as its LoRA grammar, so forwarding the user's spelling (`qwen2.5-0.5b-instruct-awq:4bit`) made it demand adapter `4bit` and 400. The relay now stamps the child-side model per engine: sglang children receive the bare row name, mistral.rs receives `default` (its single served alias), and llama.cpp keeps the caller's spelling for echo fidelity - the phantom-adapter 400 is gone (live-validated end to end on the awq row).

- **Engine spawn failures carry the io detail.** A failed `spawn()` of an engine wrapper surfaced as a bare 500; the error now names the exact path, the io error, and the remedy hint (re-rooted engines adopt the live data dir, so this usually means `blazar engine update`).

- **Relocated engine rows heal permanently instead of warning forever.** A row installed under a different data dir (say, before the pallama-to-blazar rename) carried a stale absolute server path that load-time adoption fixed only in memory - so the relocation warning fired on every daemon boot. The startup supersede pass now persists the adopted path once: boot one warns and heals, every later boot is silent.

- **`blazar doctor` model readability is lane-aware.** The models check parsed every artifact with the GGUF metadata reader, so healthy pulls warned `metadata unreadable`: HF-style safetensors shard directories, diffusers layouts (`model_index.json` plus subdirectory shards), and component-carrying DiT `.gguf` exports that ship zero metadata KVs by design (the architecture arrives via the row's `--vae`/`--llm` component set, so the LLM reader can never accept them). Readability now checks the lane the row actually serves - GGUF metadata for bare LLM weights, a structural container check plus every component present for diffusion rows, shard or `model_index.json` presence for directories. Five live false-warns reduced to zero (`11 pulled, all readable`).

- **The spawn-window reservation no longer double-counts the incoming floor.** The post-reservation admission re-check re-added the incoming model's floor on top of the reservation already holding those bytes, so a load that genuinely coexisted (6.3 GiB floor beside a 0.7 GiB resident on an 8 GiB card) wrongly evicted the resident. The re-check now tests whether the device's load (reservation included) fits the budget - live-validated: the 9b load now settles beside the resident instead of evicting it.

- **Video requests now carry a frame-count knob across the compat vocabulary.**
 `/v1/videos/generations` accepted only sd-server's native `video_frames` key - the OpenAI-style `frames`/`num_frames` synonyms and the REPL's `/duration` seconds knob passed through unvalidated and unmapd, so those callers silently got whatever frame count the child defaulted to. The video handler now canonicalizes the whole vocabulary onto `video_frames` before relay: `frames`/`num_frames` map directly, `duration` translates through the request `fps` (default 16, the child's own), values below 1 are refused with a teaching 400, and conflicting spellings (`frames: 4` + `video_frames: 8`, or a `duration` that disagrees with an explicit count) are named in the error instead of racing. Wan-family alignment (4k+1 temporal grid) still belongs to the engine - a request for 4 frames arrives as `video_frames: 4` and the child aligns it; the gateway teaches the vocabulary, not the model's math.

- **Over-budget video requests are now rejected at submit time with the math shown.** The gateway estimates the generation scratch (latent + VAE working set, calibrated against measured peaks on a quiet box: flat ~3.0 GiB floor in frame count, ~3.2 KiB per pixel of resolution) plus staged weights for a cold spawn, applies a 1.25x safety factor to the uncertain terms only, and compares against live free VRAM sampled at submit. A request that cannot fit gets a 400 with the full estimate breakdown and levers (`vram_overcommit: true` to accept the risk deliberately, smaller size, fewer frames) instead of an opaque child abort minutes later. The check steps aside (not blocks) when no live census is available.

- TTS streaming: `response_format: "pcm"` on `/v1/audio/speech` streams raw s16le as it is synthesized (sentence-bounded chunks, peak-limited, `x-blazar-pcm-format` header describes the actual bytes) - time-to-first-audio measured ~3-4x faster than buffered WAV on the same input; `wav` stays buffered, other formats still teach 400.
- Idle HTTP pool churn: the three gateway reqwest clients (engine relay, OTLP, batch) now tune pool idle timeout / per-host idle / TCP keepalive instead of library defaults.
- `blazar doctor` GPU section now warns when non-blazar processes hold VRAM (with pids and MiB), since the planner budgets against free VRAM.
- REPL one-shot media artifacts no longer overwrite each other when two land in the same second: the filename stamp is now millisecond epoch plus a per-process sequence counter (`<name>-<millis>-<seq>.<ext>`), so back-to-back `blazar tts` / image one-shots each keep their own file (live-proven: two one-shots inside one wall-clock second produced two distinct WAVs).

- Benchmark harness: the blazar single-stream comparison cell ran once on a leftover loop variable (empty engine sweep made it execute against the wrong engine) - it now lives inside the per-engine loop; media engine kinds (sdcpp/whisper) are excluded from model-serving lanes; sandbox staging carries the piper engine binary (the gateway 404s "piper is not installed" without it) and whisper models.

- Video generation through the gateway returned an empty `data` array: the native vid_gen job answers with a flat `b64_json`/`fps`/`frame_count` payload instead of the nested `images[]` list the image path uses. The job-to-OpenAI mapper now folds the flat video bytes into the same `data[0]` envelope, so `/v1/videos/generations` (sync, `"async": true`, and `"stream": true`) all return playable WebM bytes.

- **Diffusion families with architecture tags now pull their component set.** city96 FLUX.1 DiT GGUFs carry `general.architecture: flux`, which slipped past the kvless-only attach gate and landed as a pseudo-text model; family membership (not metadata absence) now decides the diffusion domain.
- **Gated downloads teach the license wall.** A 401/403 on a component download (Black Forest Labs VAE and friends) now says to accept the repo license on huggingface.co and set `HF_TOKEN`, instead of a bare `403 Forbidden`.

### Added
- **Whisper as a first-class engine lane (`--kind whisper`).** `whisper-server` now registers in the engines table like every other lane (kind `whisper`, 54-flag `--help` probe - usage prints to stderr, handled), installs/updates via `blazar engine install/update --kind whisper` (ggml-org/whisper.cpp prebuilt tars, CPU), and NEVER claims the serving-active flag: lazy audio lanes serve from the gateway on demand, so `serve` keeps its serving adapter. `POST /v1/audio/translations` joins transcriptions as a first-class OpenAI route (forced `translate=true` onto the native `/inference`); both routes forward a live-verified 21-field whitelist (beam_size, no_timestamps, temperature_inc, best_of, offsets, thresholds, audio_ctx, ...). Model names accept `ggml-<size>` (HF naming) beside `whisper-*`. Currency hints (engine list, doctor, boot-time check) are per-lane now - the llama.cpp channel verdict never leaks onto foreign lanes; doctor folds whisper into the standard inventory/retention/currency loops. The legacy `blazar whisper --install` tree still resolves (engines lane wins) and `blazar whisper --list/--pull` keep managing ggml models. Proven live end-to-end: JFK sample transcription = exact upstream ground-truth text, translation 200 `task=translate`.

- **First-class `sdcpp` engine lane: diffusion GGUF serving via stable-diffusion.cpp.** A fourth engine family wraps leejet/stable-diffusion.cpp's `sd-server` (prebuilt releases, Vulkan-first so one asset covers NVIDIA/AMD/Intel; `blazar engine install --kind sdcpp`). Pulling a known diffusion family fetches the whole component set as ONE model with per-file resume and sha256 verification, re-using any byte-exact files already on disk. Components are flag-keyed per family - Qwen-Image-2.1 (`--vae` + `--llm` text encoder + optional `--llm_vision` for edits) and FLUX.1 (`--vae` + `--t5xxl` + `--clip_l`; matches dev/schnell/mirrors, excludes FLUX.2) - stored as a JSON list in one `components` column (schema v6; v5 databases fold their legacy per-flag columns in place, v4 databases upgrade through both steps). Routing gains a bidirectional domain gate: component rows can only route to `sdcpp`, text models can never route to it (`DiffusionUnserved` teaching names the install command when no sdcpp lane exists). The gateway exposes `POST /v1/images/generations` and `POST /v1/images/edits` (OpenAI images shape, multipart relayed untouched) through the same admission/ensure/supervision path as chat; edits on a family without a vision encoder are refused with a family-aware teaching instead of a re-pull loop; `blazar run` refuses component sets with teaching instead of spawning a child that would 404 every send. The teaching is bidirectional at the gateway too: posting a component set to any text or embedding surface (`/v1/chat/completions`, `/api/chat`, `/api/generate`, `/v1/embeddings`, `/v1/messages`, rerank...) answers 400 with the images endpoints instead of booting sd-server into a guaranteed 404. Health checks use sd-server's real ready signal (`/v1/models`), and VRAM-based `--offload-to-cpu` placement follows the same 75% ladder as mistral.rs (resident budget = DiT + every component file) so 8 GB GPUs can serve 9 GB component sets.
- **Video generation: `POST /v1/videos/generations` bridges sd-server's native `/sdcpp/v1/vid_gen` surface.** Wan 2.1 T2V joins the curated family table as the first video family (ComfyUI-repackaged DiT + same-repo `--vae` + city96 umt5-xxl `--t5xxl`, standalone-checkpoint pull with component attachment - the same merged path SDXL pioneered, no schema change). sd-server takes no mode flag: the loaded model decides whether it serves `img_gen` or `vid_gen`, so the gateway gates the video surface off the family table - an image family posted to `/v1/videos` (and a video family posted to `/v1/images`) is refused with route teaching, both directions pinned. Job routes mount at both trees (`GET /v1/videos/jobs/{id}`, `POST /v1/videos/jobs/{id}/cancel`, `GET /v1/videos/capabilities`) - upstream runs one shared job queue, `kind: vid_gen` distinguishes the answers.
- **Image generation is a first-class served surface, not a relay.** `POST /v1/images/generations` speaks three dialects: plain OpenAI requests ride sd-server's compat endpoint byte-identical; `"async": true` submits to sd-server's native job queue and answers with poll/cancel URLs (`GET /v1/images/jobs/{id}`, `POST /v1/images/jobs/{id}/cancel`); `"stream": true` streams SSE progress frames to completion. Rich requests (cache engines, per-request LoRA strengths, guidance subtrees, VAE tiling, negative prompts) are shallow-translated to the native `/sdcpp/v1/img_gen` dialect - typed top-level renames only, every other key passes verbatim - so OpenAI callers keep their sync answer shape while reaching the full native surface. Job routes resolve live children only (never trigger a spawn; jobs die with their child and the 404 says so), and `GET /v1/images/capabilities` relays the live sampler/cache/limits catalog. The curated family table grew to nine: Qwen-Image-2.1, Qwen-Image (v1), FLUX.1, Z-Image, Chroma, FLUX.2-dev, single-checkpoint SDXL and SD 1.5 (self-contained safetensors that boot on `-m/--model` alone) and Wan 2.1 T2V (video). Pulls now also reuse the local huggingface hub cache: a byte-exact snapshot file (diffusers/ComfyUI/`hf download` installs) is hardlinked into the models dir - zero re-download, and `blazar rm` still only removes blazar's own link, never the hub blob.
- **The sdcpp installer picks up a CUDA prebuilt the day upstream ships one.** The asset picker now takes the GPU vendor into account: an NVIDIA box prefers a CUDA zip (self-contained build; the size-optimized `cudart` variant is skipped), every other GPU rides Vulkan, and the CPU resort can no longer mislabel a CUDA zip as its fallback. Windows already publishes CUDA builds - NVIDIA Windows installs take them starting now; a future Linux CUDA release needs zero code change on our side (pinned against synthetic future assets).
- **Diffusion-component GGUFs now fail with teaching instead of a raw parse error.** Image-repo GGUF splits (DiT / text-encoder / VAE components, e.g. `Qwen-Image-2.1-GGUF`) carry no `general.architecture`, so no llama.cpp lane can ever load them - previously a chat attempt surfaced `gguf metadata: config: gguf: missing general.architecture` with zero guidance. The daemon now names the file as a diffusion/model component and points at the `sdcpp` lane (install + re-pull to fetch the set); `blazar list` marks such rows `†` with a dedicated footer line, and `list --json` reports `"engine_arch_gap": "(no architecture metadata)"`. Pull still succeeds - the component files remain on disk for the lane.
- **Engine listings now predict the capability-rescue lane.** The ENGINE field in `blazar list`, `/api/tags`, and `/v1/models` mirrors the router's lane choice - but the supervisor re-routes a spawn to an installed lane that advertises the model's GGUF architecture after the picked lane rejects it, so with a fork lane installed the previews showed a mainstream tag that would crash first. All three previews now show the lane that will ULTIMATELY serve, through the same preference rule the spawn rescue uses (one core `advertising_lanes` fn: mainstream beats fork, newest-first within class). A user pin is never overridden (the spawn rescue has the same gate), and rows whose arch set was never mined stay unpredicted (honest unknown). Live-proven end-to-end: with a lane advertising `instella-moe` installed, all three listings flip to it and the spawn goes straight to that lane with no wasted mainstream crash.
- **`list` now marks engine-architecture gaps instead of implying support.** The ENGINE column shows the routing lane (format/policy/pin), which says nothing about whether that engine's build can load the model's GGUF architecture - an unknown architecture crash-classifies at spawn. A model whose architecture is provably absent from the routed llama.cpp lane's mined arch table now renders as `tag†` with a teaching footer (fork-lane rescue via `blazar engine offers`), and `list --json` rows carry an additive `engine_arch_gap` field for the same case. Rows whose answer is unknowable (pre-v2 manifests with no arch table, non-llama.cpp kinds, models without a parsed arch) and all healthy rows are byte-identical to before.

### Fixed

- **Every pull lane now re-uses byte-exact files before downloading.** Content-first reuse existed only on the diffusion-component path; a row-less re-pull (store row deleted, file intact on disk) rode the main download path and re-downloaded a byte-exact 4.3 GiB DiT through `.part` - only `.part` resume existed there. The bare-leaf -> collision-resolved dest -> huggingface-hub-cache decision is now one shared helper consulted by every download site (gguf shards, mmproj sidecars, safetensors shards, components): a hit records the reused path on the row, advances the progress bar, and sweeps the stale `dest.part`/`.part.progress` orphans from interrupted attempts. Multi-shard pulls adopt a bare leaf only when the set is a single file, so shard-set derivation from the recorded path never strands siblings at a disambiguated name. Live-verified: the exact incident scenario now rebuilds the row and full component set in 12 s with zero network transfer (a wiremock pin additionally proves exactly one blob request across both pulls).
- **Session-bank save/restore now report the token truth, not just HTTP 200.** A bank restore could log "restored banked session" while the checkpoint actually injected zero tokens (upstream has a restored-then-empty re-prefill bug class). Both slot actions now parse the engine's own counts from the response - restore logs the injected token total and warns "continuing cold" on a zero-token 200; save warns when it banks an empty slot instead of a cached prefix (happy path stays a debug line). The counts are live-verified semantics: a 31-token save/restore cycle on this engine served the next same-prefix request with `cache_n = 23, prompt_n = 1` (96% prefill skip). The `cache_reuse` knob doc no longer claims "cross-slot prefix sharing" - `--cache-reuse N` reuses KV chunks within one child's own slot cache, per-process, never cross-replica.
- **The engine help census no longer drops underscore flags.** The shared `--help` parser filtered flag lines through a dash-era charset, so sd.cpp's five underscore flags (`--llm_vision`, `--clip_vision`, `--qwen2vl_vision`, `--clip_g`, `--clip_l`) never reached the engine manifest - and the strict probed-flags argv gate then refused `--llm_vision` at spawn, silently degrading `/v1/images/edits` to a confusing upstream "generate_image returned no results". The charset now admits `_`, the five flags probe cleanly (152 -> 157), and existing installs recover by re-running `blazar engine install --kind sdcpp` (re-probe in place).
- **Memoryless device census rows never reach the GPU pool.** sd.cpp's `--list-devices` prints accelerators without memory numbers (all `total_mib = 0`); copied verbatim into the hardware census they made the GPU picker tie-break on zero and hand a Vulkan device name (or worse, the host `CPU` row) to a CUDA llama-server, which crashed at spawn (`invalid device: CPU`). Census rows without memory totals are now treated as "not a capacity census" - the picker falls back to nvidia-smi when the whole pool is memoryless, and the sd.cpp device parser drops the host CPU row outright (it is not an accelerator). The sdcpp offload ladder also gets real VRAM numbers back for its placement decisions.
- **Component re-pull re-uses byte-exact files even when the store name differs.** The reuse check ran on the store's collision-safe (repo-prefixed) destination name, so a hand-placed byte-exact file under its bare leaf name missed the check and triggered a full multi-GiB re-download next to its own copy - on a nearly-full disk that aborted the whole pull. Reuse is now checked against both the bare leaf and the resolved destination (size gate, then sha256 when known), pinning the truth table.
- **A diffusion-family row without its component set is a repair, not "already present".** The re-pull gate treated a never-attached set (`NULL` components) as fine and the repair path only fired when at least one component path existed, so `blazar pull` on a family-known row reported present without attaching the set. Any row whose repo matches a known diffusion family now requires every required component file to exist; a fixed-binary re-pull attaches the missing set and leaves the DiT untouched.
- **A 0-KV component GGUF on disk is intact, not corrupt.** The re-pull integrity gate required the GGUF metadata parse to succeed, but diffusion DiT files never carry `general.architecture` - sound on-disk sets were pruned as failed-integrity and re-downloaded in full. The gate now walks the container structurally: the exact "missing general.architecture" parse error means the header, KV section, and tensor table all parsed cleanly, so the file is byte-structurally fine for the sdcpp lane.
- **`doctor` port check now verifies daemon identity, not just liveness.** A bound port answering `/healthz` used to be reported as "blazar daemon already answering" - during the rename window a pre-rename pallama daemon (same default port 11435) earned a false ok. The daemon's `/api/version` now advertises `name: blazar`; doctor reports ok only for a named blazar answer, warns with the observed version for a pre-rename/foreign daemon, and keeps the occupied-port hint otherwise.

## [0.10.0] - 2026-09-21

### Changed

- **Project renamed: `pallama` -> `blazar`.** Crates (`blazar-core`, `blazar-runtime`, `blazar-gateway`, `blazar-cli`), the binary, the `BLAZAR_*` env prefix, XDG dirs (`~/.config/blazar`, `~/.local/share/blazar`) and every install URL now carry the new name. Pre-1.0 break, no migration: existing installs should re-run the install script and re-pull models from their plain `.gguf` files. The repo rename keeps old GitHub links redirecting; older entries have since been swept to the current `blazar` name (commands, env vars, unit names) so nothing in this file teaches a dead identifier.
- **The product repo no longer hosts llama.cpp builds.** The legacy `engine-cuda` + `overlay-freshness` workflows (hourly cron) published upstream llama.cpp CUDA builds as `bNNNN-cuda` releases here - third-party binaries on the product release page, consumed by no default code path. Deleted outright. The prebuilt CUDA channel consumes upstream `ggml-org/llama.cpp` official ubuntu-cuda assets directly (same-release first, then scan-back); `BLAZAR_ENGINE_REPO` remains the supported opt-in for operators who publish their own overlay builds.

### Fixed

- **Parallel-lane pulls now resume at byte granularity instead of restarting from zero.** The parallel download lane (default >=8 connections for files >=32 MiB) split files into 8-128 MiB chunks but persisted its `.part.progress` resume ledger only when a whole chunk finished - with chunks spread across connections, none finished until the file was nearly complete, so any interrupt (Ctrl-C, network drop, daemon kill) left a full-length sparse `.part` with no ledger and the next pull hit the orphan heuristic and re-fetched every byte. The sidecar is now v2 with an aria2-style per-chunk ledger: it is seeded the moment the lane engages, workers count only bytes that survived a positional write (refunding counters when a retried attempt rewinds), and the coordinator snapshots every pending chunk's verified prefix on a 1s cadence plus immediately on each chunk completion. A re-pull continues each chunk exactly at its persisted prefix - verified live against registry.ollama.ai (three interrupted sessions of qwen3:0.6b, 523 MiB: 22 MiB -> 246 MiB -> 260 MiB, every chunk prefix strictly growing, zero orphan re-fetches). v1 sidecars (done-chunks only) load unchanged and keep their guarantees; the classic single-stream lane and the orphan path (full-length `.part` with no ledger at all - sparse holes are unresolvable) are untouched.

### Added
- **`blazar pull <target> --verify`: re-hash a pulled model against its recorded sha256.** Verify-only mode - no network, no pull lock: streams the file through sha256 on the blocking pool and exits non-zero on a mismatch, printing the expected and actual digests plus the file path. Registry pulls (content digest), HF GGUF pulls (LFS digest) and `model:tag` aliases all resolve; safetensors directory rows are refused loudly (their stored hash is a revision identity, not a content digest) and rows without any digest are reported as unverifiable instead of failing. The `--verify` flow ran live against the interrupted-pull test bed: the completed qwen3:0.6b (498 MiB) verified exit 0 with the digest matching the registry manifest byte-for-byte, a single flipped byte flipped the verdict to exit 1, and restoring it restored exit 0.
- **Ledger persistence is now crash-ordered.** `store_sidecar` fsyncs the `.part` data before writing the ledger, fsyncs the ledger tmp file, renames atomically, and fsyncs the parent directory - a power loss can no longer leave a sidecar claiming bytes the `.part` does not actually hold. The fsync steps degrade with a warning (never abort the download) on filesystems that refuse sync; a missing `.part` still gets its ledger written, which a regression test pins.
- **`blazar search --quant <q>`: filter search results by quantization on each repo's real file set.** The Hub exposes no quant facet, so the filter runs client-side against the same quant set the QUANTS column renders (per-file GGUF tokens, repo-id bit-width markers for safetensors/MLX lanes - filter and table can never disagree). `--quant q4` matches the whole Q4 family (`q4_0`, `q4_k_m`, `q4_k_xl`, `iq4_xs`, ...), `--quant Q4_K_M` that exact quant, comma-lists OR (`q4,q5`), and matching is case-insensitive; an `iq4` filter stays i-quant-only. A bare query token that is itself a quant (`blazar search qwen image 2.1 gguf q4`) is lifted out of the Hub full-text query into the filter automatically - such tokens are dead weight server-side - with a stderr notice (stdout stays clean for `--json` pipes); `--format` composes independently. Quant token extraction also widened, verified against a 4,346-file live Hub scan: double-extension layouts (`Q4_K_M.GGUF.gguf`, ~5% of scanned files) and quant-in-folder layouts (`Q4_K_M/model.gguf`) now yield tokens in both the search table and the `pull <repo>:quant` path, which shares the grammar.

## [0.9.1] - 2026-09-21

### Fixed

- **The keep-CUDA update guard now covers windows-x86_64 (CI windows lane had been red since the OS matrix was restored).** `keep_cuda_skip_pred` was hardcoded to linux-x86_64, so a Windows box with an active locally built CUDA engine (`engine build cuda`) downloaded the standard Vulkan asset on every channel update and registered it dormant - the exact wasted-download the guard exists to prevent, and the platform where the dormant copy is largest. The skip now applies on both x64 desktop OSes (macOS stays excluded: no CUDA, Metal lane); surfaced by the windows CI job failing `integration__update_resolved__keep_cuda_skip_downloads_nothing` since commit 426a9d7 restored the full OS matrix after an ubuntu-only era.

- **`engine rm` refuses while a live child serves from the engine and can no longer leave ghost rows.** `/api/ps` (and `blazar ps`) now report the serving engine per row (`blazar_engine`); `engine rm` bails with a stop-first teach when any live child runs the target engine, falls back to refusing on leftover child pidfiles when the daemon is down (possible orphans of a killed daemon), and removes dir+row through the same restorable aside-first unit the retirement sweep uses - a store failure mid-removal restores the directory instead of leaving a live row over a deleted path. Live-observed before the fix: rm of a hot fork lane deleted its tree while the daemon kept serving requests from the unlinked binary.
- **Fork lanes no longer shadow mainstream engines for overlapping models (E2E lifecycle audit).** Lane selection (`serving_lane`, shared by the supervisor, gateway, and CLI) previously took the newest lane of the required kind - so on a box whose global engine is sglang/mistral.rs, installing a fork lane for one exotic architecture silently moved EVERY GGUF model onto the fork. Selection now carries lane provenance (`LaneClass`: manifest `source` field) and a mainstream build always beats a fork shim for same-kind overlaps, newest-first preserved inside each class; the unknown-architecture rescue ordering (`advertising_lanes`) applies the same rule, and an explicit `model_overrides.<model>.engine` pin still forces a fork when wanted. A fork remains eligible whenever it is the only lane of its kind. The default capability registry now ships in-repo (`registry/capability-lanes.json`, served from the default URL) with the live-validated instella-moe lane - previously the URL 404'd and every real user saw an empty catalog. Caller-provided source trees whose git origin is not upstream llama.cpp are stamped as the fork lanes they are (honest provenance: correct tag shape, trust tier, and retention treatment) instead of Upstream. The supervisor's localhost control-plane calls (warm-peg probes, session-bank save/restore) share one pooled HTTP client instead of minting a client per call.
- **Capability-lane audit hardening (7 findings, all root-cause).** Unknown-architecture classification no longer panics on stderr tails containing multi-byte case folds (U+0130/U+212A shifted the byte offsets between original and lowercased strings; extraction now runs entirely on the lowercased copy, which is also the matching key advertised lane manifests carry - mixed-case architecture names now classify). The retirement sweep retires a lane dir aside-first and only deletes the row afterward, restoring the aside on a store failure (no ghost row over a deleted dir), and one un-reclaimable lane warns and frees the rest of the pass instead of aborting the whole sweep. `llama-arch.cpp` mining fetches now carry a 10s per-request timeout (a blackholed route previously stalled daemon startup behind the 2-minute client read timeout). Registry fetches read a bounded body (1 MiB cap, refused loudly - the registry URL is user-configurable and a hostile mirror must not be bufferable behind the fetch timeout) over a shared pooled HTTP client (previously three one-shot clients). Fork repo slugs reject `.`/`..` traversal segments. `engine install --lane` refuses a backend the lane does not advertise (a CUDA build of a cpu-only fork previously died silently in cmake) and `engine offers` gains a BACKENDS column.

### Added
- **Capability-lane registry + supersede lifecycle (`engine offers`, `engine install --lane`, auto-retire).** A curated registry (JSON array of `{id, repo, ref_sha, upstream_pr, architectures, backends, status, note, added_at}`; URL via `capability_registry_url`, env `BLAZAR_CAPABILITY_REGISTRY`, `""` disables) catalogs community fork lanes per missing architecture: `blazar engine offers` lists the catalog (`--arch` filter, `--json`), and `blazar engine install --lane <id> --backend cpu|cuda` builds one - registry data never bypasses the fork validators (defense in depth) and installs carry the curated trust banner. When every architecture a fork lane serves ships upstream, the lane is stamped `superseded by <tag>` (binary upstream lanes get their architecture set mined once from their tag's `llama-arch.cpp` on first refresh - release-installed lanes have no mined set of their own), learned rescue pins clear lazily on next resolve, `engine list` shows the stamp, and curated-trust lanes are deleted after `fork_retire_days` (default 7, 0 disables) once superseded, inactive, and unpinned - user-built forks and pinned lanes are never auto-deleted. The unknown-architecture failure teaching now also names a matching curated lane from the registry when one advertises the missing architecture. Live-validated end-to-end: registry catalog + filtered offers, curated build (152 architectures mined), binary-lane mining + supersede stamping, and a patched-GGUF unknown-arch crash -> classification -> fork-build teaching + registry offer chain.
- **Capability lanes: run GGUF architectures that only exist in unmerged llama.cpp forks.** `blazar engine build --backend cpu --fork owner/llama.cpp@<commit-sha>` (long form: `--repo owner/llama.cpp --ref <sha>`) clones the fork at that exact commit - never a branch - verifies the checked-out SHA matches the pin, resolves abbreviated pins (>= 4 hex) through the commits API first, mines the architecture table out of the fork's `src/llama-arch.cpp`, and registers the build as an additive engine lane (`fork-owner_repo-<sha8>-<backend>`) whose manifest records full provenance (source, repo, ref pin, base tag, advertised architecture set). Fork lanes never consume the KEEP_TAGS retention budget and are never auto-pruned or sibling-pruned; `engine list` shows the provenance suffix (`fork owner/llama.cpp@7c81a9f0 (base bNNNN)`) and `--json` rows gain additive `source`/`provenance` keys. At spawn time, a model that dies with `unknown model architecture: 'x'` is classified, and if an installed lane advertises that architecture the supervisor re-routes to it exactly once per spawn and remembers the rescue pin for the daemon's lifetime - a user `model_overrides.<model>.engine` pin always wins and is never overwritten; when no lane advertises the architecture the failure teaches the exact `--fork` build command. Upstream source builds now record their own resolved commit in the same provenance fields. Fork builds print an explicit trust banner (third-party code compiled and run with your privileges), skip the b-tag regression gate (they live outside the b-tag currency), and leave sibling engines untouched.

## [0.9.0] - 2026-09-19

### Changed
- **Prebuilt CUDA channel now consumes upstream llama.cpp releases directly; the project builds no llama.cpp artifacts at all.** The engine channel installs upstream's official ubuntu-cuda assets automatically on Linux-NVIDIA boxes (same-release asset first, then a scan-back for the newest release that ships one, then the Vulkan universal asset). The overlay concept survives only as a self-hosted escape hatch: `BLAZAR_ENGINE_REPO` points at a repo publishing `bNNNN-cuda` builds of upstream sources (unset or empty skips the overlay lanes with zero network probes; `blazar engine install bNNNN-cuda` requires it). The hourly freshness watcher, the CUDA build workflow, and every project-published `bNNNN-cuda` tag are gone.

### Added
- **On-demand LoRA variants (`model+adapter`).** Any request may name `model+adapter` (stem = file stem of an adapter attached via `blazar lora add`): the variant spawns as its own instance carrying ONLY that adapter, so the dense model stays warm beside it - per-request adapter swaps with no restarts, no config edits. Base spelling resolves through the existing exact/colon-swap/prefix ladder; unknown or duplicated stems 404 with the exact `blazar lora add`/`lora rm` remedy. `blazar ps` lists the variant as `model+adapter`; session banks, prefix heat, and keep_alive keep keying the plain model. Router mode (single child) rejects plus-syntax with the `/v1/adapters` alternative instead of a confusing child-side 404.
- **Per-request speculation control, spec autopull, and spec visibility.** `options.spec` (ollama dialect) and `X-Blazar-Spec` (OpenAI dialect) queue a spec mode for the model's next spawn - same restart-once semantics as `options.num_ctx`, and same-shape requests never churn a matching instance. The REPL rides it with `blazar run <model> --no-draft` (dense spawn for that whole session, config untouched, re-queued every turn so mid-session evictions keep the shape). Invalid modes 400 with the full vocabulary instead of silently falling to the catalog pair. New opt-in `spec_autopull = true` pulls a missing catalog draft at first spawn instead of degrading to dense (auto) or failing (explicit modes); any autopull failure falls back to exactly the without-autopull behavior - per-model ensure lane only. `blazar ps` and `/api/ps` now show the effective spec mode + draft file per instance (`SPEC` column, `blazar_spec`/`blazar_draft`), and `blazar doctor` gains a chunking row surfacing the effective prefill knobs (llamacpp `ubatch_size`, sglang `chunked_prefill_size`/`mixed_chunk`) with the engine defaults they fall back to.
- **Cache-busting client detection (`cache_bust_system`).** Chatty agent clients that mutate the system prompt or tool list every turn silently destroy prefix-cache reuse - every turn re-prefills the whole conversation. The gateway now fingerprints system+tools per conversation (first-user-message identity, 1 KiB affinity discipline) on `/api/chat` and `/v1/chat/completions`, and after two consecutive mutations on a stable conversation emits one advisory detection into the sentinel ring (`blazar why`), with the fix spelled out: keep the system prompt byte-stable, move per-turn values into the last user message. Purely advisory telemetry - requests are never modified, rejected, or retried.
- **Per-model cache-hit visibility.** The gateway's warm/cold classification now keeps a per-model token split (same lock-free atomics as the global): `blazar ps` gains a `HIT` column and `/api/ps` a `blazar_cache_hit` ratio (null until the gateway has classified a completed response - never a lying 0%), and `/metrics` gains `blazar_gateway_cache_hit_ratio{model=...}` per model. sglang children now carry `--enable-cache-report` by default (it powers the warm/cold split and these surfaces; metrics reporting only, `cache_report = false` opts out) - the scrape-derived `blazar_cache_hit_ratio` remains the engine-side truth.
- **Offline text-to-speech (`blazar tts` + `/v1/audio/speech`).** A piper lane (rhasspy/piper binary from its GitHub release, voices from `rhasspy/piper-voices` on HF) speaks the OpenAI TTS shape locally: `model` IS the piper voice id (`en_US-amy-medium`), output is a full WAV (`response_format` teaches instead of transcoding), `speed` maps to piper's inverse length scale. `blazar tts --install / --pull <voice> / --list / --pin` manage the lane with the same retention semantics as whisper (tag pinning, KEEP_TAGS prune, replace-don't-merge installs); synthesis spawns the one-shot binary per request (`kill_on_drop` bounded, 10k-char input cap) - no server child, nothing pooling. Remote intent (`name:model`) forwards to fleet remotes like every other lane.

## [0.8.0] - 2026-09-18

### Added
- **The REPL asks for thinking on every turn.** The gateway translates the request to the engine's chat-template thinking knobs; reasoning streams dim-italic with a blank line before the bright answer - no tags, no toggles, nothing chat-app-shaped. Models whose template has no thinking markers get a teaching 400 from the gateway; the CLI remembers that per model (reset on `/model`), prints a one-line notice, and re-sends without the knob - capability negotiation, never a silent retry. Reasoning stays out of conversation memory; only the answer is remembered.

### Changed
- **The interactive REPL chat stream is sacred: no `[profile]` lines after replies anymore.** Profile telemetry for a run (KV/ctx fit, slot autofit, load-mode choice, spec fallback) now reaches the user only through `blazar ps` (table `warn[...]` rows and `--json`) - the surfaces you consult on purpose - while pure auto-tuning decision notes (`slots auto`, `slots auto-fit`, `spec=auto` dense fallback, `load-mode mlock auto`, and the `cache_ram_mb` default meeting the adaptive 30%-of-RAM cap) moved to the daemon journal (`journalctl -u blazar`), emitted once per spawn. What stays a `blazar ps` warning is input divergence worth acting on: a user-pinned `cache_ram_mb` that got clamped, a spec draft pair that exists in the catalog but is not pulled, engines lacking flags you requested. Net effect on a default-config small-RAM box: zero warning noise, same decisions, same journal audit trail.
- **README restructured for scannability** with the ollama conversion path up front, and CI hardened: audit-job annotations, ruff pinned at 0.16.8 with a frozen rule set, hermetic e2e XDG pins, tampered-digest guarantee.

### Fixed

- **A failed engine replacement can no longer destroy the working engine it was replacing.** All install lanes (llama.cpp release assets, mistral.rs releases, sglang pip venvs, source builds) now run through one rollback-safe swap: the installed `engines/<tag>` dir is renamed aside before the new install starts at the final path (venvs and extracted archives embed absolute paths, so a scratch-name build cannot be renamed in), restored untouched when anything fails - download, extract, probe rejection, store failure; live incident 2026-09-18: a full disk ate a healthy sglang venv mid-rebuild under the old remove-first flow - and the superseded copy is deleted only after the replacement registers. A replacement briefly needs headroom for both copies; that disk cost is the price of never leaving a tag empty-handed. Leftover rollback copies from crashed runs of the same tag are swept automatically.

### Security
- **rustls bumped to 0.23.45** (RUSTSEC-2026-0285) across the workspace HTTP stack.

## [0.7.0] - 2026-09-18

### Fixed
- **Engine probes no longer misread fork/fd/writeback pressure as a broken engine.** `Command::spawn` transients - EAGAIN/EINTR/ENOMEM (fork pressure), EMFILE/ENFILE (fd pressure), ETXTBSY (write->close->exec writeback race on a just-installed binary, captured live on the install lane, not only tests) - are now classified and retried through one bounded policy (4 attempts, 250 ms backoff) at the shared spawn layer: `probe_output`, the post-crash `verify_engine_binary` probe, and the mistral.rs help census all inherit it. Permanent failures (missing binary, permissions, ENOEXEC/garbage asset) still fail on attempt one, so a genuinely bad engine is rejected just as fast as before; what disappears is the flake class where a healthy engine failed its probe under load and `register_or_clean` deleted a perfectly good engine dir. The retry lives in `blazar-runtime` internals - no config surface, no behavior change for healthy runs.

### Changed
- **Default gateway port: 11434 -> 11435.** Blazar now owns its port identity and never collides with a running ollama (which lives on 11434). Config files without an explicit `port` inherit the new default on upgrade - re-point clients (`OLLAMA_HOST=http://127.0.0.1:11435`, OpenAI base URL) accordingly. Drop-in `OLLAMA_HOST` replacement remains available as an opt-in: set `port = 11434` in `config.toml` once ollama is removed from the box. Explicit `port = 11434` pins keep parsing and binding unchanged.

## [0.6.1] - 2026-09-18

First tagged source release of the Blazar server (consolidates the 2026-09-17 engine-routing era entries below under the same version).
### Added
- `blazar fit --json`: fit rows as JSONL with the machine context (`repo`, `vram_bytes`) riding every row - `fits_vram` is meaningless without the hardware that produced it; header, table and lane hints suppressed.
- `blazar show --json`: the model card as one machine-typed object - nested GGUF metadata (null on safetensors rows) and the stored profile with argv/benchmark embedded as real JSON values instead of double-encoded strings (a corrupted row degrades to its raw string rather than failing the listing).
- `--json` on `list`, `ps` and `engine list`: the `search --json` JSONL contract across every table command - machine-typed rows (raw bytes, null-able optionals, full untruncated engine sha256), banners/hints/catalog lines suppressed so stdout is pure data; empty listings stream zero rows.
- `blazar fit` on safetensors repos: one aggregate row (full shard set summed from Hub blob sizes) through the same rule-6 KV ladder as the GGUF lane, with the sglang/mistralrs serving-lane hint; sizeless repos now teach "nothing to preview" instead of printing a bare empty table.
- `blazar search --json`: one JSON object per row (JSONL, matching `doctor --json`) - machine-typed `ctx`/`size_bytes`/`arch` (null without GGUF metadata) and the FULL quants list (no `+N` collapse) for scripting; empty results stream zero rows (`jq -s` reads `[]`), and SIGPIPE is reset to default so `| head`/`| jq` closing early ends quietly instead of panicking.
- `blazar search --format <F>`: weight-format filter beyond the GGUF default - any Hub tag (`safetensors`, `awq`, `gptq`, `fp8`, `mlx`, `onnx`, ...) or `any`/`all` for an unfiltered browse; `--format` works in any argument position; new FORMAT column (Hub tags, most-specific-first: an AWQ repo shows `awq`, not its `safetensors` container tag; `gguf` outranks the `mlx` tag GGUF mirrors self-apply), non-GGUF QUANTS mined from repo-id bit-widths (`-8bit`, `-AWQ`, `-GPTQ-Int4`, `IQ4_XS`), and format-aware pull footers (safetensors -> sglang/mistralrs lane; MLX -> convert guidance). Empty results now name the format and teach valid tags.

Engine routing, the HF format audit, and a hardened engine store - the "pick the right engine for the model" release. Era highlights below; entries were drafted under Unreleased as they landed.

### Added
- **`blazar doctor` routing rows (2026-09-17).** Doctor now resolves every pulled model through the same lane resolver as the listings and warns per-model when nothing can serve it, quoting the exact `blazar engine install --kind <kind>` remedy; a healthy store gets one `routing` ok row naming the active mode.
- **`blazar list` shows the routed engine per model (2026-09-17).** New ENGINE column resolves through the same lane logic as `/v1/models` and `/api/tags` - the three listings can never disagree. Manual mode shows the global active engine; auto mode routes per format+policy; `-` means nothing installed can serve the model.
- **Engine routing v1 - `[engine_routing]` mode + policy + per-model pin (2026-09-16/17).** Default `manual` is byte-identical to 0.6.0. `mode = "auto"` routes each spawn by model format through the evidence-backed table: GGUF -> llamacpp (mistral.rs GGUF 0.462 vs llama 0.500/0.526 quality, same Q4_K_M - measured, not assumed); safetensors -> sglang on `quality`/`throughput` (0.612 quality / 752 tok/s conc4) or mistral.rs on `latency` (26 ms TTFT, 8 s cold). `policy` routes for real; a per-model `engine = "<tag|kind>"` pin beats both modes. Routed spawns use a per-spawn local adapter - the global active engine and the supervisor arc are untouched - and the gateway now keys mistral.rs quirks off the per-child kind (Instance/EngineRef carry `kind`). `/v1/models` + `/api/tags` advertise the routed engine per model row.
- **`blazar engine use --kind <kind>`** - switch lanes by kind, newest-first.
- **`model_load_timeout_secs`** - raise the hardcoded 180 s health budget for first-ever JIT lanes (marlin repack + graph capture can exceed it).
- **HF file-type coverage audit** (`docs/hf-format-coverage.md`) - pull/serve lane + evidence tag for every HF format: GGUF (any quant, sharded, MTP heads - llamacpp, PROVEN incl 1.35x MTP speedup), safetensors BF16/AWQ/GPTQ/FP8 on sglang (AWQ marlin ~1.7x faster than BF16 same-window; GPTQ 329-358 tok/s; FP8 ~260-275 tok/s w8a8), MLX/EXL2 documented convert-first (no fake support), mistral.rs fallbacks + its ISQ lane verdict (upstream-broken at request time in v0.9.3).
- **Auto-slots ceiling 8 on >=8 GiB cards** (np-sweep evidence), **llama-server child knobs** (sse ping, timeout, template kwargs, cont-batching, reuse-port, lora-init), **mistral.rs tuning surface** (21 knobs + LoRA ALIAS=SOURCE lane), **dotted config edits** (`config set sglang.grammar_backend xgrammar`), **`config edit [model]`** with schema-pinned knob hints, **installer engine menu**, **`engine update --check`** dry-run.

### Fixed

- **Wrong-lane teaching names the engine you already have (2026-09-17).** Pulling a safetensors model while llamacpp is active in manual mode used to advise `blazar engine install --kind sglang` even when sglang was installed all along - the error could not see the store. The mismatch teaching now appends the installed lane and the zero-flip remedy: `... but sglang-0.5.19 is already installed: blazar engine use sglang-0.5.19 (then restart the daemon), or let routing pick per model: blazar config set engine_routing.mode auto`.
- **Per-kind engine probe** - false rollbacks dethroned healthy sglang/mistral.rs engines on ANY spawn failure (the probe only ever looked for `llama-server`).
- **mistral.rs paged-attention co-tenancy** - the 0.90-of-total PA fraction silently truncated KV into ~60 ms empty responses on shared GPUs (the matrix MULTITURN 0.0 mystery); now derived from free VRAM with a classic-KV fallback. Matrix recovery: quality 0.509 -> 0.575, MULTITURN 0.0 -> 0.733, conc4 186 -> 508.
- **mistral.rs `extra_args` strict manifest-gated passthrough** - the blanket refusal silently disabled engine-only flags (ISQ A/B measured 1.00x doing nothing).
- **Manual-mode mistral.rs model rewrite regression** (introduced + fixed within this release): the pre-spawn predictor now resolves `Ok(None)` to the global kind.
- **Installer hangs forever running `blazar serve` from a comment** - dash executes backticks inside `$( )` heredocs at parse time; also wrote a corrupted unit file.
- **Relocatable engine rows + verified downloads** - `server_path` re-roots to the live data dir; engine downloads verify length AND digest and never leave partials behind (the truncated 14 MiB/768 MiB mistral.rs tarball class).
- **Warm-peg after sglang/llamacpp spawn** (`[warm_peg]`) - health flips 200 before sglang's residual warmup; the first concurrent batch paid a one-time shape JIT (the 39.6 tok/s mystery -> 752 at steady state).

### Added
- **FP8 safetensors proven live (2026-09-17).** RedHatAI/Qwen2.5-0.5B-Instruct-FP8-dynamic pulls by HF name and serves on the sglang lane: cold 31.7 s (raise `model_load_timeout_secs` and disable the prefill graph on JIT-laptop boxes), warm ~260-275 tok/s - the w8a8-dynamic class sits between BF16 and 4-bit marlin as expected. Coverage table updated.
- **`/v1/models` and `/api/tags` advertise the routed engine per model (2026-09-17).** Every model row carries an additive `engine` field naming the tag that would serve it right now: manual mode shows the global active engine; `[engine_routing] mode = "auto"` resolves per model through the same format+policy lane as the supervisor (GGUF -> llamacpp, safetensors -> sglang/mistral.rs per policy); `null` means nothing installed can serve it. One shared resolver (`LaneResolution`) backs the listing, the chat-time model rewrite, and routing - the three can no longer disagree.
- **Engine routing v1 - `[engine_routing]` (2026-09-17).** `mode = "manual" | "auto"` (default `manual` = byte-identical to today: an engine/format mismatch keeps its teaching error). In `auto`, each spawn routes by model format - GGUF -> llamacpp, safetensors -> sglang, mistral.rs as fallback for both, and a strict teaching error when nothing installed can serve the format - via a per-spawn local adapter: the global active engine row and the supervisor's engine are untouched, co-residency stays guarded by the existing VRAM ladders. A per-model `engine = "<tag-or-kind>"` pin in `[model_overrides."<model>"]` wins over both modes; a pin naming nothing installed fails loudly with the roster. `policy = latency|quality|throughput` now routes (default `quality`): on safetensors, `latency` prefers mistral.rs (26 ms TTFT, 8 s cold) and `quality`/`throughput` prefer sglang (0.612 quality, 752 tok/s conc4); GGUF stays llamacpp under every policy until a quant-matched mistral.rs GGUF matrix row exists. Live-proven both directions: sglang active + GGUF model + auto -> routed to llamacpp and served (log: `engine routing: spawn uses a routed adapter`); manual -> the existing safetensors/GGUF teaching error, unchanged.

### Added
- **`model_load_timeout_secs` (2026-09-17).** The health-window budget for a spawning engine child was hardcoded at 180s - plenty for precompiled lanes, but a first-ever sglang quantized spawn (marlin repack + JIT + CUDA-graph capture) can exceed it and the daemon kills a child that was making progress. `blazar config set model_load_timeout_secs 600` raises the budget; the knob validates > 0 and feeds the supervisor verbatim.
- **`sglang.cuda_graph_backend_prefill` knob (2026-09-16): unsticks quantized spawns on hybrid-GPU laptops.** sglang 0.5.19's default `breakable` prefill CUDA-graph capture (42 shapes) deadlocks at 0% on hybrid iGPU+dGPU laptops - live-proven with an AWQ marlin load that never finished capturing while decode graphs captured fine. `cuda_graph_backend_prefill = "disabled"` (choices: full/breakable/tc_piecewise/disabled) skips the prefill capture and lets the spawn reach healthy: AWQ cold 21.8 s, warm ~369 tok/s through the gateway (parity with direct-shim 371 = zero gateway overhead). AWQ/marlin lane itself verified end-to-end (quant auto-detected, 0.46 GB weights); same-window A/B (correction of the initial cross-window read): **AWQ marlin decodes ~1.7x FASTER than BF16 on this 8 GiB laptop** (steady ~351 vs ~196 tok/s, back-to-back phases, BF16 got the cooler GPU and still lost - decode is bandwidth-bound) plus 708 MiB vs 953 MiB weights; forcing the vanilla path (`quantization = "awq"`) is blocked on nvcc <= 12.0 by an sglang JIT source bug (`assert` undefined in `awq_dequantize.cuh`) - the default marlin path never compiles that kernel.

### Changed
- **Auto engine routing is the default (2026-09-17).** `[engine_routing] mode` flips `manual` -> `auto`: a freshly pulled safetensors model now serves through sglang (or mistral.rs per policy) with zero configuration, instead of hitting the wrong-lane 400 out of the box. Set `mode = "manual"` to keep the active engine serving everything - the wrong-lane teaching (now store-aware, see Fixed) covers that path.
- **Auto-slots ceiling 8 on 8 GiB+ cards (2026-09-17).** `slots = 0` (auto) used to cap at 4 slots on every GPU; live `-np` sweep on an 8 GiB RTX 4070 Laptop shows slots=8 sustains 440.7 combined tok/s at conc4 vs 394 at 4 (identical per-request walls = true parallelism, not queueing). The cap is now 8 when the card has >= 8 GiB VRAM, 4 below; VRAM/RAM/context mins still bind first. Test expectations that pinned the old cap moved with it.
- **mistral.rs `extra_args` is now strict manifest-gated passthrough (2026-09-16).** The lane used to blanket-refuse every override with a warn-drop ("its 'serve' grammar does not accept llama-server flags"), which silently disabled legitimate mistral.rs-only flags (`--isq` measured a perfect 1.00x A/B doing nothing). Now mirrors the sglang contract: a flag must exist in the engine's probed manifest (unknown -> hard error with manifest teaching) and must not collide with the twelve supervisor/ladder-owned flags (reserved -> hard error); everything else rides the child argv verbatim, and the argv translator forwards it manifest-gated. Live caveat from the proving experiment: mistral.rs v0.9.3 `--isq` itself is broken upstream on the cuda130-sm89 build (request-time `model_error` for GGUF and safetensors sources, `q4k` and `q8_0`, free or busy GPU) - passthrough verified working end-to-end, documented in `docs/engine-coverage.md`.

### Fixed

- **Routed-spawn mistral.rs requests keep their model rewrite in manual mode (2026-09-17).** The per-child-kind gateway refactor (routing wave) taught the pre-spawn predictor only the routed-lane shape, so in manual mode - where the global active engine serves - the ollama-lane translation stopped rewriting the request model to mistral.rs's literal `default` and every chat came back `model ... was not found` (matrix rerun showed it as an 85-error all-red row and zeroed bench lanes). The predictor now resolves manual mode to the global engine's kind, matching the old daemon-lifetime behavior; live re-proof serves GGUF through the mistral.rs lane 200/OK.
- **mistral.rs silently served empty responses on a GPU shared with another tenant (2026-09-16).** Upstream's default `--pa-memory-fraction 0.90` is a fraction of TOTAL VRAM; with a co-tenant (e.g. ollama holding 6.3 of 8 GiB) the paged-KV pool lands on absent memory and long prompts - 17k-char system + tool schemas - came back empty in ~60 ms while short prompts looked healthy. The profile compiler now derives a conservative `--pa-memory-fraction` from FREE VRAM at spawn (model weights + projector + headroom subtracted, clamped 0.05-0.90, explicit `mistralrs_pa_memory_fraction` pin always wins) and falls back to `--paged-attn off` + classic ctx-sized KV with a loud teaching warning when even the minimum KV doesn't fit (forced-on never emits conflicting flags). Single-tenant and probe-blind boxes are byte-identical to before. Live-proven both ways: the exact failing workload (co-tenant + full tool prompt) went from instant-empty to a real tool call.
- **Engine rollback no longer dethrones healthy sglang/mistral.rs engines (2026-09-16).** The crash-path probe walked for a binary named `llama-server` only - structurally always false on the sglang (`sglang-server` shim) and mistral.rs (`mistralrs`) lanes, so ANY spawn failure on those engines triggered a false `--version probe failed` rollback to llamacpp (first live hit: a config-induced flashinfer JIT crash took the whole sglang lane out of `active`). New `verify_engine_binary` probes per kind - manifest `server_path` for llama/mistral.rs, the venv's `importlib.metadata` for sglang (the shim has no `--version` and would boot torch) - behind a real time budget (5s/15s, std-only thread + channel; the old probe documented a budget it never enforced and could block the spawn path forever). A config-induced crash now yields the request error alone; the genuine-ABI-crash heuristic (2+ models failing with a healthy probe) still rolls back. Live-proven by replaying the exact incident: 502 for the request, no rollback line, sglang stays active.

### Added
- **`blazar engine use --kind <kind>` (2026-09-17).** Shorthand for switching the serving lane by engine kind instead of tag - resolves the newest installed row of that kind (newest-first, the same contract rollback relies on); the plain tag form is unchanged.
- **HF file-type coverage audit (2026-09-17).** `docs/hf-format-coverage.md` - which Hugging Face file types each engine pulls and serves, with live-probe evidence: GGUF (any quant) + GGUF-MTP on llamacpp, BF16/AWQ/GPTQ safetensors on sglang (GPTQ Int4 0.5B proven this release: 329-358 tok/s warm, marlin class), mistral.rs GGUF+BF16 lanes; MLX/EXL2/bitsandbytes honestly N/A on Linux with conversion guidance; upstream/env-blocked lanes (mistral.rs `--isq`, sglang vanilla-AWQ and flashinfer under nvcc <= 12.0) documented with root causes.
- **`blazar engine update --check` (2026-09-16).** Dry-run both lanes: resolves the newest compatible build and prints the full upgrade story - channel, up-to-date-or-available, and for the llamacpp CUDA lane the overlay state (driver vs newest CUDA, overlay-published-but-too-new with the `blazar engine build cuda` hint, or the hourly overlay-lag note) - without downloading, installing, or writing anything. sglang lane: reports PyPI currency the same way; a pinned `--version` is ignored with a note under `--check`.
- **The installer teaches the engine menu (2026-09-16).** Bootstrap stays zero-touch (llamacpp auto-picks the newest driver-compatible CUDA build; skip with `BLAZAR_INSTALL_ENGINE=0`), but every install now prints the one-liner for the other engines - `blazar engine install --kind sglang` / `--kind mistralrs` with honest cost notes (~6 GiB venv, Linux+NVIDIA; ~0.8 GiB) plus `engine list` / `engine use <tag>` for switching - so the choice is discoverable from the install output itself instead of the docs.

## [0.6.0] - 2026-09-16

Full native tuning surface for all three engines, warm-peg, and the
relocatable/verified engine store.

### Added
- **Engine flag coverage audit (2026-09-16): `scripts/engine_coverage.py` + `docs/engine-coverage.md`.** A reproducible answer to "how much of each backend is actually wired": the script reads each engine's probed manifest from the store, greps the profile compiler + argv translators for wired flags, and buckets the long tail (multi-node, observability, per-request, product-specific families). The doc states the two-layer model - first-class knobs for the single-box product, universal `extra_args` passthrough for everything else (manifest-gated on sglang, reserved-seven hard error) - with live numbers: llama-server 174/328 wired, sglang 74/541, mistral.rs 41/93, plus the promotion policy and the proof-artifact map (argv pins, lockstep tests, live e2e, matrix benchmarks).
- **`config edit <model>` hint coverage is pinned in BOTH directions (2026-09-16).** The uncomment-all schema probe already caught stale keys; `unit__knob_hint_block__covers_every_tuning_field` now parses the tuning structs from blazar-core source and fails naming any field that lacks a hint line (and any hint key that is not a field) - a new knob can no longer ship without editor hints.
- **`blazar config edit` opens the config in `$VISUAL`/`$EDITOR` (2026-09-16).** Previously every table-scoped tweak meant `nano $(blazar config path)`-style archaeology. The command bootstraps the config file if missing, runs the editor on it, and validates the result on exit - a hand-broken file surfaces immediately with the offending error instead of at the next daemon boot. No editor set is a teaching error (export EDITOR), not a guess; a non-zero editor exit propagates. With a model name (`config edit <model>`) the editor opens with a comment hint block at the top: the model's engine lane, every tuning knob family with example values, and its `[model_overrides."<model>".<engine>]` skeleton - the block strips itself on save (mangled markers stay as harmless comments), and its keys are unit-pinned to the config schema so hints never drift stale.
- **A successful engine update prunes the lane it updated (2026-09-16).** `KEEP_TAGS = 2` retention kept the previous build as a rollback anchor - visible as "two llama.cpp engines" after every update, each hundreds of MB. A verified, activated update (llama-server prebuilt, `engine build`, and the sglang venv lane alike) now deletes its superseded same-kind siblings outright, printing each freed tag and size; the `local` pseudo-tag and cross-kind engines are never touched, and the non-active paths (keep-CUDA guard, gate failure) keep the incumbent - nothing is deleted unless the new engine actually took over. Rollback after an update therefore fails loudly ("no older engine") instead of silently stepping back to a stale build; reinstalling an older tag is one command.
- **`config set`/`get`/`unset` now reach table knobs via dotted keys (2026-09-16).** `blazar config set sglang.grammar_backend xgrammar`, `model_overrides."qwen 7b".sglang.stream_interval 4` and `mistralrs.prefix_cache_n 0` previously failed with a duplicate-table parse and a "edit the file directly" shrug - the setter only understood root-scope pins. The command now writes/reads/removes a single leaf inside its table surgically: existing lines are replaced in place, new leaves land grouped inside their section, and absent headers (`[model_overrides."<model>".sglang]`) are created after the longest existing parent section with non-bare segments quoted. Candidates validate against the full schema before the file is touched (same reject-and-leave-unchanged contract), `get` prints the pinned line or `<not set>`, and `unset` removes just that leaf (the header and its other keys survive). Unknown dotted paths fail fast via schema probes - `sglang.bogus` is a typo, not a new key. Root-scope bare keys behave exactly as before.
- **Full sglang tuning surface (2026-09-15): 25 new `model_overrides.<name>.sglang.*` knobs (or global `[sglang]` table) + LoRA adapter lane.** The 0.5.19 flag census (541 flags) minus the multi-node service families (PD-disagg/MoE-backend/deepep - wrong product for a single-box server) is now first-class config, flag-gated per engine manifest with the usual warn-skip on older builds: tokenizer family (`tokenizer_mode`/`tokenizer_backend`/`tokenizer_worker_num`/`detokenizer_worker_num`/`dynamic_batch_tokenizer{,_batch_size,_batch_timeout}`), structured output (`grammar_backend` with xgrammar/outlines/llguidance choices, `radix_eviction_policy`, `session_radix_cache`, `mixed_chunk`), idle/VRAM hygiene (`sleep_on_idle`, `memory_saver`, `watchdog_timeout`), scheduler (`cache_report`, `batch_notify_size`, `scheduler_recv_interval`), `cuda_graph_bs` (explicit batch-size list - suppresses the tight-fit ladder's own `--cuda-graph-max-bs`), `max_total_tokens`, parallelism pins `tp/dp/pp/ep_size` (emitted only above 1, with a multi-GPU teaching warning on single-GPU boxes), and LoRA (`max_lora_rank`, `lora_backend`). LoRA adapters ride the lane natively: GGUF/`.bin` adapters are refused with the PEFT-format teaching (sglang loads HF/PEFT only), HF adapters emit `--enable-lora` + `--lora-paths name=path`, and the llamacpp `scale` field warns-and-ignores (upstream has no per-adapter scale). `deterministic = true` now also emits the native `--enable-deterministic-inference` when the engine has it (the slots=1 pin stays - additive, no behavior change). Choice fields validate against the engine's real `--help` grammar at config-parse time.
- **Warm-peg after sglang/llamacpp spawn (the `[warm_peg]` table, `default = true`) - the 39.6 tok/s concurrency mystery solved.** sglang's `/health` flips 200 before residual warmup drains, and its internal warmup covers batch-shape 1 only, so the first concurrent batch paid a one-time ~4.4 s JIT/autotune stall that a freshly-spawned engine (idle-evict cycles) handed straight to the benchmark's only burst - while llamacpp ships precompiled CUDA and pays none of it (steady-state conc4 measured 587 tok/s once warm). The supervisor now pegs the batch shapes at spawn: one single probe (90 s budget, drains the residual queue) then N truly-concurrent probes before the instance publishes Ready; idle-evict respawns re-peg automatically. llamacpp is pegged too (`-np` width, detached - its peg is near-free and a blocking one was measured to tax slow-child spawns) for uniform first-request latency; mistral.rs serves eagerly and skips. Unix-transport and other engines skip (FakeEngine-safe); a failed probe warns and never blocks the spawn. Per-engine opt-out: `blazar config set warm_peg.sglang false` (or `warm_peg.llamacpp`) overrides `default` for that lane only.
- **`blazar config unset <key>` and `blazar config defaults [key]`.** A pinned knob previously had no path back to its built-in default short of hand-editing config.toml - and stale pins outlived default changes (the retired `spec = "off"` / `cache_reuse = 256` pins did exactly that). `unset` removes the top-level pin (validated candidate, atomic write with the usual `.bak-*` trail; never touches `[model_overrides]` tables even when the same knob name appears there), reports the old line plus the default it returns to, and is idempotent when the key is not pinned (running daemons keep their loaded config until restarted; `BLAZAR_*` env overrides still win). `defaults` prints the exact TOML a fresh install writes - or one knob's default line - so "what is the default?" no longer requires a clean box. `blazar config --help` now carries a set -> get -> unset -> defaults examples footer; unknown keys fail fast with the same teaching as `get`/`set`.
- **Full mistral.rs tuning surface (2026-09-16): 21 new `model_overrides.<name>.mistralrs.*` knobs (or global `[mistralrs]` table) + LoRA adapter lane.** The v0.9.3 `mistralrs serve --help` census (82 flags) minus the agent-family/product-CLI surface (search/shell/code-exec/sandbox/mcp - their harness, our gateway owns agentic), ISQ/quantize lanes (Blazar pulls and quantizes itself), and hf-token/cache (Blazar pulls) is now first-class config, flag-gated per engine manifest with the usual warn-skip on older builds: scheduler family (`max_batch_size`, `max_prefill_chunk_tokens`, `max_decode_steps_before_prefill`, `prefix_cache_n` - 0 disables, exempt from the >=1 floor), paged-attention detail (`pa_block_size`, `pa_cache_type`, `pa_context_len`), LoRA capacity (`enable_lora` dynamic-serving switch + `lora_max_rank`/`lora_max_adapters`/`lora_max_bytes` - bare limits are refused by upstream at boot, so they are gated on `enable_lora` or a preloaded adapter with a teaching warning otherwise), MTP speculative family (`mtp` switch first, then `mtp_model`/`mtp_n_predict`/`mtp_draft_sampling` {auto,greedy,probabilistic}; `mtp_model` without `mtp` is a config-time footgun error), vision caps (`encoder_cache_memory_mb`, `max_num_images`, `max_image_length`), `disable_metrics`/`disable_access_log`, and `device_layers` (`ORD:NUM;...` grammar validated, single-GPU teaching mirrors the sglang parallelism pins). LoRA adapters ride the lane natively: mistral.rs `--lora ALIAS=SOURCE` accepts GGUF and safetensors alike (unlike sglang) - both formats now emit with the file stem as alias, and the llamacpp `scale` field warns-and-ignores (the ALIAS=SOURCE form has no scale). The argv translator forwards the tuning tokens manifest-gated (old engines drop them; the compile-time warning already taught).
- **Six llama-server child knobs (2026-09-16).** The fork-census gap after samplers/aliases/gateway-owned flags: `sse_ping_interval` (-1 disables the SSE keepalive ping), `server_timeout_secs` (`--timeout`), `chat_template_kwargs` (must be a JSON object - validated at parse time), `cont_batching` (tri-state: unset = engine default, false emits the `--no-cont-batching` negation), `reuse_port`, `lora_init_without_apply`. All top-level config pins, flag-gated per engine manifest.

### Changed
- **Engine retention tightened from 3 to 2 installed builds (2026-09-13).** Auto-prune (which runs after every engine install) now keeps the newest engine plus one rollback anchor (~215 MiB each); `local` and the active tag stay protected on top. Users who want deeper history still have `blazar engine use <tag>` re-download on demand.
- **Prebuilt CUDA engine channel slimmed to consumer archs + PTX forward-JIT (2026-09-13).** The overlay CI (`engine-cuda`) built fat binaries across every SASS arch (sm 61-120 per toolkit, both real+virtual per arch). Builds now emit SASS for the consumer set only (`61-real;75-real;86-real;89-real;120` on CUDA 12.8.1, `75-real;86-real;89-real;120` on 13.0) plus full SASS+PTX on the newest arch, so future GPUs JIT forward from its PTX - roughly a third of the nvcc work and a much smaller download. Datacenter archs (sm 70/80/90/100) stay reachable through the source lane (`blazar engine build cuda`). The CI link step also resolves CUDA driver-API symbols via the toolkit stubs (GPU-less runners have no `libcuda.so.1`; the stub's SONAME keeps the runtime NEEDED entry correct on real machines).

### Fixed

- **`install.sh` no longer hangs forever running `blazar serve` from a comment (2026-09-16).** The systemd-unit heredoc is collected inside a command substitution, and dash executes backticked text - and any literal dollar-parenthesis - at PARSE time, before the heredoc is even read. A unit comment reading "`blazar serve`" therefore launched the real server with its stdout wired to the capture pipe: the installer blocked reading a daemon that never exits (40+ minutes, twice, terminal blinking), and once unblocked the `sudo tee` wrote the corrupted capture (the server's startup banner spliced mid-comment) into `/etc/systemd/system/blazar.service`. The backticks are gone, the heredoc carries a NOTE forbidding both syntaxes in its body, and the repaired installer ran end-to-end clean (unit rewritten, service active, healthz green). Reproduced with a 6-line dash repro and `sh -x` on a fakesystemctl sandbox before the fix; verified clean after.
- **The intermittent ~1.9 s test flake in the stale-release pin is root-caused, not just budgeted (2026-09-16).** With NVIDIA driver persistence mode off (laptop default) the GPU drops to P3 after ~45 s idle and the first `nvidia-smi` of a burst re-wakes it - measured 1.9 s 3/3 after idle vs 33-46 ms back-to-back, with CPU load ruled out as the trigger. The GPU-facts probe and the 15 s test budget now document the mechanism (and the `nvidia-smi -pm 1` server-side remedy) where the swing is paid.
- **Engine rows are relocatable: `server_path` re-roots to the live data dir (2026-09-15).** Manifests baked the absolute server path probed at install time, so a row installed under one data dir failed ENOENT at spawn under another (move `XDG_DATA_HOME`, restore a backup, or copy the DB into a sandbox) while the binaries sat intact under the new engines root - the engine-matrix harness hit exactly this: a sandbox DB seeded from the user store pointed b10970-cuda at a pruned user-store path and every request 500'd in <500 ms. On load (`blazar serve` startup and `engine` manager reads), a recorded path that no longer exists is re-anchored when the same `engines/<tag>/...` tail exists under the live engines dir (warn names both roots); anything ambiguous is left untouched so a genuinely missing binary still fails loudly at spawn.
- **Engine downloads verify length AND digest, and never leave partials behind (2026-09-15).** The install lane accepted a cleanly-EOF'd stream as a complete asset: a truncated mistral.rs v0.9.3 archive (14 MiB of a multi-hundred-MiB tarball - HTTP/2 END_STREAM mid-transfer) landed in the store as a valid engine row and only failed at spawn with ENOENT. `download_asset_file` now captures `Content-Length` before the stream loop, removes the partial on EVERY error path (mid-stream error, digest mismatch, length mismatch), and refuses the install naming the mismatch source (response header vs release metadata); `download_asset_bytes` cross-checks the release-API size. (hyper itself rejects most header/body mismatches as decode errors - the in-code guards are defense-in-depth for clean-EOF transports; the guaranteed contract is fail-loud + no partial left on disk.)
- **Image data-URLs tolerate MIME-wrapped base64** (python `base64.encodebytes` and friends emit newlines every 76 chars): the gateway now strips all whitespace from base64 image payloads before sniffing and forwarding. llama-server b10970's strict decoder rejected wrapped payloads with 'Failed to load image or audio file' (b10948 tolerated them; ollama strips server-side), so a whole geokit vision suite errored. Post-fix that suite scores 6/6 1.00 with zero errors; clean payloads pass through byte-identical.
- **mistral.rs now actually serves HF/safetensors rows** (first live attempt caught two argv dialect bugs): directory rows ride `-m/--model-id <dir>` instead of `-f/--quantized-file` (GGUF-only - the HF loader refused to infer a format), `--max-model-len` is emitted only for GGUF loads (the HF loader serves native ctx from config.json and rejects the knob), and the GGUF shard-view staging farm passes directory rows through untouched (an HF tree produced an empty view and a nonexistent staged path). Live-proven: v0.9.3 serving qwen2.5-0.5b-instruct BF16 end-to-end through the gateway on the engine-matrix harness.
- Bare `blazar engine install` no longer silently defaults to `--kind mistralrs` - it prints the lane chooser (all four lanes, their model formats, and the exact install command each). `blazar engine list` now catalogs every installable-but-absent lane plus the separate whisper voice lane (tag or install command), and the engine group help cross-links voice.
- Two daemons, one lock: a session-spawned `blazar serve` holding the pidfile while the systemd unit respawns used to exit 1 in a `Restart=always` crash loop. Lock refusals now carry a `LockHeld` marker and exit the same singleton-conflict code as a port bind conflict (exit 3, already covered by the unit's `RestartPreventExitStatus`), with the remove-pidfile teaching - verified live.
- `blazar quantize` is now crash-atomic: output writes to a hidden `.part-<pid>` sibling promoted by rename only after the verify gates, so an interrupted run never leaves an orphan that blocks the next one. `blazar pull` missteps name the model verbatim (no `library/` prefix) and teach the registry's no-tag-listing reality with a `search` pointer; the upgrade banner prints only on success. `blazar tune --load` announces the model load behind its first probe row; `lora`/`session`/`search` args carry real descriptions; `blazar coreside` states the device-backed KV truth and prints `-` for unmeasurable KV instead of a fake `0M`.
- **Streaming tool calls now arrive as one complete ollama-shaped line** (the dialect real ollama emits): fragment deltas are merged by index, arguments re-assembled and re-parsed (raw-string fallback when malformed), name/id/index nested as ollama clients expect, and a stream that ends mid-call still flushes. The non-stream path reshapes to the same dialect and the request normalizer stringifies object arguments the engine rejects. Clients that replay tool_calls (multi-turn agents - geokit harness) previously sent nameless fragments back and took 500s; MULTITURN 0.00 -> 0.60 with zero errors.
- **Template-thinking evidence is cached per model file** (len+mtime stat guard): the absent-`think` default previously re-read and fully parsed the model GGUF on every request - ~60ms of KV-walk on a 5.7 GiB file before dispatch (first-token 133-141ms absent vs 70-80ms explicit). Post-cache all payload classes 92-97ms flat; the HTTP listener also sets `TCP_NODELAY` (correct-by-construction for NDJSON streams). Harness verdict vs ollama 0.34.0: 10/11 axes green - warm TTFT median 0.078 vs 0.080, decode +5.2%, cold load -48.7%, long-gen +2.0%, concurrency +3.6%/+3.5%/p95 -2.8%.
- `think` now defaults OFF on the ollama API for thinking-capable templates, matching ollama semantics. qwen-dialect chat templates render thinking ON when the kwarg is missing, so an unbounded reasoning trace ate the whole `num_predict` budget and the answer never arrived (70k-char `reasoning_no_answer` spirals observed live on the geokit harness). The gate reuses the `think: true` capability evidence (template markers; fail-open without a readable template), explicit `think` values pass through untouched, and user `chat_template_kwargs` still win. Both `/api/chat` and `/api/generate` run the think gates BEFORE translation - a post-translate mutation would never reach the engine (live-caught: the first landing injected `think: false` after the translator had already consumed the field).
- **Wrong-lane model metadata now teaches 400 at the door instead of crashing 500 deep in the engine.** `read_model_meta` is format-aware: a safetensors directory under the llamacpp engine (or GGUF under sglang) is refused pre-spawn with the exact engine switch remedy (`blazar engine install --kind ...`, `engine use <tag>`, restart) - previously the daemon fed a directory to the GGUF reader and surfaced `gguf metadata: io: Is a directory (os error 21)` as a 500. Profile-compile teachings ride the same `UnsupportedModel -> 400` mapping, so unfit pins and reserved-flag errors reach clients as remedies, not 500s. (Latent twin fixed: mistralrs + safetensors-dir previously took the GGUF reader too; it now reads the HF config.)
- **All engine-kind teachings now name remedies that exist (backend-audit gaps).** (1) The llamacpp wrong-lane message taught `blazar run <model> --engine sglang` - a flag `run` never had; it now teaches the install/use/restart sequence. (2) `extra_args` on a mistralrs model was silently dropped; the compiler now warns naming every ignored flag (its `serve` grammar shares none of the llama-server dialect - a passthrough would hard-fail the boot). (3) The llama-server-only endpoint gate (`/props`, `/slots`, `/tokenize`, `/apply-template`, `/infill`, rerank, stream-lookup) and the `/api/session` slot-checkpoint gate fired only for mistralrs; an sglang child now gets the same teaching 400 (naming its kind) instead of a bare upstream 404, and `action: close` still bypasses the gate. (4) Router-mode and child-auth warnings fork their remedy on engine kind - `engine update` for llamacpp/sglang, `engine install --kind mistralrs` for mistral.rs (which has no update lane), and a non-llamacpp router request is told router mode is llama-server-only rather than sent down an update that can never add `--models-preset`.
- **Unified-KV capacity model rewritten to device truth - loop-arch KV counted, placement corrected, storm class dead.** Two stacked estimator defects made every unified-lane capacity decision judge fiction. (1) KV layer count used `block_count` alone, but loop architectures (nanbeige4.2: `nanbeige.num_loops = 2`) build `n_layer = blocks x loops` - the estimate was exactly HALF the child's allocation (22 vs 44 layers -> 2816 vs 5632 MiB f16 KV @ 32768, live-proven by manual llama-server exec). `GgufMeta` now reads `<arch>.num_loops` (clamped 1..=8) and the KV math multiplies it in. (2) The unified lane assumed `--kv-unified` moves the KV pool into `--cache-ram` system RAM (RAM-budget verdicts, raise-to machinery, flat slot caps, floor-based `-ngl 999` pinning); b10948 proves the pool is DEVICE-backed (`CUDA0 KV buffer` with the flag on - it shares one buffer across sequences, `--cache-ram` is the weights-mmap cap per PR #16391). One placement model now governs both lanes: the 2b fit judges GPU VRAM, `unified_ctx_verdict{Fit, Refuse}` refuses only what the device physically cannot host (weights + quant-scaled KV + 700 MiB spawn overhead > VRAM), the 85-100% middle zone serves degraded with `--gpu-layers` left to the engine fitter (the old floor-pin disabled the fitter - "n_gpu_layers already set to 999, abort" - and OOM'd exactly there), and the gateway `num_ctx` preflight uses the same verdict with the model's effective `cache_type` quant applied so its own `cache_type = "q8_0"` teaching is never a dead end. The pinned-slot walk-down and budget-raise machinery from the earlier num_ctx fix are removed with it (the capacity axes are now strictly tighter than the verdict - the split brain they patched is gone). Live: nanbeige pin 32768 = single 400 naming true demand (weights 2455 + KV 5632) and the q8_0 lever; with `cache_type = "q8_0"` set the same pin serves (2455 + 2816 fits); autofit shrinks honestly on true KV; qwen3.5-9b pin 32768 still serves.
- **`think: true` on a non-thinking model now teaches 400 (ollama parity).** The ollama lane silently no-op'd `think` on models whose chat template has no thinking markers, while real ollama answers 400. A marker sniff (`enable_thinking` / `<think>` / `reasoning` in the GGUF chat template) gates both `/api/chat` and `/api/generate` after resolve: hard template evidence produces a 400 naming the cause and remedy; a missing or unreadable template (safetensors rows, legacy files) fails open - never a new failure class on shapes we cannot judge.
- **OpenAI `reasoning_effort` on `/v1/chat/completions` reaches the engine.** llama-server ignores the top-level field, so /v1 clients tuning reasoning got silent no-ops (200, no effect). The chat-completions lane now bridges a non-empty top-level `reasoning_effort` into `chat_template_kwargs.reasoning_effort` - explicit user kwargs win, the top-level field stays for children that read it. `completions`/`responses` paths are untouched (unverified child surfaces), and the file's zero-rewriting contract now names this and `stream_options.include_usage` as the two deliberate injections.
- **Anthropic `thinking.budget_tokens` is honored in `/v1/messages`.** The lane preserved thinking blocks but ignored the request budget. `thinking{type,budget_tokens}` now maps to `chat_template_kwargs {thinking, enable_thinking[, thinking_budget]}`, and `budget_tokens >= max_tokens` is rejected with Anthropic's own `invalid_request_error` shape (spec rule) instead of loading a model that can only emit thinking. Enabled-without-budget is a documented leniency (flags only).
- **`blazar run` renders thinking deltas dimmed on a real terminal.** The streaming REPL printed only `message.content` - reasoning vanished. On a TTY, thinking deltas render inline dimmed (ANSI 2m) with a single separator before the first content token; piped output omits thinking entirely so `jq`/scripts stay clean.
- **`blazar bench`/`tune` find llama-bench in any engine layout and teach the real remedy when it is absent.** The locator hardcoded the classic `engines/<tag>/llama-<tag>/` path, so per-arch slim assets (which unpack into vendor-suffixed dirs like `llama-b10948-bin-ubuntu-cuda-13.0-sm89-x64`) missed the bench binary even if present - and its error sent users down a dead end (`blazar engine update` fetches another server-only slim asset). The search now walks each llamacpp engine dir for the real layout (reusing the engine module's symlink-safe walk; active engine first, shallowest match = deterministic), only accepts a `llama-bench` with `llama-server` in the same dir (the Tuner spawns load/replica probes from the bench dir - a tool-only dir would fail confusingly later), skips mistralrs/sglang rows entirely, and the error names remedies that actually produce a bench binary: `blazar engine build cuda` (the source lane builds the full tool set) or `blazar engine local <dir>` for a full bundle. The validator's engine lanes now run a REAL switch dance when two or more server-bearing engines exist (slim boxes previously fell into a fail-all branch despite having two), and its bench/tune lanes boundary honestly - carrying the remedy text - when no llama-bench is installed, instead of failing red.
- **Colon `model:tag` names resolve by tag, not prefix luck.** The gateway's model resolver stripped everything after `:` and then prefix-matched - the tag was silently discarded. With one `qwen2.5-0.5b` row that accident resolved; the safetensors lane's `qwen2.5-0.5b-instruct` / `qwen2.5-1.5b-instruct` rows exposed it as `model "qwen2.5:0.5b" is ambiguous: [...]` (404) on every gateway surface (`/v1/chat/completions`, `/api/chat`, show, sessions - all ride one choke point). The resolver now applies the store's documented shared rule FIRST - exact case-insensitive match, then the `:`->`-` swap onto an existing row - before the prefix/Levenshtein ladder; the tag is never discarded. A wrong tag (`qwen2.5:7b`) still fails with the ambiguity teaching, and typos keep their `did you mean` hint. The resolver had zero covering tests (why this regressed silently); it now carries five pins including the exact 3-row store shape that failed live.
- **The `num_ctx` respawn OOM storm (21x HTTP 502 from one doomed pin).** A request pinning `options.num_ctx` larger than the warmup shape evicted the instance and re-spawned with the pin - but the profile compiler only WARNED "pinned ctx exceeds budget - will likely fail" and proceeded, so the child died at context creation on every spawn attempt while each retried request re-pinned it (breaker-blind: spawn-phase deaths never counted toward the circuit). Three root-cause layers, one shared verdict: (1) the unified-KV 2b fit and the gateway's `num_ctx` preflight now judge through one `unified_ctx_verdict` - a hostable pin HONORS itself by raising the `--cache-ram` budget within the 60% RAM guard (2a-bis floor algebra; a floor that already covers the pin raises nothing), an unhostable one is refused ONCE with teaching (lower `num_ctx` / smaller quant `blazar fit` / `cache_type = "q8_0"` / `kv_unified = false`) - pre-spawn 400 on the request path, compile error on CLI spawns; (2) auto slots at a pinned ctx are now pool-validated: capacity axes derived np4 at a 32768 pin on a 262k-trained model (pool 131072 no legal budget could host) while np1 hosted the same pin - auto walks down to the largest hostable count (explicit `slots` pins never walk; they conflict loudly); (3) spawn-phase child deaths (load-timeout retries exhausted with `child_died`) now count toward the circuit breaker, so a true death-loop opens `CircuitOpen` (503, `ps --reset`) instead of 502-ing forever - clean churn and load-timeout stay uncounted (wave-7 contract). Explicit `extra_args --cache-ram` owns the budget absolutely (no clamp, no floor, no raise; an unfit pin under it teaches the minimum value to set), and the budget is resolved ONCE before slot derivation so the walk judges against the exact budget the fit sees. Live-proven on qwen3.5-9b/13.6 GiB: pin 32768 walked np4->np1 and answered through the raised-floor budget; pin 131072 returned a single 400 and the running instance survived untouched.
- Request-level `chat_template_kwargs` now forwards 1:1 to the engine on both `/api/chat` and `/api/generate` (audit H1: the field was silently dropped - power users coming from llama-server/vllm/sglang lost template switches with no error). Explicit user keys beat the `think`-derived pair (`think` fills only missing keys); e.g. `"think": true` + `{"chat_template_kwargs": {"enable_thinking": false}` now disables thinking, as does `"enable_thinking": false` alone.
- Engine retention is now scoped per engine kind: installing a mistral.rs or sglang engine no longer prunes the newest llama.cpp builds (and vice versa) - each lane keeps its own newest `KEEP_TAGS`; active and `local` stay protected on top. Kind-blind retention deleted cross-lane engines on back-to-back installs (mistralrs install pruned the active CUDA engine; the CUDA reinstall then pruned sglang).
- **Interrupted large downloads no longer 416-loop (found live during the SGLang validation pull).** The parallel downloader preallocates `.part` files to full length (sparse holes); if its resume sidecar was lost mid-download, the next attempt declined the parallel lane and the classic lane sent `bytes=<full-length>-` against a sparse file - 416 with no self-heal. Now: a full-length `.part` without a sidecar is re-fetched in place by the parallel lane (chunk writes are idempotent), a short sidecar-less `.part` is handed to the classic lane from zero (hasher reset, no Range header), and only a mismatched sidecar is discarded. Pinned by wiremock 416-mount tests plus a live interrupted-pull rerun.
- **Test-only port TOCTOU (1-in-10 full-suite flakes).** Three engine tests asserted connect-fails on ports they had just bound-and-dropped; under parallel runs another test's port-0 bind could rebind the released port, flipping "dead endpoint" fixtures alive. Replaced by a `dead_port()` helper that verifies refusal (retrying on a different port if something rebinds) - 10/10 consecutive full-suite runs green.
- Engine probes (`--version`/`--help`/device census) can no longer deadlock or fail blind: `probe_output` drained piped stdout/stderr only after the child exited, so any probe target writing more than the ~64 KiB pipe buffer blocked on write, never exited, and surfaced as a misleading "timed out or failed to spawn" after a full 30 s deadline. Pipes are now drained on reader threads while the child runs (pinned by a 4 MiB flood test), and transient spawn failures (e.g. fork pressure) are logged with their `io::Error` instead of being silently folded into the timeout case.
- **`uninstall.sh --yes` no longer implies `--remove-models` (data-loss fix, found in the 2026-09-13 uninstall/install loop).** Flag parsing aliased `--remove-models | --yes` (last-flag-wins), so `--keep-models --yes` silently deleted every downloaded model. `--yes` now means "skip prompts using SAFE defaults (models kept)" and conflicts hard with `--remove-models`. Also: privilege preflight refuses non-tty unprivileged runs instead of half-deleting (systemd crash-loop split-brain); root-run uninstalls resolve the real user's home via `SUDO_USER` instead of `/root`; SQLite WAL sidecars (`blazar.db-wal/-shm`) are removed with the db; and a trailing `[ ... ] && status` made flawless `--remove-models` runs exit 1 (a false test as the script's last command becomes its exit status - POSIX footgun, now an explicit `if` + `exit 0`).
- **`install.sh` now runs every user-state step as the invoking user.** Under `sudo`, toolchain probing, `migrate`, engine bootstrap, model pulls, and the source build previously ran as root - populating `/root` (rustup into `/root/.cargo`, root-owned `target/`, engine rows the service user could never see -> permanent engine-less crash-loop). All steps route through an `as_user` wrapper; the health poll falls back to port 11435 (was 11434 - ollama's port, answered green while blazar was dead); fresh installs `enable` without `--now` and start the unit only after the engine bootstrap (previously measured 86 `no engine installed` restarts during the install window).
- Test-suite leaks: `unit__run_list_devices__parses_live_census_output` hand-rolled a `/tmp/blazar-census-<pid>` fixture dir and removed only the script file, and the engine-manager suite's `stub_engine_dir` staged pid-keyed dirs it never removed - together one leaked dir per `cargo test` run (200+ had accumulated). Both fixtures now own `tempfile` guards that clean up on drop.
- `blazar engine update` on an NVIDIA box now warns with the exact recovery command whenever the prebuilt CUDA lane is dropped - driver older than the overlay's newest asset (both versions named), overlay release not yet published for a fresh upstream tag, driver CUDA capability unprobed (reboot path), or pre-CUDA-12 drivers. These lane drops were `info`-level and easy to miss.

### Added
- `blazar doctor` now renders six grouped sections (SYSTEM, GPU, ENGINES, MODELS, CHANNELS, RUNTIME) with per-section rollups; `--flat` keeps the legacy single table and `--json` emits one object per check for scripting. New checks: GPU driver/CUDA + VRAM headroom + largest-model fit + engine-asset SM-arch match; per-kind engine inventory (llamacpp/mistralrs/sglang, tag + provenance + size) and retention vs the keep-policy; compiler-cache channel (ccache/sccache); daemon uptime + restart count, tempdir hygiene, bench baseline presence, and model type mix (gguf/safetensors/stale).
- `blazar list` gained a TYPE column: `gguf` (single-file GGUF), `safetensors` (HF-style directory for the mistralrs/sglang lanes), `dir?` (unexpected dir layout - inspect with `blazar show`), `missing!` (stale row whose file is gone, matching the VISION column convention).
  The table now auto-sizes every column to its widest cell (long ARCH values like `Qwen2ForCausalLM` no longer overlap CTX), SIZE/CTX right-align, NAME/ARCH truncate with `...` - char-safe, fixing a latent byte-slice panic on multibyte names.
- **Per-arch CUDA engine assets (~60% smaller downloads).** The prebuilt CUDA channel now publishes one slim asset per GPU architecture (`llama-bNNNN-bin-ubuntu-cuda-13.0-sm89-x64.tar.gz`, 9 assets per tag across CUDA 12.8/13.0) instead of a fat multi-arch tarball; the sm120 asset carries PTX for forward JIT on future GPUs. `blazar engine update` picks the exact asset for the local GPU's compute capability, falls back to legacy fat assets during the transition, then to the PTX asset for GPUs newer than sm120. CI wall time drops in parallel (per-arch jobs ~15-20min with ccache vs ~50min serial fat build).
- mistral.rs profiles now reach the FULL `mistralrs serve` surface: every flag the probed engine binary offers forwards verbatim (bools like `--flash-attn` and valued pairs like `--dtype bf16` - attention method, dtype, KV-cache quant, prefix cache, token source, LoRA, device mapping, log control), gated by the same manifest capability check as the sglang lane. Explicit profile values beat derived ones (`--max-model-len` from the profile wins over ctx synthesis, no duplicates); llama.cpp-only dialect words are still dropped with the compiler's existing warning.
- **SGLang engine kind + safetensors model lane (2026-09-14).** `blazar engine install --kind sglang [version]` installs a pinned venv (`sglang==0.5.19` default; uv lane with `--prerelease=allow` for transitive pre-release pins, pip fallback; `ninja` installed and venv-PATH exported in the shim so flashinfer JIT can compile; >=10 GiB disk preflight; orphan-dir cleanup on every failure path; non-Linux fails fast with a teaching error). `blazar pull <hf-repo>` gains a safetensors lane for repos without GGUFs: root-level shards + config/tokenizer allowlist land in `models/<name>.d/` with LFS sha256 verification, `.part` resume, shard-index coverage checks, and idempotent repulls; GGUF repos keep the existing lane and a repo offering both teaches which lane won. SGLang models serve through the same single-port gateway - `/api/chat`, `/api/generate`, OpenAI `/v1/*`, Anthropic `/v1/messages` - with zero client change and per-child auth. The profile compiler adds a low-VRAM ladder (full -> KV fp8 -> CPU offload bounded by host RAM -> refusal with weights/KV/VRAM numbers - it can never emit a spawn that OOM-crash-loops), `--max-running-requests` from slots, EAGLE3 speculative pair, ~20 first-class tuning knobs under `model_overrides.<name>.sglang.*`, a reserved-flag guard on `extra_args` for lifecycle/security flags the ladder owns, and portability-first attention/sampling backend defaults (`triton`/`pytorch`, flag-gated and overridable) for boxes whose system nvcc can't satisfy flashinfer JIT. Unix child transport is refused with a teaching error (SGLang is TCP-only).
- **Overlay-lag fallback for CUDA engine updates (2026-09-13).** When the update channel resolves a target build that the prebuilt overlay has not published yet (upstream moved first, watcher up to an hour behind), `engine update` now installs the newest *published* overlay build the driver can run - never newer than the channel target, never the already-active tag - instead of demoting the box to Vulkan or the hours-long source lane. Exact-tag pins never fall back. With the hourly freshness watcher this bounds the CUDA-download lane to minutes of user time in the common case.
- `blazar engine prune` - manual trigger for the engine retention policy (same keep-newest + protect-active/local logic that runs automatically after each install); useful after lowering retention or cleaning up accumulated builds.
- Installer: `BLAZAR_UNIT_MEMORY_HIGH` sets a systemd `MemoryHigh` soft ceiling on the daemon cgroup (default `85%` of RAM, recomputed by systemd at every unit start - soft reclaim/throttle only, never an OOM kill; empty string omits the line).
- **Sentinel detection codes unified to snake_case everywhere
  (2026-09-13).** The `Code` enum serialized via serde derive as
  PascalCase (`ReasoningNoAnswer`) while every display/filter surface
  used its `as_str()` snake_case form (`reasoning_no_answer`) - the
  persisted `run/sentinel.jsonl` and doctor's offline scan counted the
  former, so doctor's own hint `blazar why --code ReasoningNoAnswer`
  matched nothing. `#[serde(rename_all = "snake_case")]` puts the
  derive path (persistence, doctor) on the same spelling as `/api/why`,
  the CLI, and the filter; existing JSONL histories migrate with a
  one-time rewrite (backup kept alongside). Pinned by a round-trip test
  over all nine codes.
- **`blazar engine update` no-op on source-built engines - now routes
  to the local build lane (2026-09-13).** With a source-built engine
  active (`built-cuda`/`built-cpu` asset) and no prebuilt overlay
  release published, `engine update` resolved the channel target,
  found nothing installable, and exited with "engine b...-cuda already
  active - nothing new installed" behind a dead-end warning (live:
  b10931-cuda active, b10936 target, overlay repo 404). Update now
  detects that state (source-built active + strictly newer upstream
  target + `engine_asset` not pinned to a prebuilt lane) and, when the
  toolchain is present, delegates to the `engine build` flow - same F7
  regression gate, progress lines, and restart hint; explicit `--tag`
  pins and channel downgrades keep the old behavior. Missing
  toolchain now prints the exact install hint instead of the vague
  lane warning.
- **`blazar why` observability dead-end + actionable
  ReasoningNoAnswer detail + validate-daemon orphan leak
  (2026-09-13).** `/api/why` scanned only the newest 100 ring records
  and hard-capped output at 10 - flagged records older than the latest
  clean batch were unreachable, making doctor's `blazar why` hint a
  dead end (live: 45 flagged requests invisible behind 10 clean ones).
  New `/api/why` params `flagged=1` and `limit=<n>` (default 10, capped
  at the 256-record ring) plus `blazar why --flagged/--code/--model/
  --limit`; filters apply before the newest-first cut. Doctor's
  sentinel hint is now directly runnable (`blazar why --flagged`,
  plus `blazar why --code <dominant>`). ReasoningNoAnswer detail now
  names the budget when usage proves it (`finish=length at 5
  completion tokens (reasoning consumed the budget)`). Validate
  sandbox daemons install a Linux PDEATHSIG parent-death guard
  (`BLAZAR_VALIDATE=1` only) and validate.py routes SIGTERM/SIGHUP/
  SIGINT through its atexit cleanup - a `timeout(1)` kill previously
  leaked daemons for hours (live: pid 1134882, 8h).

### Changed
- **Source builds now use ccache/sccache when on PATH.** Every build
  ran cold in a fresh tempdir (by design: probe-after-teardown keeps
  the install check honest), so each engine update recompiled all of
  llama.cpp (10-30 min for CUDA). `detect_toolchain` now also probes
  `ccache`/`sccache` and, when found, configure gains
  `CMAKE_{C,CXX,CUDA}_COMPILER_LAUNCHER` - repeat builds skip
  recompiling unchanged translation units while the per-build tempdir
  discipline stays intact. The cache is purely optional;
  `require_toolchain` never demands it.

### Added
- **`reasoning` config knob - llama.cpp's server-side reasoning
  switch.** `reasoning = "on" | "off" | "auto"` (default `""` = engine
  auto-detect from the chat template) maps to llama-server's
  `--reasoning` flag, global or per-model via
  `[model_overrides.<model>].reasoning`. This is the authoritative
  thinking kill-switch for templates that ignore the
  `thinking`/`enable_thinking` request variables (the ollama `think`
  toggle sets template vars, which qwen-family templates honor but
  e.g. harmony-class ones do not). Invalid values fail config load
  naming the `on|off|auto` set (overlay values validated too);
  default emits no flag, argv byte-identical. Completes Blazar's
  wiring of llama.cpp's full reasoning flag family
  (`--reasoning`, `--reasoning-format`, `--reasoning-effort`,
  `--reasoning-budget`, `--reasoning-budget-message`,
  `--reasoning-preserve`).
- **Ollama drop-in parity: `/api/generate` rides the full chat-bus
  pipeline.** The generate lane previously mapped to a bare
  `/v1/completions` post - no streaming (an SSE request hit a
  `.json()` parse and died), no images, no `system`, no `think`, no
  sentinel enforcement, no TTFT clock. It now translates through the
  same `/v1/chat/completions` core as `/api/chat` (admission,
  preflight, num_ctx restart, keep_alive, priority, sentinel
  enforce+observe, TTFT/TPOT, accounting, evict-after) with a
  generate-shaped wire: `system` becomes `messages[0]`, the raw
  `prompt` the user turn, `images[]` multimodal `image_url` parts
  (mime sniffed from magic bytes - PNG/JPEG/GIF/WEBP; unknown magic
  is a 400, never a silent mislabel), `think` maps to
  `chat_template_kwargs` exactly like the chat lane, and
  `stream:true` returns real NDJSON `response` deltas with a usage
  final line. `template`/`suffix` stay rejected with a teaching 400
  (the engine owns templates). One semantic change: raw generate
  prompts now get the engine's chat template applied - matching real
  ollama, whose generate is templated (raw completions remain one
  `POST /v1/completions` away).
- **Ollama chat `images[]` translate to multimodal parts.**
  Message-level `images[]` were copied verbatim to the child, which ignores
  unknown fields - vision routing (`@vision` respawn, mmproj attach)
  existed but the pixels never reached the model. `chat_to_openai`
  now converts them to `image_url` data-URL parts; text-only
  requests are byte-identical to before.
- **`/api/show` reports `capabilities`.** `["completion"]` always,
  `"vision"` when the store row has an `mmproj` path - the
  evidence-based source, no guessing. Ollama clients that probe
  capabilities (geokit's vision-model discovery) now see vision
  models.
- **`logprobs` mapped back in `/api/chat`.** Requests with
  `logprobs:true` passed through but the response never carried
  them back. Both the non-stream body and every stream chunk now
  clone `choices[].logprobs.content` to the top-level `logprobs`
  array (ollama-native field names - verifier clients parse it
  directly).
- **`blazar doctor` flags model-dir orphans**: GGUF files in the
  models folder that no store row owns (the "folder shows many, `list`
  shows few" confusion) are reported by the models check with a
  `blazar import <file> --name <n>` hint - import to register or
  delete to reclaim. Hardlink twins of registered files (import's
  dedup shape, e.g. case-duplicate leaves) are counted separately with
  the teaching that deleting them reclaims no space (same inode);
  attached projectors are never orphans (they ride their model row).
  Unix uses (dev,ino) twin detection; Windows counts all unreferenced
  GGUFs as orphans. Clean boxes emit byte-identical output (suffix
  only appears when there is something to say).
- **`blazar doctor` flags config pins that mirror retired defaults**:
  template pins outlive default changes - a config written when
  `cache_reuse = 256` or `spec = "off"` were the defaults silently keeps
  the old behavior after the defaults moved to `0` / `"auto"` (both bit
  live users). Doctor now emits one WARN row naming each stale pin, the
  retired value and the current default, teaching that deleting the
  line adopts the new default while keeping it is legitimate for
  deliberate pins (e.g. `spec = "off"` for bit-exact greedy). Global
  and `model_overrides` spellings both checked; a fresh/default config
  emits no row. The check registry is a maintenance contract: future
  default changes add their entry there.
- **GPU driver preflight - the zero-touch last mile**: the Linux
  installer now detects PCI GPU hardware before the engine bootstrap
  (`lspci`; pciutils provisioned when missing) and, when the driver
  userspace is absent, installs it from **first-party distro repos
  only** (announce-then-act, never fatal): NVIDIA via apt's
  `nvidia-driver` metapackage / pacman's `nvidia nvidia-utils`; dnf
  auto-installs `akmod-nvidia` only when RPMFusion is already enabled;
  zypper (and every third-party-only lane) prints the exact command
  instead of running it. AMD/Intel cards without a Vulkan ICD get
  `mesa-vulkan-drivers`/`vulkan-radeon`/`vulkan-intel`. A driver
  install ends with the loud chain: REBOOT, then `blazar engine
  update` - which auto-picks the newest CUDA build the driver supports
  (runtimes bundled; no CUDA toolkit). Opt out with
  `BLAZAR_AUTO_DRIVER=0` (acknowledged even when the engine bootstrap
  is off; skipped entirely under `BLAZAR_INSTALL_ENGINE=0`). The
  Windows installer is advise-only (detects NVIDIA hardware without
  `nvidia-smi`, links the driver download). `blazar doctor` gains
  `nvidia driver` / `vulkan driver` WARN rows when PCI GPU hardware is
  present but its driver is not (new pure helpers
  `probe::parse_pci_vendors`/`pci_gpu_vendors`).
- **Profile warnings surfaced to users**: compile-time decisions
  (unified-KV ctx fit, slot auto `-np`, gpu-offload rationale,
  cache-ram clamp, dense-fallback) were daemon-log-only. They now ride
  `/api/ps` rows as `blazar_warnings`, print as `[profile] ...` lines
  after a `blazar run` stream, and as `warn[<model>]` lines under the
  `ps` table. The REPL prints them once after the first turn of each
  model (re-armed on `/model` switches).
- **`run` auto-pull**: `blazar run <model>` with a model missing from
  the store now pulls it first (the exact `blazar pull` flow -
  progress, resumable `.part`, pull locks, mmproj attach, warnings)
  and starts the chat once the download lands. Triggers only when the
  input parses as an `owner/repo[:QUANT]` ref or a catalog short name;
  store hits never touch the network, and unknown names keep the
  not-found teaching error. `blazar pull` itself is unchanged.
- **Unified-KV pool must fit the `--cache-ram` budget**: with
  `--kv-unified`, the whole KV pool + weights live inside the
  `--cache-ram` system-RAM budget - a default 32k ctx on a 1.7B model
  needs a ~7.3 GiB pool against a ~4.1 GiB budget and the engine child
  died at context creation regardless of free VRAM. The profile
  compiler now shrinks ctx (256-token steps, never below the 4096
  floor) until the f16 KV + weights fit the budget, marks the profile
  `ctx_autofit`, and warns loudly; a pinned ctx is never touched -
  it warns instead (raise the budget via model_overrides
  extra_args `--cache-ram`). Engine-crash errors now carry the
  child's last log lines (e.g. "failed to create context ... cudaMalloc
  failed: out of memory") instead of a bare key.
- **Colon-name resolution (ollama muscle memory)**: every model-taking
  command (`show`, `run`, `rm`, `cp` source, `stop`, `bench`, `tune`,
  `mmproj`, `quantize`, `drafts`, `session`, `lora`) resolves
  `model:tag` input onto the flat store row (`qwen3.5:9b` ->
  `qwen3.5-9b`), and the gateway's `ensure` choke point applies the
  same rule to API traffic (`/api/chat`, `/api/generate`, the OpenAI
  routes) - colon-gated, so canonical-name requests pay nothing. Exact
  rows always win; a miss on both forms errors with the input verbatim
  plus a flat-form teaching hint (`blazar names are flat; ...-form
  would be its flat form`). `pull` is exempt - its colon is the
  `owner/repo:QUANT` separator. The rule lives in
  `Store::resolve_model_name` (one implementation, CLI + gateway).
- **`ps` names the card**: `/api/ps` rows carry `blazar_device` and
  the CLI GPU column renders `full@<card>` (e.g. `full@NVIDIA
  GeForce RTX 4070`) so you always see which card holds the model;
  router mode / unknown placement keeps the bare offload label.

- **Grouped top-level help**: `blazar --help` renders commands by
  category (Serve & Chat / Model Management / Tuning & Benchmarks /
  Engine & Config / Observability / Refused by design) instead of a
  38-row wall. clap has no native subcommand grouping (verified against
  clap 4.6), so a custom renderer reads descriptions and aliases live
  from the clap command tree - the enum stays the single source of
  truth, and `unit__grouped_help__covers_every_subcommand` fails
  `cargo test` if the grouping table and the enum ever disagree.
  Per-command help (`blazar help <cmd>`, `<cmd> --help`), error usage
  and shell completions remain clap-native.
- **`blazar why --watch`**: tails sentinel detections live (same lane
  as `blazar watch`); conflicts with a positional TRACE (loud clap
  error, not a silent precedence).
- **Refusal hint**: the local-only refusal stubs (`push`/`signin`/
  `login`/`signout`/`logout`) now also point at `blazar search` for
  GGUF discovery, not just `blazar pull`.

- **Prebuilt CUDA engine channel** (`engine-cuda` CI workflow + runtime
  overlay): upstream llama.cpp publishes no Linux-CUDA binaries, so the
  workflow compiles pristine upstream b-tags with `-DGGML_CUDA=ON` on
  CUDA 12.8/13.0 devel images (arch matrix per toolkit major, Blackwell
  included) and publishes them as `bNNNN-cuda` releases bundling
  libcudart/libcublas/libcublasLt + NVIDIA EULAs - target machines need
  only the driver, never a toolkit. On Linux-x86_64-NVIDIA,
  `blazar engine update` prefers them automatically on Linux-NVIDIA
  (zero-touch; `BLAZAR_ENGINE_REPO=owner/repo` points at a fork)
  prefers the highest `ubuntu-cuda-{X.Y}-x64` asset the probed driver
  can run (strict ceiling - an older driver stays on the Vulkan lane
  instead of risking an unbootable child); every miss (env unset,
  release absent, asset not runnable) falls back to today's behavior
  unchanged. `blazar engine install bNNNN-cuda` pins an overlay build
  explicitly; `engine_asset` overrides still win over the overlay.

### Fixed


- **Dead `--rpc` endpoint no longer crash-loops the child**: upstream
  llama-server connects RPC backends eagerly at argv-parse and SIGABRTs
  when one is down (ggml-rpc.cpp), so a `rpc_servers` entry pointing at
  a stopped worker turned every spawn into a crash-loop of 502s. Every
  `--rpc` endpoint in the final child argv (global knob, model overlay
  and `extra_args` occurrences alike) is now TCP-probed in parallel
  (2s budget) before the process exists: a dead one refuses the spawn
  with a teaching 500 naming the endpoint, with no child process, no
  engine rollback and no circuit-breaker trip - the engine binary is
  healthy, the worker is not.
- **Bank restore defers while the triggering request runs**: the
  detached slot-restore still queued the request that caused the
  spawn ~1s behind cache priming (the pending request was invisible
  to busy-polls). `ensure_routed` now brackets itself with a pending
  counter and the restore posts only at idle (100ms poll, 30s bound,
  bank preserved for the next spawn). Racing request: 5.44s vs the
  5.3s no-bank floor.
- **Session-bank restore leaves the spawn critical path**: the ~1s
  slot-0 restore POST runs detached behind an fs-only identity
  preflight, so Ready publishes at engine-health time (cold 9B
  5.37s vs ~6.4s) and non-racing first requests pay nothing;
  continuation chats still get the banked KV.
- **Evict teardown no longer pins a std lock across awaits**: the
  evicting mark is a `tokio::sync::Mutex` with an explicit async
  release (every exit path clears it; a leaked mark starved every
  future spawn of that name - the `/api/evict`-timeout wedge class
  observed once live). Concurrent `stop`+`run` churn on a 9B is
  clean 6/6 (was 3/6 with spawn failures).
- **mlock auto-policy charges resident siblings**: the 40%-of-RAM
  gate now counts other live instances' weights, so a churn
  replacement racing its dying predecessor's pinned pages degrades
  to plain mmap instead of double-pinning (2 x 5.4 GiB mlock on
  13.6 GiB RAM live-repro'd as spawn failures).
- **Bench warm cells assert GPU idle**: `gpu_busy_mib` recorded in
  cells.jsonl; contaminated runs self-label instead of silently
  halving both sides' decode numbers.
- **Sub-weights `--cache-ram` budget no longer CPU-splits the model**:
  the unified-KV budget floor now derives from rule 2b's own
  constraint at the ctx floor (weights + f16 KV + 64 MiB, over the
  0.85 compute share) and engages rule 2b at the raw budget - floored
  spawns stop hard-warning by construction and autofit ctx outcomes
  survive.
- **Bench cross-runtime prefill parity**: the ollama lane (no tokenize
  route) sized prompts by char estimate - 371 real tokens vs blazar's
  527 at the same target. Lanes now converge on the engine's own
  `prompt_eval_count`; re-measured same-token counts put blazar at or
  above ollama on every metric (prefill 1346 vs 1337 t/s, decode 41.1
  vs 40.5, ttft 123 vs 131 ms, qwen3.5-9b warm) - the reported 29%
  prefill gap was a measurement artifact.

- **Draft-decline keeps the gpu-layers pin**: the wave-5 unpin
  (draft pairs leave `--gpu-layers` to the engine fitter) now only
  applies when the draft will actually attach; a capacity-declined
  draft (running dense) keeps the pinned fast path instead of
  inheriting the fitter's conservative split.
- **Sub-weights cache-ram budget under unified KV floored at the
  weights** (3.3x decode fix): on a 13.6 GiB RAM / 8 GiB VRAM box the
  30% clamp (4102 MiB) sat below qwen3.5-9b's weights (5417 MiB) while
  `--kv-unified` was on, so the engine's live fitter honored the
  unsatisfiable sysmem budget and CPU-split the layers - 15.6 vs 39.9
  t/s, silently. The budget is now floored at weights + KV floor +
  64 MiB with a loud warning (measured numbers included); a floor over
  60% of RAM keeps the clamp and teaches `kv_unified = false` / smaller
  quant instead. Default-config 9B decode is 40.9 t/s (was 12.4;
  ollama 40.5 same-settings, direct ceiling 41.2).
- **Spawns plan against live census VRAM, not the boot snapshot**:
  single-GPU boxes fell back to the daemon-boot `Hardware` when no
  card pick applied, so a daemon started while a foreign context
  (e.g. the user's ollama model) held VRAM would forever CPU-split
  spawns and decline speculative drafts against stale free-VRAM
  readings (live-repro'd: 7.8 GiB free, planner saw 3.2 GiB). The
  profile now uses scoped-pick > fresh census > boot snapshot, and
  evict invalidates the census cache so our own teardowns are
  re-measured. Measured effect on qwen3-8b + draft pair: 28 t/s
  dense CPU-split -> 45.8 t/s spec-accelerated full-GPU.
- **`run` parses its flags instead of swallowing them into the
  prompt**: `trailing_var_arg` made `blazar run m 'Say ok'
  --max-tokens 5 --verbose` send the flag TEXT to the model and
  never parse either flag (live-repro'd: every completion echoed
  "--max-tokens 5"; `--verbose` stats silently absent from the
  wave-6 TTFT notes). Flags now parse normally before the prompt; a
  leading `-` word needs quoting or `--`.
- **Circuit breaker counts crash restarts, not churn**:
  `record_restart` fired on every successful spawn, so a user
  stop->run churn x4 inside the 60 s window opened the breaker on the
  5th and 503'd until `blazar ps --reset` (live-repro'd). Restarts
  now count only when the spawn consumes an unclean-death mark set by
  the child reaper (non-zero exit); clean teardowns (stop / idle /
  capacity) reset the mark - churn is a cold start, not a crash loop.
- **Draft KV charged in the co-residency planner**: the pressure and
  admission math counted only the dense model's KV
  (`kv_est_bytes`), so a speculative pair's draft KV (device-side,
  often LARGER than its weights - e.g. 2.2 GiB vs 0.35 GiB on the
  eagle3 8B pair) was invisible to card-capacity decisions. The
  profile now adds the draft's f16 KV at the resolved ctx (unified:
  on top of the floor; classic: on top of the quantized dense KV);
  an unreadable draft header degrades to dense-only with a daemon
  warning rather than blocking the spawn.
- **Speculative drafts no longer pin `--gpu-layers 999`**: the draft's
  weights + KV allocate DEVICE-side beyond any planner charge, and a
  hard pin disables the engine's live fitter (`n_gpu_layers already
  set by user to 999, abort`) - shared-GPU spec pairs could
  cudaMalloc-OOM. Spec pairs now leave `--gpu-layers` to the fitter
  (`auto`), in both unified-KV and classic accounting, with a profile
  warning saying so. Dense models keep the pinned fast path.

### Changed

- **Highest-perf defaults from the elimination audit** (2026-09-12,
  raw-engine elim sweep, 9B q4, fadvise-cold + GPU-idle asserted per
  config, 3 reps): `--load-mode mlock` auto-policy - empty `load_mode`
  now pins weights via mlock when they fit a 40% RAM share (eager
  page-in measured ~0.7s faster to first token than lazy mmap faults;
  explicit `load_mode` always wins; low-`RLIMIT_MEMLOCK` boxes degrade
  to a benign upstream warning + plain mmap), and `cache_reuse`
  defaults to 0 - the engine's native slot prompt-cache already covers
  identical and extended prefixes (99.5% of tokens skipped on re-ask,
  measured), and the engine force-disables `--cache-reuse` at load on
  hybrid-linear archs (interleaved-rope KV cannot shift), so the flag
  only engages on full-attention models; opt back in there for
  within-child mid-prompt prefix sharing. (An earlier "~0.6s per cold
  load" figure was n=3 fadvise-cold sweep noise - unreproducible on
  the current stack, measured delta ~0.) Measured free within noise and left unchanged: `--metrics`,
  `--jinja` (quality path), `-b/-ub` at llama defaults, threads 8/16/24,
  KV q8_0, ctx 4096 vs 16384 warm.

- **Cold-start TTFT measured**: methodology + numbers landed in README
  (Performance). At 0.5B the cold `run` wall is 1.16-1.94 s, all of it
  engine load (mmap + CUDA init); blazar-side stages (profile
  compile, health poll, admission) are milliseconds. A later 9B
  parity re-run at uncontended conditions measured blazar cold
  11.4 s vs ollama 5.7 s and warm decode 12.4 vs 27.2 t/s - traced to
  the capacity-first default profile (`-np 4` + wide `--ctx-size` +
  `--kv-unified` hosting a 256k-token KV pool in the system-RAM
  `--cache-ram` budget, PCIe-bound decode) against ollama's
  single-slot in-VRAM layout. That is a defaults-policy tradeoff, not
  a daemon overhead; a single-stream-first tuning pass is the open
  follow-up. Pin `slots = 1` / `kv_unified = false` (or
  `model_overrides`) for ollama-shaped single-stream speed today.
- **Help branding de-ollama'd**: top-level about, help footer, and the
  four refused-command descriptions (`signin`/`login`/`signout`/
  `logout`) now say "blazar" instead of "ollama.com"/"ollama-grade".
  Factual wire-compat references (the ollama API dialect the gateway
  speaks, `OLLAMA_HOST`, port-11434 hint) intentionally keep the name.

- **Golden harness**: all three `--help` consumers (commands registry
  check, gates manifest cross-check, goldens capture) now share one
  parser, `_help_command_names()`, which understands the grouped help
  format (same sorted name set as before - the byte-identical
  `help.commands` golden proves the renderer dropped nothing);
  regenerated goldens also absorb two latent pre-existing drifts -
  `doctor.check-names` (the `service` row was in the subtraction list
  but the golden predated it) and `config.fresh-keys` (`cpu_ffn_n`
  knob from the working tree).
- **Heterogeneous VRAM admission**: auto capacity is now bytes-based -
  a spawn is admitted while the SUM of resident instance weights plus
  the incoming model stays within total VRAM, replacing the old
  `floor(VRAM / largest_model)` heuristic that locked heterogeneous
  pairs out (0.5B + 9B co-reside on an 8 GiB card; a second 9B still
  evicts). Explicit `max_loaded_models > 0` keeps pure-count semantics,
  CPU-only boxes stay pinned to one instance, and the fresh free-VRAM
  probe (spawn guard) still owns refuse-vs-warn at load time.
  `Supervisor::capacity_for` replaced by `instance_cap` /
  `bytes_admission_active` / `resident_bytes` / `vram_budget_bytes`.

## [0.5.0] - 2026-09-10

Behavior-changing release: spawn-time concurrency, honest capacity math.

### Added (2026-09-12 demand-driven slot reshape - LC4 generalized, live-proven)

- **Demand decay**: after 30 quiet reaper ticks (5 min at zero in-flight),
  an adopted slot shape decays back to the natural capacity shape via the
  same idle-drain respawn (per-stream latency recovers: np8 ITL ~60 ms vs
  np4 ~37 ms). Asymmetric hysteresis by design - scale-up needs 60 s of
  proven pressure, scale-down needs 5 min of quiet; saturation re-raises
  in 60 s if demand returns.
- **Adaptive slots now react to real demand**: the trigger is a gauge over
  requests parked in the admission gate (`AllSlotsBusy` queue waits - the
  same-model concurrency park), not the unobservable `in_flight > slots`
  comparison; saturation across 6 reaper ticks (60 s) adopts `-np +1`
  (cap raised 4 -> 8 on the measured np8 scaling win: conc8 sys +19%,
  queue-TTFT 5.4x better), and the reshape **respawns the instance at the
  first idle drain** (KV bank carries conversations) instead of waiting
  for the next natural spawn. Explicit `slots` overlays, replicas, and
  `deterministic` models are excluded; a spawn failure rolls the adoption
  back and clears the reshape queue.
- **`slot_cap()` live resolution** replaces the gateway's hardcoded
  admission cap of 4 (which silently defeated any adopted np5-8 shape):
  adopted value -> live child argv `-np` -> explicit config -> default,
  with replica/vision key canonicalization.
- Live proof: 12-stream sustained load on a 4-slot instance -> gauge
  fills (37-74 s parks) -> adopt 5 -> idle drain -> respawn at `-np 5`,
  greedy outputs bit-identical before/after (zero quality loss).
- Four falsified designs on the way (in-flight comparison unreachable
  through admission control; event counter drained per tick; gauge
  bracketed on the multi-model-only `AllSlotsBusy` raise) - probes and
  artifacts in `/tmp/opencode/flagprobe/`.

### Added (2026-09-12 scaling flag-space study - measured, no default changes)
- **Flag-space study (b10903, qwen3.5-9b, RTX 4070)**: probed `-ub 2048/4096`, `--kv-unified-per-slot`, `-tb`/`-Crb`, `--poll 100`/`--threads-http`, and slot-shape scaling (`np8x32768` vs `np4x65536`) across short-prompt, long-prefill (2k/8k), and 8-stream sustained regimes. Greedy parity 5/5 and 2/2 on every config - all levers are scheduling-only, zero quality impact. Verdicts: `-ub` above the 512 default is a measured REGRESSION on long prefill (2111 -> 1728 t/s at 8k, +360 MiB) - default stays; slot scaling is the concurrency lever (np8: system +19%, TTFT p99 5.4x better at 8 streams, -246 MiB; np4 keeps per-stream ITL 37 vs 60 ms) and the existing capacity-probed auto-slot rule already picks the balanced shape; `--poll 100` trims conc TTFT p99 ~11% at the cost of CPU busy-spin - documented as a high-concurrency recipe (`model_overrides.<model>.extra_args`), not a default.

### Added (2026-09-11 benchmark-parity wave)
- **MmprojPolicy tri-state (`mmproj` model override + global
  `mmproj_policy` knob), default `lazy`**: text-only cold spawns skip the
  projector read entirely (measured: 875 MiB file, ~3.0 s off cold TTFT
  on the 9B VL row, 1126 MiB VRAM freed); the first vision request
  triggers `ensure_vision` - a projector respawn under an `@vision`
  instance key with the KV bank carrying the conversation. `attach`
  restores the old always-on behavior, `skip` is text-only with a loud
  teaching error on vision requests, `extra_args -mm` still wins, and
  router mode always attaches. Accepts both `mmproj = false` and
  `mmproj = "lazy"` spellings.
- **Spec-decode capacity gate (rule 11)**: catalog draft pairs are now
  gated by measured VRAM - draft file + model + KV floor + spawn
  overhead vs the picked card's free MiB; insufficient -> dense with a
  full teaching warning (all numbers in the log), speculation engages
  automatically on cards that fit both. Plus a self-draft guard (a draft
  equal to the main model degrades dense) and a shipped
  `qwen3.5-9b -> draft-mtp` catalog pair
  (`unsloth/Qwen3.5-9B-MTP-GGUF`, resolves to a local registry row when
  pulled).
- **Vision-aware admission**: `body_needs_vision` gateway scan across
  all four request shapes (`OpenAI` chat, `OpenAI` responses, Anthropic
  messages, ollama chat/generate `images`), threading a `needs_vision`
  flag through `ensure_with_admission` into the lazy-attach path.
- **Cold-start off the spawn critical path**: the settle census
  (`--list-devices` subprocess, ~100-800 ms) now runs in a detached task
  after the instance is published - first-request latency no longer pays
  it; admission charges the weights floor until the measured settle lands
  (same guarantee as before, later timing).
- **Adaptive health polling** in both engine health checks (llama.cpp,
  mistral.rs): 25 ms start, x1.6 backoff capped at 150 ms - post-ready
  overshoot drops ~75 ms -> ~12 ms.
- **Benchmark cold/idle/ctx lanes** (`scripts/bench_matrix.py`): fadvise
  page-cache drop + GPU-idle assert before every cold probe (all
  runtimes), blazar `cold_ttft_ms` capture, ollama cold lane
  (`load_duration` counters, optional systemd-restart daemon-boot metric
  via `BENCH_SUDO_PASSWORD`), idle-wake lane (blazar sleep ladder vs
  ollama keep_alive expiry, policy verified via `/api/ps`), long-ctx
  curve lane, sustained concurrency rounds with p99 tails, ollama
  concurrency parity cell, store-row-first model pick (scratch files can
  no longer 404 gateway lanes).
- **`model_overrides.<model>.mmproj = false`** - suppress the row's
  projector for text-only spawns (projector cold read is physics: 875 MiB
  ~ +0.3-0.5 s cold TTFT on the 9B VL row). Loud teaching warning on
  skip; explicit `extra_args -mm` still wins; vision requests on a
  suppressed spawn fail loudly.
- **Census TTL cache** - `live_hardware()` caches the `--list-devices`
  census for 10 s (repeated spawns in a live daemon skip the
  ~0.2-0.26 s subprocess); invalidated on any engine spawn failure so a
  stale census can never gate admission after a failed boot.
- **Harness mmproj fadvise parity** - cold probes drop the page cache on
  the model file AND its projector (a cached projector handed blazar a
  warmer "cold" start than text-only ollama; both files now disk-cold).

### Added
- **Slots auto-fit** (throughput-first parity with ollama's VRAM-tier ctx
  default): when `slots = auto` resolves to ONE slot and the ctx came from
  `default_ctx` (not pinned by model overlay, bench tuning, or a per-request
  `num_ctx`), the same total-ctx capacity budget is re-spent as parallel
  shallow slots - e.g. 1x16384 becomes 4x4096 (floor 4096, ollama's own
  default ctx). Identical VRAM/KV budget under both the unified per-token
  guard and classic KV math (N x ctx/N == 1 x ctx), so boot risk is
  unchanged while concurrent streams batch instead of queueing (measured
  37 -> 98 t/s system at 4 streams on the tight lane). Prompts longer than
  the per-slot ctx take the existing teaching 400 + `num_ctx` restart-once
  path. Surfaces a `slots_ctx_auto_fit` event, `Profile.ctx_autofit`, and a
  loud spawn warning; any ctx pin disables it.
- `deterministic` config knob (global + per-model override, default false):
  pins slots = 1 in both engine lanes so greedy decoding reproduces
  token-for-token - multi-slot batches perturb logits in near-tie
  positions (measured: auto-slots np=4 flipped 14/20 greedy probes vs
  the same child at slots = 1). An explicit `slots > 1` under the pin
  loses loudly (warning), matching how vLLM/OpenAI document
  temperature-0 non-determinism under batching.
- Auto-slots conservative cap for vulkan-class builds: when the GPU
  census mixes integrated + discrete devices (the vulkan enumeration
  signature; CUDA builds list CUDA devices only) AND a projector is
  attached, slot count charges a measured per-token compute-buffer term
  (24 KiB/token of total ctx) against VRAM headroom. Measured on an
  8 GiB card (Qwen3.5-9B Q4_K_M + mmproj, `--kv-unified`): total ctx
  16384 boots clean (88 t/s system at 4 streams), 32768 boots degraded
  (47 t/s, 27 s load), 65536 OOMs or crawls at 96% commitment - while
  projector-free vulkan spawns and CUDA builds with the projector stay
  healthy at the same totals, so only that combination pays the charge.
  A teaching warning names the cap and the overrides.
- **`spec = "mtp"`** (opt-in): emits `--spec-type draft-mtp` for GGUFs whose
  weights ship the multi-token-prediction head (no draft model to pull -
  distinct from `spec = "auto"` pairing and `ngram` self-drafting). Engines
  that don't list `draft-mtp` among their `--spec-type` values fail fast at
  profile-compile naming `blazar engine update`. Verified absent in the
  common Unsloth Qwen3.5-9B Q4_K_M GGUF, so it stays strictly opt-in; bench
  before adopting (ngram precedent: unmeasured speculation can net-lose).
- **`spec = "eagle3"`** (opt-in): pairs a trained EAGLE3 speculator draft
  (separate GGUF) via `--spec-type draft-eagle3 --spec-draft-model`,
  inheriting the full draft-placement knob set. Catalog gained a typed
  eagle3 pair for `qwen3-8b` (williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF,
  verified ungated); typed lookup keeps plain `auto` on its existing
  draft-simple pair - precedence unchanged. Engine without `draft-eagle3`
  or unpulled draft = hard error naming the fix, never silent dense.
- **`spec = "dflash"` / `"dspark"`** (opt-in): block-diffusion drafter
  pass-through on the same two-file pairing as eagle3 (typed catalog pair +
  `--spec-draft-model`), gated on the engine advertising the spec type.
  b10896 advertises both; no catalog pairs until
  verified artifacts exist - the lanes error honestly today and light up
  with a verified draft.
- **`lazy_mode`** (`"auto"` default, global + per-model override): tensor
  residency control - `--lazy-mode` emitted only on deviation from the
  engine default (auto = >4 GiB tensors on-demand from disk via mmap; on =
  all such tensors lazy; off = fully resident). Big-MoE RAM relief;
  engine without the flag degrades to a teaching warning, never an abort.
- **Server-side tools passthrough** (experimental, global-only quartet
  `server_tools` / `server_tools_runtime` / `mcp_servers_config` /
  `mcp_servers_json`): opt-in wiring of upstream's experimental agent
  tooling (`--tools`, `--tools-runtime`, `--mcp-servers-config`,
  `--mcp-servers-json`). Runtime values (`docker:<image>`, `podman:<image>`,
  `docker-container:<id>`, `podman-container:<id>`, `ssh:<host>`) are
  validated prefixes passed through - blazar itself never requires docker.
  The MCP config path is existence-checked at profile-compile (fails before
  boot); the inline JSON is syntax-checked at config validation and the two
  forms are mutually exclusive. Global-only deliberately: tool/security
  posture must not vary silently per model. Engines without the flags
  degrade to teaching warnings. Trusted environments only - the tool set
  includes `exec_shell_command`.
- **MTP auto-detection** (`spec = "auto"` extension): GGUF metadata
  `n_predict_layers` (llama.cpp) / `nextn_predict_layers` (ollama
  converter) - both parsed, first non-zero wins - marks weights with a
  baked-in multi-token-prediction head. Auto lane emits the ollama-parity
  trio (`--spec-type draft-mtp --spec-draft-n-max min(layers,2)
  --spec-draft-backend-sampling`) when the engine advertises draft-mtp,
  superseding the catalog draft-pair; engines lacking it warn-skip to the
  pair path. Manual `spec = "mtp"` now warns on headless GGUFs (engine
  boot would fail). `spec = "off"` never speculates.
- **Pull collision guard**: two repos shipping the same leaf filename
  (verified live: unsloth base vs MTP GGUFs both ship
  `Qwen3.5-9B-Q4_K_M.gguf`) silently clobbered each other on pull; flat
  collisions now disambiguate with a repo-slug prefix
  (`unsloth--Qwen3.5-9B-MTP-GGUF--Qwen3.5-9B-Q4_K_M.gguf`).
  - **Client-disconnect mid-spawn no longer wedges a model** (live-repro'd:
    one timed-out generate during cold load left every later generate on
    that model hanging forever). Loads now run on a detached task -
    `JoinHandle` drop detaches, so the spawn always completes - and the
    supervisor's loader protocol gained a cancellation guard that wakes
    parked waiters with a loud error instead of stranding the `Notify`.
    Product semantic: a load once started runs to completion (like
    ollama), only the disconnected request stops waiting.
- **dflash/dspark catalog pairs + exact-filename pulls**: the quant slot
  of a pull target may now carry an exact `.gguf` filename
  (`blazar pull ggml-org/Qwen3-8B-GGUF:dflash-Qwen3-8B-Q8_0.gguf`) - how
  drafter artifacts sharing a quant token with their target get pulled
  unambiguously; such rows are named after the file stem so they never
  clobber the model row. When several files DO share a requested quant
  token, the largest (the model, not its drafter or an mmproj) wins with
  a warning naming the skipped files. Catalog: `qwen3-8b` shortname now
  points at unsloth (full quant family); dflash/dspark spec pairs
  reference the ggml-org block-diffusion drafters. Measured honestly:
  dflash -17% vs dense on prose (BENCHMARK.md) - strictly opt-in.
  Registry pulls also log when the GGUF carries an MTP head (ollama-side
  conversions merge it; `spec = "auto"` then enables draft-mtp).
- **registry.ollama.ai pull lane**: `blazar pull qwen3:0.6b` (or explicit
  `registry.ollama.ai/ns/model:tag[@sha256:...]`) pulls straight from the
  ollama registry - Docker-v2 manifest parsing (tolerating the lying
  `text/plain` content-type), sha256-verified resumable blob downloads via
  307->presigned-Cloudflare-R2 redirects, wildcard redirect allowlist
  (`*.r2.cloudflarestorage.com`, apex excluded), optional
  `BLAZAR_REGISTRY_TOKEN` attached only to the first-party registry host.
  Model + projector layers land as plain GGUF files under the store's
  collision-safe naming; template/params/license/adapter layers are
  skipped with a log line (the GGUF's own template/sampler defaults are
  authoritative in blazar). Digest pins verify the manifest body hash.
  Gateway `/api/pull` and CLI share the same router (`route_pull`).
- **`docs/registry-ollama-pull.md`** - implementation spec for pulling
  directly from registry.ollama.ai (wire protocol live-verified 2026-09-10:
  Docker-v2 manifest envelope, `...ollama.image.*` layers, 307->Cloudflare-R2
  signed blob redirects, no tags/list). Closes the spec half of the
  ecosystem-gravity gap; implementation follows the same security
  discipline as the HF lane (allowlisted redirects, sha256-verified,
  resumable).
- **`cpu_ffn_n` knob** (`--n-cpu-ffn`, global + per-model overlay + `BLAZAR_CPU_FFN_N`):
  dense-model twin of `cpu_moe_n` - keep the first N layers' FFN weights on
  CPU for fine-grained VRAM trading on dense models (0 = off; `Some(0)`
  overlay is an explicit off per the F114 discipline). Emitted only when
  nonzero; registered in the argv spawn groups and fresh-keys surface.
- **Full sampler surface on ollama request options**: `options` now accepts
  every llama-server-native sampler field 1:1 - XTC (`xtc_probability`,
  `xtc_threshold`), `top_n_sigma`, `logit_bias`, the DRY family
  (`dry_multiplier`/`dry_base`/`dry_allowed_length`/`dry_penalty_last_n`/
  `dry_sequence_breakers`, the latter shape-checked as a non-empty string
  array), mirostat (`mirostat`/`mirostat_tau`/`mirostat_eta`),
  dynatemp (`dynatemp_range`/`dynatemp_exponent`), adaptive
  (`adaptive_target`/`adaptive_decay`), the `samplers` chain, and
  `adaptive_p: true` which joins the sampler chain post-pass (so an
  explicit `samplers` list and `adaptive_p` compose regardless of key
  order). Field names verified against the b10896 request schema +
  live /props; unknown keys still 400 listing them.

### Changed
- **CUDA dethrone guard + build advisory**: installing/updating a non-CUDA
  llama.cpp engine on an NVIDIA box no longer auto-DEMOTEs an installed
  CUDA engine (the previous hardware-blind activation silently cost
  ~18% first-token latency on this class of card when a Vulkan engine
  update landed); `blazar engine use <tag>` still switches explicitly.
  NVIDIA + Vulkan-only active + no CUDA engine installed now logs a
  one-time teaching advisory: `blazar engine build cuda` (one-time ~7 min
  in-tree build; upstream ships no Linux CUDA prebuilts).
- **`spec` default is now `"auto"`** (was `"off"`): an opportunistic lane -
  `draft-mtp` when the GGUF ships an MTP head (measured +50% decode),
  the catalog draft pair when pulled, dense-with-teaching-warning when
  the pair is not (auto never refuses a spawn; hard errors belong to the
  explicit typed modes). Target-side verification keeps output
  lossless. Matches ollama's own MTP auto-enable posture; `spec = "off"`
  still forces dense.
- **Spawn capacity now sizes against live free VRAM** (`capacity_bytes`):
  profile math (slot/KV/offload sizing, paged-attn auto-off) previously
  compared against *total* VRAM while the engine's `--fit` refuses to
  shrink an explicit `--gpu-layers` pin - a busy card (fresh probe
  free ≪ total) produced a 999 pin that fit could not correct and the
  child OOM'd. Capacity now means free-when-probed (idle behavior
  unchanged; a zero probe fails open to total).
- **Validation consolidated into `scripts/validate.py`** - the manifest
  registry (command/knob coverage tables, formerly
  `validate_manifests.py`) is merged in as the MANIFEST REGISTRY section;
  `--phase=manifests` echoes registry sanity (81 command paths, 136 knobs,
  21 model-override fields). One validation script, same gates.
- **Benchmarking consolidated into `scripts/bench_matrix.py`** - the single
  entry point. It now also renders the publication-format report (`--md`,
  or `--render-only` to re-render an existing campaign's `cells.jsonl`
  without re-measuring); the internal forensics report stays at
  `<artifacts>/benchmark.md`. Supersedes and removes `bench_compare.py`,
  `bench_engines.py`, and `soak.sh` (the `--soak` flag covers sustained-load
  probing inside the isolated harness).
- **`slots = 0` (new default) is now blazar capacity-aware auto** instead
  of the upstream `-np -1` passthrough: the total `--ctx-size` scales so
  every slot keeps the resolved per-slot context, and the slot count
  clamps to the KV budget (cache-ram under `--kv-unified`), the model's
  trained context, and - on the classic non-unified path - the 85% VRAM
  envelope, capped at 4. Concurrent streams batch on the GPU instead of
  queueing on one slot (measured ~2.5x system throughput at 4 streams;
  single-stream speed unchanged). Pin `slots = 1` for the previous
  single-client behavior. `Profile.ctx` now reports the per-slot context
  (the argv `--ctx-size` is the scaled total).
- `Hardware::total_vram_mib()` counts discrete GPUs only when any exist:
  integrated GPUs report shared system RAM as VRAM, and summing them
  invented capacity (a vulkan census of [iGPU 10 GiB, 8 GiB discrete]
  read as 18 GiB and over-pinned offload decisions). Integrated-only
  boxes keep the integrated sum.
- KV charges for GPU-capacity decisions (co-residency planner, auto
  tensor-split, `Profile.kv_est_bytes`) are now layout-aware: the
  measured 512 MiB working-set floor under `--kv-unified` (the buffer
  lives in the `--cache-ram` system-RAM budget) instead of the full f16
  estimate that read as 2-4x the real VRAM demand.
- The per-request `num_ctx` VRAM preflight and `blazar coreside` use the
  same unified-aware charge (`kv_unified_for`, single decision source
  with profile compilation): legal `num_ctx` bumps on unified spawns no
  longer read as OOM and refuse; `coreside` plans unified models at the
  512 MiB floor instead of deferring them on phantom pressure.
- `adaptive_slots` now defaults to true (sustained concurrency on a
  1-slot model still auto-adopts `-np +1` in memory, cap 4; set
  `adaptive_slots = false` to pin single-slot until asked).
- mistral.rs engines without an explicit `mistralrs_paged_attn` now
  auto-disable paged attention when weights+projector occupy >75% of
  VRAM (upstream's paged-KV pool computes to zero there and the load
  fails with "Num GPU blocks is 0"); a teaching warning explains the
  fallback and the override.
- Gateway hot path parses each JSON request body once (model
  extraction, usage-flag injection, model-id rewrite, single-flight
  stream detection previously re-parsed the same bytes up to 3x), and
  per-request SQLite connections (open + pragmas at ~16 gateway sites)
  are replaced by one lazily-reused connection; `[[keys]]` secret
  comparison is constant-time. No wire behavior changes.

### Removed
- `engine_pin` config key (+ `BLAZAR_ENGINE_PIN` env override): dead
  surface - written and documented but never read since engine pinning
  moved to the engine marker (`blazar engine use <tag>`). Configs
  carrying the key fail fast with a TOML parse error naming it; delete
  the line to migrate.

### Fixed

- Gateway offload under-count (D1): the offload resolver double-charged
  full f16 KV while emitting `--kv-unified` (which hosts KV in the
  cache-ram budget), dropping tight-fit models into the engine's auto
  band and parking layers on the CPU - measured -22% decode. The unified
  branch now pins full offload on an absolute test (resident + 512 MiB
  KV floor + 700 MiB measured spawn overhead <= VRAM).
- `--cache-reuse` is no longer emitted on multimodal spawns (upstream
  silently disables the combination; the dead flag misled profile
  readers).
