# Speech-wave defect register (D1-D6): proof gaps found and closed

Status: CLOSED with evidence (2026-12-02). Every item names the gap as
it stood, the fix, and the receipt. The register was reconstructed from
the surviving scope.json footnote after the original session notes were
lost; each definition was re-verified against the tree before closure.
References cite symbols and repo-relative paths, never line numbers.

| Id | Defect | Close evidence |
|---|---|---|
| D1 | Engine `/tts` passthrough had no committed end-to-end proof | 2 e2e pins |
| D2 | Remote-instructions forwarding was verbatim but unproven | 1 e2e pin |
| D3 | DGL relay against a live diffusion child never exercised | 1 e2e pin |
| D4 | whisper.cpp #4211 burst advisory untested | e2e pin (prior wave) |
| D5 | Denoise warm-up replay dropped the opening | live receipt |
| D6 | `interrupt_response: false` ignored on the mid-turn path | e2e pins + live receipt |

## D1 - engine `/tts` passthrough (llamacpp_tts_lane)

Gap: `blazar_gateway::tts::llamacpp_tts_lane` forwards to the llama.cpp
child's `/tts` route with a validated body and WAV-checked reply, but no
test drove the lane end to end - only unit and teaching-path evidence
stood, and the stub engine had no `/tts` route at all.

Close: `tests/fixtures/stub_llama_server.rs` gained a `/tts` route
replying a minimal valid PCM16 RIFF/WAVE (so the gateway's WAV parse and
peak limiter run their happy path), and
`crates/blazar-gateway/tests/gateway.rs` pins both halves:
`e2e__engine_tts__stub_speech_synthesis_relayed_as_wav` (sidecar-attached
row, 200 `audio/wav` with RIFF/WAVE magic, diag proves the child saw the
input, the @vision `-mm` spawn is exercised) and
`e2e__engine_tts__teaches_stream_instructions_piper_opts_and_missing_sidecar`
(the cheapest-first gate order: stream, piper opts, instructions,
modality, sidecar).

## D2 - remote-instructions recording server

Gap: `split_remote` forwards the `/v1/audio/speech` body VERBATIM to
`name:model` remotes, but no test recorded the forwarded body - the
instructions passthrough claim in the CHANGELOG was unproven.

Close: `e2e__remote_tts__forwards_instructions_and_body_verbatim`
(`crates/blazar-gateway/tests/gateway.rs`) runs a one-shot raw-TCP peer
that captures head+body and asserts: model prefix stripped, `input`
verbatim, `instructions` verbatim, no transfer-encoding, reply bytes
relayed as `audio/wav`.

## D3 - DGL relay against a live diffusion child

Gap: only teaching-refusal tests existed for the DGL routes
(`e2e__images_dgl__teaches_without_a_child_and_validates_ids`); no test
ever held a live SdCpp child and proved the relay, the status
verbatim-passthrough (a 404 on a script name), or the 202 poll_url
rewrite.

Close: `plant_sd_stub` + `plant_sd_model`
(`crates/blazar-gateway/tests/gateway.rs`) plant an sdcpp engine row
(python `sd-server` stub serving the full DGL dialect) and an SDXL-family
model row; `e2e__images_dgl__stub_child_relays_scripts_jobs_and_rewrites_poll_url`
boots the child through the real spawn path via one
`/v1/images/generations` call, then walks scripts list/get (404
verbatim), script save (201), job create (202 with gateway-relative
`poll_url` + added `cancel_url`), job get and cancel.

Dialect note (cost one red run, now pinned): job CREATE relays to the
child's `/sdcpp/v1/dgl/jobs`, but poll/cancel relay to the SHARED
`/sdcpp/v1/jobs/{id}[/cancel]` dialect. A stub child must answer both
trees, and its 202 `poll_url` must use the shared dialect for
`rewrite_dgl_poll_url` to fire; foreign shapes relay verbatim. Production
was internally consistent; the first stub was not.

## D4 - whisper.cpp #4211 advisory (prior wave)

Gap: the gateway names whisper.cpp #4211 (a burst of ~0.1 s segments
under `vad_simple` + `max_len`) in `x-blazar-warnings`, but no test
drove the defective reply shape through the stream.

Close: `crates/blazar-gateway/tests/gateway.rs` plants an HTTP whisper
stub (`plant_http_whisper`) whose reply carries the burst pattern and
pins the advisory (`two_second_wav` fixture feeding the SSE stream).

## D5 - denoise warm-up replay dropped the opening

Gap: the RNNoise-lineage filter's one-off 200 ms warm-up held back the
session's opening audio, and the pre-fix code never replayed it - the
first phrase of a realtime voice session was silently lost.

Close: `warmup_stash` replay in `crates/blazar-gateway/src/realtime.rs`
feeds the held-back opening through the settled filter. Live receipt:
`probe_d5b.py` against a local instance (parakeet STT + qwen3 chat +
piper TTS) - both utterances transcribed, turn 1 opening " The Quick
Brown Fox." delivered, no `response.cancelled`.

## D6 - `interrupt_response: false` ignored mid-turn

Gap: the knob was parsed and honored on the idle path, but
`dispatch_mid_turn`'s VAD barge-in call passed a hardwired `true` - a
session that opted out of interruption still had its turn cancelled at
the post-STT checkpoint, dropping the completed transcript.

Close: `dispatch_mid_turn` gained the `interrupt_response` parameter
threaded from the session config (same plumbing as
`create_response`); the mid-turn emit uses it. Pins:
`realtime__interrupt_response_false__speech_mid_turn_runs_to_done_and_queues`
and `realtime__interrupt_response_default__barge_in_cancels_the_running_turn`
(`crates/blazar-gateway/tests/realtime.rs`), plus the live D5 receipt
(both transcripts, no cancel).

## Evidence index

- Full suite: 3721/3721 passed (three packages, nextest), clippy 0, fmt 0,
  `scripts/engine_coverage.py --check` green.
- Bench: `bench-artifacts/20261202-media-stt/` - speechcpp transcription
  lane, gateway vs direct `speech serve` (paired receipts).
- Live voice-loop: both-utterance transcript receipt (D5/D6).
