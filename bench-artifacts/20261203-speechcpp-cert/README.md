# speech.cpp live capability certification — 2026-12-03

Certifies the speech.cpp lane end-to-end: the lazy, OpenAI-audio-shaped
`speech serve` child Blazar spawns for ASR model classes whisper.cpp cannot
load. The lane previously lacked any live receipt (flag surface stays
disposition-only by design — the serving argv is fixed by the runtime — so
this receipt certifies the capability, not flags).

Environment: RTX 4070 8 GB, Linux. Installed daemon (media-wave build,
`/api/version` `blazar_version` 0.34.3) on `127.0.0.1:11435`; speech.cpp
v0.11.3 engine at `~/.local/share/blazar/engines/v0.11.3/speech`; model
`parakeet-tdt-0.6b-v3-q4_k` (the lane's smallest/default class) from
`~/.local/share/blazar/speech/models`.

## Transcription correctness (TTS→STT roundtrip, main daemon port 11435)

- `POST /v1/audio/speech` `{"model":"en_US-amy-medium","input":"The quick
  brown fox jumps over the lazy dog."}` → HTTP 200, `roundtrip.wav` =
  164,000 bytes, RIFF/WAVE, mono 22.05 kHz 16-bit PCM, 3.718 s (piper lane).
- `POST /v1/audio/transcriptions` multipart `model=parakeet-tdt-0.6b-v3-q4_k`,
  `file=@roundtrip.wav` → HTTP 200 `{"text":"The quick brown fox jumps over
  the lazy dog."}` — exact 44/44-character match with the synthesized input.
- First call (cold, lazy child spawn included): 0.762 s wall. Three warm
  repeats: byte-identical transcript every run — the lane is deterministic
  on this fixture.

## Child lifecycle

- Child argv captured (`ps`), spawned by the first transcription request:
  `~/.local/share/blazar/engines/v0.11.3/speech serve --host 127.0.0.1
  --port 0 ~/.local/share/blazar/speech/models/parakeet-tdt-0.6B-v3-Q4_K.gguf`
  — the fixed serving argv the runtime composes (no CLI knob surface).
- Child PPID equals the daemon PID (parent tie); model files live in the
  speech models dir, which is why `/api/tags` does not list parakeet.

## Performance ladder (2026-12-02, receipts in `bench-artifacts/20261202-media-stt/`)

Gateway vs directly-spawned `speech serve` child, same model + same wav
fixture, `scripts/bench_media.py` (commit c7bed56a), isolated ephemeral
gateway: C=1 p50 155 ms (RTF 18.3), C=2 p50 253 ms (RTF 11.6), C=4
p50 464 ms (RTF 6.4); direct child C=1 p50 127–147 ms (RTF 20–21);
6/6 ok per concurrency, errors 0 everywhere, transcript deterministic
(44 chars) across all runs. Gateway overhead ≈ 10–20 ms at C=1.

## Reproduce

    curl -o roundtrip.wav http://127.0.0.1:11435/v1/audio/speech \
      -H 'content-type: application/json' \
      -d '{"model":"en_US-amy-medium","input":"The quick brown fox jumps over the lazy dog."}'

    curl http://127.0.0.1:11435/v1/audio/transcriptions \
      -F model=parakeet-tdt-0.6b-v3-q4_k \
      -F file=@roundtrip.wav

Artifacts: `roundtrip.wav`, `resp.json` (local; binary not tracked by git).
