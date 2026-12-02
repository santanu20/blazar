# Media and Multimodal Lanes - SOTA Research and Architecture Recommendations

Date: 2026-12-01
Type: research (this document changes no code)
Applies to: ASR (`/v1/audio/transcriptions`, `/v1/audio/translations`), TTS
(`/v1/audio/speech`), Realtime voice (`/v1/realtime`), images (`/v1/images/*`),
video (`/v1/videos*`), multimodal chat input, multimodal embeddings, VoiceTee.

## 0. Verification legend and upstream pins

Every factual claim carries one of two tags:

- `[V]` verified: read in Blazar source, in upstream engine source at the pinned
  revision, in official API documentation, on a model card, or resolved through
  the arXiv API while this document was researched.
- `[U]` unverified: a lead that must be confirmed before any implementation
  depends on it. Section 11 lists every one.

Upstream revisions used as the baseline:

| Component | Revision | Date |
|---|---|---|
| llama.cpp | source `779b413`; releases `b12846`..`b12864` | 2026-11-30 |
| whisper.cpp | `master` (nightly `master-115x`); tag `v1.9.6` | 2026-11-29 / 2026-11-23 |
| stable-diffusion.cpp | `master` | 2026-11-30 |
| vLLM | `main` | 2026-11-30 |
| OpenAI API reference | Realtime, Speech, Transcriptions, Videos | 2026-12-01 |
| Ollama | `docs/api.md` and issue tracker | 2026-12-01 |

## 1. Executive summary

1. Blazar's media surface is already broader than Ollama's. Ollama documents no
   audio, speech or transcription endpoint at all [V], while Blazar ships
   transcriptions, translations, speech, a Realtime WebSocket, Sora-compatible
   video, image edits and upscale, and durable job ledgers. The gap that
   matters is against OpenAI parity and local SOTA, not against Ollama.
2. The three largest experience gaps today: (a) Realtime has no server VAD and
   no barge-in (`"turn_detection": null` is set on purpose,
   `crates/blazar-gateway/src/realtime.rs:1777`); (b) `diarized_json` labels
   stereo channels, not speakers; (c) Piper TTS spawns a new process per
   sentence (about 1 s cold start each) [V].
3. The engines Blazar already ships can do far more than Blazar asks of them.
   whisper.cpp has a streaming-capable VAD API, `--dtw` word timing and
   miniaudio decoding of compressed audio; llama.cpp exposes `/tts` and
   `/v1/audio/speech` with voice-clone knobs Blazar never forwards; sd.cpp
   exposes capability discovery, recipes, a DGL script API, in-place job
   preview frames, and roughly 25 model families Blazar cannot route [V].
4. Recommended architectural spine: a capability-discovered media plane (live
   capability probes plus a hardware-adaptive router) that replaces static
   family gating for routing decisions. It scored highest (7.6/10) of four
   options evaluated (Section 6.7) and is the prerequisite that makes every
   later lane routable without code changes.
5. Roadmap shape: 4 P0 items (truth and guards; additive, low risk), 5 P1 items
   (capability plane, server VAD and barge-in, persistent TTS workers,
   truthful ASR, native audio decode), 2 P2 items (sd.cpp family catch-up,
   video containers/upscale/S2V), 2 P3 items (full-duplex speech-to-speech,
   Realtime MCP and transcription sessions), plus a short backlog.
6. Licensing is a first-class constraint. The best open streaming diarizer
   (Sortformer) is CC-BY-NC-4.0 and Silero VAD's README carries conflicting
   license statements [V]. Permissive defaults exist for every layer: TEN VAD
   (Apache-2.0 with conditions), DeepFilterNet (Apache-2.0/MIT), Parakeet-TDT
   (CC-BY-4.0), Qwen3-ASR and Qwen3-TTS (Apache-2.0), Kokoro (Apache-2.0
   weights) [V].
7. Two platform dependencies stand between Blazar and "any OS": system ffmpeg
   (TTS transcode, optional whisper transcode) and python (Kokoro shim) [V].
   Both can be removed in slices, but there is no pure-Rust H.264 encoder, so
   premium mp4 output stays an optional path.
8. Security: llama.cpp issue #33239 (open, 2026-11-28) reports a potential DoS
   in the multimodal audio path from an uploaded WAV [V]. Blazar forwards
   audio transparently, so a gateway-side audio guard is recommended as P0.
9. Every recommendation carries a benchmark plan following the project's
   benchmarking contract. Items involving large video models need >= 40 GB
   VRAM hardware for receipts (the development GPU has 8 GB) [V].
10. Nothing here changes behavior by itself. All P0 items are additive; every
    refactor item requires golden parity receipts before and after.

## 2. Current state (verified in source)

### 2.1 Inventory

| Module | Path | LoC | Tests | Role |
|---|---|---|---|---|
| images + video gateway | `crates/blazar-gateway/src/images.rs` | 4134 | 43 | OpenAI images dialect, sdcpp native dialect, jobs, video objects |
| ASR gateway | `crates/blazar-gateway/src/whisper.rs` | 2929 | 29 | 4-lane dispatch, diarized_json builder, streaming, async jobs |
| TTS gateway | `crates/blazar-gateway/src/tts.rs` | 2051 | 19 | remote -> engine -> kokoro -> piper dispatch, formats, streaming |
| Realtime | `crates/blazar-gateway/src/realtime.rs` | 2094 | 15 (`tests/realtime.rs`) | WebSocket voice session |
| VoiceTee | `crates/blazar-gateway/src/voice_tee.rs` | 303 | 8 | chat `"voice"` -> reply audio |
| diffusion runtime | `crates/blazar-runtime/src/diffusion.rs` | 2333 | 13 | families, pull plans, sd-server child |
| whisper runtime | `crates/blazar-runtime/src/whisper.rs` | 2260 | 36 | whisper.cpp lazy child, install |
| piper runtime | `crates/blazar-runtime/src/piper.rs` | 1222 | 11 | Piper CLI driver |
| kokoro runtime | `crates/blazar-runtime/src/kokoro.rs` + `engine/kokoro_server.py` | 427 | - | Python shim child, ONNX |
| CLIP embeddings | `crates/blazar-runtime/src/clip.rs` | 580 | 9 | candle CLIP in-process |

Engine kinds (10): LlamaCpp, MistralRs, Sglang, Vllm, SdCpp, Whisper, Piper,
Kokoro, Mlx, OpenAiHost. Whisper, Piper and Kokoro are lazy audio lanes that
serve no model rows [V].

Cargo dependencies relevant here: `candle-core/nn/transformers` 0.11.1,
`image` 0.25.10 (png + jpeg features only). `Cargo.lock` contains none of
`ort`, `symphonia`, `hound`, `opus`, `rubato`, `mp4`, `openh264` [V].
ffmpeg is a system binary spawned for lossy TTS transcode [V].

### 2.2 Audio understanding (ASR)

Routes: `/v1/audio/transcriptions`, `/v1/audio/translations` plus the
`/audio/*` compat pair [V].

Lanes [V]:

1. Remote `name:model` forward.
2. Engine-row lane: a llama.cpp row -> child native `/v1/audio/transcriptions`
   (mtmd audio tower; buffered only; `transcript.text.done` normalized to
   OpenAI `{text}`). Seen live with Voxtral-Mini.
3. Local whisper.cpp lazy child (whisper-server + `ggml-*.bin` from
   ggml-org/whisper.cpp; 33 models tiny..large-v3, `.en`, q5, q8). The
   multipart body is rebuilt from a field whitelist and posted to `/inference`.
4. Teaching 501 when no lane can serve.

Forwarded fields [V]: language, temperature(_inc), prompt, beam_size, best_of,
entropy_thold, logprob_thold, suppress_non_speech/nst, diarize,
no_language_probabilities, the VAD knob set (vad_simple, vad_threshold,
vad_min_speech_duration_ms, vad_min_silence_duration_ms,
vad_max_speech_duration_s, vad_speech_pad_ms, vad_samples_overlap), token
fields. `response_format` supports text, json, verbose_json, srt, vtt [V]
(`whisper.rs:1576-1578`).

- `timestamp_granularities` word|segment -> verbose_json with engine token
  timings folded into `segments[].words` (engine-derived only). `--dtw` is
  never passed to the child [V].
- `diarized_json` is built by the gateway from verbose_json + `diarize=true`;
  the speaker label is the stereo channel index (ch0/ch1; mono -> one speaker).
  It is not speaker diarization [V].
- VAD is Silero inside whisper-server, but the model file must be placed by the
  operator (`whisper_vad_model`); there is no install path [V].
- Streaming is gateway-side: `split_wav` (RIFF/WAVE only) ->
  `WavChunk{bytes, offset_ms}`, window `whisper_stream_chunk_ms` 1000..=120000,
  `MAX_STREAM_CHUNKS = 512`, sequential on one child, SSE `chunk.completed`
  per window + `transcript.completed` [V].
- Async: form field `"async":"true"` -> spawned task + gateway-owned job at
  `/v1/audio/jobs/{id}` (cancel supported; jobs die with the gateway).
  stream + async -> 400; granularities or diarize + stream -> 400 [V].

### 2.3 Speech generation (TTS) and VoiceTee

Dispatch order [V]: remote -> engine lane (model = llama.cpp store row; child
native `/tts`; `voice`, `lang`, `speaker_ref_b64` pass through; buffered
only) -> kokoro (model `kokoro` or a voice id; Python shim child; ONNX loaded
once; RIFF 24 kHz mono 16-bit) -> piper (model = voice id such as
`en_US-amy-medium`; voice-id-shaped store names are refused to avoid
collisions).

Formats [V]: `wav` (buffered default; OpenAI's default is mp3), `pcm`/`pcm16`
(raw s16le streamed sentence by sentence), `mp3`/`opus`/`aac`/`flac` through
system ffmpeg (buffered transcode, or streaming = persistent ffmpeg fed raw
s16le per sentence). ffmpeg absent -> teaching 400.

Perf-relevant facts [V]: Piper is a one-shot CLI spawn per sentence (about 1 s
cold start); first sentence eager, the rest in a spawned task; per-chunk peak
limit (`limit_wav_peak` / `limit_pcm16_peak`, -1 dBFS); channel capacity 4;
mid-stream error = truncated stream + log. `MAX_INPUT_CHARS = 10_000`
(`piper.rs:613`), rejected with "split long documents" (`tts.rs:350`) - there
is no automatic long-form chunking. No SSML or phoneme input. No voice cloning
on piper or kokoro. `speaker_ref_text`, `n_predict` and `raw_prompt` are not
forwarded on the engine lane [V].

Kokoro shim = `crates/blazar-runtime/src/engine/kokoro_server.py` importing
`kokoro_onnx` (the phonemizer lives inside that Python package) [V].

VoiceTee [V]: chat `"voice"` field -> piper reply audio; streamed: audio NDJSON
lines interleaved after each sentence's text deltas; buffered: an `"audio"`
object; text path byte-identical when absent; `degrade`/`degraded` flags.

### 2.4 Realtime voice

`GET /v1/realtime?model=&voice=&stt_model=` -> WebSocket -> `run_session`:
STT (whisper lane) -> chat (OpenAI lane) -> TTS (piper lane), each stage
calling the gateway's own handlers [V].

- Audio: PCM16LE mono 24 kHz only (wrapped to WAV for whisper) [V].
- `"turn_detection": null` on purpose - no server VAD (`realtime.rs:1777`) [V].
- Client events: `input_audio_buffer.append/commit/clear`,
  `session.update` (voice, stt_model, instructions, tools, tool_choice),
  `response.create` (= commit alias), `response.cancel`,
  `conversation.item.create` (text / client function_call / function_call_output).
- Server events: `session.created/updated`,
  `input_audio_transcription.completed/failed`, `response.audio_transcript.delta/done`,
  `response.audio.delta/done`, `response.output_item.added`,
  `response.function_call_arguments.done`, `response.done`,
  `response.cancelled`, `input_audio_buffer.cleared`,
  `conversation.item.created`, `error{type,message}`.
- Semantics: `session.update` applies next turn; `response.cancel` is checked
  between stages, not mid-stage; function-calling loop with a continuation
  turn; context capped at 16 items / 8192 chars; during a turn only cancel,
  append and item.create are accepted; tools capped (32 KiB) [V].
- Not present: g711 input, `input_audio_noise_reduction`, MCP tools,
  truncation configuration, transcription/translation sessions,
  `output_audio_buffer.*` events, image input [V].
- SDKs: Python has `realtime()` / `RealtimeSession`
  (`sdk/python/blazar/__init__.py`); the TypeScript SDK lacks realtime,
  speech, transcribe, image and video clients [V].

### 2.5 Images and video

Engine: sd-server child (stable-diffusion.cpp) [V]. Two dialects: a plain
OpenAI body `{model, prompt, size, steps, n, output_format, output_compression}`
is forwarded byte-identical to the child's compat route; richer bodies (cache
modes, LoRA, sampling subtrees, guidance) are translated to the child's native
async job dialect (`/sdcpp/v1/img_gen`, `/sdcpp/v1/jobs/{id}`) [V].

- Unsupported OpenAI fields (`response_format:"url"`, `moderation`,
  `partial_images`, `background`, `input_fidelity`) -> teaching 400
  (`images.rs:24`, `images.rs:502`) [V].
- `"async":true` -> job handle; `"stream":true` -> SSE progress relay without
  partial images [V].
- Outputs: IMG png/jpeg/webp; VID webm/webp/avi (no mp4) [V].
- Video objects are Sora-compatible: create (queued/in_progress/completed with
  progress), list (limit 10/100), get, delete (= cancel), content (404 until
  completed; 410 if a spilled artifact is gone); durable `JobRow` ledger with
  artifact spill; `media_job_wait_secs` 900 default [V].
- `images_gate` (`images.rs:999`): admits only diffusion component-set rows;
  edits additionally need the vision-encoder companion; the video surface
  requires `family_mode(row.repo) == Vid`, which is a curated static family
  table [V].
- `video_scratch_gate` (`images.rs:267`): submit-time refusal when the measured
  scratch envelope cannot fit the card's free memory; `vram_overcommit`
  request lever plus `BLAZAR_VRAM_OVERCOMMIT=0` central kill switch
  (`images.rs:149`) [V].
- `/v1/images/upscale` (`images.rs:2860`): standalone ESRGAN upscale, sync, no
  diffusion model load, weights from the engine's `--hires-upscalers-dir`
  (upstream PR2026, sd-server master-929+) [V].
- Families [V]: image - Qwen-Image-2.1, Qwen-Image(-Edit), FLUX.1, Z-Image,
  FLUX.2-dev, stable-diffusion-v1 (+SDXL/SSD-1B/Vega), iris, lens, Fibo 2.0,
  Ming-Image 0.1 Design, HiDream-O1, PixArt-XL, Anima, boogu, ERNIE-Image,
  LongCat, mage-flow, MiniT2I, Ovis, Z-Image L2P, lingbot; video - Wan 2.1
  (Comfy-Org repackaged), Wan 2.2 TI2V-5B, Wan 2.2 T2V-A14B, MiniMax-H3
  (video + stereo audio), LTX-2.3 (audio + video) and two smaller stacks.
- `standalone_file_plan` picks ONE file; shard SETS are unsupported, which
  blocks models shipped as multi-shard safetensors (for example the Wan 2.2
  S2V DiT, 4 shards, about 32.6 GB) [V].
- Wan 2.2 S2V (audio-conditioned video) exists only as a blueprint
  (`docs/research/2026-10-31-wan22-s2v-blueprint.md`); `ref_audios` is already
  gated in the request schema [V].
- The supervisor has no media scheduling functions; `/api/fit` reports
  `media_jobs` contention [V]. An open question in `MEMORY.md` notes that
  media lanes still return untyped/generic supervision statuses [V].

### 2.6 Multimodal chat input and embeddings

`body_needs_vision` (`crates/blazar-gateway/src/proxy.rs:341`) detects content
parts `image*`/`video*`/`input_audio`/`audio`, keys `image_url`/`video_url`/
`input_video`/`input_audio`, Responses `function_call_output.output[]`
`input_image`, embeddings content arrays, Ollama `messages[].images`, Anthropic
audio blocks; admission spawns the child WITH the mmproj projector, else
`VISION_PROJECTOR_MISSING` teaching error [V]. The gateway is a transparent
passthrough of base64/data URIs/URLs.

Embeddings: candle CLIP in-process for `CLIPModel` rows; VLM/mmproj rows via
llama-server; text via text lane [V].

## 3. Engine capability left on the table

### 3.1 llama.cpp (`779b413`, releases `b12846`..`b12864`)

| Capability | [V] detail | Blazar today |
|---|---|---|
| `POST /tts` | raw audio bytes (`audio/wav` default), buffered; params `raw_prompt`, `voice` (from `GET /props` `voices`), `speaker_ref_b64` (or multipart `speaker_ref=@file.wav`), `speaker_ref_text` (Fish Audio S2 Pro, Qwen3-TTS), `n_predict` (max audio frames, default 512); README: "highly recommended to always provide a speaker reference voice" | engine lane buffered; forwards `voice`, `lang`, `speaker_ref_b64` only |
| `POST /v1/audio/speech` | alias route, proxied through the models sub-router | not used |
| `GET /props` | `voices`, modalities (`audio` = can generate speech) | not probed |
| `--tts-lang`, `--tts-voice` | ISO 639-1 language, model-dependent voice | `lang` forwarded per request |
| `/v1/audio/transcriptions` | mtmd audio tower (Qwen3-ASR, Voxtral, Qwen2-Audio, SeaLLM-Audio, Qwen2.5/3-Omni) | used (buffered) |
| mtmd video templates | `DEFAULT`, `LFM3`, `LFM3_OMNI` (soundtrack per frame group), `QWEN3VL` | passthrough; no soundtrack-aware routing |
| Audio-tower models | Qwen3-ASR 0.6B/1.7B GGUF, Qwen3-Omni 30B-A3B, Qwen2.5-Omni 3B/7B, SmolVLM2 (video) | routable if a row exists; not capability-aware |
| Release `b12864` | "common: fix Qwen3-ASR transcription context placement (#33075)" | - |
| Open issues | #33239 WAV DoS in multimodal audio path; #31792 FR video-with-audio; #31796 Qwen2.5-Omni 30 s padding; #32050 Qwen3-TTS nondeterminism (Vulkan); #31436 LFM3-Audio realtime glitches | no guards or pins |

### 3.2 whisper.cpp (`master`, `v1.9.6`)

| Capability | [V] detail | Blazar today |
|---|---|---|
| Streaming VAD API | `whisper_vad_context`, `whisper_vad_detect_speech_no_reset` ("use for streaming"), `whisper_vad_reset_state`, `whisper_vad_probs`, `whisper_vad_segments_from_probs`; token timings mapped to the original timeline when VAD is on | fixed-window WAV chunking in the gateway |
| `--dtw MODEL` | token-level timestamps | never passed |
| `--convert` | ffmpeg transcode for files (`ffmpeg -ar 16000 -ac <1 or 2> -c:a pcm_s16le`) | not used |
| miniaudio decode | `read_audio_data` decodes in-memory or file audio (wav/mp3/flac/ogg via miniaudio and stb_vorbis), falls back to `ffmpeg_decode_audio` | gateway has no decode; passes bytes |
| VAD defaults | threshold 0.5, min speech 250 ms, min silence 100 ms, pad 30 ms, overlap 0.10 | forwarded per request |
| Parakeet example | `parakeet-cli` runs Parakeet-TDT v3 (`ggml-parakeet-tdt-0.6b-v3-f16.bin`); server-side Parakeet support is [U] | none |
| `stream` example | `whisper-stream --step 500 --length 5000`; `--step 0` sliding-window energy VAD | none |
| Open bugs to pin | #4191 segfault with `--vad` + verbose_json when no speech; #4211 VAD + `--max-len` segments collapse to 0.1 s; #4046 token timestamps in VAD timeline; #3951 streaming VAD degrades short phrases | no pins |

### 3.3 stable-diffusion.cpp (`master`)

| Capability | [V] detail | Blazar today |
|---|---|---|
| `GET /sdcpp/v1/capabilities` | reports `generation_features`, `effective_features` | static family table |
| `GET /sdcpp/v1/recipes`, `/model-files`, `/models/status`, `POST /models/refresh` | model catalog and recipes | unused |
| `/sdapi/v1/*` discovery | `samplers`, `schedulers`, `upscalers`, `latent-upscale-modes`, `loras`, `options`, `progress` | unused |
| DGL editor API | `GET /sdcpp/v1/dgl/scripts`, `GET/POST /sdcpp/v1/dgl/script`, `POST /sdcpp/v1/jobs` (202 + poll URL); `sd-cli -M dgl --script file.dgl` | unused |
| Job preview | `/sdcpp/v1/jobs/{id}` preview frame updated in place while sampling | SSE progress relay without previews |
| Native inputs | `mask_image`, `ref_images`, `end_image`, `control_frames`, `ref_videos`, `ref_audios`, `ref_video_audios` | subset gated structurally |
| Hires | `hires.upscaler` (Lanczos/Nearest/Latent*, model-backed from `--hires-upscalers-dir`), `hires.custom_sigmas`, `hires.denoising_strength` | ESRGAN endpoint only |
| Result MIME allow-list | `image/png`, `video/webm`, `video/x-msvideo` (viewer also sniffs webp/mp4) | webm/webp/avi |
| Families not routable | HunyuanVideo 1.5, LTX-2.5, FLUX.3 Klein, MOSS-Image, MiniMax-H3-Image, P-H3, Chroma (+Radiance), Kontext, Krea2, Ideogram4, LLaDA-Image, SD3/3.5, AnimateDiff, PhotoMaker, IP-Adapter, PuLID, PID, Sensenova-U1, Sefi | absent from FAMILIES |
| Video upscale (DGL, experimental) | SeedVR2 (3B, frame windows 4n+1, retains source audio), RelayVSR (x2/x4 int8) | none |
| Audio plumbing | `SDAudio`, `audio_vae_path`, `audio_encoder_path`, `retain_result_audio`; webm encoding is silent; AVI carries up to 64 MiB PCM | joint audio families served as silent webm |
| Open issue #2233 | webm audio-video outputs mux raw PCM that WebM players drop | unresolved upstream |

### 3.4 vLLM (`main`) and Ollama

- vLLM has a transcription router (`vllm/entrypoints/speech_to_text/`),
  `run_batch.py`, and a disaggregated-encoder doc; it has NO TTS endpoint
  [V]. Production TTS for Fish Speech and IndexTTS is recommended on
  SGLang-Omni / vLLM-Omni [V]. Blazar's vLLM lane parity is therefore correct
  for TTS; transcription could be routed to the vLLM lane when the model row
  is a vLLM ASR model (whisper.py, voxtral.py, funasr.py exist upstream) [U:
  Blazar-side routing not inspected].
- Ollama: `docs/api.md` documents only completion/chat "(with images)" for
  media [V]. See Appendix A for complaint themes.

## 4. Local SOTA landscape (with licenses)

### 4.1 ASR

| Model | License | Why it matters | Runtime | [V]/[U] |
|---|---|---|---|---|
| Parakeet-TDT-0.6B-v3 | CC-BY-4.0 | FastConformer-TDT, multilingual, 3 h audio with local attention; streaming script in NeMo | GGUF (`q8_0`) via NVIDIA NeMo-Speech.cpp; `parakeet-cli` f16 bin in whisper.cpp | V; whisper-server support U |
| Qwen3-ASR 0.6B/1.7B | Apache-2.0 | speech/music/song recognition, language ID, timestamp prediction; vLLM streaming inference section | llama.cpp GGUF (Blazar already routes it) | V |
| Qwen3-ForcedAligner-0.6B | Apache-2.0 (family) | forced alignment for word timestamps | transformers/vLLM [U] | U for Blazar runtime |
| Voxtral-Mini-3B-2507 | not captured | transcription, translation, audio understanding | llama.cpp lane (seen live) | license U |
| SenseVoiceSmall | code MIT; weights license not captured | non-autoregressive low latency; zh/yue/en/ja/ko, LID, emotion, audio-event tags; `runtime/llama.cpp` dir in repo; arXiv 2407.04051 | llama.cpp [U] | V except weight license |
| Moonshine Voice | MIT (code and models) | very low latency STT, intent, TTS; one library across Python, WASM, iOS, Android, macOS, Linux, Windows, Raspberry Pi | own runtime | V |
| VibeVoice-ASR | MIT | BitNet 1.58 GB, RTF < 1 on 3+ CPU threads, no GPU; streaming variant emits text per chunk; arXiv 2609.02812 | VibeASR.cpp | V |
| Kyutai DSM STT | Apache-2.0/MIT | stt-1b-en_fr 0.5 s delay with semantic VAD and word timestamps; 64 concurrent streams at RTF 3x | MLX + Python; C++ [U] | V; native runtime U |
| Step-Audio-2-mini | Apache-2.0 | 8B audio LLM | llama.cpp quants | V |

### 4.2 VAD, denoise, diarization

| Component | License | Facts | Runtime |
|---|---|---|---|
| Silero VAD | conflict: badge CC BY-NC 4.0 vs blurb MIT [V] | < 1 ms per 30 ms chunk single thread; ONNX 4-5x faster; 8/16 kHz | ggml in whisper.cpp; ONNX |
| TEN VAD | Apache-2.0 with additional conditions | RTF 0.0136-0.016 on desktop CPUs (Silero 0.0127); 306 KB lib; WASM/Android/iOS/Web | C, Python + ONNX |
| DeepFilterNet | Apache-2.0 + MIT | Rust `libDF`; `deep-filter` binary without Python; LADSPA plugin for real-time mic denoise; arXiv 2305.08227, 2205.05474, 2110.05588 | Rust, Linux/macOS/Windows |
| diar_sortformer_4spk-v1 | CC-BY-NC-4.0 | 123M, streaming-capable E2E speaker diarization; arXiv 2409.06656; newer "Nemotron 3 Diarization" linked | NeMo / ONNX [U] |
| pyannote-audio | code MIT; weights gated | streaming VAD, segmentation | Python |
| whisper.cpp VAD | MIT (project) | `whisper_vad_detect_speech_no_reset`, `whisper_vad_reset_state`; open bugs #4191 #4211 #4046 #3951 | embedded |

### 4.3 TTS and omni speech

| Model | License | Facts | Runtime |
|---|---|---|---|
| Qwen3-TTS 0.6B/1.7B | Apache-2.0 | streaming generation, free-form voice design, voice cloning; 12 Hz tokenizer | llama.cpp `/tts` (GGUF), vLLM |
| Kokoro-82M | Apache-2.0 weights | 82M params | ONNX (Blazar shim) |
| Fish Speech S2-Pro 4B / Drama 3 35B-A3B | FISH AUDIO COMMUNITY LICENSE | streaming RTF 0.195 on H200, about 100 ms first audio; S2 Pro runs in llama.cpp per README; arXiv 2610.18010 | llama.cpp `/tts` |
| VibeVoice (Realtime-0.5B) | MIT | experimental realtime, 9 languages; vLLM plugin | vLLM |
| Kyutai DSM TTS | Apache-2.0/MIT | same family as the STT models | MLX |
| Moshi | Apache-2.0/MIT | Mimi streaming codec, 7B temporal transformer, theoretical latency 160 ms (80 ms frame + 80 ms), full-duplex; MLX implementation; int4/int8/bf16 | MLX; GGUF runtime [U] |
| Orpheus 3B | HF gated | "real-time streaming" | llama.cpp (FR #12476 open) |
| IndexTTS-2.5 | bilibili Model Use License | duration control 0.5x-2x, pinyin/phoneme control | vLLM recipes |
| Chatterbox | MIT; repo archived | Turbo 350M low-latency English | Python |
| Qwen3-Omni 30B-A3B | Apache-2.0 | text/audio/image/video in, real-time speech out; SGLang-Omni cookbook (`sgl-omni serve ... --text-only`, 12.5 Hz talker codebooks, 24 kHz Code2Wav) | vLLM / SGLang-Omni; llama.cpp speech output [U] |
| ACE-Step 3.5B | Apache-2.0 (repo) | music generation; RTF tables on RTX 4090 / M2 Max | Python |
| Haru-4B | Apache-2.0 (blog claim) | full-duplex speech-to-speech, 9 languages, about 12 GB | [U] |

### 4.4 Video and audio-video generation

| Model | License | Facts | Engine |
|---|---|---|---|
| LTX-2.5 | repo Apache-2.0 | 22B distilled transformer bf16 + gemma4-12b text encoder + video VAE + audio VAE; joint audio+video; LoRA trainer | sd.cpp `ltx2` |
| HunyuanVideo-1.5 | not captured | 8.3B DiT + 3D causal VAE (16x spatial, 4x temporal); consumer GPUs; prompt rewrite via a vLLM-compatible API | sd.cpp `hunyuan_video` |
| MiniMax-H3 | (Comfy-Org weights; GGUF pruned Q4_K_M) | joint video + STEREO audio; T2VA and Ref2VA; 4-step HyperFlow Flash adapter | sd.cpp (Blazar has it) |
| Ovi | Apache-2.0 | 11B (5B audio branch + video); text or text+image conditioning; joint AV | ComfyUI-class [U] |
| InfiniteTalk | Apache-2.0 (models) | Wan2.1-I2V-14B-480P + wav2vec2; single/multi-stream audio; 8-step distillation; unlimited length | ComfyUI-class [U] |
| FantasyTalking | Apache-2.0 | Wan2.1-I2V-14B-720P talking video (ACM MM 2025) | ComfyUI-class [U] |
| FramePack | Apache-2.0 | next-frame prediction; 1 min 30 fps with a 13B model on a 6 GB laptop GPU | Python |
| SeedVR2 / RelayVSR | (sd.cpp docs) | video upscale; SeedVR2 3B with 4n+1 frame windows, keeps source audio | sd.cpp DGL (experimental) |
| Wan 2.2 S2V | Apache-2.0 (family) | audio-conditioned video; 4-shard DiT about 32.6 GB | sd.cpp; Blazar blueprint only |

## 5. Gap analysis

Severity: H = breaks a primary OpenAI-compatible workflow or a core promise;
M = notable feature or quality gap; L = polish.

### 5.1 Realtime voice

| # | Capability | OpenAI reference [V] | Local SOTA | Blazar today [V] | Gap |
|---|---|---|---|---|---|
| R1 | Server VAD | `server_vad`: threshold, prefix_padding_ms, silence_duration_ms, create_response, idle_timeout_ms 5000-30000 (`input_audio_buffer.timeout_triggered`), interrupt_response | whisper.cpp streaming VAD API; TEN VAD; Silero | `turn_detection: null` (client commits manually) | H |
| R2 | Semantic end-of-turn | `eagerness`, `interrupt_response` on semantic VAD (per LiveKit docs) | LiveKit turn detector model; Kyutai DSM semantic VAD | none | M |
| R3 | Input formats | pcm16, g711_ulaw, g711_alaw | g711 codecs trivial; opus for WebRTC transport | PCM16LE mono 24 kHz only | H |
| R4 | Noise reduction | `input_audio_noise_reduction` near_field/far_field | DeepFilterNet (Apache-2.0/MIT, Rust) | none | M |
| R5 | Tools | function + MCP (`mcp_list_tools.*`) | - | function only | M |
| R6 | Output buffer | `output_audio_buffer.clear` -> `output_audio_buffer.cleared` | - | none | M |
| R7 | Session types | transcription sessions, translation sessions | Qwen3-ASR (LID, timestamps), Voxtral translation | none | M |
| R8 | Context control | truncation `auto`/`disabled`/retention ratio | - | fixed 16 items / 8192 chars | M |
| R9 | Cancellation | `response.cancel` mid-response | - | between stages only | M |
| R10 | Incremental STT | `conversation.item.input_audio_transcription.completed` with usage; logprobs option | streaming VAD + incremental decode | buffered whisper per commit, no partials | H |
| R11 | Speech-to-speech | n/a | Moshi (full-duplex, 160 ms), Kyutai DSM (0.5 s), Qwen3-Omni (realtime speech out), Haru-4B | cascaded STT -> chat -> TTS | H (cutting edge) |
| R12 | SDK coverage | official SDKs all languages | - | Python only; TypeScript lacks realtime | M |

### 5.2 ASR

| # | Capability | OpenAI [V] | Local SOTA | Blazar today [V] | Gap |
|---|---|---|---|---|---|
| A1 | Streaming events | `stream=true` -> `transcript.text.delta` (with `segment_id`) and `transcript.text.segment` | whisper.cpp streaming VAD; Kyutai DSM | SSE per fixed WAV window; WAV-only input on the streaming path | H |
| A2 | Diarization | `diarized_json` with real speakers, `known_speaker_names[]`, `known_speaker_references[]`, `chunking_strategy` | Sortformer (CC-BY-NC), pyannote (gated) | speaker = stereo channel index | H (truthfulness) |
| A3 | Word timestamps | `verbose_json.words` | whisper.cpp `--dtw`; Qwen3-ForcedAligner | engine-derived only; `--dtw` never passed | M |
| A4 | Compressed input | common browser/telephony formats [U: exact list] | whisper.cpp miniaudio; llama.cpp decoder [U] | gateway performs no decode; engines decode what they can | M |
| A5 | Model breadth | whisper-1, gpt-transcribe family | Parakeet-TDT (fastest multilingual), Qwen3-ASR, SenseVoice, Moonshine, VibeVoice-ASR (CPU RTF < 1), Kyutai DSM | whisper.cpp (33 models) + any llama.cpp audio model | M |
| A6 | VAD model install | - | Silero ggml shipped in whisper.cpp releases [U: asset name] | operator must place `whisper_vad_model` | M |
| A7 | Upstream bug guards | - | whisper.cpp #4191 #4211 #4046 #3951 | no pins; a child segfault surfaces as an untyped fault | M |
| A8 | Translation | `translations` endpoint | Voxtral translation; whisper `--translate` | supported (forwarded) | ok |

### 5.3 TTS

| # | Capability | OpenAI [V] | Local SOTA | Blazar today [V] | Gap |
|---|---|---|---|---|---|
| T1 | Time to first byte | streaming audio by default | Qwen3-TTS streaming; Fish S2 Pro RTF 0.195 | Piper: process spawn per sentence (about 1 s); engine lane buffered (upstream limit) | H |
| T2 | Default format | mp3 | - | wav (documented deviation) | L (decision) |
| T3 | Steerability | `instructions` | Qwen3-TTS voice design; llama.cpp `raw_prompt` | none | M |
| T4 | Voice cloning | voices fixed set | llama.cpp `speaker_ref_b64` + `speaker_ref_text` | `speaker_ref_b64` only; `speaker_ref_text`, `n_predict`, `raw_prompt` not forwarded; none on piper/kokoro | M |
| T5 | Streaming API shape | `stream_format` sse/audio | - | raw audio bytes only | L |
| T6 | Long-form | input limit with clear error [U: value] | - | 10 000 chars hard stop, no auto-chunking | M |
| T7 | Expressiveness | - | IndexTTS duration/phoneme control | no SSML/phoneme input | M (backlog) |
| T8 | Platform deps | - | - | system ffmpeg for mp3/opus/aac/flac; Python for Kokoro | H (any-OS promise) |
| T9 | Speed range | 0.25-4.0 | - | `speed` -> inverse length scale [U: range enforcement] | L |

### 5.4 Images and video

| # | Capability | OpenAI [V] | Engine (sd.cpp) [V] | Blazar today [V] | Gap |
|---|---|---|---|---|---|
| I1 | Capability discovery | - | `/sdcpp/v1/capabilities`, recipes, sdapi discovery | static FAMILIES + `images_gate` | H (architecture) |
| I2 | Family coverage | gpt-image class | ~25 additional families | 20 image + 6 video families | M |
| I3 | Streaming previews | `partial_images` | in-place job preview frame | teaching 400; progress relay only | M |
| I4 | Video container | mp4 (sora-2, sora-2-pro; up to 20 s; 480p/720p) | webm, avi (+ webp) | webm/webp/avi, no mp4 | H (UX) |
| I5 | Joint audio delivery | - | AVI carries PCM; webm broken (#2233) | served as produced | H |
| I6 | Shard-set pulls | - | multi-file component sets | single-file plans only | H (blocks S2V and others) |
| I7 | Video upscale | - | SeedVR2, RelayVSR (DGL) | ESRGAN image upscale only | M |
| I8 | Hires / face / identity | - | hires upscale modes, adetailer, IP-Adapter, PuLID, PhotoMaker | none | M |
| I9 | Workflow surface | - | DGL script API + editor | none | M (differentiator) |
| I10 | Audio-conditioned / talking video | - | Wan 2.2 S2V, InfiniteTalk, FantasyTalking | blueprint only | M |
| I11 | Edits fields | mask, input_fidelity, background, moderation | mask_image, end_image, control_frames | teaching 400 for several | L |

### 5.5 Multimodal input, embeddings, infrastructure

| # | Capability | SOTA | Blazar today [V] | Gap |
|---|---|---|---|---|
| M1 | Video with soundtrack understanding | mtmd `LFM3_OMNI`/`QWEN3VL` templates; Qwen3-Omni | passthrough, no soundtrack-aware admission | L (upstream-bound) |
| M2 | Audio/video embeddings | Qwen3-Omni, Voxtral, audio embedders [U] | CLIP image + VLM text-content | backlog |
| M3 | Media scheduling | - | no scheduler functions for media; `media_jobs` only reported in `/api/fit` | M |
| M4 | Supervision statuses | - | untyped on media lanes (open question) | M |
| M5 | Audio input safety | - | transparent passthrough; llama.cpp #33239 open | H (security) |
| M6 | SDK coverage | - | TypeScript lacks speech/transcribe/image/video/realtime | M |

## 6. Target architecture

### 6.1 Overview

```
                       OpenAI-compatible surfaces (REST / SSE / WebSocket)
         /v1/audio/*  /v1/images/*  /v1/videos*  /v1/realtime  chat (VoiceTee, mm input)
                                                 |
                                                 v
                       +--------------------------------------------------+
                       | MEDIA GATEWAY (guards)                           |
                       | feature validation against capabilities,         |
                       | audio and container sanity,                      |
                       | size and time budgets                            |
                       +--------------------------------------------------+
                                                 |
                                                 v
                       +--------------------------------------------------+
                       | CAPABILITY PLANE + ROUTER                        |
                       | predicted: store / GGUF metadata at admission    |
                       | confirmed: live probe at child boot              |
                       | order: constraints > quality tier                |
                       |        > free VRAM > queue depth                 |
                       +--------------------------------------------------+
                                                 |
                                                 v
                       +--------------------------------------------------+
                       | SUPERVISOR + MEDIA SCHEDULER                     |
                       | typed faults, VRAM census, queue depth,          |
                       | job ledger, QoS tiers                            |
                       +--------------------------------------------------+
                                                 |
          +-------------------+------------------+------------------+-------------------+
          v                   v                  v                  v                   v
+-------------------+ +----------------+ +----------------+ +----------------+ +-----------------+
| ASR lanes         | | TTS lanes      | | Realtime voice | | Image / video  | | A/V I/O layer   |
| whisper.cpp       | | piper worker   | | pipeline       | | sd.cpp child   | | decode, codecs, |
| llama.cpp audio   | | kokoro worker  | | VAD -> STT ->  | | (capabilities, | | wav/pcm writers |
| opt-in:           | | llama.cpp /tts | | chat -> TTS    | | recipes, DGL,  | | mux / demux     |
| diarizer, aligner | | (buffered)     | | cancel tokens, | | previews)      | | (ffmpeg opt.)   |
|                   | |                | | barge-in       | |                | |                 |
+-------------------+ +----------------+ +----------------+ +----------------+ +-----------------+
```

### 6.2 Media capability plane and router (spine)

Two-tier capability model, because Blazar children are lazy and a live probe
is only possible after boot:

1. Predicted capability (admission time): derived from the model row and
   file metadata (GGUF metadata modality/arch, component-set layout, repo
   identity). Answers "can this lane ever do X?" before a spawn.
2. Confirmed capability (boot time): live probe - llama.cpp `GET /props`
   (voices, modalities), sd.cpp `GET /sdcpp/v1/capabilities`
   (`generation_features`, `effective_features`), whisper.cpp argv flags and
   model kind. Disagreement between predicted and confirmed is an observable
   event (log + typed status), never a silent reroute.

Router decision, in order (no weighted scoring engine until benchmarks
justify one):

1. Hard constraints: requested features must be a subset of confirmed (or
   predicted) capabilities; codecs and surfaces must match; otherwise a
   teaching 400 that names the unsupported feature and the closest supported
   path.
2. Quality tier: operator-declared or model-derived tier per lane.
3. Free VRAM: existing `video_scratch_gate` census and the runtime spawn
   heuristic.
4. Queue depth: per-lane in-flight count from the scheduler.

`FAMILIES` and `standalone_file_plan` stay as install/pull provenance (repo
-> file plan). The capability plane replaces only the routing decision, so
nothing is deleted.

### 6.3 Streaming voice pipeline (Realtime)

- Turn detection: `server_vad` with threshold, prefix_padding_ms,
  silence_duration_ms, idle_timeout_ms, create_response, interrupt_response.
  VAD runs in the gateway process (engine ggml VAD through the whisper child
  where available; otherwise an in-process VAD). Semantic end-of-turn is a
  later option behind a model gate.
- Incremental STT: VAD-segmented decode instead of buffered commit; partial
  transcripts emitted as `conversation.item.input_audio_transcription.*`.
- Barge-in: a cancellation token per response, checked per audio chunk on
  streaming lanes (piper/kokoro/pcm) and at utterance boundaries on the
  buffered llama.cpp `/tts` lane. `/v1/audio/capabilities` and
  `session.created` advertise the granularity per lane.
- Input: pcm16 (24 kHz mono), g711_ulaw, g711_alaw; opus as a Blazar
  extension (not an OpenAI format). Optional noise reduction (near/far field)
  mapped onto DeepFilterNet's Rust library.
- Output buffer: `output_audio_buffer.clear` -> `output_audio_buffer.cleared`.
- Context: truncation policy (`auto`/`disabled`/retention ratio) replacing the
  fixed 16-item cap, with the current cap kept as the default.

### 6.4 Truthful ASR pipeline

- `diarization_mode` metadata on every `diarized_json` response: `channel`
  (today's behavior, preserved) or `speaker` (real diarization, opt-in,
  license-gated).
- Word timing: `--dtw` on the whisper.cpp lane; forced alignment as an
  opt-in second pass for engine-row lanes.
- Streaming: `transcript.text.delta` / `transcript.text.segment` events with
  `segment_id` for the buffered-ASR `stream=true` path, produced by VAD-aware
  segmentation rather than fixed windows.
- Guards: audio header sanity (declared vs actual sizes), max upload bytes,
  decode time budget; pins for whisper.cpp #4191, #4211, #4046.

### 6.5 A/V I/O layer (thin slice first)

Phase 1: decode (wav/mp3/flac/ogg, m4a/webm where the chosen crate supports
them), g711 codecs, wav/pcm writers, AVI demux, WebM/MP4 muxing of
engine-encoded tracks. Resampling stays with the engine until Realtime needs
it. Phase 2 (optional): in-process Kokoro ONNX, gated on a Rust phonemizer
(the Python `kokoro_onnx` package owns phonemization today). ffmpeg remains an
optional, engine-provided binary (`video_ffmpeg_dir` exists) for H.264/AAC.

mp4 decision (three options, license verification required for each):

| Option | Gives | Cost |
|---|---|---|
| Engine-encoded VP9/AV1 in WebM | playable video, no new deps | not an mp4 file; some players/clients expect mp4 |
| MP4 container with engine-encoded video + Opus/PCM audio | mp4 file without an H.264 encoder | audio playback varies by player [U] |
| MP4 with H.264 via optional ffmpeg or an OpenH264 binding | broadest compatibility | platform dependency or a new native crate with patent/license review [U] |

### 6.6 Supervision, scheduling, safety

- Typed fault enums for tts/whisper/images lanes (same shape the chat lanes
  received in C2), with child death mapped to a typed 5xx plus a recovery
  hint instead of a hang.
- A media scheduler owning per-lane concurrency, VRAM census, queue depth and
  job-ledger interaction, consumed by the router and reported by `/api/fit`.
- Audio and container guards in front of every proxying lane (Section 6.4),
  covering the open llama.cpp #33239 report.

### 6.7 Options evaluated

| Branch | Feasibility | Completeness | Coherence | Risk | Score | Verdict |
|---|---|---|---|---|---|---|
| A. Capability-discovered media plane + router | 7 | 9 | 9 | 5 | 7.60 | spine (chosen) |
| B. Streaming-first voice pipeline | 5 | 9 | 8 | 6 | 6.55 | pursue on top of A |
| C. Full native A/V I/O crate | 4 | 6 | 7 | 6 | 5.25 | thin slice first |
| D. Truthful ASR pipeline | 6 | 7 | 8 | 4 | 6.75 | pursue on top of A |

Divergence from upstream engines: engines stay opaque children; Blazar derives
truth from their capability endpoints and adds the quality/perf-aware routing,
guards and supervision layer that none of the engines expose themselves.

## 7. Roadmap

Each item lists the surfaces it must reach (the integration contract for
implementation), acceptance criteria, benchmark plan and license notes. Every
refactor item requires pin tests first and golden parity receipts.

### P0 - truth and guards (additive, low risk)

| ID | Item | Surfaces | Acceptance | Benchmark | License |
|---|---|---|---|---|---|
| P0-1 | Truthful capability advertisement + `diarization_mode` | `whisper.rs` diarized builder; `/v1/audio/capabilities`, `/v1/images/capabilities`, `/v1/videos/capabilities`; API spec doc | every `diarized_json` carries `diarization_mode`; capabilities endpoints list deviations (wav default, no server VAD, formats) | contract test + golden JSON | none |
| P0-2 | Typed supervision statuses for media lanes | supervisor; fault paths in `images.rs`, `whisper.rs`, `tts.rs`; `/api/fit` | typed fault enums per lane; child death -> typed 5xx with recovery hint; closes the open `MEMORY.md` question | fault-injection test per lane | none |
| P0-3 | Audio input guards | proxy admission for audio parts; `whisper.rs` upload path; `tts.rs` engine lane | RIFF header sanity, max bytes, decode time budget; pins for whisper.cpp #4191/#4211/#4046 | guard overhead < 1 ms p99; fuzz corpus passes | none |
| P0-4 | VAD model install for the whisper.cpp lane | `runtime/whisper.rs` install plan; `whisper.rs` VAD knobs | VAD knobs work without an operator-placed `whisper_vad_model`; asset name verified against the pinned release | long-audio RTF + WER with and without VAD | Silero license conflict: install only after the license file is verified; otherwise document as opt-in |

### P1 - experience and perf

| ID | Item | Surfaces | Acceptance | Benchmark | License |
|---|---|---|---|---|---|
| P1-1 | Media capability plane + router (minimal slice) | new runtime capability module; `images_gate` -> router; `whisper.rs`/`tts.rs` dispatch; capabilities endpoints; `/api/fit` | routing from predicted + confirmed capabilities, then quality tier, free VRAM, queue depth; unknown features -> teaching 400; golden receipts prove byte-identical forwards on unchanged paths | direct engine vs Blazar -> same engine at C=1,2,4,8; routing decision < 1 ms p99 | none |
| P1-2 | Realtime server VAD + barge-in + input parity | `realtime.rs`; `session.update` schema; Python and TypeScript SDK clients | `server_vad` params, idle timeout, interrupt_response honored per audio chunk on streaming lanes; pcm16/g711_ulaw/g711_alaw input; `output_audio_buffer.*`; `response.cancel` mid-stage; opus as documented extension | end-of-speech -> first audio byte p50/p95/p99; barge-in stop latency | VAD: TEN VAD (Apache-2.0 with conditions) or engine ggml |
| P1-3 | Noise reduction | `realtime.rs`; optional native dep | near_field/far_field mapped onto DeepFilterNet | latency added per 20 ms frame; quality proxy on noisy set | DeepFilterNet Apache-2.0/MIT (dependency gate) |
| P1-4 | Persistent TTS workers | `runtime/piper.rs`, `runtime/kokoro.rs`, `gateway/tts.rs` | no per-sentence process spawn on piper or kokoro lanes; worker restart on crash; shutdown drains | TTFB p50/p95 at C=1..8 direct vs Blazar; cold start | none |
| P1-5 | Full `/tts` knob passthrough + steerability | `tts.rs` engine lane | forward `speaker_ref_text`, `n_predict`, `raw_prompt`; map OpenAI `instructions` where the model supports it; `/props` voices listed in capabilities | A/B quality (MOS proxy) + latency | model-dependent |
| P1-6 | Truthful ASR | `whisper.rs`; `runtime/whisper.rs` args; capabilities; license gate | `--dtw` word timings; `stream=true` emits `transcript.text.delta`/`segment`; VAD-aware streaming; speaker diarization opt-in with recorded acceptance | WER, word alignment error (ms), DER vs channel baseline, latency ladder | Sortformer CC-BY-NC-4.0 opt-in; pyannote weights gated |
| P1-7 | Native audio decode for ASR | new thin A/V module (decode only); `whisper.rs` streaming path | mp3/webm/m4a/ogg/flac accepted on buffered and streaming ASR; `split_wav` replaced by decode -> PCM framing | decode overhead vs engine-native decode; streaming accuracy on compressed input | crate choice through the dependency gate |
| P1-8 | Parakeet-TDT lane (verify first) | research, then ASR dispatch | only after whisper-server Parakeet support is confirmed on the pinned build, or via a separate engine that passes the dependency gate | batch ASR throughput + WER vs whisper large-v3-turbo class | Parakeet CC-BY-4.0 |

### P2 - generation breadth

| ID | Item | Surfaces | Acceptance | Benchmark | License |
|---|---|---|---|---|---|
| P2-1 | Shard-set pulls | `diffusion.rs` `standalone_file_plan` -> multi-file plans | component sets shipped as N shards are installable (Wan 2.2 S2V DiT as the first case) | install time + integrity checks | model-specific |
| P2-2 | sd.cpp family catch-up via capability discovery | `diffusion.rs` pull plans; `images.rs` gates; docs | HunyuanVideo-1.5, LTX-2.5, FLUX.3, MOSS-Image, MiniMax-H3-Image, Kontext, Chroma, SD3/3.5 routable; hires modes; DGL script API surfaced | per-family smoke + direct sd-server A/B | per family (HunyuanVideo-1.5 license unverified) |
| P2-3 | Joint audio-video delivery + mp4 decision | A/V module mux/demux; `/v1/videos/{id}/content`; job pipeline; `scripts/bench_media.py` | joint families deliver playable audio (gateway remux from AVI PCM until upstream #2233 is fixed); mp4 per the chosen option; player validity matrix | mux overhead; output validity across players; direct engine A/B | encoder decision (Section 6.5) |
| P2-4 | Video upscale + streaming previews | `/v1/videos/*` or DGL surface; SSE relay | SeedVR2/RelayVSR reachable; job preview frames relayed on `stream:true` | upscale throughput; preview cadence vs engine | per model |

### P3 - frontier (each behind a research gate)

| ID | Item | Surfaces | Acceptance | Benchmark | License |
|---|---|---|---|---|---|
| P3-1 | Full-duplex speech-to-speech + semantic turn detection | new engine lane; `realtime.rs`; router | engine with cross-platform binaries identified and VERIFIED 2026-12-02: speech.cpp (nyosegawa/speech.cpp, MIT, 583 stars, active) ships release binaries for linux-x64 (cpu+vulkan), macos-arm64 (metal), windows-x64 (vulkan) and wasm with SHA256SUMS; `speech talk` = full-duplex dialogue on Haru-4B (GGUF, Apache-2.0, 10.56 GB, 9 languages, voice + persona cards); `speech serve` = OpenAI audio API over HTTP incl. realtime transcription; `speech worker` = JSON-Lines resident process (the piper line-protocol pattern). Binary boots on the dev box (speech.cpp 0.11.3, C API 4.3, sha256-verified). Moshi (rustymimi releases = source-only, no Moshi in speech.cpp) and Kyutai DSM (no binary releases) remain unverified. Model family: Qwen3-TTS/ASR GGUF (Apache-2.0), Parakeet-TDT-v3 (CC-BY-4.0), Nemotron-3-Diarization (OpenMDW-1.1, 8 speakers, streaming), Silero VAD (MIT), RE-USE enhancement, Drama-3 (83 langs). NEXT: a `SpeechCpp` EngineKind lane (install/pull/serve/talk supervision) - deliberately not built this wave: Haru-4B cannot run on the 8 GB shared dev box, and a lane is T3 scope (never partial) | S2S latency + quality vs the cascaded pipeline | speech.cpp MIT; models per family |
| P3-2 | Realtime MCP tools, transcription/translation sessions, image input | `realtime.rs`; SDKs | OpenAI event parity for `mcp_list_tools.*`, `TranscriptionSessionUpdate`, image content items | tool-call accuracy + latency | none |
| P3-3 | Wan 2.2 S2V + talking-video class | video surface; scheduler | audio-conditioned video behind a hardware-adaptive gate (>= 40 GB VRAM for receipts) | direct engine A/B; quality rubric | per model |

### Backlog (research gates, not committed)

- TTS expressiveness: SSML-lite, phoneme input, duration control.
- Music generation lane (ACE-Step 3.5B, Apache-2.0 repo) - engine and runtime
  availability unverified.
- Audio and video embeddings.
- TypeScript SDK media clients (speech, transcribe, image, video) - could be
  promoted ahead of P2 if SDK parity is a priority.

## 8. Decisions needed

1. TTS default format: keep `wav` (documented deviation, lossless, no ffmpeg)
   or switch to OpenAI's mp3 default (needs an encoder). Recommendation: keep
   wav, state it in capabilities.
2. Default VAD stack for Realtime: engine ggml VAD via the whisper child
   (no new dependency) vs in-process TEN VAD (lower latency, new native
   artifact). Recommendation: engine VAD first, measure, then decide.
3. Diarization default: stay on channel mode (truthful label) vs prompt for
   opt-in speaker mode during install. Recommendation: opt-in prompt with the
   license text shown.
4. Kokoro: persistent Python worker (cheap, keeps Python) vs in-process ONNX
   (drops Python, needs a Rust phonemizer). Recommendation: persistent worker
   now; in-process only if a phonemizer passes the dependency gate.
5. mp4 option (Section 6.5).
6. Parakeet-TDT: wait for whisper-server support vs add NeMo-Speech.cpp as a
   new engine (dependency gate).

## 9. Risks and licensing

| Risk | Impact | Mitigation |
|---|---|---|
| Capability-plane refactor changes non-targeted behavior | regressions across every media surface | refactor-guard ledger; pin tests before edits; golden parity receipts per surface |
| Upstream capability JSON drift | probe failures | tolerant parsing; fall back to predicted capability with a logged warning (observable, never silent) |
| Engine lanes die mid-request (whisper.cpp #4191 segfault) | hangs or untyped faults | P0-2 typed faults + child restart; pins against the pinned build |
| Non-commercial or conflicting licenses (Sortformer CC-BY-NC, Silero conflict, pyannote gated) | legal exposure | opt-in installs with recorded acceptance; permissive defaults for every layer |
| Buffered `/tts` upstream | barge-in only at utterance boundaries on that lane | advertise granularity; prefer streaming lanes for realtime |
| No pure-Rust H.264 encoder | mp4 compatibility | Section 6.5 options; ffmpeg optional |
| Large video receipts need >= 40 GB VRAM | unvalidated claims | hardware-adaptive gate; receipts from suitable hardware |
| Open llama.cpp #33239 (WAV DoS) | gateway forwards malicious audio to children | P0-3 guards |

## 10. Benchmark plan

Follows the project's benchmarking contract: direct engine vs Blazar -> same
engine, identical model/revision/quant/hardware/build/config, concurrency
ladder C=1,2,4,8.., warm-up, repeated trials, raw receipts (JSON/JSONL + CSV)
and a Markdown report.

| Lane | Direct baseline | Blazar path | Metrics | Quality check |
|---|---|---|---|---|
| ASR | whisper-server `/inference`; llama-server `/v1/audio/transcriptions` | `/v1/audio/transcriptions` (buffered, streaming, async) | TTFT (streaming), RTF, p50/p95/p99 latency, throughput | WER on a golden set; word alignment error; DER |
| TTS | piper CLI; kokoro shim; llama-server `/tts` | `/v1/audio/speech` per format | TTFB, tokens/s, cold start, concurrency scaling | MOS proxy; format validity |
| Realtime | none (OpenAI-spec baselines) | `/v1/realtime` | end-of-speech -> first audio byte, barge-in stop latency, session stability | transcript accuracy of the STT stage |
| Images | sd-server `/v1/images/generations` | same via Blazar | TTFT, job latency, overhead p50/p95 | image validity + prompt adherence rubric |
| Video | sd-server `/sdcpp/v1/vid_gen` | `/v1/videos` | queue wait, render time, overhead | container validity matrix (players), audio presence |

Existing harness: `scripts/bench_media.py` (embeddings, speech with `--direct`,
image with `--direct` sd-server, video) emits JSONL + CSV receipts with a VRAM
sampler [V]. Extensions needed: ASR lane, Realtime latency, container validity
checks, and cached receipts so identical harness/model/precondition runs are
not repeated.

## 11. Unresolved and unverified

1. whisper-server support for Parakeet-TDT (only `parakeet-cli` verified).
2. Silero VAD license (README conflict) and the exact VAD asset name in
   whisper.cpp releases.
3. Native runtimes with cross-platform binaries for Moshi, Kyutai DSM, Haru-4B;
   whether llama.cpp can emit speech for Qwen3-Omni.
4. Weight licenses not captured: HunyuanVideo-1.5, Voxtral-Mini, SenseVoice.
5. Whether llama.cpp decodes compressed audio formats server-side for
   `/v1/audio/transcriptions`; whether whisper-server decodes non-WAV uploaded
   buffers or requires `--convert`/WAV.
6. OpenAI exact accepted upload formats and input length limits for
   Transcriptions and Speech; OpenAI Realtime image input (not read this pass).
7. Piper long-lived serving options (library FFI vs a server protocol) and
   libpiper streaming API shape.
8. A Rust phonemizer suitable for Kokoro; `kokoro_onnx` phonemizer internals.
9. Opus-in-MP4 and VP9-in-MP4 player support; OpenH264 binding crate license
   and patent terms.
10. `kokoro` and `piper` speed-range enforcement; `srt`/`vtt` on the engine-row
    lane (verified on the whisper lane only).
11. sd.cpp per-family VRAM and quant tables (`wan.md`, `ltx2.md`,
    `hunyuan_video.md` not read); llama.cpp `docs/multimodal/tts.md` per-model
    notes not read.
12. Blazar-side routing of vLLM ASR model rows to the vLLM transcription
    router (not inspected).
13. Full-duplex landscape details beyond the blog level (Haru-4B, PersonaPlex,
    Raon-SpeechChat, Sophon-Realtime) - single third-party source.

## 12. Sources and reproduction

Engines (read at the pinned revisions):

- llama.cpp: `tools/server/server.cpp`, `common/arg.cpp`, `tools/mtmd/mtmd.h`,
  `docs/multimodal.md`, `tools/server/README.md`; releases `b12846`..`b12864`;
  issues #33239 #31792 #31796 #32050 #31436 #31043 #12476 #28541 #32681.
- whisper.cpp: `examples/server/server.cpp`, `examples/server/README.md`,
  `common-whisper.cpp`, `include/whisper.h`, `examples/{parakeet-cli,stream,talk-llama}`;
  issues #4191 #4211 #4046 #3951 #4202 #4113 #4156 #4039 #3933 #3932.
- stable-diffusion.cpp: `examples/server/api.md`, `routes_*.cpp`,
  `async_jobs.cpp`, `docs/models/*`, README news; issue #2233 #2386 #1674 #1866.
- vLLM: `vllm/entrypoints/speech_to_text/`, `vllm/entrypoints/openai/api_server.py`,
  `docs/serving/online_serving/speech_to_text.md`, `docs/features/disagg_encoder.md`.
- Ollama: `docs/api.md`; issues #19378 #19396 #19437 #20020 #19295 #15807
  #7514 #9804 #19503 #18151 #17321 #14629 #16583 #17261 #16490 #19127 #19062
  #11422 #6878 #7897 #15519; PRs #18079 #14916 #12801.

API references: OpenAI Realtime, Speech, Transcriptions, Videos (live
reference, 2026-12-01); Gemini Live API guide; LiveKit turn-detection docs.

Model cards and repositories: nvidia/parakeet-tdt-0.6b-v3, Qwen3-ASR,
Qwen3-TTS, Qwen3-Omni, Voxtral-Mini, SenseVoice, Moonshine, VibeVoice,
Kyutai DSM, Step-Audio-2-mini, Silero VAD, TEN VAD, DeepFilterNet,
diar_sortformer_4spk-v1, pyannote-audio, Kokoro-82M, Chatterbox, Orpheus,
IndexTTS, Fish Speech, Moshi, ACE-Step, LTX-2, HunyuanVideo-1.5, Ovi,
InfiniteTalk, FantasyTalking, FramePack, SGLang-Omni cookbook.

Papers (arXiv IDs resolved through the arXiv API):

- 2305.08227 DeepFilterNet (perceptual), 2205.05474 DeepFilterNet2,
  2110.05588 DeepFilterNet.
- 2407.04051 FunAudioLLM (SenseVoice).
- 2409.06656 Sortformer; 2310.12371 multi-speaker data simulation.
- 2609.02812 VibeVoice-ASR-Streaming Technical Report.
- 2610.18010 Fish Audio Drama 3 Technical Report.

Reproduction sketch:

```
git clone --depth 1 https://github.com/ggml-org/llama.cpp
git clone --depth 1 https://github.com/ggml-org/whisper.cpp
git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp
rg -n 'post_tts|post_speech_oai|post_transcriptions_oai' llama.cpp/tools/server
rg -n 'whisper_vad_detect_speech_no_reset|--dtw|--convert' whisper.cpp
rg -n 'sdcpp/v1/capabilities|sdcpp/v1/recipes|sdcpp/v1/dgl' stable-diffusion.cpp/examples/server
```

Blazar-side facts: `rg` over `crates/blazar-gateway/src/{images,whisper,tts,realtime,voice_tee,proxy}.rs`
and `crates/blazar-runtime/src/{diffusion,whisper,piper,kokoro,clip}.rs`.

## Appendix A. Ollama complaint themes and Blazar's position

All issue facts [V] from the Ollama tracker (O = open, C = closed).

| Theme | Ollama evidence | Blazar position |
|---|---|---|
| Audio field silently ignored | #19378 (O) `/api/chat` ignores `audio` for audio-capable models | Blazar routes audio parts to children with the projector and teaches when it is missing; the capability plane makes unsupported features a 400 by construction |
| No documented audio API | `docs/api.md` lists only chat/completion with images | Blazar documents and serves transcriptions, translations, speech, jobs |
| No realtime voice | #15807 (O), #7514 (C), #9804 (O) | Blazar ships `/v1/realtime` (cascaded); server VAD and barge-in are P1-2 |
| Speech streaming bugs | #20020 (O) CLI speech streaming misses paragraphs; #19396 (O) proposal for streamed native audio | Blazar streams audio per sentence on piper/kokoro lanes and via VoiceTee |
| Memory growth on repeated speech | #19437 (O) LFM3-Omni speech memory grows on macOS | not reproduced on Blazar; typed supervision + `media_jobs` reporting exist, a leak test belongs to the lifecycle suite for P1-2 |
| Video input broken or slow | #19503 #18151 #17321 #14629 | Blazar passes video through to llama.cpp mtmd templates; perf depends on the engine |
| Vision regressions after updates | #16490 #19127 #19062 #11422 | Blazar pins engine builds from upstream releases and runs a capability census gate; pins keep regressions visible |
| TTS model requests | #1234 (O), #13857 (C), #19295 (C), #11021 (C) | Blazar serves piper, kokoro and llama.cpp `/tts` models (Qwen3-TTS class) |
| Image + voice generation on Windows | #17261 (C) | P1-4 persistent workers and P2-3 container work are the cross-platform answers |
