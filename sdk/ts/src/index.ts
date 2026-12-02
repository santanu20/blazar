/**
 * blazar-sdk — zero-dependency TypeScript client for the blazar
 * inference control plane.
 *
 * House style mirrors sdk/python: one file, no runtime dependencies,
 * environment-driven defaults. Node's global fetch does the transport;
 * realtime voice speaks RFC 6455 directly on node:net/node:tls so no
 * ws package is needed.
 *
 * Missing in v1 (python SDK covers these today): anthropic batch
 * endpoints.
 */

import { createHash, randomBytes } from "node:crypto";
import net from "node:net";
import { readFile } from "node:fs/promises";
import tls from "node:tls";

/** Default gateway origin; overridden by `BLAZAR_URL` then `Client` arg. */
export const BLAZAR_URL = "http://127.0.0.1:11435";

export class BlazarError extends Error {
  readonly status: number;
  readonly blazarCode: string | null;

  constructor(status: number, message: string, blazarCode: string | null) {
    super(message);
    this.name = "BlazarError";
    this.status = status;
    this.blazarCode = blazarCode;
  }
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  [k: string]: unknown;
}

export interface ChatUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  [k: string]: unknown;
}

export interface ChatResponse {
  id: string;
  model: string;
  created: number;
  choices: Array<{
    index?: number;
    message?: ChatMessage;
    delta?: Partial<ChatMessage>;
    finish_reason?: string | null;
    [k: string]: unknown;
  }>;
  usage?: ChatUsage;
  [k: string]: unknown;
}

export interface ChatOptions {
  temperature?: number;
  max_tokens?: number;
  top_p?: number;
  seed?: number;
  stop?: string | string[];
  signal?: AbortSignal;
  [k: string]: unknown;
}

export interface PsRow {
  model: string;
  [k: string]: unknown;
}

export interface ExplainCard {
  model: string;
  [k: string]: unknown;
}

export interface McpServerInfo {
  [k: string]: unknown;
}

export interface FailoverReport {
  [k: string]: unknown;
}

export interface ModelInfo {
  id: string;
  [k: string]: unknown;
}

// -- audio result shapes ----------------------------------------------------

export interface SpeechOptions {
  /** wav (default) | pcm | pcm16 | mp3 | opus | aac | flac */
  response_format?: string;
  /** Aborts the request; gateway-side timeout still applies. */
  signal?: AbortSignal;
  /** Native piper/kokoro/engine knobs pass through as sent. */
  [k: string]: unknown;
}

export interface SpeechResult {
  contentType: string;
  audio: Uint8Array;
}

export interface TranscribeOptions {
  model?: string;
  response_format?: string;
  /** Aborts the request; gateway-side timeout still applies. */
  signal?: AbortSignal;
  /** List values (e.g. timestamp_granularities) send per item as `key[]`. */
  [k: string]: unknown;
}

export type TranscriptionResult = Record<string, unknown> | string;

export interface VoicesResponse {
  data?: unknown[];
  [k: string]: unknown;
}

export interface RealtimeOptions {
  voice?: string;
  sttModel?: string;
}

export interface VoiceTurnResult {
  session: Record<string, unknown> | null;
  transcript: string;
  reply: string;
  audio: Uint8Array;
}

/**
 * Incremental server-sent-events parser: feed() accepts arbitrary byte
 * chunks (may split a line anywhere, including mid-CR), nextEvent()
 * yields parsed `{ data }` frames and skips comment lines. Follows the
 * SSE framing rules the gateway emits: `\n`, `\r\n`, or `\r` line ends,
 * `:`-prefixed comments, multi-line `data:` joined with `\n`.
 */
export class SseParser {
  private buf = "";

  feed(chunk: string): void {
    this.buf += chunk;
  }

  /** Pops one complete event, or null while the buffer holds no full line. */
  nextEvent(): { data: string } | null {
    for (;;) {
      const idx = this.findLineEnd();
      if (idx === null) return null;
      const line = this.buf.slice(0, idx.pos);
      this.buf = this.buf.slice(idx.next);
      if (!line.trim()) continue; // event separator
      if (line.startsWith(":")) continue; // comment / keep-alive
      if (line.startsWith("data:")) return { data: line.slice(5).replace(/^ /, "") };
      // Other fields (event:, id:, retry:) are not used by the gateway.
    }
  }

  private findLineEnd(): { pos: number; next: number } | null {
    const lf = this.buf.indexOf("\n");
    const cr = this.buf.indexOf("\r");
    if (lf === -1 && cr === -1) return null;
    if (cr === -1 || (lf !== -1 && lf < cr)) return { pos: lf, next: lf + 1 };
    // CR found first: it ends the line unless it is the final byte in the
    // buffer, where a following LF may still arrive in the next chunk.
    if (cr === this.buf.length - 1) return null;
    const two = this.buf[cr + 1] === "\n" ? 2 : 1;
    return { pos: cr, next: cr + two };
  }
}

export class Client {
  readonly base: string;
  readonly apiKey: string | null;
  readonly timeoutMs: number;

  constructor(baseUrl?: string, apiKey?: string, timeoutMs = 300_000) {
    this.base = (
      baseUrl ??
      process.env.BLAZAR_URL ??
      BLAZAR_URL
    ).replace(/\/+$/, "");
    this.apiKey = apiKey ?? process.env.BLAZAR_API_KEY ?? null;
    this.timeoutMs = timeoutMs;
  }

  /** One-shot chat completion (non-streaming). */
  async chat(model: string, messages: ChatMessage[], opts: ChatOptions = {}): Promise<ChatResponse> {
    const { signal, ...body } = opts;
    return this.json<ChatResponse>(
      "/v1/chat/completions",
      { model, messages, stream: false, ...body },
      signal,
      "POST",
    );
  }

  /** Streaming chat: yields incremental delta objects, then a final usage chunk if sent. */
  async *chatStream(
    model: string,
    messages: ChatMessage[],
    opts: ChatOptions = {},
  ): AsyncGenerator<Record<string, unknown>> {
    const { signal, ...body } = opts;
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const merged = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const res = await fetch(`${this.base}/v1/chat/completions`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify({ model, messages, stream: true, ...body }),
      signal: merged,
    });
    if (!res.ok) throw await blazarError(res);
    if (!res.body) throw new BlazarError(0, "gateway returned no body", null);
    const decoder = new TextDecoder();
    const parser = new SseParser();
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.feed(decoder.decode(value, { stream: true }));
      let ev: { data: string } | null;
      while ((ev = parser.nextEvent()) !== null) {
        if (ev.data === "[DONE]") return;
        const parsed = JSON.parse(ev.data) as Record<string, unknown>;
        yield parsed;
      }
    }
  }

  /** OpenAI-style model listing. */
  async models(signal?: AbortSignal): Promise<{ data: ModelInfo[] }> {
    return this.json("/v1/models", undefined, signal, "GET");
  }

  /** Resident children snapshot (`blazar ps` surface). */
  async ps(signal?: AbortSignal): Promise<PsRow[]> {
    const r = await this.json<{ models?: PsRow[] }>("/api/ps", undefined, signal, "GET");
    return r.models ?? [];
  }

  /** Routing decision card for a model (`blazar explain` surface). */
  async explain(model: string, signal?: AbortSignal): Promise<ExplainCard> {
    return this.json(`/api/explain/${encodeURIComponent(model)}`, undefined, signal, "GET");
  }

  /** Federation failover report. */
  async failover(signal?: AbortSignal): Promise<FailoverReport> {
    return this.json("/api/failover", undefined, signal, "GET");
  }

  /** Configured MCP servers. */
  async mcpServers(signal?: AbortSignal): Promise<McpServerInfo[]> {
    const r = await this.json<{ servers?: McpServerInfo[] }>("/api/mcp", undefined, signal, "GET");
    return r.servers ?? [];
  }

  // -- audio: voices + speech ----------------------------------------------

  /** GET /v1/audio/voices - the voice menu; `search` also queries HF. */
  async voices(search?: string, signal?: AbortSignal): Promise<VoicesResponse> {
    const path = search
      ? `/v1/audio/voices?search=${encodeURIComponent(search)}`
      : "/v1/audio/voices";
    return this.json(path, undefined, signal, "GET");
  }

  /**
   * POST /v1/audio/speech - offline TTS.
   *
   * Returns the raw audio bytes with their content type.
   * `opts.responseFormat` is one of wav (default), pcm/pcm16, or the
   * lossy family (mp3/opus/aac/flac - needs system ffmpeg on the
   * gateway host). Native piper knobs (speed, speaker, noise_scale,
   * noise_w, sentence_silence) pass through as sent.
   */
  async speech(voice: string, input: string, opts: SpeechOptions = {}): Promise<SpeechResult> {
    const { signal, ...body } = opts;
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const merged = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const res = await fetch(`${this.base}/v1/audio/speech`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify({ model: voice, input, ...body }),
      signal: merged,
    });
    if (!res.ok) throw await blazarError(res);
    return {
      contentType: res.headers.get("content-type") ?? "application/octet-stream",
      audio: new Uint8Array(await res.arrayBuffer()),
    };
  }

  /**
   * POST /v1/audio/transcriptions - speech-to-text from a local audio
   * file (wav/flac/mp3/webm/...).
   *
   * Returns the parsed object for the JSON family (json default,
   * verbose_json, diarized_json) or the raw string for text/srt/vtt.
   * Everything else passes through as form fields; list values (e.g.
   * `timestampGranularities`) are sent per item, matching the python
   * SDK's `key[]` convention.
   */
  async transcribe(path: string, opts: TranscribeOptions = {}): Promise<TranscriptionResult> {
    const { signal, model, response_format, ...rest } = opts;
    const audio = await readFile(path);
    const form = new FormData();
    form.append("model", String(model ?? "whisper-1"));
    if (response_format !== undefined) {
      form.append("response_format", String(response_format));
    }
    for (const [k, v] of Object.entries(rest)) {
      if (v === undefined || v === null) continue;
      if (Array.isArray(v)) {
        for (const item of v) form.append(`${k}[]`, String(item));
      } else {
        form.append(k, String(v));
      }
    }
    const filename = path.split(/[\\/]/).pop() ?? "audio.bin";
    form.append("file", new Blob([audio]), filename);

    const timeout = AbortSignal.timeout(this.timeoutMs);
    const merged = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const headers: Record<string, string> = {};
    if (this.apiKey) headers.authorization = `Bearer ${this.apiKey}`;
    const res = await fetch(`${this.base}/v1/audio/transcriptions`, {
      method: "POST",
      headers,
      body: form,
      signal: merged,
    });
    if (!res.ok) throw await blazarError(res);
    const fmt = response_format ?? "json";
    if (fmt === "text" || fmt === "srt" || fmt === "vtt") return await res.text();
    return (await res.json()) as Record<string, unknown>;
  }

  // -- realtime voice -------------------------------------------------------

  /**
   * Open a /v1/realtime voice session (STT -> chat -> TTS).
   *
   * Returns a connected `RealtimeSession`; feed PCM16 mono 24 kHz audio
   * via `voiceTurn`, or drive the event protocol by hand with `send` /
   * `events`. Audio in and out is PCM16LE mono 24 kHz.
   */
  realtime(model: string, opts: RealtimeOptions = {}): RealtimeSession {
    return new RealtimeSession(this, model, opts);
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { "content-type": "application/json" };
    if (this.apiKey) h.authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  private async json<T>(
    path: string,
    body: unknown,
    signal: AbortSignal | undefined,
    method: "GET" | "POST",
  ): Promise<T> {
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const merged = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const res = await fetch(`${this.base}${path}`, {
      method,
      headers: this.headers(),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: merged,
    });
    if (!res.ok) throw await blazarError(res);
    return (await res.json()) as T;
  }
}

// -- realtime voice (RFC 6455 on raw sockets; no ws dependency) -------------

/**
 * Encode one client-to-server WebSocket frame. Client frames MUST be
 * masked (RFC 6455 sec 5.3); `mask` defaults to fresh random bytes.
 */
export function encodeClientFrame(
  opcode: number,
  payload: Uint8Array,
  mask: Uint8Array = randomBytes(4),
): Uint8Array {
  const len = payload.length;
  const headLen = len < 126 ? 2 : len < 1 << 16 ? 4 : 10;
  const out = new Uint8Array(headLen + 4 + len);
  const odv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const pdv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const mdv = new DataView(mask.buffer, mask.byteOffset, mask.byteLength);
  out[0] = 0x80 | opcode; // FIN + opcode
  if (len < 126) {
    out[1] = 0x80 | len;
  } else if (len < 1 << 16) {
    out[1] = 0x80 | 126;
    odv.setUint16(2, len);
  } else {
    out[1] = 0x80 | 127;
    odv.setUint32(2, Math.floor(len / 2 ** 32));
    odv.setUint32(6, len % 2 ** 32);
  }
  out.set(mask, headLen);
  for (let i = 0; i < len; i++) {
    out[headLen + 4 + i] = (pdv.getUint8(i) ^ mdv.getUint8(i % 4)) as number;
  }
  return out;
}

/**
 * Parse one server-to-client frame from `buf`. Returns null while the
 * buffer holds less than a complete frame; otherwise the frame plus
 * how many bytes it consumed (server frames arrive unmasked, but a
 * masked frame is still accepted and unmasked for robustness).
 */
export function parseServerFrame(
  buf: Uint8Array,
): { opcode: number; data: Uint8Array; consumed: number } | null {
  if (buf.length < 2) return null;
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const b0 = dv.getUint8(0);
  const b1 = dv.getUint8(1);
  const opcode = b0 & 0x0f;
  const masked = (b1 & 0x80) !== 0;
  let len = b1 & 0x7f;
  let off = 2;
  if (len === 126) {
    if (buf.length < 4) return null;
    len = dv.getUint16(2);
    off = 4;
  } else if (len === 127) {
    if (buf.length < 10) return null;
    len = dv.getUint32(2) * 2 ** 32 + dv.getUint32(6);
    off = 10;
  }
  const maskLen = masked ? 4 : 0;
  if (buf.length < off + maskLen + len) return null;
  const raw = buf.subarray(off + maskLen, off + maskLen + len);
  let data = raw;
  if (masked) {
    data = new Uint8Array(len);
    const rdv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const mdv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    for (let i = 0; i < len; i++) {
      data[i] = (rdv.getUint8(i) ^ mdv.getUint8(off + i % 4)) as number;
    }
  }
  return { opcode, data, consumed: off + maskLen + len };
}

/**
 * One /v1/realtime voice session over a raw WebSocket (RFC 6455).
 *
 * Mirrors the python SDK's RealtimeSession: `voiceTurn` for one
 * utterance start-to-finish, or `send`/`events` to drive the protocol
 * by hand. Call `close()` when done (idempotent).
 */
export class RealtimeSession {
  private readonly client: Client;
  private sock: net.Socket | tls.TLSSocket | null = null;
  private recvBuf: Uint8Array = new Uint8Array(0);
  private waiter: (() => void) | null = null;
  private closed = false;
  private handshakeDone = false;
  private readonly timeoutMs: number;
  private readonly decoder = new TextDecoder();
  /** Resolves once the RFC 6455 upgrade completes; rejects on failure. */
  readonly ready: Promise<void>;

  constructor(client: Client, model: string, opts: RealtimeOptions = {}) {
    this.client = client;
    this.timeoutMs = client.timeoutMs;
    const url = new URL(client.base);
    const secure = url.protocol === "https:";
    const port = url.port ? Number(url.port) : secure ? 443 : 80;
    const host = url.hostname;
    const query = new URLSearchParams({ model });
    if (opts.voice) query.set("voice", opts.voice);
    if (opts.sttModel) query.set("stt_model", opts.sttModel);
    const path = `/v1/realtime?${query.toString()}`;

    this.sock = secure
      ? tls.connect({ host, port, servername: host })
      : net.connect({ host, port });
    this.sock.on("data", (chunk: Buffer) => {
      this.appendRecv(chunk);
      this.wake();
    });
    this.sock.on("error", () => {
      this.closed = true;
      this.wake();
    });
    this.sock.on("close", () => {
      this.closed = true;
      this.wake();
    });
    // The constructor cannot await; consumers gate on `ready` (events()
    // and voiceTurn() do), and a failed upgrade still tears the socket
    // down so close() stays idempotent.
    this.ready = this.handshake(path);
    this.ready.catch(() => this.close());
  }

  private appendRecv(chunk: Uint8Array): void {
    const merged = new Uint8Array(this.recvBuf.length + chunk.length);
    merged.set(this.recvBuf, 0);
    merged.set(chunk, this.recvBuf.length);
    this.recvBuf = merged;
  }

  private wake(): void {
    const w = this.waiter;
    this.waiter = null;
    w?.();
  }

  private async waitData(): Promise<void> {
    if (this.closed) return;
    await new Promise<void>((resolve) => {
      this.waiter = resolve;
    });
  }

  private write(bytes: Uint8Array): void {
    const sock = this.sock;
    if (sock === null || this.closed) {
      throw new BlazarError(0, "realtime session is closed", null);
    }
    if (!this.handshakeDone) {
      throw new BlazarError(0, "realtime session is still connecting", null);
    }
    sock.write(bytes);
  }

  private async handshake(path: string): Promise<void> {
    const key = randomBytes(16).toString("base64");
    const url = new URL(this.client.base);
    const lines = [
      `GET ${path} HTTP/1.1`,
      `Host: ${url.host}`,
      "Upgrade: websocket",
      "Connection: Upgrade",
      `Sec-WebSocket-Key: ${key}`,
      "Sec-WebSocket-Version: 13",
    ];
    if (this.client.apiKey) {
      lines.push(`Authorization: Bearer ${this.client.apiKey}`);
    }
    const sock = this.sock;
    if (sock === null) {
      throw new BlazarError(0, "realtime session is closed", null);
    }
    sock.write(new TextEncoder().encode(`${lines.join("\r\n")}\r\n\r\n`));

    // The server controls the handshake size; past 64 KiB it is a
    // misbehaving peer, not a header block worth buffering.
    for (;;) {
      if (this.indexOfHeaderEnd() !== null) break;
      if (this.closed) {
        throw new BlazarError(0, "realtime handshake: connection closed", null);
      }
      if (this.recvBuf.length > 64 * 1024) {
        throw new BlazarError(0, "realtime handshake: response headers too large", null);
      }
      await this.waitData();
    }
    const end = this.indexOfHeaderEnd();
    if (end === null) {
      throw new BlazarError(0, "realtime handshake: incomplete response", null);
    }
    const headerBytes = this.recvBuf.subarray(0, end);
    const rest = this.recvBuf.subarray(end + 4);
    const text = this.decoder.decode(headerBytes, { stream: true });
    const statusLine = text.split("\r\n", 1)[0] ?? "";
    if (!statusLine.includes(" 101 ")) {
      throw new BlazarError(0, `realtime upgrade refused: ${statusLine}`, null);
    }
    const expected = createHash("sha1")
      .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
      .digest("base64");
    // HTTP header names arrive lowercased from hyper and mixed-case from
    // other servers: locate the accept line case-insensitively, then
    // compare the base64 value exactly.
    const acceptLine = text
      .split("\r\n")
      .find((l) => l.toLowerCase().startsWith("sec-websocket-accept:"));
    const accept = acceptLine?.slice(acceptLine.indexOf(":") + 1).trim() ?? "";
    if (accept !== expected) {
      throw new BlazarError(
        0,
        `realtime handshake: Sec-WebSocket-Accept mismatch (want ${expected}, got ${accept})`,
        null,
      );
    }
    this.recvBuf = rest; // the server may have pipelined the first event
    this.handshakeDone = true;
  }

  private indexOfHeaderEnd(): number | null {
    // \r\n\r\n ends the header block; find it without string copies.
    const dv = new DataView(this.recvBuf.buffer, this.recvBuf.byteOffset, this.recvBuf.byteLength);
    for (let i = 0; i + 3 < this.recvBuf.length; i++) {
      if (
        dv.getUint8(i) === 13 &&
        dv.getUint8(i + 1) === 10 &&
        dv.getUint8(i + 2) === 13 &&
        dv.getUint8(i + 3) === 10
      ) {
        return i;
      }
    }
    return null;
  }

  private sendFrame(opcode: number, payload: Uint8Array): void {
    this.write(encodeClientFrame(opcode, payload));
  }

  private async recvFrame(): Promise<{ opcode: number; data: Uint8Array }> {
    for (;;) {
      const frame = parseServerFrame(this.recvBuf);
      if (frame !== null) {
        this.recvBuf = this.recvBuf.subarray(frame.consumed);
        return frame;
      }
      if (this.closed) {
        throw new BlazarError(0, "realtime socket closed mid-frame", null);
      }
      await this.waitData();
    }
  }

  /** Send one realtime event (e.g. input_audio_buffer.append). */
  send(event: Record<string, unknown>): void {
    this.sendFrame(0x1, new TextEncoder().encode(JSON.stringify(event)));
  }

  /** Yield server events until the socket closes or errors. */
  async *events(): AsyncGenerator<Record<string, unknown>> {
    await this.ready;
    for (;;) {
      const { opcode, data } = await this.recvFrame();
      if (opcode === 0x8) return; // close
      if (opcode === 0x9) {
        // ping -> pong (a server keep-alive, not app data)
        this.sendFrame(0xa, data);
        continue;
      }
      if ((opcode === 0x1 || opcode === 0x2 || opcode === 0x0) && data.length > 0) {
        yield JSON.parse(this.decoder.decode(data)) as Record<string, unknown>;
      }
    }
  }

  /** Queue PCM16 mono 24 kHz audio for the next utterance. */
  appendAudio(pcm: Uint8Array): void {
    this.send({
      type: "input_audio_buffer.append",
      audio: Buffer.from(pcm).toString("base64"),
    });
  }

  /** End the utterance: STT -> chat -> TTS runs server-side. */
  commit(): void {
    this.send({ type: "input_audio_buffer.commit" });
  }

  /**
   * One utterance, start to finish.
   *
   * Returns `{ session, transcript, reply, audio }` where `audio` is
   * the spoken reply as PCM16 mono 24 kHz bytes. Server error events
   * throw as `BlazarError` carrying the teaching text.
   */
  async voiceTurn(pcm: Uint8Array): Promise<VoiceTurnResult> {
    await this.ready;
    this.appendAudio(pcm);
    this.commit();
    const out: VoiceTurnResult = { session: null, transcript: "", reply: "", audio: new Uint8Array(0) };
    const deadline = Date.now() + this.timeoutMs;
    for await (const event of this.events()) {
      const etype = String(event.type ?? "");
      if (etype === "session.created") {
        out.session = (event.session ?? null) as Record<string, unknown> | null;
      } else if (etype === "input_audio_transcription.completed") {
        out.transcript = String(event.transcript ?? "");
      } else if (etype === "response.audio_transcript.delta") {
        out.reply += String(event.delta ?? "");
      } else if (etype === "response.audio.delta") {
        const chunk = Buffer.from(String(event.delta ?? ""), "base64");
        const merged = new Uint8Array(out.audio.length + chunk.length);
        merged.set(out.audio, 0);
        merged.set(chunk, out.audio.length);
        out.audio = merged;
      } else if (etype === "response.audio.done") {
        break; // terminal: TTS chunks stream after transcript.done
      } else if (etype === "error") {
        const err = (event.error ?? {}) as { message?: string };
        throw new BlazarError(0, err.message ?? JSON.stringify(event.error), null);
      }
      if (Date.now() > deadline) {
        throw new BlazarError(0, "realtime voiceTurn: session deadline exceeded", null);
      }
    }
    return out;
  }

  /** Close the socket (best effort; idempotent). */
  close(): void {
    const sock = this.sock;
    this.closed = true;
    if (sock !== null) {
      try {
        this.sendFrame(0x8, new Uint8Array(0));
      } catch {
        // a dead socket must not raise out of close()
      }
      sock.destroy();
      this.sock = null;
    }
    this.wake();
  }
}

async function blazarError(res: Response): Promise<BlazarError> {
  let message = `${res.status} ${res.statusText}`;
  let blazarCode: string | null = null;
  try {
    const v = (await res.json()) as {
      error?: { message?: string; blazar_code?: string };
    };
    if (v.error?.message) message = v.error.message;
    blazarCode = v.error?.blazar_code ?? null;
  } catch {
    // non-JSON error body: keep the status line
  }
  return new BlazarError(res.status, message, blazarCode);
}
