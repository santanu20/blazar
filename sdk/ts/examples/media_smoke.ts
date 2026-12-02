/** Live smoke of the TS SDK media surface against a running gateway:
 * speech (kokoro), transcribe (whisper), realtime voiceTurn (full loop).
 * Run: npx tsx examples/media_smoke.ts (instance on 127.0.0.1:45465). */

import { writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client } from "../src/index.ts";

const BASE = process.env.BLAZAR_BASE ?? "http://127.0.0.1:45465";
const client = new Client(BASE);
const speechWav = join(tmpdir(), "blazar-ts-speech.wav");

async function main(): Promise<void> {
  // 1. speech: kokoro lane
  const speech = await client.speech("kokoro", "TypeScript integrates with one call.", {
    responseFormat: "wav",
  });
  const wavMagic = Buffer.from(speech.audio.slice(0, 4)).toString("ascii");
  console.log(
    `[speech] ${speech.contentType} ${speech.audio.byteLength} bytes magic=${wavMagic}`,
  );
  if (wavMagic !== "RIFF") throw new Error("speech: expected a RIFF container");
  writeFileSync(speechWav, speech.audio);

  // 2. transcribe: whisper lane on the wav we just made
  const text = await client.transcribe(speechWav, {
    model: "base",
  });
  const heard = typeof text === "string" ? text : JSON.stringify(text);
  console.log(`[transcribe] ${heard.slice(0, 80)}`);
  if (!heard.toLowerCase().includes("typescript")) {
    throw new Error("transcribe: expected the spoken sentence back");
  }

  // 3. realtime: one voice turn over raw PCM (append + commit)
  const pcm = Buffer.from(speech.audio.slice(44)); // strip the WAV header
  const session = client.realtime("qwen3-0.6b");
  await session.ready;
  // voiceTurn appends the audio and commits - one call, one turn.
  const turn = await session.voiceTurn(pcm);
  const transcript = (turn.transcript ?? "").trim();
  const reply = (turn.reply ?? "").trim();
  console.log(
    `[realtime] transcript=${transcript.slice(0, 60)} reply=${reply.slice(0, 60)} audio=${turn.audio.byteLength} bytes`,
  );
  if (turn.audio.byteLength === 0 && reply === "") {
    throw new Error("realtime: expected a spoken or text reply");
  }
  await session.close();

  console.log("TS SDK media smoke: PASS");
}

main().catch((err) => {
  console.error("TS SDK media smoke: FAIL", err);
  process.exit(1);
});
