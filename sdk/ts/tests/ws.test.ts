import test from "node:test";
import assert from "node:assert/strict";
import { encodeClientFrame, parseServerFrame } from "../src/index.ts";

function hex(b: Uint8Array): string {
  return Buffer.from(b).toString("hex");
}

test("short client frames mask a small payload with 7-bit length", () => {
  const mask = Uint8Array.from([1, 2, 3, 4]);
  const frame = encodeClientFrame(0x1, Uint8Array.from([10, 20, 30]), mask);
  // FIN+text, masked length 3, mask bytes, then XOR-masked payload.
  assert.equal(hex(frame.subarray(0, 2)), "8183");
  assert.deepEqual(Array.from(frame.subarray(2, 6)), [1, 2, 3, 4]);
  assert.deepEqual(Array.from(frame.subarray(6)), [10 ^ 1, 20 ^ 2, 30 ^ 3]);
});

test("medium client frames use the 16-bit extended length", () => {
  const payload = new Uint8Array(300).fill(0xab);
  const frame = encodeClientFrame(0x2, payload);
  assert.equal(frame[1], 0x80 | 126);
  const len = (frame[2]! << 8) | frame[3]!;
  assert.equal(len, 300);
  assert.equal(frame.length, 4 + 4 + 300);
});

test("large client frames use the 64-bit extended length", () => {
  const payload = new Uint8Array(70_000).fill(0x11);
  const frame = encodeClientFrame(0x1, payload);
  assert.equal(frame[1], 0x80 | 127);
  const dv = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const len = dv.getUint32(2) * 2 ** 32 + dv.getUint32(6);
  assert.equal(len, 70_000);
});

test("server frames round-trip unmasked and masked", () => {
  const payload = new TextEncoder().encode('{"type":"ping"}');
  // client frame (masked) -> clear the mask bit, strip the 4 mask
  // bytes -> an unmasked server frame with the raw payload.
  const client = encodeClientFrame(0x1, payload);
  const built = new Uint8Array(2 + payload.length);
  built.set(client.subarray(0, 2), 0);
  built.set(payload, 2);
  built[1] = payload.length; // clear the mask bit
  const parsed = parseServerFrame(built);
  assert.ok(parsed !== null, "unmasked frame parses");
  assert.equal(parsed.opcode, 0x1);
  assert.deepEqual(Array.from(parsed.data), Array.from(payload));
  assert.equal(parsed.consumed, built.length);

  const maskedParsed = parseServerFrame(client);
  assert.ok(maskedParsed !== null, "masked frame parses");
  assert.deepEqual(Array.from(maskedParsed.data), Array.from(payload));
  assert.equal(maskedParsed.consumed, client.length);
});

test("fragmented input returns null until the frame completes", () => {
  const payload = new TextEncoder().encode("x".repeat(200));
  // header: 2 + 2 (16-bit extended length) + 4 mask + 200 body
  const frame = new Uint8Array(4 + 4 + 200);
  const dv = new DataView(frame.buffer);
  frame[0] = 0x81;
  frame[1] = 0x80 | 126;
  dv.setUint16(2, 200);
  frame.set(randomMask(), 4);
  const body = frame.subarray(4 + 4);
  const mask = frame.subarray(4, 8);
  for (let i = 0; i < 200; i++) body[i] = payload[i]! ^ mask[i % 4]!;

  assert.equal(parseServerFrame(frame.subarray(0, 50)), null);
  const parsed = parseServerFrame(frame);
  assert.ok(parsed !== null);
  assert.equal(new TextDecoder().decode(parsed.data), "x".repeat(200));
});

function randomMask(): Uint8Array {
  return Uint8Array.from([9, 8, 7, 6]);
}
