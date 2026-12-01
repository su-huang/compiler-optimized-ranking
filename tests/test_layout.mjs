import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { barWidth } from "../web/public/request-visual.js";
import { viewResult } from "../web/public/app.js";

const cases = [
  [5, 10, 620, 310],
  [0, 10, 620, 0],
  [100, 10, 620, 620],
  [1, 0, 620, 0],
  [NaN, 10, 620, 0],
  [Infinity, 10, 620, 0],
  [-1, 10, 620, 0],
  [1, 10, -1, 0],
  [1, 10, Infinity, 0],
];
test("fallback geometry handles empty, invalid and oversized durations", () => {
  for (const [duration, max, width, expected] of cases)
    assert.equal(barWidth(duration, max, width), expected);
});
test("response maps model labels to display names without interpreting markup", () => {
  const result = viewResult(
    { preferred: "text_b", served_by: "stable", confidence: 0.9, timing: {} },
    { text_a: "A", text_b: "<b>B</b>" },
  );
  assert.equal(result.title, "The model predicts you’d rate <b>B</b> higher.");
  assert.throws(() => viewResult({ preferred: "unknown" }));
});
test("compiled rust wasm matches fallback geometry", async (t) => {
  let bytes;
  try {
    bytes = await readFile(
      new URL("../web/public/wasm/request_layout.wasm", import.meta.url),
    );
  } catch (error) {
    if (error.code !== "ENOENT" || process.env.REQUIRE_WASM) throw error;
    return t.skip(
      "run bash scripts/build_web.sh to include the compiled wasm check",
    );
  }
  const { instance } = await WebAssembly.instantiate(bytes, {});
  for (const [duration, max, width, expected] of cases)
    assert.equal(instance.exports.bar_width(duration, max, width), expected);
});
