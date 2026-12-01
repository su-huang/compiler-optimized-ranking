// Batch bars compare measured durations, not live stages or an additive timeline.
export function barWidth(duration, maximum, available) {
  if (
    ![duration, maximum, available].every(Number.isFinite) ||
    duration < 0 ||
    maximum <= 0 ||
    available <= 0
  )
    return 0;
  return Math.min(duration / maximum, 1) * available;
}
let layout = barWidth;
let engine = "JavaScript fallback";
export const layoutReady = (async () => {
  try {
    const response = await fetch("/wasm/request_layout.wasm");
    if (!response.ok) return;
    const { instance } = await WebAssembly.instantiate(
      await response.arrayBuffer(),
      {},
    );
    const candidate = instance.exports.bar_width;
    if (
      typeof candidate === "function" &&
      candidate(5, 10, 100) === 50 &&
      candidate(-1, 10, 100) === 0
    ) {
      layout = candidate;
      engine = "Rust / WebAssembly";
    }
  } catch {
    /* Missing/unsupported WASM never prevents comparison. */
  }
})();
export async function renderRequestVisual(container, timing) {
  await layoutReady;
  const document = container.ownerDocument;
  const heading = document.createElement("p");
  heading.className = "mono";
  heading.textContent = "MEASURED BATCH DURATIONS / NOT A LIVE TIMELINE";
  const rows = [
    ["Compute lock", "lock_wait_ms"],
    ["Tokenization", "tokenization_ms"],
    ["Device transfer", "transfer_ms"],
    ["Model + softmax", "model_ms"],
  ];
  const maximum = Math.max(
    0,
    ...rows.map(([, key]) => (Number.isFinite(timing[key]) ? timing[key] : 0)),
  );
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 640 200");
  svg.setAttribute("role", "img");
  const title = document.createElementNS(ns, "title");
  title.textContent =
    "Measured durations shared by the whole serving batch; bars share a relative scale.";
  svg.append(title);
  rows.forEach(([label, key], index) => {
    const y = 24 + index * 46;
    const text = document.createElementNS(ns, "text");
    text.setAttribute("x", "0");
    text.setAttribute("y", String(y));
    const duration = timing[key];
    const valid = Number.isFinite(duration) && duration >= 0;
    text.textContent = `${label}: ${valid ? duration.toFixed(2) + " ms" : "not reported"}`;
    const bar = document.createElementNS(ns, "rect");
    bar.setAttribute("x", "0");
    bar.setAttribute("y", String(y + 8));
    bar.setAttribute("height", "3");
    bar.setAttribute(
      "width",
      String(valid ? layout(duration, maximum, 620) : 0),
    );
    bar.setAttribute("fill", "currentColor");
    svg.append(text, bar);
  });
  const note = document.createElement("p");
  note.className = "note";
  note.dataset.layoutEngine = engine;
  note.textContent = `Layout: ${engine}. Bar lengths share a relative scale, not an absolute latency target. Queue and total request times are shown separately above. Rust handles layout only—not inference.`;
  container.replaceChildren(heading, svg, note);
}
