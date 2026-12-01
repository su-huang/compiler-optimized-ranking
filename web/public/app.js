import { renderRequestVisual } from "./request-visual.js";

export const examples = [
  [
    "Clear contrast",
    "Cedar Table",
    "Juniper Kitchen",
    "The noodles were springy, the broth rich, and our server made us feel genuinely welcome. I would happily return.",
    "We waited forty minutes for lukewarm soup. The noodles were mushy and nobody came back to check on us.",
  ],
  [
    "Mixed feelings",
    "Little Ember",
    "Sunday House",
    "The pasta was excellent, but the room was loud and our mains arrived twenty minutes apart. A frustrating evening despite the kitchen’s talent.",
    "Nothing adventurous on the menu, but the roast chicken was well cooked and the service was warm. A dependable neighborhood dinner.",
  ],
  [
    "A closer call",
    "Tea & Steam",
    "The Long Room",
    "Brilliant dumplings and a lovely tea selection. The cramped seating and rushed service took some of the shine off.",
    "A spacious, relaxed room with thoughtful service. The dumplings were pleasant, though I wished the filling had more flavor.",
  ],
];
export function viewResult(
  data,
  names = { text_a: "Review A", text_b: "Review B" },
) {
  if (
    !["text_a", "text_b"].includes(data.preferred) ||
    !["stable", "canary"].includes(data.served_by) ||
    !Number.isFinite(data.confidence) ||
    data.confidence < 0 ||
    data.confidence > 1 ||
    !data.timing
  )
    throw new Error("The server returned an unexpected response.");
  return {
    title: `The model predicts you’d rate ${names[data.preferred]} higher.`,
    score: data.confidence.toFixed(3),
    variant: data.served_by,
  };
}
export function errorMessage(status) {
  return (
    {
      429: "The demo is busy. Wait a few seconds before trying again.",
      503: "The model is unavailable, starting, or at capacity. Please try again later.",
      504: "The server timed out. Please try again later.",
      422: "Check that both reviews contain text and are at most 2,000 characters.",
    }[status] || "The request failed. Please try again later."
  );
}
if (typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const a = $("text-a"),
    b = $("text-b"),
    nameA = $("name-a"),
    nameB = $("name-b");
  const radios = [...document.querySelectorAll("[name=pick]")];
  let busy = false;
  const names = () => ({
    text_a: nameA.value.trim() || "restaurant A",
    text_b: nameB.value.trim() || "restaurant B",
  });
  const pick = () => radios.find((r) => r.checked)?.value;
  function clearResult() {
    $("result").hidden = true;
    ["a", "b"].forEach((side) => {
      $("panel-" + side).classList.remove("model-selected");
      $("badge-" + side).textContent =
        pick() === "text_" + side ? "YOUR PICK" : "";
    });
  }
  function edited(event) {
    // Changing the experience invalidates both the old prediction and old choice.
    if (event && [a, b, nameA, nameB].includes(event.target))
      radios.forEach((r) => (r.checked = false));
    $("count-a").textContent = `${a.value.length} / 2000`;
    $("count-b").textContent = `${b.value.length} / 2000`;
    $("choice-a").textContent = names().text_a;
    $("choice-b").textContent = names().text_b;
    clearResult();
    $("status").textContent = pick()
      ? "Your pick is set. Compare it with the model."
      : "Choose which experience you’d rate higher before comparing.";
  }
  [a, b, nameA, nameB].forEach((input) =>
    input.addEventListener("input", edited),
  );
  radios.forEach((r) => r.addEventListener("change", edited));
  examples.forEach(([label, firstName, secondName, first, second]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => {
      if (busy) return;
      nameA.value = firstName;
      nameB.value = secondName;
      a.value = first;
      b.value = second;
      radios.forEach((r) => (r.checked = false));
      edited();
    });
    $("examples").append(button);
  });
  $("swap").onclick = () => {
    if (busy) return;
    const previous = pick();
    [a.value, b.value] = [b.value, a.value];
    [nameA.value, nameB.value] = [nameB.value, nameA.value];
    radios.forEach((r) => (r.checked = previous && r.value !== previous));
    edited();
  };
  fetch("/health")
    .then((r) => r.json())
    .then((d) => {
      $("health").textContent =
        d.status === "ok"
          ? "● MODEL READY"
          : "○ MODEL UNAVAILABLE / MAY BE STARTING";
    })
    .catch(() => {
      $("health").textContent = "○ BACKEND UNREACHABLE";
    });
  $("compare-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy) return;
    clearResult();
    const invalidName = [nameA, nameB].find(
      (input) => !input.value.trim() || input.value.length > 80,
    );
    const invalidReview = [a, b].find(
      (input) =>
        input.value.replace(/\s/gu, "").length < 40 ||
        input.value.length > 2000,
    );
    if (invalidName || invalidReview || !pick()) {
      $("status").textContent = invalidName
        ? "Give both restaurants a name (1–80 characters). Names are only display labels."
        : invalidReview
          ? "Write at least 40 non-whitespace characters in each review, and at most 2,000 characters total per review."
          : "Choose which experience you’d give a higher rating.";
      (invalidName || invalidReview || radios[0]).focus();
      return;
    }
    busy = true;
    const submittedNames = names(),
      submittedPick = pick();
    const controls = [
      ...document.querySelectorAll(
        "form button, form input, textarea, #examples button",
      ),
    ];
    controls.forEach((c) => (c.disabled = true));
    $("compare").textContent = "Comparing…";
    $("compare-form").setAttribute("aria-busy", "true");
    $("status").textContent =
      "Waiting for the model. Your comparison may share a batch with other requests.";
    const slow = setTimeout(() => {
      $("status").textContent =
        "Still waiting. The service may be starting or handling other requests; no result has been returned yet.";
    }, 4000);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 25000);
    const start = performance.now();
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text_a: a.value, text_b: b.value }),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(errorMessage(response.status));
      const data = await response.json();
      const elapsed = performance.now() - start;
      const view = viewResult(data, submittedNames);
      $("health").textContent = "● MODEL READY";
      $("result-title").textContent = view.title;
      $("score").textContent = view.score;
      $("variant").textContent = view.variant;
      $("latency").textContent = `${elapsed.toFixed(0)} ms`;
      $("your-pick").textContent = submittedNames[submittedPick];
      $("model-pick").textContent = submittedNames[data.preferred];
      $("agreement").textContent =
        data.preferred === submittedPick
          ? "Your pick and the model’s prediction agree."
          : "Your pick and the model’s prediction differ. The model only sees the review text—not everything about your experience.";
      ["a", "b"].forEach((side) => {
        const modelPick = data.preferred === "text_" + side;
        $("panel-" + side).classList.toggle("model-selected", modelPick);
        $("badge-" + side).textContent = [
          submittedPick === "text_" + side && "YOUR PICK",
          modelPick && "MODEL PICK",
        ]
          .filter(Boolean)
          .join(" / ");
      });
      $("telemetry").replaceChildren();
      const values = [
        ["Route", data.route],
        ["Actual batch size", data.timing.batch_size],
        ...[
          ["Queue / request", "queue_ms"],
          ["Compute lock / batch", "lock_wait_ms"],
          ["Tokenization / batch", "tokenization_ms"],
          ["Device transfer / batch", "transfer_ms"],
          ["Model + softmax / batch", "model_ms"],
          ["Server / request", "server_ms"],
        ].map(([label, key]) => [
          label,
          Number.isFinite(data.timing[key])
            ? `${data.timing[key].toFixed(2)} ms`
            : "Not reported",
        ]),
      ];
      values.forEach(([label, value]) => {
        const row = document.createElement("div");
        const term = document.createElement("span");
        const val = document.createElement("strong");
        term.textContent = label;
        val.textContent = value ?? "Not reported";
        row.append(term, val);
        $("telemetry").append(row);
      });
      renderRequestVisual($("request-visual"), data.timing);
      $("result").hidden = false;
      $("status").textContent =
        "Comparison complete. This is a model prediction, not a verified rating.";
      $("result").focus({ preventScroll: true });
    } catch (error) {
      $("status").textContent =
        error.name === "AbortError"
          ? "The browser timed out after 25 seconds. No prediction is available. Please try later."
          : error instanceof TypeError
            ? "Cannot reach the backend. Check your connection or try later."
            : error.message;
    } finally {
      clearTimeout(slow);
      clearTimeout(timeout);
      busy = false;
      controls.forEach((c) => (c.disabled = false));
      $("compare").textContent = "Compare with the model ↗";
      $("compare-form").setAttribute("aria-busy", "false");
    }
  });
}
