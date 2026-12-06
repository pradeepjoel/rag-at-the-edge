const byId = (id) => document.getElementById(id);
const modeNames = { lexical: "Keyword", dense: "Semantic", hybrid: "Hybrid" };
let activeRequest;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Please check your question and try again.",
    );
  }
  return data;
}

function sourceCitation(sentence) {
  let link;
  try {
    const url = new URL(sentence.url);
    if (["http:", "https:"].includes(url.protocol)) link = url.href;
  } catch {
    /* Local documents have a file reference. */
  }
  const label = link
    ? "View source · " + sentence.title + " ↗"
    : "Source · " + sentence.source;
  const node = element(link ? "a" : "span", label, "citation");
  if (link) {
    node.href = link;
    node.target = "_blank";
    node.rel = "noopener noreferrer";
  }
  return node;
}

function renderAnswer(result) {
  const box = byId("answer");
  box.replaceChildren();
  byId("latency").textContent =
    modeNames[result.mode] + " · " + Math.round(result.latency_ms) + " ms";
  if (result.abstained) {
    box.append(
      element("h3", "Insufficient evidence", "answer-title"),
      element("p", result.answer, "answer-text"),
    );
  } else if (result.generation_status === "generated") {
    box.append(
      element("h3", "Local synthesis", "answer-title"),
      element("p", result.answer, "answer-text"),
    );
    for (const citation of result.sentences) {
      const excerpt = element(
        "blockquote",
        "[" + citation.passage + "] " + citation.text,
      );
      excerpt.append(element("br"), sourceCitation(citation));
      box.append(excerpt);
    }
  } else {
    box.append(
      element("h3", result.sentences[0].title, "answer-title"),
      element(
        "p",
        result.sentences.map((s) => s.text).join(" "),
        "answer-text",
      ),
      sourceCitation(result.sentences[0]),
    );
  }

  if (result.generation_status.startsWith("fallback_")) {
    const explanation =
      result.generation_status === "fallback_model_unavailable"
        ? "The local model is unavailable. Showing the source extract."
        : "The model returned an unverifiable citation. Showing the source extract.";
    box.append(element("p", explanation, "muted"));
  }
  const hits = byId("hits");
  hits.replaceChildren();
  byId("count").textContent = result.retrieved_chunks.length + " matches";
  for (const [i, hit] of result.retrieved_chunks.entries()) {
    const details = element("details");
    const summary = element("summary");
    summary.append(
      element("span", String(i + 1).padStart(2, "0"), "rank"),
      element("span", hit.title),
    );
    const metric = {
      lexical: "BM25",
      dense: "cosine similarity",
      hybrid: "reciprocal rank fusion",
    }[result.mode];
    details.append(
      summary,
      element("p", hit.text),
      element(
        "p",
        "Passage " +
          (hit.chunk_number + 1) +
          " · " +
          metric +
          " " +
          hit.score.toFixed(4),
        "rank",
      ),
    );
    hits.append(details);
  }
  if (!result.retrieved_chunks.length)
    hits.append(element("p", "No matching passages.", "muted"));
}

async function ask() {
  const input = byId("question");
  const question = input.value.trim();
  if (!question) {
    input.focus();
    return;
  }
  const selected = document.querySelector('input[name="mode"]:checked');
  if (!selected) return;
  if (activeRequest) activeRequest.abort();
  const request = new AbortController();
  activeRequest = request;
  byId("submit").disabled = true;
  byId("answer-card").setAttribute("aria-busy", "true");
  byId("answer").replaceChildren(
    element("p", "Searching the local index…", "muted"),
  );
  byId("hits").replaceChildren();
  byId("latency").textContent = "";
  byId("count").textContent = "";
  try {
    const result = await fetchJSON("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        mode: selected.value,
        answer_style: byId("style").value,
      }),
      signal: request.signal,
    });
    if (request === activeRequest) renderAnswer(result);
  } catch (error) {
    if (request === activeRequest && error.name !== "AbortError")
      byId("answer").replaceChildren(element("p", error.message, "muted"));
  } finally {
    if (request === activeRequest) {
      byId("answer-card").setAttribute("aria-busy", "false");
      byId("submit").disabled = false;
    }
  }
}

async function loadProfile() {
  const meta = await fetchJSON("/api/index");
  const weather =
    Object.keys(meta.kinds || {}).length === 1 && meta.kinds.glossary;
  byId("heading").textContent = weather
    ? "Weather reference desk"
    : "Document reference desk";
  byId("profile-title").textContent = weather
    ? "Weather glossary"
    : "Document collection";
  byId("source-name").textContent = weather
    ? "U.S. National Weather Service"
    : Object.keys(meta.inputs || {})
        .slice(0, 3)
        .join(", ");
  byId("documents").textContent = meta.number_of_documents.toLocaleString();
  byId("chunks").textContent = meta.number_of_chunks.toLocaleString();
  byId("revision").textContent = (meta.build_id || "legacy").slice(0, 10);
  const histogram = meta.profile?.word_histogram || [];
  if (histogram.length) {
    byId("distribution").hidden = false;
    const max = Math.max(...histogram.map((item) => item.count));
    for (const item of histogram) {
      const row = element("div", undefined, "bar-row");
      const track = element("div", undefined, "bar-box");
      const bar = element("div", undefined, "bar");
      bar.style.width = (100 * item.count) / max + "%";
      track.append(bar);
      row.append(
        element("span", item.label),
        track,
        element("span", item.count.toLocaleString()),
      );
      byId("bars").append(row);
    }
  }
  for (const mode of meta.modes) {
    const label = element("label");
    const radio = element("input");
    radio.type = "radio";
    radio.name = "mode";
    radio.value = mode;
    radio.checked = mode === meta.default_mode;
    radio.addEventListener("change", ask);
    label.append(radio, element("span", modeNames[mode]));
    byId("options").append(label);
  }
  if (meta.llm_model) {
    byId("style-row").hidden = false;
    byId("style").addEventListener("change", ask);
  }
  for (const question of meta.examples) {
    const example = element("button", question);
    example.type = "button";
    example.addEventListener("click", () => {
      byId("question").value = question;
      ask();
    });
    byId("examples").append(example);
  }
  if (meta.examples.length) {
    byId("question").value = meta.examples[0];
    await ask();
  }
}

byId("searchform").addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
loadProfile().catch((error) => {
  byId("answer").replaceChildren(element("p", error.message, "muted"));
});
