const sourceSelect = document.querySelector("#source");
const promptSelect = document.querySelector("#prompt");
const searchSelect = document.querySelector("#search");
const rerankerSelect = document.querySelector("#reranker");
const sourceDetail = document.querySelector("#source-detail");
const form = document.querySelector("#question-form");
const questionInput = document.querySelector("#question");
const submit = document.querySelector("#submit");
const message = document.querySelector("#message");
const answerSection = document.querySelector("#answer-section");
const answer = document.querySelector("#answer");
const answerStatus = document.querySelector("#answer-status");
const references = document.querySelector("#references");
let sources = [];
let busy = false;

function updateSource() {
  const source = sources.find((item) => item.collection === sourceSelect.value);
  sourceDetail.textContent = source
    ? `${source.folder} · ${source.commit.slice(0, 7)}`
    : "Index a repository to get started.";
}

async function loadSettings() {
  try {
    const response = await fetch("/api/settings");
    if (!response.ok) throw new Error("Could not load indexes. Check the server logs and refresh.");
    const settings = await response.json();
    sources = settings.sources;
    sourceSelect.replaceChildren();
    for (const source of sources) {
      const option = document.createElement("option");
      option.value = source.collection;
      option.textContent = `${source.owner}/${source.repo} · ${source.folder}`;
      sourceSelect.append(option);
    }
    if (sources.some((source) => source.collection === settings.default_collection)) {
      sourceSelect.value = settings.default_collection;
    }
    if (!sources.length) {
      sourceSelect.add(new Option("No indexed repositories", ""));
      message.textContent = "No indexes found. Run uv run -m ask_repo.index <url>, then refresh this page.";
    }
    for (const prompt of settings.prompts) promptSelect.add(new Option(prompt, prompt));
    promptSelect.value = settings.default_prompt;
    for (const search of settings.searches) searchSelect.add(new Option(search, search));
    searchSelect.value = settings.default_search;
    searchSelect.disabled = false;
    rerankerSelect.add(new Option(`None · ${settings.top_k} chunks`, ""));
    for (const name of settings.rerankers) {
      rerankerSelect.add(new Option(`${name} · best ${settings.rerank_top_k} of ${settings.rerank_candidates}`, name));
    }
    rerankerSelect.disabled = false;
    if (!promptSelect.value) {
      message.textContent = "The default prompt is missing. Check the prompts folder.";
    }
    sourceSelect.disabled = !sources.length;
    promptSelect.disabled = !settings.prompts.length;
    submit.disabled = !sources.length || !promptSelect.value;
    updateSource();
  } catch (error) {
    message.textContent = error.message || "Could not load indexes. Refresh to try again.";
  }
}

function showSources(items) {
  references.replaceChildren();
  if (!items.length) {
    references.textContent = "No matching source chunks were found.";
    return;
  }
  for (const item of items) {
    const link = document.createElement("a");
    link.className = "reference";
    link.href = item.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const icon = document.createElement("span");
    icon.className = "reference-icon";
    icon.textContent = "↗";
    const detail = document.createElement("span");
    const name = document.createElement("strong");
    name.textContent = item.name;
    const path = document.createElement("small");
    path.textContent = `${item.path} · lines ${item.start}–${item.end}`;
    detail.append(name, path);
    link.append(icon, detail);
    references.append(link);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy) return;
  busy = true;
  submit.disabled = true;
  sourceSelect.disabled = true;
  promptSelect.disabled = true;
  searchSelect.disabled = true;
  rerankerSelect.disabled = true;
  message.textContent = "";
  answer.textContent = "";
  references.textContent = "Searching indexed code…";
  answerSection.hidden = false;
  answerStatus.textContent = rerankerSelect.value ? "SEARCHING AND RERANKING…" : "SEARCHING YOUR CODE…";

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        collection: sourceSelect.value,
        prompt: promptSelect.value,
        search: searchSelect.value,
        reranker: rerankerSelect.value || null,
      }),
    });
    if (!response.ok) {
      const body = await response.json();
      throw new Error(typeof body.detail === "string" ? body.detail : "Could not submit the question.");
    }
    if (!response.body) throw new Error("Streaming is not supported by this browser.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finished = false;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "sources") {
          showSources(event.sources);
          answerStatus.textContent = "GENERATING ANSWER…";
        } else if (event.type === "token") {
          answer.textContent += event.text;
        } else if (event.type === "error") {
          throw new Error(event.message);
        } else if (event.type === "done") {
          finished = true;
        }
      }
      if (done) break;
    }
    if (!finished) throw new Error("The answer was interrupted. Please try again.");
    answerStatus.textContent = "ANSWER COMPLETE";
  } catch (error) {
    answerStatus.textContent = "UNABLE TO COMPLETE";
    message.textContent = error.message || "Something went wrong. Please try again.";
  } finally {
    busy = false;
    submit.disabled = false;
    sourceSelect.disabled = false;
    promptSelect.disabled = false;
    searchSelect.disabled = false;
    rerankerSelect.disabled = false;
  }
});

sourceSelect.addEventListener("change", updateSource);
loadSettings();
