const byId = id => document.getElementById(id);
const query = byId("query");
const reader = byId("reader");
const library = byId("library");
let documents = [];
let busy = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {method: "POST", body};
  if (typeof body === "string") options.headers = {"Content-Type": "application/json"};
  const response = await fetch("/api/" + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check your input.");
  return data;
}

function notice(text, error = false) {
  byId("notice").textContent = text;
  byId("notice").classList.toggle("error", error);
}

async function run(action) {
  if (busy) return;
  busy = true;
  document.querySelectorAll("button").forEach(button => button.disabled = true);
  try {
    await action();
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    document.querySelectorAll("button").forEach(button => button.disabled = false);
  }
}

function toggleLibrary(show) {
  library.classList.toggle("visible", show);
  byId("open-library").setAttribute("aria-expanded", String(show));
  if (show) byId("close-library").focus();
  else if (window.innerWidth <= 850) byId("open-library").focus();
}

function badge(name) {
  const type = name.split(".").pop().toLowerCase().replace("markdown", "md");
  return element("span", type.toUpperCase(), "type " + type);
}

async function refresh() {
  const stats = await api("stats");
  documents = stats.documents;
  byId("count").textContent = documents.length;
  byId("chunks").textContent = stats.chunks.toLocaleString();
  byId("dim").textContent = stats.dimension;
  byId("size").textContent = (stats.index_bytes / 1048576).toFixed(1) + " MiB";
  byId("empty").hidden = documents.length > 0;
  byId("samples").hidden = !documents.length;
  byId("documents").replaceChildren(...documents.map(doc => {
    const item = element("li");
    const button = element("button");
    button.title = doc.name + " · " + doc.chunks + " passages";
    button.append(badge(doc.name), element("span", doc.name, "filename"));
    button.onclick = () => run(() => showSource(doc));
    item.append(button);
    return item;
  }));
}

async function showSource(doc, hit) {
  const page = hit?.page || 1;
  const {text} = await api("documents/" + doc.id + "/pages/" + page);
  const source = byId("source");
  const pdf = doc.name.toLowerCase().endsWith(".pdf");
  byId("title").textContent = doc.name + (pdf ? " · Page " + page : "");
  const navigation = byId("pages");
  navigation.replaceChildren();
  if (doc.pages > 1) {
    for (const [label, target] of [["Previous page", page - 1], ["Next page", page + 1]]) {
      if (target < 1 || target > doc.pages) continue;
      const button = element("button", label, "context");
      button.onclick = () => run(() => showSource(doc, {page: target}));
      navigation.append(button);
    }
  }
  if (hit?.start !== undefined) {
    // Python offsets count Unicode code points, while JS strings use UTF-16.
    const chars = Array.from(text);
    const selection = element("mark", chars.slice(hit.start, hit.end).join(""));
    source.replaceChildren(chars.slice(0, hit.start).join(""), selection, chars.slice(hit.end).join(""));
  } else {
    source.textContent = text;
  }
  if (library.classList.contains("visible")) toggleLibrary(false);
  if (!reader.open) reader.showModal();
  reader.scrollTop = 0;
  source.querySelector("mark")?.scrollIntoView({block: "center"});
}

function resultRow(hit) {
  const item = element("li");
  const head = element("div", undefined, "result-head");
  const pdf = hit.name.toLowerCase().endsWith(".pdf");
  const label = pdf ? "Page " + hit.page : "Passage " + hit.passage;
  const score = element("span", hit.similarity.toFixed(3), "score");
  score.title = "Cosine similarity";
  const meter = element("span", undefined, "meter");
  const fill = element("i");
  fill.style.width = Math.max(0, Math.min(1, hit.similarity)) * 100 + "%";
  meter.append(fill);
  score.prepend(meter);
  head.append(badge(hit.name), element("h3", hit.name), element("span", label, "location"), score);
  const button = element("button", "View in context ↗", "context");
  button.onclick = () => run(() => showSource(documents.find(doc => doc.id === hit.document), hit));
  item.append(head, element("p", hit.excerpt, "excerpt"), button);
  return item;
}

async function search() {
  const text = query.value.trim();
  if (!text) return notice("Enter a search query.", true);
  if (!documents.length) return notice("Import documents or load the samples first.");
  notice("Searching…");
  const data = await api("search", JSON.stringify({query: text}));
  query.value = text;
  byId("matches").textContent = data.hits.length + " matches";
  byId("timings").textContent = "Retrieval " + data.retrieval_ms.toFixed(3) +
    " ms · Total " + data.total_ms.toFixed(1) + " ms · Cosine similarity";
  byId("hits").replaceChildren(...data.hits.map(resultRow));
  byId("results").hidden = false;
  notice("");
}

async function ingest(files) {
  toggleLibrary(false);
  notice("Indexing documents…");
  const body = new FormData();
  for (const file of files) body.append("files", file);
  const report = await api(files.length ? "import" : "samples", body);
  await refresh();
  const added = report.files.filter(file => file.status === "indexed").length;
  const duplicates = report.files.filter(file => file.status === "duplicate").length;
  const errors = report.files.filter(file => file.status === "error");
  const summary = [added + " indexed"];
  if (duplicates) summary.push(duplicates + " already in library");
  const problems = errors.map(file => file.name + " — " + file.reason);
  notice([summary.join(" · "), ...problems].join("\n"), errors.length > 0);
  if (added && !errors.length && !files.length) {
    query.value = "How can I bring back a deleted table?";
    await search();
  } else if (added) {
    byId("results").hidden = true;
    query.focus();
  }
}

byId("open-library").onclick = () => toggleLibrary(true);
byId("close-library").onclick = () => toggleLibrary(false);
byId("close-reader").onclick = () => reader.close();
byId("samples").onclick = byId("try-samples").onclick = () => run(() => ingest([]));
byId("upload").onclick = () => byId("files").click();
byId("files").onchange = event => {
  const files = Array.from(event.target.files);
  event.target.value = "";
  if (files.length) run(() => ingest(files));
};
byId("search").onsubmit = event => {
  event.preventDefault();
  run(search);
};
document.querySelectorAll(".suggestions button").forEach(button => {
  button.onclick = () => {
    query.value = button.textContent;
    run(search);
  };
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && library.classList.contains("visible")) toggleLibrary(false);
});
run(refresh);
