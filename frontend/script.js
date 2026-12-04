const API_BASE = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);
const fileInput = $("file-input");
const dropZone = $("drop-zone");
const uploadStatus = $("upload-status");
const documentList = $("document-list");
const documentCount = $("document-count");
const indexedLabel = $("indexed-label");
const connectionLabel = $("connection-label");
const researchForm = $("research-form");
const queryInput = $("research-query");
const searchButton = $("search-button");
const answerSection = $("answer-section");
const answerNode = $("answer");
const answerStatus = $("answer-status");
const sourcesNode = $("sources");
const sourceCount = $("source-count");
const copyButton = $("copy-answer");

let currentAnswer = "";
let indexedDocuments = [];

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : await response.text();
  if (!response.ok) {
    const message = typeof data === "object" ? data.detail || JSON.stringify(data) : data;
    throw new Error(message || `Request failed (${response.status})`);
  }
  return data;
}

function setUploadMessage(message, isError = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error", isError);
}

async function checkHealth() {
  try {
    const health = await apiRequest("/api/health");
    if (!health.chat_model_available || !health.embedding_model_available) {
      connectionLabel.textContent = "Model missing — check Ollama";
      return;
    }
    connectionLabel.textContent = "Local engine connected";
  } catch {
    connectionLabel.textContent = "Backend unavailable";
  }
}

function renderDocuments(documents) {
  indexedDocuments = documents;
  documentCount.textContent = String(documents.length);
  indexedLabel.textContent = `${documents.length} paper${documents.length === 1 ? "" : "s"} indexed`;
  documentList.replaceChildren();

  if (!documents.length) {
    const empty = document.createElement("p");
    empty.className = "empty-library";
    empty.textContent = "Your indexed papers will appear here.";
    documentList.append(empty);
    return;
  }

  for (const doc of documents) {
    const item = document.createElement("div");
    item.className = "document-item";

    const info = document.createElement("div");
    const name = document.createElement("div");
    name.className = "document-name";
    name.textContent = doc.filename;
    const meta = document.createElement("div");
    meta.className = "document-meta";
    meta.textContent = `${doc.total_pages} pages · ${doc.total_chunks} chunks · Indexed`;
    info.append(name, meta);

    const remove = document.createElement("button");
    remove.className = "delete-doc";
    remove.type = "button";
    remove.title = `Remove ${doc.filename}`;
    remove.setAttribute("aria-label", `Remove ${doc.filename}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => deleteDocument(doc));

    item.append(info, remove);
    documentList.append(item);
  }
}

async function refreshDocuments() {
  try {
    const result = await apiRequest("/api/documents");
    renderDocuments(result.documents || []);
  } catch (error) {
    setUploadMessage(`Could not load document library: ${error.message}`, true);
  }
}

async function deleteDocument(doc) {
  if (!window.confirm(`Remove "${doc.filename}" and its indexed passages?`)) return;
  try {
    await apiRequest(`/api/documents/${encodeURIComponent(doc.document_id)}`, {
      method: "DELETE",
    });
    setUploadMessage(`Removed ${doc.filename}.`);
    await refreshDocuments();
  } catch (error) {
    setUploadMessage(`Could not remove document: ${error.message}`, true);
  }
}

async function uploadFiles(files) {
  const pdfs = Array.from(files).filter(file =>
    file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")
  );
  if (!pdfs.length) {
    setUploadMessage("Choose one or more PDF files.", true);
    return;
  }

  for (let i = 0; i < pdfs.length; i++) {
    const file = pdfs[i];
    setUploadMessage(`Indexing ${i + 1}/${pdfs.length}: ${file.name}\nExtracting text, creating chunks and generating local embeddings…`);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const result = await apiRequest("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      setUploadMessage(`Indexed: ${result.filename}\n${result.total_pages} pages · ${result.total_chunks} chunks stored.`);
      await refreshDocuments();
    } catch (error) {
      setUploadMessage(`Failed: ${file.name}\n${error.message}`, true);
    }
  }
  fileInput.value = "";
}

fileInput.addEventListener("change", event => uploadFiles(event.target.files));

dropZone.addEventListener("dragover", event => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
dropZone.addEventListener("drop", event => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  uploadFiles(event.dataTransfer.files);
});

$("refresh-documents").addEventListener("click", refreshDocuments);
$("new-research").addEventListener("click", () => {
  queryInput.value = "";
  answerSection.hidden = true;
  queryInput.focus();
});
document.querySelectorAll(".suggestion").forEach(button => {
  button.addEventListener("click", () => {
    queryInput.value = button.dataset.prompt || "";
    queryInput.focus();
  });
});

function addSourceCards(sources) {
  sourcesNode.replaceChildren();
  sourceCount.textContent = `${sources.length} SOURCE${sources.length === 1 ? "" : "S"}`;
  for (const source of sources) {
    const card = document.createElement("div");
    card.className = "source-card";
    const file = document.createElement("div");
    file.className = "source-file";
    file.textContent = source.filename;
    const page = document.createElement("div");
    page.className = "source-page";
    page.textContent = `Page ${source.page} · Chunk ${source.chunk_index}`;
    const distance = document.createElement("div");
    distance.className = "source-distance";
    distance.textContent = Number.isFinite(source.distance)
      ? `Cosine distance: ${source.distance.toFixed(4)}`
      : "Retrieved passage";
    card.append(file);
    if (source.type === "WEB" && source.url) {
      const link = document.createElement("a");
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "source-page";
      link.textContent = "Open original webpage ↗";
      card.append(link);
    } else {
      card.append(page);
    }
    card.append(distance);
    sourcesNode.append(card);
  }
}

async function streamResearch(query) {
  const response = await fetch(`${API_BASE}/api/research/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, scope: $("research-scope").value }),
  });
  if (!response.ok) {
    let message = `Research request failed (${response.status})`;
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {}
    throw new Error(message);
  }
  if (!response.body) throw new Error("Streaming is not supported by this browser.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processEvent = rawEvent => {
    const dataLine = rawEvent.split("\n").find(line => line.startsWith("data:"));
    if (!dataLine) return;
    const payload = JSON.parse(dataLine.slice(5).trim());
    if (payload.type === "sources") {
      addSourceCards(payload.sources || []);
      answerStatus.textContent = "Evidence retrieved. Generating answer…";
    } else if (payload.type === "token") {
      currentAnswer += payload.content;
      answerNode.textContent = currentAnswer;
      answerStatus.textContent = "Writing evidence-grounded answer…";
    } else if (payload.type === "done") {
      answerStatus.textContent = "Research response complete.";
    } else if (payload.type === "error") {
      throw new Error(payload.message || "The research stream failed.");
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";
    for (const rawEvent of events) processEvent(rawEvent);
  }
  buffer += decoder.decode();
  if (buffer.trim()) processEvent(buffer);
}

researchForm.addEventListener("submit", async event => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (query.length < 3) {
    answerSection.hidden = false;
    answerStatus.textContent = "Enter a research question with at least 3 characters.";
    return;
  }
  const scope = $("research-scope").value;
  if (!indexedDocuments.length && scope === "library") {
    answerSection.hidden = false;
    answerStatus.textContent = "Upload and index at least one PDF, or switch to Free web search.";
    return;
  }

  currentAnswer = "";
  answerNode.textContent = "";
  sourcesNode.replaceChildren();
  sourceCount.textContent = "0 SOURCES";
  answerSection.hidden = false;
  answerStatus.textContent = "Searching your research library…";
  searchButton.disabled = true;
  searchButton.textContent = "Researching…";

  try {
    await streamResearch(query);
    if (!currentAnswer) {
      answerStatus.textContent = "No answer was generated. Try a more specific question.";
    }
  } catch (error) {
    answerStatus.textContent = `Research error: ${error.message}`;
  } finally {
    searchButton.disabled = false;
    searchButton.innerHTML = 'Research <span>↗</span>';
  }
});

copyButton.addEventListener("click", async () => {
  if (!currentAnswer) return;
  try {
    await navigator.clipboard.writeText(currentAnswer);
    copyButton.textContent = "Copied";
    setTimeout(() => copyButton.textContent = "Copy answer", 1400);
  } catch {
    answerStatus.textContent = "Clipboard access was blocked by the browser.";
  }
});

checkHealth();
refreshDocuments();
