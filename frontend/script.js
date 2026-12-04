
const API_BASE = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

// ---------- DOM elements ----------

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
const scopeSelect = $("research-scope");

const answerSection = $("answer-section");
const answerNode = $("answer");
const answerStatus = $("answer-status");

const sourcesNode = $("sources");
const sourceCount = $("source-count");

const copyButton = $("copy-answer");
const newResearchButton = $("new-research");
const refreshButton = $("refresh-documents");

// ---------- Application state ----------

let currentAnswer = "";
let indexedDocuments = [];

let activeController = null;

let lastRenderTime = 0;
let renderScheduled = false;
let renderTimer = null;

const RENDER_INTERVAL = 50;

// ---------- API helper ----------

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);

  const contentType = response.headers.get("content-type") || "";

  let data;

  if (contentType.includes("application/json")) {
    data = await response.json();
  } else {
    data = await response.text();
  }

  if (!response.ok) {
    const message =
      typeof data === "object" && data !== null
        ? data.detail || JSON.stringify(data)
        : data;

    throw new Error(message || `Request failed (${response.status})`);
  }

  return data;
}

// ---------- Safe Markdown rendering ----------

function renderResearchAnswer(markdown) {
  if (!answerNode) return;

  if (!markdown) {
    answerNode.replaceChildren();
    return;
  }

  if (
    typeof marked === "undefined" ||
    typeof DOMPurify === "undefined"
  ) {
    answerNode.textContent = markdown;
    return;
  }

  try {
    const html = marked.parse(markdown, {
      gfm: true,
      breaks: true,
    });

    const cleanHTML = DOMPurify.sanitize(html, {
      USE_PROFILES: { html: true },
      ADD_ATTR: ["target", "rel"],
    });

    answerNode.innerHTML = cleanHTML;

    // Secure external links.
    answerNode.querySelectorAll("a").forEach((link) => {
      try {
        const url = new URL(link.href, window.location.href);

        if (url.protocol === "http:" || url.protocol === "https:") {
          link.target = "_blank";
          link.rel = "noopener noreferrer";
        } else {
          link.removeAttribute("href");
        }
      } catch {
        link.removeAttribute("href");
      }
    });

    // Render mathematical expressions.
    if (typeof renderMathInElement === "function") {
      renderMathInElement(answerNode, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
        ignoredTags: [
          "script",
          "noscript",
          "style",
          "textarea",
          "pre",
          "code",
        ],
      });
    }

  } catch (error) {
    console.error("Markdown rendering error:", error);
    answerNode.textContent = markdown;
  }
}

// ---------- Streaming render scheduler ----------

function scheduleAnswerRender() {
  if (renderScheduled) return;

  const now = performance.now();

  const delay = Math.max(
    0,
    RENDER_INTERVAL - (now - lastRenderTime)
  );

  renderScheduled = true;

  renderTimer = window.setTimeout(() => {
    renderScheduled = false;
    renderTimer = null;

    lastRenderTime = performance.now();

    renderResearchAnswer(currentAnswer);

  }, delay);
}

function flushAnswerRender() {
  if (renderTimer !== null) {
    window.clearTimeout(renderTimer);
  }

  renderTimer = null;
  renderScheduled = false;

  lastRenderTime = performance.now();

  renderResearchAnswer(currentAnswer);
}

// ---------- Status helpers ----------

function setUploadMessage(message, isError = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("error", isError);
}

function setConnectionStatus(message, isError = false) {
  connectionLabel.textContent = message;

  connectionLabel.classList.toggle("text-danger", isError);
  connectionLabel.classList.toggle("text-success", !isError);
}

// ---------- Backend health ----------

async function checkHealth() {
  try {
    const health = await apiRequest("/api/health");

    if (
      !health.chat_model_available ||
      !health.embedding_model_available
    ) {
      setConnectionStatus("Model missing — check Ollama", true);
      return;
    }

    setConnectionStatus("Local engine connected");

  } catch (error) {
    console.error("Health check failed:", error);
    setConnectionStatus("Backend unavailable", true);
  }
}

// ---------- Document library ----------

function renderDocuments(documents) {
  indexedDocuments = documents;

  documentCount.textContent = String(documents.length);

  indexedLabel.textContent =
    `${documents.length} paper${documents.length === 1 ? "" : "s"} indexed`;

  documentList.replaceChildren();

  if (!documents.length) {
    const empty = document.createElement("p");

    empty.className = "empty-library";
    empty.textContent =
      "Your indexed research papers will appear here.";

    documentList.append(empty);
    return;
  }

  for (const doc of documents) {
    const item = document.createElement("div");
    item.className = "document-item";

    const info = document.createElement("div");
    info.className = "document-info";

    const name = document.createElement("div");
    name.className = "document-name";
    name.textContent = doc.filename || "Untitled PDF";

    const meta = document.createElement("div");
    meta.className = "document-meta";

    meta.textContent =
      `${doc.total_pages ?? "?"} pages · ` +
      `${doc.total_chunks ?? "?"} chunks · Indexed`;

    info.append(name, meta);

    const remove = document.createElement("button");

    remove.className = "delete-doc";
    remove.type = "button";
    remove.title = `Remove ${doc.filename}`;
    remove.setAttribute("aria-label", `Remove ${doc.filename}`);
    remove.textContent = "×";

    remove.addEventListener("click", () => {
      deleteDocument(doc);
    });

    item.append(info, remove);
    documentList.append(item);
  }
}

async function refreshDocuments() {
  try {
    const result = await apiRequest("/api/documents");

    renderDocuments(result.documents || []);

  } catch (error) {
    console.error("Document refresh failed:", error);

    setUploadMessage(
      `Could not load document library: ${error.message}`,
      true
    );
  }
}

// ---------- Delete document ----------

async function deleteDocument(doc) {
  const confirmed = window.confirm(
    `Remove "${doc.filename}" and its indexed passages?`
  );

  if (!confirmed) return;

  try {
    await apiRequest(
      `/api/documents/${encodeURIComponent(doc.document_id)}`,
      { method: "DELETE" }
    );

    setUploadMessage(`Removed ${doc.filename}.`);

    await refreshDocuments();

  } catch (error) {
    setUploadMessage(
      `Could not remove document: ${error.message}`,
      true
    );
  }
}

// ---------- PDF upload ----------

async function uploadFiles(files) {
  const pdfs = Array.from(files).filter((file) => {
    return (
      file.type === "application/pdf" ||
      file.name.toLowerCase().endsWith(".pdf")
    );
  });

  if (!pdfs.length) {
    setUploadMessage("Choose one or more PDF files.", true);
    return;
  }

  const invalidFiles = pdfs.filter(
    (file) => file.size > 20 * 1024 * 1024
  );

  if (invalidFiles.length) {
    setUploadMessage(
      `These files exceed the 20 MB limit: ${invalidFiles.map((file) => file.name).join(", ")
      }`,
      true
    );

    return;
  }

  let successfulUploads = 0;

  for (let i = 0; i < pdfs.length; i++) {
    const file = pdfs[i];

    setUploadMessage(
      `Indexing ${i + 1}/${pdfs.length}: ${file.name}\n` +
      "Extracting text, creating chunks and generating local embeddings..."
    );

    const formData = new FormData();
    formData.append("file", file);

    try {
      const result = await apiRequest(
        "/api/documents/upload",
        {
          method: "POST",
          body: formData,
        }
      );

      successfulUploads++;

      setUploadMessage(
        `Indexed: ${result.filename}\n` +
        `${result.total_pages} pages · ` +
        `${result.total_chunks} chunks stored.`
      );

      await refreshDocuments();

    } catch (error) {
      console.error("Upload failed:", error);

      setUploadMessage(
        `Failed: ${file.name}\n${error.message}`,
        true
      );
    }
  }

  fileInput.value = "";

  if (successfulUploads > 0) {
    setUploadMessage(
      `Successfully indexed ${successfulUploads} of ${pdfs.length} PDF file(s).`
    );

    await refreshDocuments();
  }
}

// ---------- File input and drag/drop ----------

fileInput.addEventListener("change", (event) => {
  uploadFiles(event.target.files);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");

  uploadFiles(event.dataTransfer.files);
});

// ---------- Source cards ----------

function addSourceCards(sources) {
  sourcesNode.replaceChildren();

  sourceCount.textContent =
    `${sources.length} SOURCE${sources.length === 1 ? "" : "S"}`;

  if (!sources.length) {
    const empty = document.createElement("p");

    empty.className = "text-muted";
    empty.textContent = "No sources were returned.";

    sourcesNode.append(empty);
    return;
  }

  sources.forEach((source, index) => {
    const card = document.createElement("div");
    card.className = "source-card";

    const type = String(source.type || "PDF").toUpperCase();

    const file = document.createElement("div");
    file.className = "source-file";

    file.textContent =
      `${index + 1}. ${source.filename || "Unknown source"}`;

    const typeLabel = document.createElement("div");
    typeLabel.className = "source-page";

    if (type === "WEB") {
      typeLabel.textContent = "WEB SOURCE";
    } else {
      typeLabel.textContent =
        source.page != null
          ? `PDF · Page ${source.page}`
          : "PDF SOURCE";
    }

    card.append(file, typeLabel);

    if (type === "WEB" && source.url) {
      try {
        const url = new URL(source.url);

        if (
          url.protocol === "http:" ||
          url.protocol === "https:"
        ) {
          const link = document.createElement("a");

          link.href = url.href;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.className = "source-page";
          link.textContent = "Open original webpage ↗";

          card.append(link);
        }
      } catch {
        // Ignore malformed URLs.
      }

    } else if (source.chunk_index != null) {
      const chunk = document.createElement("div");

      chunk.className = "source-distance";
      chunk.textContent = `Chunk ${source.chunk_index}`;

      card.append(chunk);
    }

    if (Number.isFinite(source.distance)) {
      const distance = document.createElement("div");

      distance.className = "source-distance";
      distance.textContent =
        `Cosine distance: ${source.distance.toFixed(4)}`;

      card.append(distance);
    }

    sourcesNode.append(card);
  });
}

// ---------- Server-sent event parser ----------

function parseSSEEvent(rawEvent) {
  const lines = rawEvent.split(/\r?\n/);

  const dataLines = lines
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trimStart());

  if (!dataLines.length) return null;

  const data = dataLines.join("\n");

  try {
    return JSON.parse(data);

  } catch (error) {
    console.error("Invalid SSE JSON:", data, error);

    throw new Error(
      "The server sent an invalid research response."
    );
  }
}

// ---------- Handle backend research events ----------

function processResearchEvent(payload) {
  if (!payload || !payload.type) return;

  switch (payload.type) {

    case "sources": {
      addSourceCards(payload.sources || []);

      answerStatus.textContent =
        "Evidence retrieved. Generating answer...";

      break;
    }

    case "token": {
      if (typeof payload.content === "string") {
        currentAnswer += payload.content;

        scheduleAnswerRender();

        answerStatus.textContent =
          "Writing evidence-grounded answer...";
      }

      break;
    }

    case "done": {
      flushAnswerRender();

      answerStatus.textContent =
        "Research response complete.";

      break;
    }

    case "error": {
      throw new Error(
        payload.message || "The research stream failed."
      );
    }

    case "warning": {
      answerStatus.textContent =
        payload.message ||
        "Some research sources were unavailable.";

      console.warn("[Research X]", payload.message);

      break;
    }

    default: {
      console.warn(
        "Unknown research event:",
        payload.type
      );
    }
  }
}

// ---------- Stream research response ----------

async function streamResearch(query, scope) {
  const controller = new AbortController();

  activeController = controller;

  const response = await fetch(
    `${API_BASE}/api/research/stream`,
    {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
      },

      body: JSON.stringify({
        query,
        scope,
      }),

      signal: controller.signal,
    }
  );

  if (!response.ok) {
    let message =
      `Research request failed (${response.status})`;

    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {
      // Keep default error.
    }

    throw new Error(message);
  }

  if (!response.body) {
    throw new Error(
      "Streaming is not supported by this browser."
    );
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  let buffer = "";
  let receivedDoneEvent = false;

  function processRawEvent(rawEvent) {
    if (!rawEvent.trim()) return;

    const payload = parseSSEEvent(rawEvent);

    if (!payload) return;

    processResearchEvent(payload);

    if (payload.type === "done") {
      receivedDoneEvent = true;
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read();

      if (done) break;

      buffer += decoder.decode(value, {
        stream: true,
      });

      const events = buffer.split(/\r?\n\r?\n/);

      buffer = events.pop() || "";

      for (const rawEvent of events) {
        processRawEvent(rawEvent);
      }
    }

    // Flush any remaining decoder bytes.
    buffer += decoder.decode();

    // Process every remaining complete or incomplete event.
    if (buffer.trim()) {
      const remainingEvents = buffer.split(/\r?\n\r?\n/);

      for (const rawEvent of remainingEvents) {
        processRawEvent(rawEvent);
      }
    }

    flushAnswerRender();

    if (!receivedDoneEvent && currentAnswer) {
      answerStatus.textContent =
        "Connection closed after receiving the answer.";
    }

    if (!receivedDoneEvent && !currentAnswer) {
      throw new Error(
        "The stream ended before an answer was generated."
      );
    }

  } finally {
    reader.releaseLock();

    if (activeController === controller) {
      activeController = null;
    }
  }
}

// ---------- Reset research UI ----------

function resetResearchOutput() {
  currentAnswer = "";

  lastRenderTime = 0;

  if (renderTimer !== null) {
    window.clearTimeout(renderTimer);
  }

  renderTimer = null;
  renderScheduled = false;

  answerNode.replaceChildren();
  sourcesNode.replaceChildren();

  sourceCount.textContent = "0 SOURCES";
}

// ---------- Research form ----------

researchForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const query = queryInput.value.trim();
  const scope = scopeSelect.value;

  if (query.length < 3) {
    answerSection.hidden = false;

    answerStatus.textContent =
      "Enter a research question with at least 3 characters.";

    return;
  }

  if (!["library", "web", "both"].includes(scope)) {
    answerSection.hidden = false;

    answerStatus.textContent =
      "Choose a valid research mode.";

    return;
  }

  if (
    indexedDocuments.length === 0 &&
    scope === "library"
  ) {
    answerSection.hidden = false;

    answerStatus.textContent =
      "Upload and index at least one PDF, or choose Web Search or Both.";

    return;
  }

  // Cancel the previous request if one is still active.
  if (activeController) {
    activeController.abort();
    activeController = null;
  }

  resetResearchOutput();

  answerSection.hidden = false;

  answerStatus.textContent =
    scope === "library"
      ? "Searching your research library..."
      : scope === "web"
        ? "Searching the web..."
        : "Searching your papers and the web...";

  searchButton.disabled = true;
  searchButton.textContent = "Researching...";

  try {
    await streamResearch(query, scope);

    if (!currentAnswer.trim()) {
      answerStatus.textContent =
        "No answer was generated. Try a more specific question.";
    }

  } catch (error) {
    console.error("Research error:", error);

    if (error.name === "AbortError") {
      answerStatus.textContent =
        "Research request cancelled.";
    } else {
      answerStatus.textContent =
        `Research error: ${error.message}`;
    }

  } finally {
    searchButton.disabled = false;

    searchButton.innerHTML =
      'Research <span>↗</span>';

    activeController = null;
  }
});

// ---------- Copy answer ----------

copyButton.addEventListener("click", async () => {
  if (!currentAnswer.trim()) return;

  try {
    await navigator.clipboard.writeText(currentAnswer);

    const previousText = copyButton.textContent;

    copyButton.textContent = "Copied";

    window.setTimeout(() => {
      copyButton.textContent =
        previousText || "Copy answer";
    }, 1500);

  } catch (error) {
    console.error("Clipboard error:", error);

    answerStatus.textContent =
      "Clipboard access was blocked by the browser.";
  }
});

// ---------- New research ----------

newResearchButton.addEventListener("click", () => {
  if (activeController) {
    activeController.abort();
    activeController = null;
  }

  queryInput.value = "";

  resetResearchOutput();

  answerStatus.textContent = "";
  answerSection.hidden = true;

  queryInput.focus();
});

// ---------- Refresh library ----------

refreshButton.addEventListener("click", refreshDocuments);

// ---------- Suggested prompts ----------

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    queryInput.value = button.dataset.prompt || "";
    queryInput.focus();
  });
});

// ---------- Keyboard shortcut ----------

queryInput.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    (event.ctrlKey || event.metaKey)
  ) {
    event.preventDefault();

    if (!searchButton.disabled) {
      researchForm.requestSubmit();
    }
  }
});

// ---------- Initialize application ----------

async function initializeResearchX() {
  await Promise.all([
    checkHealth(),
    refreshDocuments(),
  ]);
}

initializeResearchX();
