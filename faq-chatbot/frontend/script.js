/**
 * Frontend logic for the modular FAQ Chatbot (Module 5).
 *
 * Connects to the FastAPI backend on http://127.0.0.1:8000:
 *   - GET  /api/health  -> Check server status and FAQ count
 *   - GET  /api/faqs    -> Load starter quick-prompt chips
 *   - POST /api/chat    -> Send user question and display reply + confidence score
 */

const API_BASE = "http://127.0.0.1:8000";
const INITIAL_CHIP_COUNT = 6;

const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");
const statusBadge = document.getElementById("status-badge");
const statusText = document.getElementById("status-text");
const connectionBanner = document.getElementById("connection-banner");
const retryBtn = document.getElementById("retry-btn");
const quickChips = document.getElementById("quick-chips");
const toggleChipsBtn = document.getElementById("toggle-chips-btn");

let allFaqs = [];
let showAllChips = false;
let isSending = false;

/**
 * Update the header status pill and offline banner.
 */
function setConnectionState(online, faqCount = 0) {
  statusBadge.classList.remove("status-checking", "status-online", "status-offline");

  if (online) {
    statusBadge.classList.add("status-online");
    statusText.textContent = faqCount ? `Online · ${faqCount} FAQs` : "Online";
    connectionBanner.classList.add("hidden");
  } else {
    statusBadge.classList.add("status-offline");
    statusText.textContent = "Offline";
    connectionBanner.classList.remove("hidden");
  }
}

/**
 * Render clickable starter FAQ chips fetched from GET /api/faqs.
 */
function renderChips() {
  quickChips.innerHTML = "";

  if (!allFaqs.length) {
    toggleChipsBtn.classList.add("hidden");
    return;
  }

  const visibleFaqs = showAllChips ? allFaqs : allFaqs.slice(0, INITIAL_CHIP_COUNT);

  visibleFaqs.forEach((faq) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = faq.question;
    chip.title = `Category: ${faq.category}`;
    chip.addEventListener("click", () => {
      if (isSending) return;
      messageInput.value = faq.question;
      sendMessage(faq.question);
    });
    quickChips.appendChild(chip);
  });

  if (allFaqs.length > INITIAL_CHIP_COUNT) {
    toggleChipsBtn.classList.remove("hidden");
    toggleChipsBtn.textContent = showAllChips
      ? "Show fewer"
      : `Show all (${allFaqs.length})`;
  } else {
    toggleChipsBtn.classList.add("hidden");
  }
}

/**
 * Copy text to clipboard with a safe fallback for local file:// pages.
 */
async function copyTextToClipboard(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.style.position = "fixed";
  textarea.style.left = "-9999px";
  document.body.appendChild(textarea);
  textarea.focus();
  textarea.select();
  const copied = document.execCommand("copy");
  document.body.removeChild(textarea);

  if (!copied) {
    throw new Error("Copy command failed");
  }
}

/**
 * Scroll the chat container to the newest message.
 */
function scrollToBottom() {
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Create a confidence badge describing the cosine similarity score.
 */
function createConfidenceBadge(score, matched) {
  const percent = Math.round(score * 100);
  const badge = document.createElement("span");
  badge.classList.add("confidence-badge");

  if (!matched) {
    badge.classList.add("confidence-low");
    badge.textContent = `No match (${percent}%)`;
  } else if (score >= 0.55) {
    badge.classList.add("confidence-high");
    badge.textContent = `Confidence: ${percent}%`;
  } else {
    badge.classList.add("confidence-medium");
    badge.textContent = `Confidence: ${percent}%`;
  }

  badge.title = `Cosine similarity score: ${score.toFixed(4)}`;
  return badge;
}

/**
 * Append a user or bot message bubble to the chat stream.
 */
function appendMessage({ role, text, meta = null, isError = false }) {
  const row = document.createElement("div");
  row.className = `message-row ${role}${isError ? " error" : ""}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.appendChild(bubble);

  // Add subtle metadata controls (confidence badge, copy button, NLP details) for bot replies.
  if (role === "bot" && !isError) {
    const metaRow = document.createElement("div");
    metaRow.className = "message-meta";

    if (meta && typeof meta.score === "number") {
      const matched = Boolean(meta.matched_question);
      metaRow.appendChild(createConfidenceBadge(meta.score, matched));
    }

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "meta-btn";
    copyBtn.textContent = "Copy";
    copyBtn.setAttribute("aria-label", "Copy answer to clipboard");
    copyBtn.addEventListener("click", async () => {
      try {
        await copyTextToClipboard(text);
        copyBtn.textContent = "Copied";
        copyBtn.classList.add("copied");
        setTimeout(() => {
          copyBtn.textContent = "Copy";
          copyBtn.classList.remove("copied");
        }, 1600);
      } catch {
        copyBtn.textContent = "Failed";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1600);
      }
    });
    metaRow.appendChild(copyBtn);

    // Collapsible NLP inspector so learners can see the matched FAQ and tokens.
    if (meta && (meta.tokens || meta.matched_question)) {
      const detailsBtn = document.createElement("button");
      detailsBtn.type = "button";
      detailsBtn.className = "meta-btn";
      detailsBtn.textContent = "NLP details";
      detailsBtn.setAttribute("aria-expanded", "false");

      const detailsPanel = document.createElement("div");
      detailsPanel.className = "nlp-details hidden";

      const matchedLine = document.createElement("div");
      matchedLine.textContent = meta.matched_question
        ? `Matched FAQ: ${meta.matched_question}`
        : "Matched FAQ: None (below similarity threshold)";
      detailsPanel.appendChild(matchedLine);

      const tokensLine = document.createElement("div");
      tokensLine.textContent = "Tokens: ";
      const tokensCode = document.createElement("code");
      tokensCode.textContent = meta.tokens || "(none)";
      tokensLine.appendChild(tokensCode);
      detailsPanel.appendChild(tokensLine);

      detailsBtn.addEventListener("click", () => {
        const isHidden = detailsPanel.classList.toggle("hidden");
        detailsBtn.setAttribute("aria-expanded", String(!isHidden));
        detailsBtn.textContent = isHidden ? "NLP details" : "Hide details";
      });

      metaRow.appendChild(detailsBtn);
      row.appendChild(metaRow);
      row.appendChild(detailsPanel);
    } else {
      row.appendChild(metaRow);
    }
  }

  chatMessages.appendChild(row);
  scrollToBottom();
  return row;
}

/**
 * Show an animated loading indicator while waiting for the backend response.
 */
function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row bot";
  row.setAttribute("aria-label", "Assistant is typing");

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const dots = document.createElement("div");
  dots.className = "typing-indicator";
  dots.innerHTML = "<span></span><span></span><span></span>";

  bubble.appendChild(dots);
  row.appendChild(bubble);
  chatMessages.appendChild(row);
  scrollToBottom();
  return row;
}

/**
 * Show the default welcome message.
 */
function showWelcomeMessage() {
  chatMessages.innerHTML = "";
  appendMessage({
    role: "bot",
    text: "Hello! Ask me anything about CloudNote accounts, billing, security, or features. You can also click one of the starter questions above.",
  });
}

/**
 * Send a user query to POST /api/chat and render the bot reply.
 */
async function sendMessage(rawText) {
  const message = rawText.trim();
  if (!message || isSending) return;

  isSending = true;
  sendBtn.disabled = true;
  messageInput.value = "";

  appendMessage({ role: "user", text: message });
  const loadingRow = appendTypingIndicator();

  try {
    const response = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      const detail = errData.detail || `Server returned HTTP ${response.status}.`;
      throw new Error(detail);
    }

    const data = await response.json();
    loadingRow.remove();
    setConnectionState(true, allFaqs.length);

    appendMessage({
      role: "bot",
      text: data.reply,
      meta: {
        matched_question: data.matched_question,
        score: data.score,
        tokens: data.tokens,
      },
    });
  } catch (error) {
    loadingRow.remove();
    const isNetworkError = error instanceof TypeError;

    if (isNetworkError) {
      setConnectionState(false);
      appendMessage({
        role: "bot",
        isError: true,
        text: "I could not reach the FastAPI backend on http://127.0.0.1:8000. Please start the server with:\nuvicorn backend.app:app --reload --port 8000",
      });
    } else {
      appendMessage({
        role: "bot",
        isError: true,
        text: `Something went wrong: ${error.message}`,
      });
    }
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    messageInput.focus();
  }
}

/**
 * Check backend health and load starter FAQ chips on startup.
 */
async function initializeApp() {
  try {
    const [healthRes, faqsRes] = await Promise.all([
      fetch(`${API_BASE}/api/health`),
      fetch(`${API_BASE}/api/faqs`),
    ]);

    if (!healthRes.ok || !faqsRes.ok) {
      throw new Error("Backend returned an unexpected status.");
    }

    const health = await healthRes.json();
    const faqs = await faqsRes.json();

    allFaqs = Array.isArray(faqs) ? faqs : [];
    setConnectionState(true, health.faq_count ?? allFaqs.length);
    renderChips();
  } catch {
    setConnectionState(false);
  }
}

// --- Event Listeners --------------------------------------------------------

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(messageInput.value);
});

toggleChipsBtn.addEventListener("click", () => {
  showAllChips = !showAllChips;
  renderChips();
});

clearBtn.addEventListener("click", () => {
  showWelcomeMessage();
  messageInput.focus();
});

retryBtn.addEventListener("click", () => {
  initializeApp();
});

// Boot up
showWelcomeMessage();
initializeApp();
