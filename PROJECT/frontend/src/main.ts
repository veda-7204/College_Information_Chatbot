/**
 * main.ts — Chatbot Widget Entry Point
 * Injects the floating chatbot button and chat window into any host page.
 */
import "./style.css";
import { sendMessage, checkHealth, HistoryTurn, ChatAPIError } from "./api";

// ── State ─────────────────────────────────────────────────────────────────────
let history: HistoryTurn[] = [];
let isOpen = false;
let isTyping = false;

// ── DOM Helpers ───────────────────────────────────────────────────────────────
function $(sel: string): HTMLElement {
  return document.querySelector(sel) as HTMLElement;
}

function createMessageEl(role: "user" | "bot", text: string): HTMLElement {
  const wrap = document.createElement("div");
  wrap.className = `msg msg-${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  wrap.appendChild(bubble);
  return wrap;
}

function createTypingIndicator(): HTMLElement {
  const wrap = document.createElement("div");
  wrap.className = "msg msg-bot";
  wrap.id = "typing-indicator";
  wrap.innerHTML = `<div class="bubble typing"><span></span><span></span><span></span></div>`;
  return wrap;
}

function appendMessage(role: "user" | "bot", text: string): void {
  const container = $("#messages");
  container.appendChild(createMessageEl(role, text));
  container.scrollTop = container.scrollHeight;
}

function showTyping(): void {
  if (isTyping) return;
  isTyping = true;
  const container = $("#messages");
  container.appendChild(createTypingIndicator());
  container.scrollTop = container.scrollHeight;
}

function hideTyping(): void {
  isTyping = false;
  const indicator = document.getElementById("typing-indicator");
  if (indicator) indicator.remove();
}

function setInputEnabled(enabled: boolean): void {
  const input = $("#chat-input") as HTMLInputElement;
  const btn = $("#send-btn") as HTMLButtonElement;
  input.disabled = !enabled;
  btn.disabled = !enabled;
}

// ── Chat Logic ────────────────────────────────────────────────────────────────
async function handleSend(): Promise<void> {
  const input = $("#chat-input") as HTMLInputElement;
  const query = input.value.trim();
  if (!query || isTyping) return;

  input.value = "";
  appendMessage("user", query);
  showTyping();
  setInputEnabled(false);

  // Optimistically add to history
  history.push({ role: "user", content: query });

  try {
    const res = await sendMessage({ query, history: history.slice(0, -1) });
    hideTyping();

    const answer = res.answer;
    appendMessage("bot", answer);
    history.push({ role: "assistant", content: answer });

    // Keep history from growing too large
    if (history.length > 20) {
      history = history.slice(-20);
    }
  } catch (err) {
    hideTyping();
    history.pop(); // undo optimistic add

    if (err instanceof ChatAPIError) {
      if (err.statusCode === 429) {
        appendMessage(
          "bot",
          `⚠️ You're sending messages too quickly. Please wait ${err.retryAfter || "a moment"} and try again.`
        );
      } else if (err.statusCode === 400) {
        appendMessage("bot", `⚠️ ${err.message}`);
      } else {
        appendMessage("bot", "⚠️ Something went wrong. Please try again.");
      }
    } else {
      appendMessage("bot", "⚠️ Could not connect to the server. Please check your connection.");
    }
  } finally {
    setInputEnabled(true);
    ($("#chat-input") as HTMLInputElement).focus();
  }
}

// ── Widget Toggle ─────────────────────────────────────────────────────────────
function toggleWidget(): void {
  isOpen = !isOpen;
  const widget = $("#chat-widget");
  const toggleBtn = $("#toggle-btn");

  widget.classList.toggle("open", isOpen);
  toggleBtn.setAttribute("aria-expanded", String(isOpen));
  toggleBtn.innerHTML = isOpen ? "✕" : "💬";

  if (isOpen) {
    setTimeout(() => ($("#chat-input") as HTMLInputElement).focus(), 300);
  }
}

// ── Render UI ─────────────────────────────────────────────────────────────────
function renderWidget(): void {
  const app = document.getElementById("root")!;

  app.innerHTML = `
    <!-- Floating toggle button -->
    <button id="toggle-btn" class="toggle-btn" aria-label="Open KMIT Assistant" aria-expanded="false">
      💬
    </button>

    <!-- Chat widget -->
    <div id="chat-widget" class="chat-widget" role="dialog" aria-label="KMIT Assistant">
      <div class="chat-header">
        <div class="header-info">
          <div class="avatar">🎓</div>
          <div>
            <div class="header-title">KMIT Assistant</div>
            <div class="header-sub">Ask me about events, exams, portals...</div>
          </div>
        </div>
        <button class="close-btn" id="close-btn" aria-label="Close chat">✕</button>
      </div>

      <div id="messages" class="messages" role="log" aria-live="polite" aria-label="Chat messages">
        <!-- Welcome message injected by JS -->
      </div>

      <div class="input-area">
        <input
          type="text"
          id="chat-input"
          class="chat-input"
          placeholder="Ask about exams, events, portals..."
          maxlength="500"
          autocomplete="off"
          aria-label="Type your message"
        />
        <button id="send-btn" class="send-btn" aria-label="Send message">
          ➤
        </button>
      </div>
    </div>
  `;

  // Inject welcome message
  appendMessage("bot", "👋 Hi! I'm the KMIT Assistant. Ask me about exams, events, attendance, portals, clubs, and more!");

  // Event listeners
  $("#toggle-btn").addEventListener("click", toggleWidget);
  $("#close-btn").addEventListener("click", toggleWidget);
  $("#send-btn").addEventListener("click", handleSend);
  $("#chat-input").addEventListener("keydown", (e: Event) => {
    if ((e as KeyboardEvent).key === "Enter" && !(e as KeyboardEvent).shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });
}

// ── Init ──────────────────────────────────────────────────────────────────────
async function init(): Promise<void> {
  renderWidget();

  // Health check — show a banner if backend is down
  try {
    const health = await checkHealth();
    if (health.status !== "ok" || !health.model_loaded) {
      appendMessage("bot", "⚠️ The assistant is warming up. Please try again in a moment.");
    }
  } catch {
    // Silently handle — chatbot still renders, first real query will fail gracefully
    console.warn("KMIT Chatbot: backend health check failed.");
  }
}

init();
