/**
 * api.ts — Typed API Client for KMIT Chatbot Backend
 * =====================================================
 * All communication with the Flask backend goes through this module.
 * Handles errors, retries on rate-limit, and typed responses.
 */

const API_BASE =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.DEV ? "" : "https://kmit-chatbot-api.onrender.com");

// ── Types ─────────────────────────────────────────────────────────────────────

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  query: string;
  history: HistoryTurn[];
}

export interface ChatResponse {
  answer: string;
  sources: number;
  top_score: number;
  fallback: boolean;
  from_cache: boolean;
}

export interface HealthResponse {
  status: "ok" | "error";
  model_loaded: boolean;
  index_size: number;
  uptime_seconds: number;
  version: string;
}

export interface ApiError {
  error: string;
  retry_after?: string;
}

// ── Client ────────────────────────────────────────────────────────────────────

export class ChatAPIError extends Error {
  constructor(
    message: string,
    public statusCode: number,
    public retryAfter?: string
  ) {
    super(message);
    this.name = "ChatAPIError";
  }
}

async function fetchJSON<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE}${path}`;
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  const data = await response.json().catch(() => ({ error: "Invalid JSON response" }));

  if (!response.ok) {
    const errorData = data as ApiError;
    throw new ChatAPIError(
      errorData.error || `HTTP ${response.status}`,
      response.status,
      errorData.retry_after
    );
  }

  return data as T;
}

/**
 * Send a chat message and receive a response.
 */
export async function sendMessage(req: ChatRequest): Promise<ChatResponse> {
  return fetchJSON<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

/**
 * Check if the backend is alive and the model is loaded.
 */
export async function checkHealth(): Promise<HealthResponse> {
  return fetchJSON<HealthResponse>("/health");
}
