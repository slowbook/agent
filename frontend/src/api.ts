const raw = (import.meta.env.VITE_API_URL as string | undefined) || "http://localhost:8000";
// Render's fromService gives a bare host; add the scheme if it's missing.
export const API_URL = (raw.startsWith("http") ? raw : `https://${raw}`).replace(/\/$/, "");

export type Figure = { id: string; page: number | null; kind: string; caption: string };
export type Source = { file: string; page: number | null };
export type Todo = { content?: string; status?: string };
export type Step = { tool: string; label: string; detail?: string | null };
export type User = { id: string; email: string; is_guest?: boolean };
export type ConversationSummary = { id: string; title: string; updated_at: string };
export type DocumentInfo = { file_name: string; status: string; created_at: string };

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  text: string;
  steps?: Step[];
  todos?: Todo[];
  figures?: Figure[];
  sources?: Source[];
  error?: boolean;
};

export type AgentEvent =
  | ({ type: "step" } & Step)
  | { type: "todos"; todos: Todo[] }
  | { type: "answer"; text: string; figures: Figure[]; sources: Source[] }
  | { type: "error"; message: string };

export const figureUrl = (id: string) => `${API_URL}/figures/${id}`;

// --- Session ---------------------------------------------------------------
const TOKEN_KEY = "authToken";
let onUnauthorized: () => void = () => {};

export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (token: string | null) =>
  token ? localStorage.setItem(TOKEN_KEY, token) : localStorage.removeItem(TOKEN_KEY);
export const setUnauthorizedHandler = (fn: () => void) => (onUnauthorized = fn);

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch {
    // The browser hides the reason for network-level failures. The usual
    // causes: the server is waking up, restarted, or crashed mid-request.
    throw new ApiError(
      "Couldn't reach the server, or it stopped responding mid-request. If it was asleep, " +
        "wait a minute and retry. If it keeps happening, check the API logs on Render.",
      0,
    );
  }
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail[0]?.msg || message;
    } catch {
      /* not JSON */
    }
    if (res.status === 401 && token) onUnauthorized();
    throw new ApiError(message, res.status);
  }
  return res;
}

const json = async <T,>(path: string, init?: RequestInit): Promise<T> => (await request(path, init)).json();
const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// --- Auth ------------------------------------------------------------------
type AuthResponse = { token: string; user: User };
export const signup = (email: string, password: string) => json<AuthResponse>("/auth/signup", post({ email, password }));
export const login = (email: string, password: string) => json<AuthResponse>("/auth/login", post({ email, password }));
export const me = () => json<User>("/auth/me");
export const guestLogin = () => json<AuthResponse>("/auth/guest", { method: "POST" });
export const upgradeAccount = (email: string, password: string) =>
  json<AuthResponse>("/auth/upgrade", post({ email, password }));

// --- Conversations and documents ------------------------------------------
export const listConversations = () => json<ConversationSummary[]>("/conversations");
export const getMessages = (id: string) => json<ChatMessage[]>(`/conversations/${id}/messages`);
export const deleteConversation = (id: string) => request(`/conversations/${id}`, { method: "DELETE" });
export const listDocuments = () => json<DocumentInfo[]>("/documents");

export async function uploadDocument(file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  return (await json<{ message: string }>("/upload", { method: "POST", body: form })).message;
}

/** POST /chat and yield Server-Sent Events as they arrive. */
export async function* streamChat(message: string, conversationId: string): AsyncGenerator<AgentEvent> {
  const res = await request("/chat", post({ message, conversation_id: conversationId }));
  if (!res.body) throw new Error("No response stream.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const chunk = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = chunk
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trim())
        .join("");
      if (data) yield JSON.parse(data) as AgentEvent;
    }
  }
}

export async function checkHealth(timeoutMs = 90000): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_URL}/health`, { signal: controller.signal });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}
