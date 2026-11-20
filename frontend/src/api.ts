const raw = (import.meta.env.VITE_API_URL as string | undefined) || "http://localhost:8000";
// Render's fromService gives a bare host; add the scheme if it's missing.
export const API_URL = (raw.startsWith("http") ? raw : `https://${raw}`).replace(/\/$/, "");

export type Figure = { id: string; page: number | null; kind: string; caption: string };
export type Source = { file: string; page: number | null };
export type Todo = { content?: string; status?: string };
export type Step = { tool: string; label: string; detail?: string | null };

export type AgentEvent =
  | ({ type: "step" } & Step)
  | { type: "todos"; todos: Todo[] }
  | { type: "answer"; text: string; figures: Figure[]; sources: Source[] }
  | { type: "error"; message: string };

export const figureUrl = (id: string) => `${API_URL}/figures/${id}`;

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    return body.detail || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

/** Random ID per browser; scopes uploaded documents and chat threads to this visitor. */
export function getUserId(): string {
  let id = localStorage.getItem("userId");
  if (!id) {
    id = `u_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
    localStorage.setItem("userId", id);
  }
  return id;
}

/** POST /chat and yield Server-Sent Events as they arrive. */
export async function* streamChat(message: string, threadId: string): AsyncGenerator<AgentEvent> {
  const res = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, thread_id: threadId, user_id: getUserId() }),
  });
  if (!res.ok || !res.body) throw new Error(await errorMessage(res));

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

export async function uploadDocument(file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  form.append("user_id", getUserId());
  const res = await fetch(`${API_URL}/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await errorMessage(res));
  return (await res.json()).message;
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
