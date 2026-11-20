import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  API_URL,
  checkHealth,
  figureUrl,
  streamChat,
  uploadDocument,
  type Figure,
  type Source,
  type Step,
  type Todo,
} from "./api";

type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  steps?: Step[];
  todos?: Todo[];
  figures?: Figure[];
  sources?: Source[];
  error?: boolean;
  pending?: boolean;
};

type ServerStatus = "checking" | "waking" | "online" | "offline";

const EXAMPLES = [
  { icon: "📊", text: "How many units were shipped in Q4?" },
  { icon: "🧠", text: "What is the Transformer architecture? Show the diagram." },
  { icon: "🌦️", text: "What's the weather in Berlin for the next 3 days?" },
  { icon: "💱", text: "Convert 500 USD to INR" },
  { icon: "🗓️", text: "Which public holidays does India have in December?" },
  { icon: "🧭", text: "Compare Q2 and Q4 shipments, then check the weather in Pune" },
];

const CAPABILITIES = [
  ["🔍", "Hybrid RAG", "Pinecone dense + sparse, RRF fusion"],
  ["🖼️", "PDF figures", "PyMuPDF + Gemini vision OCR"],
  ["🤝", "Specialist subagents", "Weather, currency, holidays"],
  ["🐘", "Memory", "Postgres-backed conversation threads"],
];

const newThreadId = () => `t_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
const uid = () => crypto.randomUUID();

export default function App() {
  const [threadId, setThreadId] = useState(() => localStorage.getItem("threadId") || newThreadId());
  const [messages, setMessages] = useState<Message[]>(() => {
    try {
      return JSON.parse(localStorage.getItem("messages") || "[]");
    } catch {
      return [];
    }
  });
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<ServerStatus>("checking");
  const [uploads, setUploads] = useState<{ name: string; state: "indexing" | "done" | "error"; note: string }[]>([]);
  const [lightbox, setLightbox] = useState<Figure | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => localStorage.setItem("threadId", threadId), [threadId]);
  useEffect(() => {
    localStorage.setItem("messages", JSON.stringify(messages.filter((m) => !m.pending)));
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Free-tier servers sleep; ping /health and tell the user if it's waking up.
  useEffect(() => {
    const slow = setTimeout(() => setStatus((s) => (s === "checking" ? "waking" : s)), 2500);
    checkHealth().then((ok) => setStatus(ok ? "online" : "offline"));
    return () => clearTimeout(slow);
  }, []);

  const updateMessage = (id: string, patch: (m: Message) => Message) =>
    setMessages((all) => all.map((m) => (m.id === id ? patch(m) : m)));

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);

    const assistantId = uid();
    setMessages((all) => [
      ...all,
      { id: uid(), role: "user", text: question },
      { id: assistantId, role: "assistant", text: "", steps: [], pending: true },
    ]);

    try {
      for await (const event of streamChat(question, threadId)) {
        if (event.type === "step") {
          updateMessage(assistantId, (m) => ({ ...m, steps: [...(m.steps || []), event] }));
        } else if (event.type === "todos") {
          updateMessage(assistantId, (m) => ({ ...m, todos: event.todos }));
        } else if (event.type === "answer") {
          updateMessage(assistantId, (m) => ({
            ...m,
            text: event.text,
            figures: event.figures,
            sources: event.sources,
            pending: false,
          }));
        } else if (event.type === "error") {
          updateMessage(assistantId, (m) => ({ ...m, text: event.message, error: true, pending: false }));
        }
      }
    } catch (err) {
      updateMessage(assistantId, (m) => ({
        ...m,
        text: err instanceof Error ? err.message : "Something went wrong.",
        error: true,
        pending: false,
      }));
    } finally {
      updateMessage(assistantId, (m) => (m.pending ? { ...m, pending: false, text: m.text || "No response." } : m));
      setBusy(false);
    }
  }

  async function onUpload(file: File) {
    setUploads((u) => [{ name: file.name, state: "indexing", note: "Reading pages and figures…" }, ...u]);
    const set = (state: "done" | "error", note: string) =>
      setUploads((u) => u.map((x) => (x.name === file.name && x.state === "indexing" ? { ...x, state, note } : x)));
    try {
      set("done", await uploadDocument(file));
    } catch (err) {
      set("error", err instanceof Error ? err.message : "Upload failed");
    }
  }

  function resetChat() {
    setMessages([]);
    setThreadId(newThreadId());
  }

  return (
    <div className="layout">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <span className="logo">🤖</span>
          <div>
            <h1>Deep Agent</h1>
            <p>Multi-agent RAG assistant</p>
          </div>
        </div>

        <button className="new-chat" onClick={resetChat}>＋ New chat</button>

        <section>
          <h2>Knowledge base</h2>
          <div
            className="dropzone"
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const file = e.dataTransfer.files[0];
              if (file) onUpload(file);
            }}
          >
            <span>📄</span>
            <strong>Drop a file or click to upload</strong>
            <small>PDF, MD, TXT, CSV · max 10 MB · PDFs up to 30 pages</small>
          </div>
          <input
            ref={fileRef}
            type="file"
            accept=".pdf,.md,.txt,.csv"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onUpload(file);
              e.target.value = "";
            }}
          />
          <ul className="uploads">
            {uploads.map((u, i) => (
              <li key={i} className={u.state}>
                <span className="dot" />
                <div>
                  <strong>{u.name}</strong>
                  <small>{u.note}</small>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <section>
          <h2>Under the hood</h2>
          <ul className="caps">
            {CAPABILITIES.map(([icon, title, desc]) => (
              <li key={title}>
                <span>{icon}</span>
                <div>
                  <strong>{title}</strong>
                  <small>{desc}</small>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <footer className={`status ${status}`}>
          <span className="dot" />
          {status === "online" && "API online"}
          {status === "checking" && "Connecting…"}
          {status === "waking" && "Waking up server (free tier, ~1 min)…"}
          {status === "offline" && `API unreachable (${API_URL})`}
        </footer>
      </aside>

      <main className="chat">
        <header className="topbar">
          <button className="menu" onClick={() => setSidebarOpen((o) => !o)} aria-label="Toggle sidebar">☰</button>
          <span>Ask about your documents, weather, currency or holidays</span>
        </header>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <h2>What can I help you with?</h2>
              <p>
                An orchestrator agent plans each request and calls document search or specialist
                subagents. Try an example, or upload your own PDF.
              </p>
              <div className="examples">
                {EXAMPLES.map((ex) => (
                  <button key={ex.text} onClick={() => send(ex.text)} disabled={busy}>
                    <span>{ex.icon}</span>
                    {ex.text}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => (
            <div key={m.id} className={`message ${m.role}`}>
              {m.role === "assistant" && <div className="avatar">🤖</div>}
              <div className={`bubble ${m.error ? "error" : ""}`}>
                {m.role === "assistant" && (m.steps?.length || 0) > 0 && (
                  <details className="steps" open={m.pending}>
                    <summary>
                      {m.pending ? "Working…" : `${m.steps!.length} step${m.steps!.length > 1 ? "s" : ""}`}
                    </summary>
                    <ol>
                      {m.steps!.map((s, i) => (
                        <li key={i}>
                          <span className="step-label">{s.label}</span>
                          {s.detail && <span className="step-detail">{s.detail}</span>}
                        </li>
                      ))}
                    </ol>
                    {m.todos && m.todos.length > 0 && (
                      <ul className="todos">
                        {m.todos.map((t, i) => (
                          <li key={i} className={t.status}>
                            {t.status === "completed" ? "✅" : t.status === "in_progress" ? "🔄" : "⏳"} {t.content}
                          </li>
                        ))}
                      </ul>
                    )}
                  </details>
                )}

                {m.pending && !m.text ? (
                  <div className="typing"><span /><span /><span /></div>
                ) : m.role === "assistant" ? (
                  <div className="markdown">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.text}</ReactMarkdown>
                  </div>
                ) : (
                  <p>{m.text}</p>
                )}

                {m.figures && m.figures.length > 0 && (
                  <div className="figures">
                    {m.figures.map((f) => (
                      <figure key={f.id} onClick={() => setLightbox(f)}>
                        <img src={figureUrl(f.id)} alt={f.caption} loading="lazy"
                          onError={(e) => ((e.target as HTMLImageElement).closest("figure")!.style.display = "none")} />
                        <figcaption>{f.kind} · page {f.page}</figcaption>
                      </figure>
                    ))}
                  </div>
                )}

                {m.sources && m.sources.length > 0 && (
                  <div className="sources">
                    {m.sources.map((s, i) => (
                      <span key={i} className="chip">📄 {s.file}{s.page ? ` · p.${s.page}` : ""}</span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <textarea
            value={input}
            placeholder="Ask anything…"
            rows={1}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
          />
          <button type="submit" disabled={busy || !input.trim()} aria-label="Send">➤</button>
        </form>
      </main>

      {lightbox && (
        <div className="lightbox" onClick={() => setLightbox(null)}>
          <figure onClick={(e) => e.stopPropagation()}>
            <img src={figureUrl(lightbox.id)} alt={lightbox.caption} />
            <figcaption>
              <strong>{lightbox.kind} · page {lightbox.page}</strong>
              <p>{lightbox.caption}</p>
            </figcaption>
          </figure>
        </div>
      )}
    </div>
  );
}
