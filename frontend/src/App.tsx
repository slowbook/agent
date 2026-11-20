import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import AuthScreen from "./AuthScreen";
import Logo from "./Logo";
import {
  API_URL,
  checkHealth,
  deleteConversation,
  figureUrl,
  getMessages,
  getToken,
  listConversations,
  listDocuments,
  me,
  setToken,
  setUnauthorizedHandler,
  upgradeAccount,
  streamChat,
  uploadDocument,
  type ChatMessage,
  type ConversationSummary,
  type Figure,
  type User,
} from "./api";

type Message = ChatMessage & { pending?: boolean };
type ServerStatus = "checking" | "waking" | "online" | "offline";
type Upload = { id: string; name: string; state: "indexing" | "done" | "error"; note: string };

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

const STEP_ICONS: Record<string, string> = {
  query_rag_pipeline: "🔎",
  index_document_tool: "📥",
  get_weather: "🌦️",
  convert_currency: "💱",
  get_public_holidays: "🗓️",
  write_todos: "📝",
  task: "🤝",
};

const newConversationId = () => `c_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
const uid = () => crypto.randomUUID();

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [status, setStatus] = useState<ServerStatus>("checking");

  const signOut = useCallback(() => {
    setToken(null);
    setUser(null);
  }, []);

  // Restore the session; an expired token sends the user back to sign-in.
  useEffect(() => {
    setUnauthorizedHandler(signOut);
    const slow = setTimeout(() => setStatus((s) => (s === "checking" ? "waking" : s)), 2500);
    checkHealth().then((ok) => setStatus(ok ? "online" : "offline"));
    if (!getToken()) {
      setAuthChecked(true);
    } else {
      me().then(setUser).catch(() => setToken(null)).finally(() => setAuthChecked(true));
    }
    return () => clearTimeout(slow);
  }, [signOut]);

  if (!authChecked) {
    return (
      <div className="loading-screen">
        <Logo size={52} />
        <div className="typing"><span /><span /><span /></div>
      </div>
    );
  }
  if (!user) return <AuthScreen onSignedIn={setUser} serverStatus={status} />;
  return <ChatApp user={user} status={status} onSignOut={signOut} onUserChange={setUser} />;
}

type ChatAppProps = {
  user: User;
  status: ServerStatus;
  onSignOut: () => void;
  onUserChange: (user: User) => void;
};

function ChatApp({ user, status, onSignOut, onUserChange }: ChatAppProps) {
  const [showUpgrade, setShowUpgrade] = useState(false);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeId, setActiveId] = useState<string>(newConversationId);
  const [messagesById, setMessagesById] = useState<Record<string, Message[]>>({});
  const [loadingChat, setLoadingChat] = useState(false);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [lightbox, setLightbox] = useState<Figure | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const messages = messagesById[activeId] ?? [];

  const refreshConversations = useCallback(() => {
    listConversations().then(setConversations).catch(() => {});
  }, []);

  // Load this account's chats and documents.
  useEffect(() => {
    refreshConversations();
    listDocuments()
      .then((docs) =>
        setUploads(docs.map((d) => ({
          id: uid(),
          name: d.file_name,
          state: d.status === "done" ? "done" : "error",
          note: d.status === "done" ? `Indexed ${new Date(d.created_at).toLocaleDateString()}` : "Indexing failed",
        }))),
      )
      .catch(() => {});
  }, [refreshConversations]);

  // Braces matter: newer browsers return a Promise from scrollIntoView, and
  // React would treat a returned value as a cleanup function and crash.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, activeId]);

  // Image viewer: close with Esc, and with the phone's Back button.
  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeLightbox();
    };
    const onPop = () => setLightbox(null);
    history.pushState({ lightbox: true }, "");
    window.addEventListener("keydown", onKey);
    window.addEventListener("popstate", onPop);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("popstate", onPop);
    };
  }, [lightbox]);

  function closeLightbox() {
    if (history.state?.lightbox) history.back(); // fires popstate, which closes it
    else setLightbox(null);
  }

  const updateMessage = (convId: string, id: string, patch: (m: Message) => Message) =>
    setMessagesById((all) => ({
      ...all,
      [convId]: (all[convId] || []).map((m) => (m.id === id ? patch(m) : m)),
    }));

  async function openChat(id: string) {
    setActiveId(id);
    setSidebarOpen(false);
    if (messagesById[id]) return;
    setLoadingChat(true);
    try {
      const loaded = await getMessages(id);
      setMessagesById((all) => ({ ...all, [id]: loaded }));
    } catch {
      setMessagesById((all) => ({
        ...all,
        [id]: [{ id: uid(), role: "assistant", text: "Couldn't load this chat.", error: true }],
      }));
    } finally {
      setLoadingChat(false);
    }
  }

  function newChat() {
    setActiveId(newConversationId()); // created on the server with its first message
    setSidebarOpen(false);
  }

  async function removeChat(id: string) {
    setConversations((all) => all.filter((c) => c.id !== id));
    setMessagesById(({ [id]: _removed, ...rest }) => rest);
    if (id === activeId) newChat();
    await deleteConversation(id).catch(() => refreshConversations());
  }

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);

    const convId = activeId;
    const assistantId = uid();
    setMessagesById((all) => ({
      ...all,
      [convId]: [
        ...(all[convId] || []),
        { id: uid(), role: "user", text: question },
        { id: assistantId, role: "assistant", text: "", steps: [], pending: true },
      ],
    }));
    const update = (patch: (m: Message) => Message) => updateMessage(convId, assistantId, patch);

    try {
      for await (const event of streamChat(question, convId)) {
        if (event.type === "step") {
          update((m) => ({ ...m, steps: [...(m.steps || []), event] }));
        } else if (event.type === "todos") {
          update((m) => ({ ...m, todos: event.todos }));
        } else if (event.type === "answer") {
          update((m) => ({ ...m, text: event.text, figures: event.figures, sources: event.sources, pending: false }));
        } else if (event.type === "error") {
          update((m) => ({ ...m, text: event.message, error: true, pending: false }));
        }
      }
    } catch (err) {
      update((m) => ({
        ...m,
        text: err instanceof Error ? err.message : "Something went wrong.",
        error: true,
        pending: false,
      }));
    } finally {
      update((m) => (m.pending ? { ...m, pending: false, text: m.text || "No response." } : m));
      setBusy(false);
      refreshConversations();
    }
  }

  async function onUpload(file: File) {
    const id = uid();
    setUploads((u) => [{ id, name: file.name, state: "indexing", note: "Reading pages and figures…" }, ...u]);
    const set = (state: "done" | "error", note: string) =>
      setUploads((u) => u.map((x) => (x.id === id ? { ...x, state, note } : x)));
    try {
      set("done", await uploadDocument(file));
    } catch (err) {
      set("error", err instanceof Error ? err.message : "Upload failed");
    }
  }

  return (
    <div className="layout">
      <div className="aurora" aria-hidden="true"><span /><span /><span /></div>
      {sidebarOpen && <div className="scrim" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar glass ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <Logo size={38} />
          <div>
            <h1>Deep Agent</h1>
            <p>Multi-agent RAG assistant</p>
          </div>
        </div>

        {user.is_guest && (
          <div className="guest-banner">
            <strong>Guest session</strong>
            <span>Your chats are kept for 7 days.</span>
            <button onClick={() => setShowUpgrade(true)}>Save them — create account</button>
          </div>
        )}

        <button className="new-chat" onClick={newChat}><span>＋</span> New chat</button>

        {conversations.length > 0 && (
          <section>
            <h2>Chats</h2>
            <ul className="chats">
              {conversations.map((c) => (
                <li key={c.id} className={c.id === activeId ? "active" : ""}>
                  <button className="chat-title" onClick={() => openChat(c.id)} title={c.title}>
                    {c.title}
                  </button>
                  <button className="chat-delete" onClick={() => removeChat(c.id)} aria-label="Delete chat">
                    ✕
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        <section>
          <h2>Your documents</h2>
          <p className="hint">Private to your account. Everyone can also ask about the demo docs.</p>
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
            {uploads.map((u) => (
              <li key={u.id} className={u.state}>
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

        <footer className="account">
          <div className={`status ${status}`}>
            <span className="dot" />
            {status === "online" && "API online"}
            {status === "checking" && "Connecting…"}
            {status === "waking" && "Waking up server (free tier, ~1 min)…"}
            {status === "offline" && `API unreachable (${API_URL})`}
          </div>
          <div className="account-row">
            <span title={user.email}>{user.is_guest ? "Guest" : user.email}</span>
            <button onClick={onSignOut}>Sign out</button>
          </div>
        </footer>
      </aside>

      <main className="chat">
        <header className="topbar">
          <button className="menu" onClick={() => setSidebarOpen((o) => !o)} aria-label="Toggle sidebar">☰</button>
          <span>Ask about your documents, weather, currency or holidays</span>
        </header>

        <div className="messages">
          {loadingChat && <div className="typing"><span /><span /><span /></div>}

          {!loadingChat && messages.length === 0 && (
            <div className="empty">
              <Logo size={56} />
              <h2>
                What can I <span className="gradient-text">help you with?</span>
              </h2>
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
              {m.role === "assistant" && <div className="avatar"><Logo size={30} /></div>}
              <div className={`bubble ${m.error ? "error" : ""}`}>
                {m.role === "assistant" && (m.steps?.length || 0) > 0 && (
                  <details className="steps" open={m.pending}>
                    <summary>
                      {m.pending ? "Working…" : `${m.steps!.length} step${m.steps!.length > 1 ? "s" : ""}`}
                    </summary>
                    <ol>
                      {m.steps!.map((s, i) => (
                        <li key={i}>
                          <span className="step-icon">{STEP_ICONS[s.tool] || "⚙️"}</span>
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

      {showUpgrade && (
        <UpgradeModal
          onClose={() => setShowUpgrade(false)}
          onUpgraded={(u) => {
            onUserChange(u);
            setShowUpgrade(false);
          }}
        />
      )}

      {lightbox && (
        <div className="lightbox" onClick={closeLightbox}>
          <button className="lightbox-close" onClick={closeLightbox} aria-label="Close image">✕</button>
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

function UpgradeModal({ onClose, onUpgraded }: { onClose: () => void; onUpgraded: (user: User) => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const res = await upgradeAccount(email, password);
      setToken(res.token);
      onUpgraded(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal glass" onClick={(e) => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose} aria-label="Close">✕</button>
        <h2>Keep your chats</h2>
        <p>Add an email and password. Your chats and documents stay with your account on every device.</p>
        <form onSubmit={submit}>
          <input type="email" required placeholder="you@example.com" autoComplete="email"
            value={email} onChange={(e) => setEmail(e.target.value)} />
          <input type="password" required minLength={8} placeholder="Password (8+ characters)"
            autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} />
          {error && <div className="auth-error">{error}</div>}
          <button type="submit" className="primary-btn" disabled={busy}>
            {busy ? "Saving…" : "Create account"}
          </button>
        </form>
      </div>
    </div>
  );
}
