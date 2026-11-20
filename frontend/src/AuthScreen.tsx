import { useState } from "react";
import Logo from "./Logo";
import { guestLogin, login, setToken, signup, type User } from "./api";

type Props = { onSignedIn: (user: User) => void; serverStatus: string };

const HIGHLIGHTS = [
  { icon: "🧭", title: "Plans like an agent", text: "An orchestrator breaks requests into steps and delegates to specialists." },
  { icon: "🔍", title: "Hybrid document search", text: "Dense + keyword retrieval on Pinecone, fused with reciprocal rank fusion." },
  { icon: "🖼️", title: "Reads charts & tables", text: "Gemini vision extracts figures from PDFs and shows them with answers." },
];

export default function AuthScreen({ onSignedIn, serverStatus }: Props) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState<"" | "form" | "guest">("");

  async function finish(action: () => Promise<{ token: string; user: User }>, kind: "form" | "guest") {
    setError("");
    setBusy(kind);
    try {
      const res = await action();
      setToken(res.token);
      onSignedIn(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy("");
    }
  }

  function submit(e: React.FormEvent) {
    e.preventDefault();
    if (mode === "signup" && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    finish(() => (mode === "login" ? login(email, password) : signup(email, password)), "form");
  }

  return (
    <div className="auth">
      <div className="aurora" aria-hidden="true"><span /><span /><span /></div>

      <section className="auth-hero">
        <div className="brand brand-lg">
          <Logo size={48} />
          <div>
            <h1>Deep Agent</h1>
            <p>Multi-agent RAG assistant</p>
          </div>
        </div>
        <h2 className="hero-title">
          Ask your documents.<br />
          <span className="gradient-text">Watch the agents work.</span>
        </h2>
        <ul className="highlights">
          {HIGHLIGHTS.map((h) => (
            <li key={h.title}>
              <span className="highlight-icon">{h.icon}</span>
              <div>
                <strong>{h.title}</strong>
                <p>{h.text}</p>
              </div>
            </li>
          ))}
        </ul>
        <p className="stack">LangGraph · FastAPI · Pinecone · Gemini · React</p>
      </section>

      <section className="auth-card glass">
        <button className="demo-btn" onClick={() => finish(guestLogin, "guest")} disabled={!!busy}>
          {busy === "guest" ? "Starting your demo…" : "✨ Try the demo — no sign-up"}
        </button>
        <p className="demo-note">Private guest session · kept for 7 days</p>

        <div className="divider"><span>or {mode === "login" ? "sign in" : "create an account"}</span></div>

        <form onSubmit={submit}>
          <label>
            Email
            <input type="email" autoComplete="email" required value={email}
              placeholder="you@example.com" onChange={(e) => setEmail(e.target.value)} />
          </label>
          <label>
            Password
            <input type="password" required minLength={mode === "signup" ? 8 : undefined}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              placeholder={mode === "signup" ? "At least 8 characters" : "••••••••"}
              value={password} onChange={(e) => setPassword(e.target.value)} />
          </label>
          {error && <div className="auth-error">{error}</div>}
          <button type="submit" className="primary-btn" disabled={!!busy}>
            {busy === "form" ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
          </button>
        </form>

        <p className="auth-switch">
          {mode === "login" ? "New here?" : "Already have an account?"}{" "}
          <button type="button" onClick={() => { setMode(mode === "login" ? "signup" : "login"); setError(""); }}>
            {mode === "login" ? "Create an account" : "Sign in"}
          </button>
        </p>

        {serverStatus === "waking" && (
          <p className="auth-wake">⏳ Waking up the server (free tier) — the first request can take about a minute.</p>
        )}
      </section>
    </div>
  );
}
