import { useState } from "react";
import { login, setToken, signup, type User } from "./api";

type Props = { onSignedIn: (user: User) => void; serverStatus: string };

export default function AuthScreen({ onSignedIn, serverStatus }: Props) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    if (mode === "signup" && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    setBusy(true);
    try {
      const res = mode === "login" ? await login(email, password) : await signup(email, password);
      setToken(res.token);
      onSignedIn(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth">
      <div className="auth-card">
        <div className="brand">
          <span className="logo">🤖</span>
          <div>
            <h1>Deep Agent</h1>
            <p>Multi-agent RAG assistant</p>
          </div>
        </div>

        <h2>{mode === "login" ? "Sign in" : "Create an account"}</h2>
        <p className="auth-sub">
          {mode === "login"
            ? "Your chats and documents are saved to your account."
            : "Free demo account. Your documents stay private to you."}
        </p>

        <form onSubmit={submit}>
          <label>
            Email
            <input type="email" autoComplete="email" required value={email}
              onChange={(e) => setEmail(e.target.value)} />
          </label>
          <label>
            Password
            <input type="password" required minLength={mode === "signup" ? 8 : undefined}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              value={password} onChange={(e) => setPassword(e.target.value)} />
          </label>
          {mode === "signup" && <small className="auth-hint">At least 8 characters.</small>}
          {error && <div className="auth-error">{error}</div>}
          <button type="submit" disabled={busy}>
            {busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
          </button>
        </form>

        <p className="auth-switch">
          {mode === "login" ? "New here?" : "Already have an account?"}{" "}
          <button type="button" onClick={() => { setMode(mode === "login" ? "signup" : "login"); setError(""); }}>
            {mode === "login" ? "Create an account" : "Sign in"}
          </button>
        </p>

        {serverStatus === "waking" && (
          <p className="auth-wake">⏳ Waking up the server (free tier). The first request can take about a minute.</p>
        )}
      </div>
    </div>
  );
}
