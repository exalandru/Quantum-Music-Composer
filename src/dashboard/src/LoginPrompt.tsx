/**
 * The admin password, asked for when the server demands it.
 *
 * Two modes, chosen by the server's answer rather than guessed: on a server with no password yet, this offers to set
 * one; otherwise it asks.
 */
import { useState } from "react";

import * as api from "./api";
import { messageOf } from "./api";

export function LoginPrompt({
  status,
  onAuthenticated,
}: {
  status: api.SessionStatus;
  onAuthenticated: () => void;
}) {
  const [value, setValue] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const first = !status.passwordSet;

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    const password = value.trim();
    if (!password || busy) return;
    setBusy(true);
    setNote(null);
    try {
      if (first) await api.setPassword(password);
      await api.logIn(password);
      onAuthenticated();
    } catch (cause) {
      setNote(messageOf(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="unreachable login">
      <header>
        <h1>Quantum Music Composer</h1>
        <span className="pill pill-down">{first ? "Unprotected" : "Locked"}</span>
      </header>

      <section className="card login-card">
        <h2>{first ? "Choose an admin password" : "Admin password"}</h2>
        <p className="muted">
          {first
            ? "This server has no admin password. Setting one protects the configuration, the models, the logs and the restart button."
            : "This is the password that protects the control plane."}
        </p>

        <form onSubmit={submit}>
          <div className="login-field">
            <label htmlFor="admin-password">{first ? "New password" : "Password"}</label>
            <input
              id="admin-password"
              type="password"
              autoComplete={first ? "new-password" : "current-password"}
              autoFocus
              value={value}
              onChange={(event) => setValue(event.target.value)}
            />
          </div>
          <button type="submit" className="primary" disabled={!value.trim() || busy}>
            {busy ? "Working…" : first ? "Set password" : "Unlock"}
          </button>
        </form>

        {note && (
          <p className="setting-error" role="status">
            {note}
          </p>
        )}

        {first && (
          <p className="setting-help">
            At least 8 characters. Forgotten it? The menubar app and the command line use a token file on this machine
            instead, so they can always reach the server to reset it.
          </p>
        )}
      </section>
    </main>
  );
}
