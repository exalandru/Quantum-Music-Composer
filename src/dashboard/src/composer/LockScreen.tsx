import { useState } from "react";

import { api, messageOf, send } from "./api";
import { IconLock } from "./Icons";

/** The composer's password. A successful login reloads the page: every request made while locked was refused. */
export function LockScreen() {
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const go = async () => {
    if (!password) return;
    setBusy(true);
    try {
      await api("/composer/session", send("POST", { password }));
      window.location.reload();
    } catch (cause) {
      setError(messageOf(cause));
      setBusy(false);
    }
  };

  return (
    <div className="lock">
      <form className="dialog lock-card" onSubmit={(e) => { e.preventDefault(); void go(); }}>
        <img src="/dashboard/icon.png" alt="" width={40} height={40} className="lock-icon" />
        <h2>Quantum Music Composer</h2>
        <p>This composer is protected. Enter its password to continue.</p>
        <input
          type="password" autoFocus autoComplete="current-password" aria-label="Composer password" placeholder="Password"
          value={password} onChange={(e) => setPassword(e.target.value)}
        />
        {error && <div className="dialog-error">{error}</div>}
        <button type="submit" className="primary" disabled={busy || !password}><IconLock /><span>Unlock</span></button>
      </form>
    </div>
  );
}
