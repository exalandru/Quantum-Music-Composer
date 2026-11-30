import { useCallback, useEffect, useState } from "react";

import * as api from "./api";
import { Unauthorized, messageOf } from "./api";
import { useJob } from "./job";
import { useLogs } from "./logs";
import { LoginPrompt } from "./LoginPrompt";
import { Configuration } from "./panels/Configuration";
import { Dashboard } from "./panels/Dashboard";
import { Logs } from "./panels/Logs";
import { Models } from "./panels/Models";
import { Unreachable } from "./Unreachable";
import type { ConfigDocument, Health, Overview, UnparsedConfig } from "./types";

type View = "dashboard" | "models" | "config" | "logs";

const VIEWS: { id: View; label: string }[] = [
  { id: "dashboard", label: "Dashboard" },
  { id: "models", label: "Models" },
  { id: "config", label: "Configuration" },
  { id: "logs", label: "Logs" },
];

export function App() {
  // The view is in the URL, so a reload keeps the screen you were on. An unknown or absent value is the dashboard.
  const [view, setView] = useState<View>(() => {
    const wanted = new URLSearchParams(window.location.search).get("view");
    return VIEWS.some((entry) => entry.id === wanted) ? (wanted as View) : "dashboard";
  });

  useEffect(() => {
    const url = new URL(window.location.href);
    url.searchParams.set("view", view);
    window.history.replaceState(null, "", url);
  }, [view]);

  const [state, setState] = useState<Overview | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [config, setConfig] = useState<ConfigDocument | UnparsedConfig | null>(null);
  // Background-only: written by the pollers below and by nothing else. Actions own their own state (`actions.tsx`),
  // and this channel reports one thing: whether the page can reach its server.
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  // Demanded, not merely absent: shown after the server answers 401, so a server with no password never puts a login
  // screen in the way.
  const [session, setSession] = useState<api.SessionStatus | null>(null);
  // Above the views on purpose: a download outlives the panel that started it.
  const jobs = useJob();
  const logs = useLogs();

  const onUnauthorized = useCallback(() => {
    void api.sessionStatus().then(setSession).catch(() => setSession(null));
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const [next, nextHealth] = await Promise.all([api.overview(), api.health()]);
      setState(next);
      setHealth(nextHealth);
      setSession(null);
      setConnectionError(null);
    } catch (cause) {
      if (cause instanceof Unauthorized) return onUnauthorized();
      setConnectionError(messageOf(cause));
    }
  }, [onUnauthorized]);

  // Status and configuration are polled separately on purpose: re-reading the config on a timer would hand
  // `Configuration` a brand-new object every tick and wipe whatever the user was typing.
  const reloadConfig = useCallback(async () => {
    try {
      setConfig(await api.configRead());
      setConfigError(null);
    } catch (cause) {
      if (cause instanceof Unauthorized) return onUnauthorized();
      setConfigError(messageOf(cause));
    }
  }, [onUnauthorized]);

  useEffect(() => {
    void refreshStatus();
    void reloadConfig();
    // The server can go away under us (it is restarted from this very page, and the menubar app can stop it), so the
    // status is re-polled rather than trusted. The configuration only changes when we change it.
    const timer = setInterval(() => void refreshStatus(), 4000);
    return () => clearInterval(timer);
  }, [refreshStatus, reloadConfig]);

  const onConfigChanged = useCallback(async () => {
    await Promise.all([reloadConfig(), refreshStatus()]);
  }, [reloadConfig, refreshStatus]);

  if (session) {
    return (
      <LoginPrompt
        status={session}
        onAuthenticated={() => {
          setSession(null);
          void refreshStatus();
          void reloadConfig();
        }}
      />
    );
  }

  // Not an error banner over an empty shell: with no answer at all there is nothing to render tabs about.
  if (!state && connectionError) return <Unreachable reason={connectionError} />;

  if (!state) {
    return (
      <main>
        <header>
          <h1>Quantum Music Composer</h1>
        </header>
        <p className="empty">Loading…</p>
      </main>
    );
  }

  return (
    <main className={view === "logs" ? "view-logs" : undefined}>
      <header>
        <div className="identity">
          <h1>Quantum Music Composer</h1>
          <span className="pill pill-live">Running</span>
          <code className="endpoint">
            {state.effectiveHost}:{state.server.port}
          </code>
        </div>
        <div className="view-row">
          <nav className="views" role="tablist" aria-label="Views">
            {VIEWS.map(({ id, label }) => (
              <button
                key={id}
                role="tab"
                aria-selected={view === id}
                // A stable accessible name: the Logs tab's count changes several times a second.
                aria-label={label}
                className="view-tab"
                onClick={() => setView(id)}
              >
                {label}
                {id === "logs" && logs.entries.length > 0 && (
                  <span className="count" aria-hidden="true">
                    {logs.entries.length}
                  </span>
                )}
              </button>
            ))}
          </nav>
          {/* A way out of this page, not a tab: the composer is another page served by this same server. */}
          <a className="shell-link" href="/" target="_blank" rel="noreferrer">
            <svg
              viewBox="0 0 24 24"
              width="14"
              height="14"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M9 18V5l11-2v13" />
              <circle cx="6.5" cy="18" r="2.5" />
              <circle cx="17.5" cy="16" r="2.5" />
            </svg>
            Composer
          </a>
        </div>
      </header>

      {state.restartRequired && (
        <div className="notice" role="status">
          <strong>A restart is needed</strong> for the saved configuration to take effect.
        </div>
      )}
      {connectionError && (
        <div className="notice notice-error" role="status">
          <strong>Background status check failed.</strong> {connectionError}
        </div>
      )}
      {configError && (
        <div className="notice notice-error" role="status">
          <strong>Could not read the configuration.</strong> {configError}
        </div>
      )}

      {view === "dashboard" && <Dashboard state={state} health={health} jobs={jobs} onChanged={refreshStatus} />}
      {view === "models" && <Models jobs={jobs} />}
      {view === "config" && (
        <Configuration config={config} state={state} onSaved={onConfigChanged} />
      )}
      {view === "logs" && <Logs entries={logs.entries} dropped={logs.dropped} onClear={logs.clear} />}
    </main>
  );
}
