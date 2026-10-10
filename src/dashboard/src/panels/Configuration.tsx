import { useEffect, useState } from "react";

import * as api from "../api";
import { ActionNote, useActions } from "../actions";
import { isUnparsed, type ConfigDocument, type Overview, type UnparsedConfig } from "../types";

type Draft = {
  port: string;
  idleUnloadS: string;
  logLevel: string;
  modelsDir: string;
  tracksDir: string;
};

const LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"];

function toDraft(config: ConfigDocument, state: Overview): Draft {
  return {
    port: String(config.server?.port ?? state.server.port),
    idleUnloadS: String(config.server?.idle_unload_s ?? 900),
    logLevel: config.server?.log_level ?? "INFO",
    modelsDir: config.storage?.models_dir ?? "",
    tracksDir: config.storage?.tracks_dir ?? "",
  };
}

/**
 * The document, written back whole. Unknown keys survive: the form edits five values and carries everything else it
 * read, because whatever it sends is what will replace the file.
 */
function toDocument(base: ConfigDocument, draft: Draft): ConfigDocument {
  return {
    ...base,
    server: {
      ...base.server,
      port: Number(draft.port),
      idle_unload_s: Number(draft.idleUnloadS),
      log_level: draft.logLevel,
    },
    storage: { ...base.storage, models_dir: draft.modelsDir.trim(), tracks_dir: draft.tracksDir.trim() },
  };
}

function problem(draft: Draft): string | null {
  const port = Number(draft.port);
  if (!Number.isInteger(port) || port < 1024 || port > 65535) return "The port must be a whole number from 1024 to 65535.";
  const idle = Number(draft.idleUnloadS);
  if (!Number.isInteger(idle) || idle < 0 || idle > 86400) return "Free memory after must be 0 to 86400 seconds.";
  return null;
}

export function Configuration({
  config,
  state,
  onSaved,
}: {
  config: ConfigDocument | UnparsedConfig | null;
  state: Overview;
  onSaved: () => void;
}) {
  const { run, dismiss, stateOf, busy, anyBusy } = useActions();
  const parsed = config && !isUnparsed(config) ? config : null;
  const [draft, setDraft] = useState<Draft | null>(null);

  // Seeded once per loaded document, never on a timer: re-reading must not wipe what is being typed.
  useEffect(() => {
    if (parsed) setDraft(toDraft(parsed, state));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [parsed]);

  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");

  if (config && isUnparsed(config)) {
    return (
      <section className="panel">
        <div className="notice notice-error" role="status">
          <strong>The configuration file cannot be read.</strong> {config.reason}
        </div>
        <pre className="library-path">{config.text}</pre>
        <p className="note">
          The server is running on its defaults. Replacing the file with an empty configuration restores them.
        </p>
        <div className="actions">
          <button
            className="primary"
            disabled={anyBusy}
            onClick={() => void run("repair", () => api.configWrite({}), "Configuration reset.").then(onSaved)}
          >
            Reset to defaults
          </button>
        </div>
        <ActionNote state={stateOf("repair")} onDismiss={() => dismiss("repair")} />
      </section>
    );
  }
  if (!parsed || !draft) return <p className="empty">Loading the configuration…</p>;

  const invalid = problem(draft);
  const set = (patch: Partial<Draft>) => setDraft({ ...draft, ...patch });
  const dirty = JSON.stringify(draft) !== JSON.stringify(toDraft(parsed, state));

  return (
    <section className="panel panel-inset">
      <div className="row spread">
        <h2 style={{ margin: 0 }}>Configuration</h2>
        <div className="row">
          <button
            className="primary"
            disabled={anyBusy || invalid !== null || !dirty}
            onClick={() =>
              void run("save", () => api.configWrite(toDocument(parsed, draft)), "Saved. It applies when the server restarts.").then(
                (ok) => ok && onSaved(),
              )
            }
          >
            {busy("save") ? "Saving…" : "Save"}
          </button>
        </div>
      </div>
      <ActionNote state={stateOf("save")} onDismiss={() => dismiss("save")} />
      <p className="note">
        Stored in <code>{state.configPath}</code>. The server reads it once, at start.
      </p>
      {invalid && <p className="setting-error">{invalid}</p>}

      <fieldset className="settings-group">
        <legend>Server</legend>
        <div className="setting-pair">
          <div className="setting">
            <label className="setting-label" htmlFor="port">
              Port
            </label>
            <input id="port" type="number" min={1024} max={65535} value={draft.port} onChange={(e) => set({ port: e.target.value })} />
            <p className="setting-help">
              The server listens on this machine only (127.0.0.1). The menubar app reads the port from this file.
            </p>
          </div>
          <div className="setting">
            <label className="setting-label" htmlFor="idle">
              Free memory after <span className="setting-unit">seconds</span>
            </label>
            <input
              id="idle"
              type="number"
              min={0}
              max={86400}
              value={draft.idleUnloadS}
              onChange={(e) => set({ idleUnloadS: e.target.value })}
            />
            <p className="setting-help">
              Idle time before the models are released. 0 keeps them loaded for as long as the server runs.
            </p>
          </div>
          <div className="setting">
            <label className="setting-label" htmlFor="log-level">
              Log level
            </label>
            <select id="log-level" value={draft.logLevel} onChange={(e) => set({ logLevel: e.target.value })}>
              {LEVELS.map((level) => (
                <option key={level}>{level}</option>
              ))}
            </select>
          </div>
        </div>
      </fieldset>

      <fieldset className="settings-group">
        <legend>Storage</legend>
        <div className="setting">
          <label className="setting-label" htmlFor="models-dir">
            Models directory
          </label>
          <input
            id="models-dir"
            type="text"
            placeholder={state.modelsDir}
            value={draft.modelsDir}
            onChange={(e) => set({ modelsDir: e.target.value })}
          />
          <p className="setting-help">
            Where model weights live (tens of GB). Empty uses the default. Existing weights are not moved: copy them
            across before restarting, or they will be downloaded again.
          </p>
        </div>
        <div className="setting">
          <label className="setting-label" htmlFor="tracks-dir">
            Tracks directory
          </label>
          <input
            id="tracks-dir"
            type="text"
            placeholder={state.tracksDir}
            value={draft.tracksDir}
            onChange={(e) => set({ tracksDir: e.target.value })}
          />
          <p className="setting-help">Where generated tracks live. Empty uses the default. Existing tracks are not moved.</p>
        </div>
      </fieldset>

      <fieldset className="settings-group">
        <legend>Access</legend>
        <div className="setting">
          <span className="setting-label" id="admin-password-label">
            Admin password
          </span>
          <div className="setting-row">
            <span className={state.adminPasswordSet ? "pill pill-ok" : "pill pill-warn"}>
              {state.adminPasswordSet ? "set" : "not set"}
            </span>
          </div>
          <div className="setting-pair" style={{ marginTop: 10 }}>
            {state.adminPasswordSet && (
              <div className="setting">
                <label className="setting-label" htmlFor="current-password">
                  Current password
                </label>
                <input
                  id="current-password"
                  type="password"
                  autoComplete="current-password"
                  value={current}
                  onChange={(e) => setCurrent(e.target.value)}
                />
              </div>
            )}
            <div className="setting">
              <label className="setting-label" htmlFor="new-password">
                {state.adminPasswordSet ? "New password" : "Choose a password"}
              </label>
              <input
                id="new-password"
                type="password"
                autoComplete="new-password"
                value={next}
                onChange={(e) => setNext(e.target.value)}
              />
            </div>
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <button
              disabled={anyBusy || next.length < 8 || (state.adminPasswordSet && !current)}
              onClick={() =>
                void run("password", () => api.setPassword(next, current || undefined), "Password saved. Sign in again.").then(
                  (ok) => {
                    if (ok) {
                      setCurrent("");
                      setNext("");
                      onSaved();
                    }
                  },
                )
              }
            >
              {busy("password") ? "Saving…" : state.adminPasswordSet ? "Change password" : "Set password"}
            </button>
            {state.adminPasswordSet && (
              <button
                className="danger"
                disabled={anyBusy}
                onClick={() => void run("clear", api.clearPassword, "Password removed.").then((ok) => ok && onSaved())}
              >
                {busy("clear") ? "Removing…" : "Remove password"}
              </button>
            )}
          </div>
          {["password", "clear"].map((key) => (
            <ActionNote key={key} state={stateOf(key)} onDismiss={() => dismiss(key)} />
          ))}
          <p className="setting-help">
            At least 8 characters. It protects this dashboard only, which is why the composer page stays on this
            machine. The menubar app and the command line use a token file instead, so a forgotten password never locks
            you out of your own server.
          </p>
        </div>
      </fieldset>
    </section>
  );
}
