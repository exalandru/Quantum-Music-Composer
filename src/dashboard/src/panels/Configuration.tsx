import { useEffect, useState } from "react";

import * as api from "../api";
import { ActionNote, useActions } from "../actions";
import { Switch } from "../Switch";
import { isUnparsed, type AuthScope, type ConfigDocument, type Overview, type UnparsedConfig } from "../types";

type Draft = {
  port: string;
  idleUnloadS: string;
  logLevel: string;
  modelsDir: string;
  tracksDir: string;
  host: string;
  apiKey: string;
  adminScope: AuthScope;
  composerScope: AuthScope;
};

const LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"];
const LOOPBACK = ["127.0.0.1", "::1", "localhost"];

/** A random key, 32 bytes of it, in a form that survives a header and a copy-paste. */
export function newApiKey(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  return "qmc_" + btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function toDraft(config: ConfigDocument, state: Overview): Draft {
  return {
    port: String(config.server?.port ?? state.server.port),
    idleUnloadS: String(config.server?.idle_unload_s ?? 900),
    logLevel: config.server?.log_level ?? "INFO",
    modelsDir: config.storage?.models_dir ?? "",
    tracksDir: config.storage?.tracks_dir ?? "",
    host: config.server?.host ?? "127.0.0.1",
    apiKey: config.server?.api_key ?? "",
    adminScope: config.server?.admin_auth_scope ?? "network",
    composerScope: config.server?.composer_auth_scope ?? "network",
  };
}

/**
 * The document, written back whole. Unknown keys survive: the form edits five values and carries everything else it
 * read, because whatever it sends is what will replace the file.
 */
function toDocument(base: ConfigDocument, draft: Draft): ConfigDocument {
  const { api_key: _previousKey, ...server } = base.server ?? {};
  return {
    ...base,
    server: {
      ...server,
      port: Number(draft.port),
      idle_unload_s: Number(draft.idleUnloadS),
      log_level: draft.logLevel,
      host: draft.host,
      // No key is the absence of the key, not an empty one.
      ...(draft.apiKey.trim() ? { api_key: draft.apiKey.trim() } : {}),
      admin_auth_scope: draft.adminScope,
      composer_auth_scope: draft.composerScope,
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
  const [composerNext, setComposerNext] = useState("");
  const [copied, setCopied] = useState(false);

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
  const lan = !LOOPBACK.includes(draft.host);
  const canEnableLan = state.adminPasswordSet && state.composerPasswordSet;
  const lanBlockedReason = !state.adminPasswordSet
    ? "Set an admin password first: the control plane must not be reachable from the network without one."
    : "Set a composer password first: nobody on the network could compose without one.";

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
      {state.issues.map((issue) => (
        <div key={issue.code} className="notice notice-warn" role="status">
          <strong>{issue.code.startsWith("unauthenticated") ? "Not reachable from the network yet." : "A password is missing."}</strong>{" "}
          {issue.message}
        </div>
      ))}

      <fieldset className="settings-group">
        <legend>Server</legend>
        <div className="setting-pair">
          <div className="setting">
            <label className="setting-label" htmlFor="port">
              Port
            </label>
            <input id="port" type="number" min={1024} max={65535} value={draft.port} onChange={(e) => set({ port: e.target.value })} />
            <p className="setting-help">The menubar app reads the port from this file.</p>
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
            {state.adminPasswordSet && !lan && draft.adminScope !== "always" && (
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
            At least 8 characters. It protects this dashboard and the configuration. The menubar app and the command line
            use a token file instead, so a forgotten password never locks you out of your own server.
          </p>
        </div>

        <hr className="setting-divider" />

        <div className="setting">
          <span className="setting-label" id="composer-password-label">
            Composer password
          </span>
          <div className="setting-row">
            <span className={state.composerPasswordSet ? "pill pill-ok" : "pill pill-warn"}>
              {state.composerPasswordSet ? "set" : "not set"}
            </span>
          </div>
          <div className="setting-row" style={{ marginTop: 10 }}>
            <input
              aria-labelledby="composer-password-label"
              type="password"
              autoComplete="new-password"
              placeholder={state.composerPasswordSet ? "new password" : "at least 8 characters"}
              value={composerNext}
              onChange={(e) => setComposerNext(e.target.value)}
            />
            <button
              disabled={anyBusy || composerNext.length < 8}
              onClick={() =>
                void run("composer-password", () => api.setComposerPassword(composerNext), "Composer password saved.").then(
                  (ok) => {
                    if (ok) {
                      setComposerNext("");
                      onSaved();
                    }
                  },
                )
              }
            >
              {busy("composer-password") ? "Saving…" : state.composerPasswordSet ? "Change" : "Set password"}
            </button>
            {state.composerPasswordSet && !lan && draft.composerScope !== "always" && (
              <button
                className="danger"
                disabled={anyBusy}
                onClick={() =>
                  void run("composer-clear", api.clearComposerPassword, "Composer password removed.").then((ok) => ok && onSaved())
                }
              >
                {busy("composer-clear") ? "Removing…" : "Remove"}
              </button>
            )}
          </div>
          {["composer-password", "composer-clear"].map((key) => (
            <ActionNote key={key} state={stateOf(key)} onDismiss={() => dismiss(key)} />
          ))}
          <p className="setting-help">
            Opens the composer and nothing else: not this dashboard, not the logs, not the restart button. Hand it to
            someone who may make songs without handing them the admin password. Changing it signs everyone out of the
            composer.
          </p>
        </div>

        <div className="setting-pair">
          <div className="setting">
            <label className="setting-label" htmlFor="admin-auth-scope">
              When the admin password applies
            </label>
            <select id="admin-auth-scope" value={draft.adminScope} onChange={(e) => set({ adminScope: e.target.value as AuthScope })}>
              <option value="network">Optional on this machine</option>
              <option value="always">Always, this machine included</option>
            </select>
            <p className="setting-help">
              <strong>Always</strong> makes an admin password mandatory: a browser on this machine is asked for it like any
              other. Once a password is set it is asked for whatever this says.
            </p>
            {draft.adminScope === "always" && !state.adminPasswordSet && (
              <p className="setting-error">Set an admin password first: until then this dashboard stays open on this machine.</p>
            )}
          </div>
          <div className="setting">
            <label className="setting-label" htmlFor="composer-auth-scope">
              When the composer password applies
            </label>
            <select
              id="composer-auth-scope"
              value={draft.composerScope}
              onChange={(e) => set({ composerScope: e.target.value as AuthScope })}
            >
              <option value="network">Only from the network</option>
              <option value="always">Always, this machine included</option>
            </select>
            <p className="setting-help">
              <strong>Only from the network</strong> keeps the composer open for whoever is sitting here.{" "}
              <strong>Always</strong> asks for the composer password even locally.
            </p>
            {draft.composerScope === "always" && !state.composerPasswordSet && (
              <p className="setting-error">Set a composer password first: until then the composer stays open on this machine.</p>
            )}
          </div>
        </div>
      </fieldset>

      <fieldset className="settings-group">
        <legend>Network</legend>
        <div className="switch-row">
          <span className="switch-row-label" id="lan-label">
            Reachable from the local network
          </span>
          <Switch
            checked={lan}
            label="Reachable from the local network"
            disabled={!lan && !canEnableLan}
            onChange={(on) => set({ host: on ? "0.0.0.0" : "127.0.0.1" })}
          />
        </div>
        {!lan && !canEnableLan && <p className="setting-help">{lanBlockedReason}</p>}
        {lan && (
          <>
            <p className="caution">
              Anyone on this network can reach this server. The connection is plain HTTP: the passwords, the session
              cookies and the API key are sent unencrypted and can be read by anyone on the same network. Use this only
              on a network you trust.
            </p>
            {state.exposed && state.addresses.length > 0 && (
              <p className="setting-help">
                Reachable at{" "}
                {state.addresses.map((address, index) => (
                  <span key={address}>
                    {index > 0 && ", "}
                    <code>
                      http://{address}:{state.server.port}
                    </code>
                  </span>
                ))}
                . It applies when the server restarts.
              </p>
            )}
          </>
        )}

        <hr className="setting-divider" />

        <div className="setting">
          <label className="setting-label" htmlFor="api-key">
            API key
          </label>
          <div className="setting-row">
            <input
              id="api-key"
              type="password"
              autoComplete="off"
              placeholder="none"
              value={draft.apiKey}
              onChange={(e) => set({ apiKey: e.target.value })}
            />
            <button type="button" onClick={() => set({ apiKey: newApiKey() })}>
              Generate
            </button>
            <button
              type="button"
              disabled={!draft.apiKey}
              onClick={() => {
                void navigator.clipboard?.writeText(draft.apiKey).then(() => setCopied(true));
              }}
            >
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
          <p className="setting-help">
            Lets another application call this server&apos;s <code>/api</code> with{" "}
            <code>Authorization: Bearer &lt;key&gt;</code>. It opens the composer&apos;s API and nothing else, never the
            control plane. Empty means no key.
          </p>
        </div>
      </fieldset>
    </section>
  );
}
