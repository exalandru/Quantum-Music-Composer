import { useEffect, useState } from "react";

import * as api from "../api";
import { messageOf } from "../api";
import { ActionNote, useActions } from "../actions";
import { formatBytes, fraction } from "../format";
import type { JobView } from "../job";
import type { GenerationStatus, Health, Overview } from "../types";

const IDLE: GenerationStatus = {
  state: "idle",
  trackId: null,
  engine: null,
  model: null,
  seed: null,
  stage: null,
  step: 0,
  total: 0,
  elapsedS: null,
  queued: 0,
  loaded: null,
};

/**
 * The operational home: what the server is doing, what it is doing it with, and what it is using.
 *
 * Two very different long things can be in flight, and they are shown as two things rather than merged into an
 * invented "activity": a generation, owned by the engine's worker, and a download, owned by a child process. They
 * have separate owners, separate cancellation and separate failure modes.
 */
export function Dashboard({
  state,
  health: polledHealth,
  jobs,
  onChanged,
}: {
  state: Overview;
  /** From the shell's own poll; this panel refines it, it does not own it. */
  health: Health | null;
  jobs: JobView;
  onChanged: () => void;
}) {
  const { run, dismiss, stateOf, busy, anyBusy } = useActions();
  const [health, setHealth] = useState<Health | null>(polledHealth);
  const [progress, setProgress] = useState<GenerationStatus>(IDLE);
  const [note, setNote] = useState<string | null>(null);

  // Generation progress changes every step, so it is polled faster than the runtime readout.
  useEffect(() => {
    const read = () =>
      void api
        .generationStatus()
        .then((next) => {
          setProgress(next);
          setNote(null);
        })
        .catch((cause) => setNote(messageOf(cause)));
    read();
    const timer = setInterval(read, 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const read = () => void api.health().then(setHealth).catch(() => undefined);
    read();
    const timer = setInterval(read, 5000);
    return () => clearInterval(timer);
  }, []);

  // Each button gets its own slot, so a failed Restart cannot erase what Free memory said.
  async function act(key: string, action: () => Promise<unknown>, success?: string) {
    if (await run(key, action, success)) onChanged();
  }

  const memory = health?.memory ?? {};
  const loaded = progress.loaded ?? health?.loaded ?? null;
  const generating = progress.state === "running";
  const idle = health?.idleUnloadS;
  const job = jobs.job;
  const ratio = job?.state === "running" ? fraction(job.bytes, job.expectedBytes) : null;

  return (
    <div className="panel">
      {/* ── Server ──────────────────────────────────────────────────────── */}
      <section className="section">
        <div className="row spread">
          <div className="row">
            <h2 style={{ margin: 0 }}>Server</h2>
            <span className="library-spec" style={{ marginLeft: 0 }}>
              {state.effectiveHost}:{state.server.port}
            </span>
            {loaded ? <span className="pill pill-ok">warm · {loaded}</span> : <span className="pill">nothing loaded</span>}
            {idle !== undefined && (
              <span className="pill">{idle === 0 ? "keeps models loaded" : `frees after ${idle}s idle`}</span>
            )}
          </div>
          {/* Restart is the one lifetime operation this page can honestly offer: the server re-execs itself, so the
              same process comes back and this page reconnects to it. */}
          <div className="actions">
            <button
              onClick={() => void act("restart", api.serverRestart, "Restarting - this page will reconnect.")}
              disabled={anyBusy}
            >
              {busy("restart") ? "Restarting…" : "Restart server"}
            </button>
          </div>
        </div>
        <ActionNote state={stateOf("restart")} onDismiss={() => dismiss("restart")} />
        <p className="note">
          The server listens within a second but loads no weights at startup: the first song pays for loading the
          models, which can take a minute.
        </p>
      </section>

      {/* ── Current activity ────────────────────────────────────────────── */}
      <section className="section">
        <h2>Current activity</h2>

        {generating ? (
          <>
            <div className="row spread" style={{ marginBottom: 8 }}>
              <span>
                {progress.total > 0 ? (
                  <>
                    <strong>{progress.model ?? progress.engine}</strong> · step {progress.step + 1}/{progress.total}
                  </>
                ) : (
                  <>
                    <strong>{progress.model ?? progress.engine}</strong> · {progress.stage ?? "starting"}
                  </>
                )}
                {progress.seed !== null && <> · seed {progress.seed}</>}
                {progress.queued > 0 && <> · {progress.queued} waiting</>}
              </span>
              {progress.elapsedS !== null && <span className="library-spec">{progress.elapsedS.toFixed(1)} s</span>}
            </div>
            {/* Loading and planning report no steps, so they get a stripe rather than a fraction nothing knows. */}
            {progress.total > 0 ? (
              <div className="bar">
                <div className="bar-fill" style={{ width: `${((progress.step + 1) / progress.total) * 100}%` }} />
              </div>
            ) : (
              <div className="bar bar-indeterminate" />
            )}
          </>
        ) : (
          <p className="empty">No generation running.</p>
        )}

        {/* The download is a separate owner from the generation above. */}
        {job?.state === "running" && (
          <div style={{ marginTop: 14 }}>
            <div className="row" style={{ marginBottom: 6 }}>
              <span className="pill pill-accent">Downloading</span>
              <strong>{job.label}</strong>
            </div>
            {ratio !== null ? (
              <div className="bar">
                <div className="bar-fill" style={{ width: `${ratio * 100}%` }} />
              </div>
            ) : (
              <div className="bar bar-indeterminate" />
            )}
            <p className="note">Manage it in Models, where it was started.</p>
          </div>
        )}

        <div className="actions" style={{ marginTop: 14 }}>
          <button
            onClick={() => void act("cancel", api.cancelGeneration, "Cancellation requested.")}
            disabled={anyBusy || !generating}
            title={generating ? undefined : "Available while a generation is running."}
          >
            {busy("cancel") ? "Cancelling…" : "Cancel generation"}
          </button>
          <button
            onClick={() => void act("free", api.freeMemory, "Models released.")}
            disabled={anyBusy || loaded === null || generating}
            title={loaded === null ? "Nothing is loaded." : generating ? "A song is being made." : undefined}
          >
            {busy("free") ? "Releasing…" : "Free memory"}
          </button>
        </div>
        {["cancel", "free"].map((key) => (
          <ActionNote key={key} state={stateOf(key)} onDismiss={() => dismiss(key)} />
        ))}

        {note && (
          <p className="note">
            <span className="pill pill-warn">reconnecting</span> Live progress stopped updating: {note}. Retrying
            automatically.
          </p>
        )}
        <p className="note">
          MLX cannot be interrupted from outside: cancellation takes effect at the next diffusion step. While the
          language model is planning there are no steps, so it waits for the diffusion to start.
        </p>
      </section>

      {/* ── Runtime ─────────────────────────────────────────────────────── */}
      <section className="section">
        <h2>Runtime</h2>
        <dl className="stats">
          <div className="stat">
            <dt>Loaded</dt>
            <dd>{loaded ?? "none"}</dd>
          </div>
          <div className="stat">
            <dt>MLX active</dt>
            <dd>{memory.activeGb !== undefined ? `${memory.activeGb.toFixed(2)} GB` : "-"}</dd>
          </div>
          <div className="stat">
            <dt>Peak</dt>
            <dd>{memory.peakGb !== undefined ? `${memory.peakGb.toFixed(2)} GB` : "-"}</dd>
          </div>
          <div className="stat">
            <dt>Cache</dt>
            <dd>{memory.cacheGb !== undefined ? `${memory.cacheGb.toFixed(2)} GB` : "-"}</dd>
          </div>
          <div className="stat">
            <dt>Server version</dt>
            <dd>{health?.version ?? "-"}</dd>
          </div>
          <div className="stat">
            <dt>Release policy</dt>
            <dd>{!health ? "-" : health.idleUnloadS === 0 ? "keep loaded" : `after ${health.idleUnloadS}s idle`}</dd>
          </div>
          <div className="stat wide">
            <dt>Working directory</dt>
            <dd>{state.dataDir}</dd>
          </div>
          <div className="stat wide">
            <dt>Model storage</dt>
            <dd>{state.modelsDir}</dd>
          </div>
          <div className="stat wide">
            <dt>Tracks</dt>
            <dd>{state.tracksDir}</dd>
          </div>
        </dl>
        {jobs.error && (
          <p className="note">
            <span className="pill pill-warn">download status unreadable</span> {jobs.error}
          </p>
        )}
        {job?.state === "running" && job.bytes !== undefined && (
          <p className="note">{formatBytes(job.bytes)} downloaded so far.</p>
        )}
      </section>
    </div>
  );
}
