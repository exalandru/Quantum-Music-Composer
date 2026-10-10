import { useCallback, useEffect, useState } from "react";

import * as api from "../api";
import { messageOf } from "../api";
import { ActionNote, useActions } from "../actions";
import { formatBytes, fraction } from "../format";
import type { JobView } from "../job";
import type { EngineModels, ModelInfo } from "../types";

const GROUPS: { kind: ModelInfo["kind"]; heading: string; note: string }[] = [
  { kind: "core", heading: "Core", note: "Required: everything else builds on it." },
  { kind: "diffusion", heading: "Diffusion models", note: "The model that turns the plan into sound. The first use of one downloads it." },
  { kind: "language", heading: "Language models", note: "The planner that drafts structure and lyrics before diffusion." },
  { kind: "generator", heading: "Song models", note: "The model that writes the song. The first use of one downloads it." },
  { kind: "assistant", heading: "Prompt enhancer", note: "Rewrites a rough description for the model that will use it. Download it here, then use the wand beside the description." },
];

/**
 * What is installed, what could be, and what is downloading.
 *
 * Installing is the server's job (a child process it can cancel), and the panel only asks. Removing deletes files, so
 * it asks twice: the second button is the real one, and it sits where the first was.
 */
export function Models({ jobs }: { jobs: JobView }) {
  const { run, dismiss, stateOf, busy, anyBusy } = useActions();
  const [engines, setEngines] = useState<EngineModels[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);

  const reload = useCallback(async () => {
    try {
      setEngines((await api.models()).engines);
      setError(null);
    } catch (cause) {
      setError(messageOf(cause));
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  // A finished download changes what is installed.
  useEffect(() => jobs.onSettled(() => void reload()), [jobs, reload]);

  // While one runs, the sizes on disk move: re-read them at the poll's pace.
  useEffect(() => {
    if (!jobs.active) return;
    const timer = setInterval(() => void reload(), 3000);
    return () => clearInterval(timer);
  }, [jobs.active, reload]);

  const job = jobs.job;
  const downloading = job?.state === "running";

  async function act(key: string, action: () => Promise<unknown>, success?: string) {
    await run(key, action, success);
    await Promise.all([reload(), jobs.refresh()]);
  }

  return (
    <>
      {job && job.state !== "idle" && (
        <section className="panel">
          <div className="row spread">
            <div className="row">
              <span
                className={
                  job.state === "running" ? "pill pill-live" : job.state === "failed" ? "pill pill-down" : "pill"
                }
              >
                {job.state === "running" ? "downloading" : job.state}
              </span>
              <strong>{job.label}</strong>
              {job.state === "running" && job.bytes !== undefined && job.expectedBytes ? (
                <span className="library-spec">
                  {formatBytes(job.bytes)} of ~{formatBytes(job.expectedBytes)}
                </span>
              ) : null}
            </div>
            {downloading && (
              <button className="danger" onClick={() => void act("cancel", api.cancelJob)} disabled={anyBusy}>
                {busy("cancel") ? "Cancelling…" : "Cancel"}
              </button>
            )}
          </div>
          {downloading && (
            <div style={{ marginTop: 10 }}>
              {fraction(job.bytes, job.expectedBytes) !== null ? (
                <div className="bar">
                  <div className="bar-fill" style={{ width: `${(fraction(job.bytes, job.expectedBytes) ?? 0) * 100}%` }} />
                </div>
              ) : (
                <div className="bar bar-indeterminate" />
              )}
              <p className="note">
                The size is measured on disk against the repository's published size.
              </p>
            </div>
          )}
          {job.state === "failed" && job.error && <p className="setting-error">{job.error}</p>}
          <ActionNote state={stateOf("cancel")} onDismiss={() => dismiss("cancel")} />
        </section>
      )}

      {error && (
        <div className="notice notice-error" role="status">
          <div className="row spread">
            <span>
              <strong>Could not read the models.</strong> {error}
            </span>
            <button className="small" onClick={() => void reload()}>
              Retry
            </button>
          </div>
        </div>
      )}
      {!engines && !error && <p className="empty">Loading…</p>}

      {engines?.map((engine) => (
        <section className="panel" key={engine.id}>
          <h2>{engine.label}</h2>
          {engine.unavailable && (
            <div className="notice notice-error" role="status">
              {engine.unavailable}
            </div>
          )}
          {GROUPS.map((group) => {
            const rows = engine.models.filter((model) => model.kind === group.kind);
            if (rows.length === 0) return null;
            return (
              <section className="catalogue-group" aria-label={group.heading} key={group.kind}>
                <h3 className="catalogue-heading">{group.heading}</h3>
                <p className="note" style={{ marginTop: 0 }}>
                  {group.note}
                </p>
                <ul className="models" aria-label={group.heading}>
                  {rows.map((model) => {
                    const key = `${engine.id}/${model.id}`;
                    return (
                      <li className="model" key={key}>
                        <div className="model-head">
                          <h3 className="model-name">{model.label}</h3>
                        </div>
                        <div className="model-badges">
                          {model.installed ? (
                            <span className="pill pill-ok">installed</span>
                          ) : (
                            <span className="pill pill-warn">not installed</span>
                          )}
                          {model.installed ? (
                            <span className="pill">{formatBytes(model.sizeBytes)}</span>
                          ) : (
                            <span className="pill" title="Size of the repository on Hugging Face, not on this disk.">
                              ~{formatBytes(model.expectedBytes)} to download
                            </span>
                          )}
                          {model.loaded && <span className="pill pill-accent">loaded</span>}
                        </div>
                        <p className="model-meta">{model.description}</p>
                        <div className="model-actions">
                          {!model.installed && (
                            <button
                              className="small"
                              onClick={() => void act(`install:${key}`, () => api.install(engine.id, model.id))}
                              disabled={anyBusy || downloading || engine.unavailable !== null}
                              title={downloading ? "Another download is already running." : undefined}
                            >
                              {busy(`install:${key}`) ? "Starting…" : "Download"}
                            </button>
                          )}
                          {model.installed && model.removable && confirming !== key && (
                            <button
                              className="small danger"
                              onClick={() => setConfirming(key)}
                              disabled={anyBusy || downloading || model.loaded}
                              title={model.loaded ? "Loaded in memory: free memory first." : undefined}
                            >
                              Remove
                            </button>
                          )}
                          {confirming === key && (
                            <span className="model-confirm">
                              Delete {formatBytes(model.sizeBytes)} from disk?
                              <button
                                className="small danger-solid"
                                onClick={() => {
                                  setConfirming(null);
                                  void act(`remove:${key}`, () => api.removeModel(engine.id, model.id), "Removed.");
                                }}
                              >
                                Delete
                              </button>
                              <button className="small" onClick={() => setConfirming(null)}>
                                Keep
                              </button>
                            </span>
                          )}
                          {!model.removable && model.installed && <span className="model-summary">required</span>}
                        </div>
                        {["install", "remove"].map((kind) => (
                          <ActionNote
                            key={kind}
                            state={stateOf(`${kind}:${key}`)}
                            onDismiss={() => dismiss(`${kind}:${key}`)}
                          />
                        ))}
                      </li>
                    );
                  })}
                </ul>
              </section>
            );
          })}
        </section>
      ))}
    </>
  );
}
