import { useCallback, useEffect, useRef, useState } from "react";

import { api, LOCKED_EVENT, messageOf, send } from "./api";
import { Compose } from "./Compose";
import { ConfirmDialog, NameDialog } from "./Dialogs";
import { Feed } from "./Feed";
import { LockScreen } from "./LockScreen";
import {
  collectParams, EMPTY_DRAFT, modelParamOf, modelsOf, NO_FILTERS, numberOrNull, paramsFor, plural, titleOf, uses,
} from "./lib";
import { Player } from "./Player";
import { usePlayer } from "./usePlayer";
import { Rail } from "./Rail";
import type { Draft, Engine, Filters, ParamValue, Project, ServerStatus, Track } from "./types";

const stored = <T,>(key: string, fallback: T): T => {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
};

type Dialog =
  | { kind: "new" }
  | { kind: "rename"; project: Project }
  | { kind: "delete-project"; project: Project }
  | { kind: "delete-track"; track: Track };

/** The model an engine opens on: the one asked for if it has it, else its own default. */
function modelFor(engine: Engine, asked: string | null): string | null {
  const p = modelParamOf(engine);
  if (!p) return null;
  return asked && p.choices.includes(asked) ? asked : String(p.default);
}

function Studio({ lockable }: { lockable: boolean }) {
  const [engines, setEngines] = useState<Engine[]>([]);
  const [keys, setKeys] = useState<string[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

  // What the form holds: the engine and model chosen, the common controls, and the engine's own.
  const [engineId, setEngineId] = useState<string | null>(null);
  const [model, setModel] = useState<string | null>(null);
  const [values, setValues] = useState<Record<string, ParamValue>>({});
  const [draft, setDraft] = useState<Draft>(EMPTY_DRAFT);
  const [notice, setNotice] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState<string | null>(() => localStorage.getItem("qmc-project"));
  const [tracks, setTracks] = useState<Track[]>([]);
  const [filters, setFilters] = useState<Filters>(() => ({ ...NO_FILTERS, ...stored<Partial<Filters>>("qmc-filters", {}) }));
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("qmc-rail") === "1");
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [dialog, setDialog] = useState<Dialog | null>(null);
  const player = usePlayer();

  const engine = engines.find((e) => e.id === engineId);
  const project = projects.find((p) => p.id === projectId);

  // ── Choosing an engine and a model ──────────────────────────────────────

  const choose = useCallback((list: Engine[], id: string, asked: string | null) => {
    const e = list.find((x) => x.id === id);
    if (!e) return;
    const next = modelFor(e, asked);
    setEngineId(id);
    setModel(next);
    // Another engine starts from its own defaults; the same engine keeps what was set, but for what the model overrides.
    setValues((now) => paramsFor(e, next, id === engineId ? now : {}));
    if (id !== engineId) setNotice(null);
    localStorage.setItem("qmc-pick", JSON.stringify([id, next]));
  }, [engineId]);

  // ── Loading ─────────────────────────────────────────────────────────────

  useEffect(() => {
    void (async () => {
      try {
        const [list, k] = await Promise.all([api<Engine[]>("/engines"), api<string[]>("/keys")]);
        setEngines(list);
        setKeys(k);
        const saved = stored<[string, string | null] | null>("qmc-pick", null);
        const start = (saved && list.find((e) => e.id === saved[0] && !e.unavailable)) || list.find((e) => !e.unavailable) || list[0];
        if (start) choose(list, start.id, saved && saved[0] === start.id ? saved[1] : null);
      } catch (cause) {
        setLoadError(messageOf(cause));
      }
    })();
    // Once, at the start.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadProjects = useCallback(async () => {
    try {
      const list = await api<Project[]>("/projects");
      setProjects(list);
      setProjectId((now) => {
        if (list.some((p) => p.id === now)) return now;
        const first = list[0]?.id ?? null;
        if (first) localStorage.setItem("qmc-project", first);
        return first;
      });
    } catch { /* the rail keeps what it had */ }
  }, []);

  const asked = useRef<string | null>(null);
  asked.current = projectId;
  const refresh = useCallback(async () => {
    const id = asked.current;
    if (!id) return;
    const list = await api<Track[]>("/generations?project=" + encodeURIComponent(id));
    if (asked.current === id) setTracks(list); // the user may have moved to another project meanwhile
    void loadProjects();
  }, [loadProjects]);

  useEffect(() => { void loadProjects(); const t = setInterval(() => void loadProjects(), 8000); return () => clearInterval(t); }, [loadProjects]);
  useEffect(() => { setTracks([]); void refresh().catch(() => {}); }, [projectId, refresh]);

  // The list endpoint reads the disk snapshot, which the worker rewrites on every progress change: a plain poll is
  // enough for a single-user local composer, and only while something is being made.
  const active = tracks.some((t) => t.status === "queued" || t.status === "running");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => void refresh().catch(() => {}), 1500);
    return () => clearInterval(t);
  }, [active, refresh]);

  useEffect(() => {
    const poll = async () => {
      try { setStatus(await api<ServerStatus>("/status")); } catch { setStatus(null); }
    };
    void poll();
    const t = setInterval(() => void poll(), 2000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => { localStorage.setItem("qmc-filters", JSON.stringify(filters)); }, [filters]);
  useEffect(() => { localStorage.setItem("qmc-rail", collapsed ? "1" : "0"); }, [collapsed]);

  // A model that is not offered by the engine's models any more must not stay selected.
  useEffect(() => {
    if (filters.model && engines.length && !engines.some((e) => modelsOf(e).some((m) => filters.model === `${e.id}|${m.id}` || filters.model === `${e.id}|`))) {
      setFilters((f) => ({ ...f, model: "" }));
    }
  }, [engines, filters.model]);

  // ── Actions ─────────────────────────────────────────────────────────────

  const submit = async () => {
    if (!engine) return;
    setSubmitting(true);
    try {
      await api("/generations", send("POST", {
        engine: engine.id, project_id: projectId, prompt: draft.prompt,
        lyrics: uses(engine, "lyrics") ? draft.lyrics : "",
        instrumental: uses(engine, "instrumental") && draft.instrumental,
        bpm: uses(engine, "bpm") ? numberOrNull(draft.bpm) : null,
        key: uses(engine, "key") ? draft.key : "",
        duration: uses(engine, "duration") ? numberOrNull(draft.duration) : null,
        language: uses(engine, "language") ? draft.language : "unknown",
        seed: numberOrNull(draft.seed),
        params: collectParams(engine, model, values),
      }));
      setNotice(null);
      await refresh();
    } catch (cause) {
      setNotice(messageOf(cause));
    } finally {
      setSubmitting(false);
    }
  };

  const reuse = async (t: Track) => {
    const full = await api<Track>("/generations/" + t.id);
    const r = full.request;
    const e = engines.find((x) => x.id === full.engine);
    if (!e) return;
    const next = modelFor(e, typeof r.params.model === "string" ? r.params.model : null);
    const base = paramsFor(e, next);
    for (const p of e.params) if (p.key !== "model" && p.key in r.params) base[p.key] = p.kind === "bool" ? Boolean(r.params[p.key]) : String(r.params[p.key]);
    setEngineId(e.id);
    setModel(next);
    setValues(base);
    setNotice(null);
    setDraft({
      prompt: r.prompt, lyrics: r.lyrics, instrumental: r.instrumental, bpm: r.bpm === null ? "" : String(r.bpm), key: r.key,
      duration: r.duration === null ? "" : String(r.duration), language: r.language, seed: String(r.seed),
    });
    localStorage.setItem("qmc-pick", JSON.stringify([e.id, next]));
  };

  const favorite = async (t: Track) => {
    const was = Boolean(t.favorite);
    const set = (on: boolean) => setTracks((list) => list.map((x) => (x.id === t.id ? { ...x, favorite: on } : x)));
    set(!was); // at once; the server confirms, or it is put back
    try {
      await api(`/generations/${t.id}/favorite`, send("PUT", { favorite: !was }));
    } catch (cause) {
      set(was);
      setNotice(messageOf(cause));
    }
  };

  const select = (id: string) => {
    if (id === projectId) return;
    localStorage.setItem("qmc-project", id);
    setProjectId(id);
  };

  const closeDialog = () => setDialog(null);
  const playing = player.track;

  return (
    <div className={`app${playing ? " has-player" : ""}`}>
      <Rail
        projects={projects} activeId={projectId} collapsed={collapsed} status={status}
        onToggle={() => setCollapsed(!collapsed)} onSelect={select}
        onNew={() => setDialog({ kind: "new" })}
        onRename={(p) => setDialog({ kind: "rename", project: p })}
        onDelete={(p) => setDialog({ kind: "delete-project", project: p })}
        onLock={lockable ? () => { void api("/composer/session", { method: "DELETE" }).finally(() => window.location.reload()); } : undefined}
      />

      {engine ? (
        <Compose
          engines={engines} engine={engine} model={model} values={values} draft={draft} keys={keys} project={project}
          notice={notice} submitting={submitting}
          onPick={(id, m) => choose(engines, id, m)}
          onDraft={(patch) => setDraft((d) => ({ ...d, ...patch }))}
          onParam={(key, v) => setValues((now) => ({ ...now, [key]: v }))}
          onSubmit={() => void submit()}
        />
      ) : (
        <div className="compose">{loadError ? <div className="banner">{loadError}</div> : null}</div>
      )}

      <Feed
        title={project?.title ?? "Tracks"} tracks={tracks} engines={engines} filters={filters}
        playingId={playing?.id ?? null} sounding={player.playing}
        onFilters={setFilters} onPlay={player.toggle} onFavorite={(t) => void favorite(t)}
        onSeed={(seed) => setDraft((d) => ({ ...d, seed: String(seed) }))}
        onReuse={(t) => void reuse(t)}
        onCancel={(t) => { void api(`/generations/${t.id}/cancel`, { method: "POST" }).catch(() => {}).then(() => refresh()); }}
        onDelete={(t) => setDialog({ kind: "delete-track", track: t })}
      />

      {playing && <Player player={player} track={playing} engines={engines} />}

      {dialog?.kind === "new" && (
        <NameDialog title="New project" value="" onClose={closeDialog} onSave={async (title) => {
          const made = await api<Project>("/projects", send("POST", { title }));
          await loadProjects();
          select(made.id);
        }} />
      )}
      {dialog?.kind === "rename" && (
        <NameDialog title="Rename project" value={dialog.project.title} onClose={closeDialog} onSave={async (title) => {
          await api(`/projects/${dialog.project.id}`, send("PATCH", { title }));
          await loadProjects();
        }} />
      )}
      {dialog?.kind === "delete-project" && (
        <ConfirmDialog
          title={`Delete “${dialog.project.title}”?`} confirm="Delete project" onClose={closeDialog}
          body={`${dialog.project.count ? `Its ${plural(dialog.project.count, "track")} and their audio will be deleted with it.` : "It is empty."} This cannot be undone.`}
          onConfirm={async () => {
            await api(`/projects/${dialog.project.id}`, { method: "DELETE" });
            if (playing && playing.project_id === dialog.project.id) player.close();
            await loadProjects();
          }}
        />
      )}
      {dialog?.kind === "delete-track" && (
        <ConfirmDialog
          title="Delete this track?" confirm="Delete track" onClose={closeDialog}
          body={`“${titleOf(dialog.track.request.prompt)}” and its audio will be deleted. This cannot be undone.`}
          onConfirm={async () => {
            await api(`/generations/${dialog.track.id}`, { method: "DELETE" });
            if (playing?.id === dialog.track.id) player.close();
            await refresh();
          }}
        />
      )}
    </div>
  );
}

type Gate = "checking" | "open" | "locked";

/** Asks the server whether the composer wants its password before it loads anything. */
export function App() {
  const [gate, setGate] = useState<Gate>("checking");
  const [lockable, setLockable] = useState(false);

  useEffect(() => {
    void api<{ required: boolean; authenticated: boolean }>("/composer/session")
      .then((s) => { setLockable(s.required); setGate(s.authenticated ? "open" : "locked"); })
      // A server that does not answer this is not asking for anything: the rest of the page says what is wrong.
      .catch(() => setGate("open"));
    const onLocked = () => setGate("locked");
    window.addEventListener(LOCKED_EVENT, onLocked);
    return () => window.removeEventListener(LOCKED_EVENT, onLocked);
  }, []);

  if (gate === "checking") return null;
  return gate === "locked" ? <LockScreen /> : <Studio lockable={lockable} />;
}
