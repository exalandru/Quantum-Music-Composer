import type { Draft, Engine, Filters, Param, ParamValue, Project, Track } from "./types";

// ── Display ────────────────────────────────────────────────────────────────

export const clock = (s: number) =>
  Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "0:00";

/** "3m ago", coarsely: a row in a sidebar, not a timestamp anybody reads twice. */
export function ago(seconds: number, now = Date.now() / 1000): string {
  const elapsed = now - seconds;
  if (elapsed < 60) return "just now";
  if (elapsed < 3600) return `${Math.floor(elapsed / 60)}m ago`;
  if (elapsed < 86400) return `${Math.floor(elapsed / 3600)}h ago`;
  return `${Math.floor(elapsed / 86400)}d ago`;
}

/** A gradient from the seed: the same song always has the same colours, and two seeds rarely look alike. */
export function gradient(seed: number | null | undefined): string {
  const n = Math.abs(Math.imul(Number(seed) || 0, 2654435761)) >>> 0;
  const a = n % 360;
  const b = (a + 40 + ((n >>> 9) % 90)) % 360;
  return `linear-gradient(135deg, hsl(${a} 60% 38%), hsl(${b} 65% 24%))`;
}

/** The picture of a project: the gradient of its latest track, or of its id when it has none. */
export function markOf(p: Project): { background: string; letter: string } {
  if (p.cover_seed !== null && p.cover_seed !== undefined) return { background: gradient(p.cover_seed), letter: "" };
  let n = 0;
  for (const c of p.id) n = (n * 31 + c.charCodeAt(0)) % 100000;
  return { background: gradient(n), letter: (p.title.trim()[0] || "·").toUpperCase() };
}

/** What a track is called: its description, or for a structured caption the line that says what the music is. */
export function titleOf(prompt: string): string {
  const text = (prompt || "").trim();
  const line = text.match(/^Basic Attributes:\s*(.+)$/m)?.[1] || text.split("\n")[0] || "Lyrics only";
  return line.length > 110 ? line.slice(0, 107) + "…" : line;
}

/** What the user typed, else what the language model wrote for them. Instrumentals have none to show. */
export function lyricsOf(t: Track): { text: string; written: boolean } | null {
  const typed = (t.request.lyrics || "").trim();
  const written = (t.meta?.lyrics || "").trim();
  const text = typed || (/^\[instrumental\]$/i.test(written) ? "" : written);
  return text ? { text, written: !typed } : null;
}

// ── Engines, models and their controls ─────────────────────────────────────

export type ModelChoice = { id: string; label: string; description: string };

export function modelParamOf(e: Engine): Param | undefined {
  return e.params.find((p) => p.key === "model");
}

export function modelsOf(e: Engine): ModelChoice[] {
  const p = modelParamOf(e);
  return p
    ? p.choices.map((id) => ({ id, label: p.labels?.[id] || id, description: p.descriptions?.[id] || "" }))
    : [{ id: "", label: e.label, description: "" }];
}

export function modelLabel(engines: Engine[], engineId: string, id: string | undefined): string {
  const engine = engines.find((e) => e.id === engineId);
  if (!engine) return id ?? "";
  return modelsOf(engine).find((m) => m.id === (id ?? ""))?.label || id || "";
}

const asValue = (p: Param, v: string | number | boolean): ParamValue => (p.kind === "bool" ? Boolean(v) : String(v));

/**
 * The values of an engine's controls for a model: each control's default, and for a control that has one for this
 * model, that one. `keep` carries what the user already set, which a model change leaves alone unless the model has
 * its own default for it.
 */
export function paramsFor(engine: Engine, model: string | null, keep: Record<string, ParamValue> = {}): Record<string, ParamValue> {
  const out: Record<string, ParamValue> = {};
  for (const p of engine.params) {
    if (p.key === "model") continue;
    if (model !== null && model in p.by_model) out[p.key] = asValue(p, p.by_model[model] as string | number | boolean);
    else out[p.key] = p.key in keep ? (keep[p.key] as ParamValue) : asValue(p, p.default);
  }
  return out;
}

/** A control the model has no use for is hidden, and its value is not sent. */
export const isVisible = (p: Param, model: string | null) => !p.only_models.length || (model !== null && p.only_models.includes(model));

/** The values to send: only the visible controls, typed. */
export function collectParams(engine: Engine, model: string | null, values: Record<string, ParamValue>) {
  const out: Record<string, string | number | boolean> = {};
  for (const p of engine.params) {
    if (!isVisible(p, model)) continue;
    const v = p.key === "model" ? model ?? "" : values[p.key];
    if (v === undefined) continue;
    out[p.key] = p.kind === "bool" ? Boolean(v) : p.kind === "choice" || p.kind === "text" ? String(v) : Number(v);
  }
  return out;
}

export const uses = (engine: Engine, field: string) => engine.fields.includes(field);

export const numberOrNull = (text: string) => (text.trim() === "" ? null : Number(text));

export const EMPTY_DRAFT: Draft = {
  prompt: "", lyrics: "", instrumental: false, bpm: "", key: "", duration: "", language: "unknown", seed: "",
};

// ── Filters over the list ──────────────────────────────────────────────────

export const NO_FILTERS: Filters = { model: "", voice: "all", favorites: false };
export const filtersActive = (f: Filters) => Boolean(f.model) || f.voice !== "all" || f.favorites;

/** A song without sung words: the toggle, no lyrics, or an engine that does not sing at all. */
export function isInstrumental(t: Track, engines: Engine[]): boolean {
  const engine = engines.find((x) => x.id === t.engine);
  return Boolean(t.request.instrumental) || !(t.request.lyrics || "").trim() || (engine !== undefined && !engine.fields.includes("lyrics"));
}

export function passes(t: Track, f: Filters, engines: Engine[]): boolean {
  if (t.status === "queued" || t.status === "running") return true; // what is being made is never filtered away
  if (f.model) {
    const [engineId, model] = f.model.split("|");
    if (t.engine !== engineId || (model && t.request.params.model !== model)) return false;
  }
  if (f.voice === "instrumental" && !isInstrumental(t, engines)) return false;
  if (f.voice === "vocal" && isInstrumental(t, engines)) return false;
  if (f.favorites && !t.favorite) return false;
  return true;
}

export const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
