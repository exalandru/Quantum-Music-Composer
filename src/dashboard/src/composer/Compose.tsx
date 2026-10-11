import { useEffect, useRef, useState } from "react";

import { api, messageOf, send } from "./api";
import { IconDice, IconGear, IconWand } from "./Icons";
import { isVisible, uses } from "./lib";
import { Modal } from "./Modal";
import { Picker } from "./Picker";
import { SwitchRow } from "./Switch";
import type { Draft, Engine, Param, ParamValue, Project } from "./types";

export const PROMPT_LIMIT = 1000;

const LANGUAGES: [string, string][] = [
  ["unknown", "auto"], ["en", "English"], ["fr", "Français"], ["es", "Español"], ["de", "Deutsch"],
  ["it", "Italiano"], ["pt", "Português"], ["ja", "日本語"], ["ko", "한국어"], ["zh", "中文"],
];

/** One of an engine's own controls. */
function ParamControl({ p, value, onChange }: { p: Param; value: ParamValue; onChange: (v: ParamValue) => void }) {
  const id = `p-${p.key}`;
  if (p.kind === "bool") {
    return (
      <div className="field" data-param={p.key}>
        <SwitchRow id={id} label={p.label} on={Boolean(value)} onChange={onChange} />
        {p.help && <div className="help">{p.help}</div>}
      </div>
    );
  }
  return (
    <div className="field" data-param={p.key}>
      <label htmlFor={id}>{p.label}</label>
      {p.kind === "choice" ? (
        <select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>
          {p.choices.map((c) => <option key={c}>{c}</option>)}
        </select>
      ) : p.kind === "text" ? (
        <input id={id} type="text" maxLength={256} value={String(value)} onChange={(e) => onChange(e.target.value)} />
      ) : (
        <input id={id} type="number" min={p.min ?? undefined} max={p.max ?? undefined} step={p.step ?? "any"} value={String(value)} onChange={(e) => onChange(e.target.value)} />
      )}
      {p.help && <div className="help">{p.help}</div>}
    </div>
  );
}

/** The engine's own controls, in a modal. Nothing is applied or cancelled: the values are read on Generate. */
function AdvancedSettings({
  engine, model, values, onChange, onClose,
}: { engine: Engine; model: string | null; values: Record<string, ParamValue>; onChange: (key: string, v: ParamValue) => void; onClose: () => void }) {
  return (
    <Modal onClose={onClose} className="adv" labelledBy="adv-title">
      <div className="adv-head">
        <h2 id="adv-title">Advanced settings</h2>
        <button type="button" className="x" autoFocus aria-label="Close" onClick={onClose}>×</button>
      </div>
      <div className="adv-grid">
        {engine.params.filter((p) => p.key !== "model" && isVisible(p, model)).map((p) => (
          <ParamControl key={p.key} p={p} value={values[p.key] ?? ""} onChange={(v) => onChange(p.key, v)} />
        ))}
      </div>
    </Modal>
  );
}

/** The description box's enhancer: rewrite, and undo. */
function useEnhancer(engine: Engine, draft: Draft, setDraft: (patch: Partial<Draft>) => void) {
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ text: string; error: boolean } | null>(null);
  const [before, setBefore] = useState<string | null>(null);

  useEffect(() => { setNote(null); setBefore(null); }, [engine.id]);

  const run = async () => {
    const original = draft.prompt;
    setBusy(true);
    setNote({ text: "Rewriting…", error: false });
    try {
      const r = await api<{ prompt: string; changed: boolean; note?: string }>("/enhance", send("POST", {
        engine: engine.id, prompt: original, instrumental: draft.instrumental,
        has_lyrics: draft.lyrics.trim().length > 0, language: draft.language,
      }));
      if (r.changed) {
        setBefore(original);
        setDraft({ prompt: r.prompt });
      }
      setNote(r.note ? { text: r.note, error: false } : null);
    } catch (cause) {
      setNote({ text: messageOf(cause), error: true });
    } finally {
      setBusy(false);
    }
  };
  const undo = () => {
    if (before !== null) setDraft({ prompt: before });
    setBefore(null);
    setNote(null);
  };
  return { busy, note, canUndo: before !== null, run, undo, forget: () => setBefore(null) };
}

export function Compose({
  engines, engine, model, values, draft, keys, project, notice, submitting,
  onPick, onDraft, onParam, onSubmit,
}: {
  engines: Engine[]; engine: Engine; model: string | null; values: Record<string, ParamValue>; draft: Draft; keys: string[];
  project: Project | undefined; notice: string | null; submitting: boolean;
  onPick: (engineId: string, model: string) => void; onDraft: (patch: Partial<Draft>) => void;
  onParam: (key: string, v: ParamValue) => void; onSubmit: () => void;
}) {
  const [advanced, setAdvanced] = useState(false);
  const enhancer = useEnhancer(engine, draft, onDraft);
  const advancedButton = useRef<HTMLButtonElement>(null);
  const banner = notice ?? engine.unavailable;
  const generate = project ? `Generate in “${project.title}”` : "Generate";
  const n = draft.prompt.length;

  return (
    <form className="compose" autoComplete="off" onSubmit={(e) => { e.preventDefault(); onSubmit(); }}>
      <header className="brand">
        <div className="where"><small>Project</small><b>{project?.title ?? ""}</b></div>
        <Picker engines={engines} engine={engine} model={model} onPick={onPick} />
      </header>
      <div>{banner && <div className="banner">{banner}</div>}</div>

      <section className="section">
        <h2 className="section-title">Song</h2>
        <div className="field">
          <div className="label-row">
            <label htmlFor="prompt">{engine.prompt.label}</label>
            <span className={`count${n >= PROMPT_LIMIT ? " full" : ""}`}>{n}/{PROMPT_LIMIT}</span>
          </div>
          <textarea
            id="prompt" maxLength={PROMPT_LIMIT} placeholder={engine.prompt.placeholder} value={draft.prompt}
            onChange={(e) => { onDraft({ prompt: e.target.value }); enhancer.forget(); }}
          />
          <div className="enhance-row">
            <button type="button" className={`wand${enhancer.busy ? " busy" : ""}`} id="enhance" disabled={enhancer.busy || !draft.prompt.trim()} title="Enhance: rewrite this description the way the model likes it" onClick={() => void enhancer.run()}>
              <IconWand /><span>Enhance</span>
            </button>
            {enhancer.canUndo && <button type="button" className="link" onClick={enhancer.undo}>Undo</button>}
          </div>
          {enhancer.note && <div className={`help${enhancer.note.error ? " error" : ""}`} id="enhance-note">{enhancer.note.text}</div>}
          {engine.prompt.help && <div className="help">{engine.prompt.help}</div>}
        </div>
        {uses(engine, "lyrics") && (
          <div className="field">
            <label htmlFor="lyrics">Lyrics</label>
            <textarea id="lyrics" className="lyrics" maxLength={4096} placeholder={"[Verse 1]\n…\n\n[Chorus]\n…"} disabled={draft.instrumental} value={draft.lyrics} onChange={(e) => onDraft({ lyrics: e.target.value })} />
          </div>
        )}
        {uses(engine, "instrumental") && (
          <div className="field">
            <SwitchRow id="instrumental" label="Instrumental (ignore lyrics)" on={draft.instrumental} onChange={(v) => onDraft({ instrumental: v })} />
          </div>
        )}
      </section>

      <section className="section">
        <h2 className="section-title">Music</h2>
        <div className="row3">
          {uses(engine, "bpm") && (
            <div className="field"><label htmlFor="bpm">BPM</label><input id="bpm" type="number" min={30} max={300} placeholder="auto" value={draft.bpm} onChange={(e) => onDraft({ bpm: e.target.value })} /></div>
          )}
          {uses(engine, "key") && (
            <div className="field"><label htmlFor="key">Key</label>
              <select id="key" value={draft.key} onChange={(e) => onDraft({ key: e.target.value })}>
                <option value="">auto</option>
                {keys.map((k) => <option key={k}>{k}</option>)}
              </select>
            </div>
          )}
          {uses(engine, "duration") && (
            <div className="field"><label htmlFor="duration">Length (s)</label><input id="duration" type="number" min={10} max={600} placeholder="auto" value={draft.duration} onChange={(e) => onDraft({ duration: e.target.value })} /></div>
          )}
        </div>
        <div className="row">
          {uses(engine, "language") && (
            <div className="field"><label htmlFor="language">Vocal language</label>
              <select id="language" value={draft.language} onChange={(e) => onDraft({ language: e.target.value })}>
                {LANGUAGES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
            </div>
          )}
          <div className="field"><label htmlFor="seed">Seed</label>
            <div className="seed">
              <input id="seed" type="number" min={0} placeholder="random" value={draft.seed} onChange={(e) => onDraft({ seed: e.target.value })} />
              <button type="button" title="Random seed" aria-label="Random seed" onClick={() => onDraft({ seed: "" })}><IconDice /></button>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <h2 className="section-title">Settings</h2>
        <button ref={advancedButton} type="button" className="adv-open" aria-haspopup="dialog" onClick={() => setAdvanced(true)}>
          <IconGear /><span>Advanced settings</span>
        </button>
      </section>
      {advanced && <AdvancedSettings engine={engine} model={model} values={values} onChange={onParam} onClose={() => setAdvanced(false)} />}

      <button className="primary" id="go" type="submit" disabled={submitting} title={project ? generate : ""}><span id="go-label">{generate}</span></button>
    </form>
  );
}
