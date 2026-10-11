import { IconPause, IconPlay, IconStar } from "./Icons";
import { clock, filtersActive, gradient, lyricsOf, modelLabel, modelsOf, NO_FILTERS, passes, plural } from "./lib";
import type { Engine, Filters, Track, Voice } from "./types";

const VOICES: [Voice, string][] = [["all", "All"], ["instrumental", "Instrumental"], ["vocal", "With vocals"]];

function FilterBar({ engines, filters, onChange }: { engines: Engine[]; filters: Filters; onChange: (f: Filters) => void }) {
  return (
    <div className="filters">
      <select aria-label="Filter by model" value={filters.model} onChange={(e) => onChange({ ...filters, model: e.target.value })}>
        <option value="">All models</option>
        {engines.flatMap((e) => {
          const models = modelsOf(e);
          return [
            ...(models.length > 1 ? [<option key={`${e.id}|`} value={`${e.id}|`}>{e.label} (all)</option>] : []),
            ...models.map((m) => <option key={`${e.id}|${m.id}`} value={`${e.id}|${m.id}`}>{e.label} · {m.label}</option>),
          ];
        })}
      </select>
      <div className="seg" role="group" aria-label="Filter by voice">
        {VOICES.map(([voice, label]) => (
          <button key={voice} type="button" aria-pressed={filters.voice === voice} onClick={() => onChange({ ...filters, voice })}>{label}</button>
        ))}
      </div>
      <button type="button" className="chip" aria-pressed={filters.favorites} onClick={() => onChange({ ...filters, favorites: !filters.favorites })}>
        <IconStar size={14} /><span>Favorites</span>
      </button>
      {filtersActive(filters) && <button type="button" className="link" onClick={() => onChange(NO_FILTERS)}>Clear filters</button>}
    </div>
  );
}

/** A structured caption runs to thousands of characters: past a few lines it folds, and the card stays a card. */
function PromptBlock({ text }: { text: string }) {
  const t = (text || "").trim();
  if (!t) return <div className="prompt"><i>lyrics only</i></div>;
  if (t.length <= 240) return <div className="prompt">{t}</div>;
  return (
    <details className="prompt long">
      <summary>{t.replace(/\s+/g, " ").slice(0, 160)}…</summary>
      <pre>{t}</pre>
    </details>
  );
}

function TrackCard({
  t, engines, playing, sounding, onPlay, onFavorite, onSeed, onReuse, onCancel, onDelete,
}: {
  t: Track; engines: Engine[]; playing: boolean; sounding: boolean;
  onPlay: () => void; onFavorite: () => void; onSeed: (seed: number) => void;
  onReuse: () => void; onCancel: () => void; onDelete: () => void;
}) {
  const r = t.request;
  const m = t.meta ?? {};
  const tags: [string | null, string | number | null | undefined | false][] = [
    [null, engines.find((e) => e.id === t.engine)?.label], [null, modelLabel(engines, t.engine, r.params.model as string | undefined)],
    ["bpm", m.bpm ?? r.bpm], ["key", m.keyscale || r.key],
    ["length", m.duration ? `${Math.round(m.duration)}s` : r.duration && `${r.duration}s`],
    ["lang", r.language !== "unknown" && r.language], [null, r.instrumental && "instrumental"],
  ];
  const length = m.duration || r.duration;
  const done = t.status === "done";
  const lyrics = lyricsOf(t);
  const finished = done || t.status === "failed" || t.status === "cancelled";

  return (
    <div className={`track ${t.status}${playing ? " playing" : ""}${sounding ? " sounding" : ""}`} data-id={t.id}>
      <div className="thumb" style={{ background: gradient(r.seed) }} onClick={done ? onPlay : undefined}>
        {done && (
          <>
            <div className="play"><span>{sounding ? <IconPause /> : <IconPlay />}</span></div>
            <div className="eq"><i /><i /><i /></div>
          </>
        )}
        {length ? <span className="dur">{clock(length)}</span> : null}
      </div>
      {done && (
        <button type="button" className={`fav${t.favorite ? " on" : ""}`} aria-pressed={Boolean(t.favorite)} title={t.favorite ? "Remove from favorites" : "Add to favorites"} onClick={onFavorite}>
          <IconStar />
        </button>
      )}
      <div className="body">
        <div className="top"><PromptBlock text={r.prompt} /></div>
        <div className="tags">
          {tags.filter(([, v]) => v).map(([k, v], i) => <span className="tag" key={i}>{k ? `${k} ` : ""}{v}</span>)}
          <span className="tag seed" title="Click to reuse this seed" onClick={() => onSeed(r.seed)}>seed {r.seed}</span>
        </div>
        {!done && <div className="status"><span className="dot" />{t.progress}</div>}
        {t.error ? <div className="err">{t.error}</div> : null}
        {lyrics && (
          <details className="lyrics-view">
            <summary>Lyrics{lyrics.written ? " (written by the model)" : ""}</summary>
            <pre>{lyrics.text}</pre>
          </details>
        )}
        <div className="actions">
          <button type="button" onClick={onReuse}>Reuse settings</button>
          {done && <a href={`/api/generations/${t.id}/audio`} download>Download</a>}
          {(t.status === "queued" || t.status === "running") && <button type="button" onClick={onCancel}>Cancel</button>}
          {finished && <button type="button" className="danger" onClick={onDelete}>Delete</button>}
        </div>
      </div>
    </div>
  );
}

export function Feed({
  title, tracks, engines, filters, playingId, sounding, onFilters, onPlay, onFavorite, onSeed, onReuse, onCancel, onDelete,
}: {
  title: string; tracks: Track[]; engines: Engine[]; filters: Filters; playingId: string | null; sounding: boolean;
  onFilters: (f: Filters) => void; onPlay: (t: Track) => void; onFavorite: (t: Track) => void; onSeed: (seed: number) => void;
  onReuse: (t: Track) => void; onCancel: (t: Track) => void; onDelete: (t: Track) => void;
}) {
  const shown = tracks.filter((t) => passes(t, filters, engines));
  const count = !tracks.length ? "" : filtersActive(filters) ? `${shown.length} of ${tracks.length} tracks` : plural(tracks.length, "track");

  return (
    <main className="feed">
      <header><h2 className="feed-title">{title}</h2><span className="hint">{count}</span></header>
      {tracks.length > 0 && <FilterBar engines={engines} filters={filters} onChange={onFilters} />}
      <div id="tracks">
        {!tracks.length ? (
          <div className="empty">This project is empty. Describe a song on the left: it will be made here.</div>
        ) : !shown.length ? (
          <div className="empty">No track matches these filters.<br /><button type="button" onClick={() => onFilters(NO_FILTERS)}>Clear filters</button></div>
        ) : shown.map((t) => (
          <TrackCard
            key={t.id} t={t} engines={engines} playing={t.id === playingId} sounding={t.id === playingId && sounding}
            onPlay={() => onPlay(t)} onFavorite={() => onFavorite(t)} onSeed={onSeed} onReuse={() => onReuse(t)}
            onCancel={() => onCancel(t)} onDelete={() => onDelete(t)}
          />
        ))}
      </div>
    </main>
  );
}
