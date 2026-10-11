import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "./api";
import { IconLoop, IconPause, IconPlay } from "./Icons";
import { clock, gradient, modelLabel, titleOf } from "./lib";
import type { PlayerHandle } from "./usePlayer";
import type { Engine, Track } from "./types";

const FLAT = Array<number>(200).fill(0.12);

/** The one player, fixed at the bottom, with the track's waveform as its progress bar. */
export function Player({ player, track, engines }: { player: PlayerHandle; track: Track; engines: Engine[] }) {
  const { audio, playing, failed, loop, volume } = player;
  const wave = useRef<HTMLDivElement>(null);
  const fill = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLSpanElement>(null);
  const seeking = useRef(false);
  const [peaks, setPeaks] = useState<number[]>(FLAT);
  const [shown, setShown] = useState({ now: 0, total: 0 });

  const length = () => {
    const a = audio.current;
    return a && Number.isFinite(a.duration) && a.duration > 0 ? a.duration : track.meta?.duration || 0;
  };

  const paint = () => {
    const a = audio.current;
    if (!a) return;
    const total = length();
    fill.current?.style.setProperty("--p", `${total ? Math.min(1, a.currentTime / total) * 100 : 0}%`);
    const now = Math.floor(a.currentTime);
    setShown((s) => (s.now === now && s.total === total ? s : { now, total }));
  };

  useEffect(() => {
    let id = 0;
    const frame = () => {
      if (audio.current && !audio.current.paused) paint();
      id = requestAnimationFrame(frame);
    };
    id = requestAnimationFrame(frame);
    const a = audio.current;
    a?.addEventListener("loadedmetadata", paint);
    a?.addEventListener("seeked", paint);
    return () => {
      cancelAnimationFrame(id);
      a?.removeEventListener("loadedmetadata", paint);
      a?.removeEventListener("seeked", paint);
    };
    // `paint` reads refs and the current track only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [track.id]);

  useEffect(() => {
    setPeaks(FLAT); // a flat one until the real one arrives
    paint();
    let current = true;
    api<{ peaks: number[] }>(`/generations/${track.id}/peaks`).then((r) => { if (current) setPeaks(r.peaks); }).catch(() => {});
    return () => { current = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [track.id]);

  // Space plays and pauses, unless the user is typing or pressing something.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const from = e.target instanceof Element ? e.target : document.body;
      if (e.code !== "Space" || from.closest("input, textarea, select, button, [contenteditable]")) return;
      e.preventDefault();
      player.toggle(track);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [player, track]);

  const bars = useMemo(
    () => peaks.map((v, i) => <div key={i} className="bar" style={{ height: `${Math.round(Math.max(0.06, v) * 100)}%` }} />),
    [peaks],
  );

  const fraction = (e: React.PointerEvent) => {
    const box = wave.current?.getBoundingClientRect();
    return box && box.width ? Math.max(0, Math.min(1, (e.clientX - box.left) / box.width)) : 0;
  };
  const seek = (e: React.PointerEvent) => {
    const a = audio.current;
    if (!a || !length()) return;
    a.currentTime = fraction(e) * length();
    paint();
  };

  const sub = [engines.find((e) => e.id === track.engine)?.label, modelLabel(engines, track.engine, track.request.params.model as string | undefined),
    track.meta?.bpm && `${track.meta.bpm} bpm`, track.meta?.keyscale].filter(Boolean).join(" · ");

  return (
    <div id="player" aria-label="Player">
      <div className="in">
        <div className="now">
          <div className="mini" style={{ background: gradient(track.request.seed) }} />
          <div className="t"><b>{titleOf(track.request.prompt)}</b><small>{failed ? "This track's audio could not be played" : sub}</small></div>
        </div>
        <button type="button" className="pbtn" aria-label="Play or pause" onClick={() => player.toggle(track)}>{playing ? <IconPause /> : <IconPlay />}</button>
        <div
          id="wave" ref={wave} role="slider" aria-label="Position" aria-valuemin={0} aria-valuemax={100} aria-valuenow={0} tabIndex={0}
          onPointerDown={(e) => { seeking.current = true; e.currentTarget.setPointerCapture?.(e.pointerId); seek(e); }}
          onPointerMove={(e) => {
            if (seeking.current) seek(e);
            if (tip.current) {
              const box = wave.current?.getBoundingClientRect();
              tip.current.style.left = `${e.clientX - (box?.left ?? 0)}px`;
              tip.current.textContent = clock(fraction(e) * length());
            }
          }}
          onPointerUp={() => { seeking.current = false; }}
          onKeyDown={(e) => {
            const a = audio.current;
            if (!a || (e.key !== "ArrowRight" && e.key !== "ArrowLeft")) return;
            a.currentTime = Math.max(0, a.currentTime + (e.key === "ArrowRight" ? 5 : -5));
            paint();
            e.preventDefault();
          }}
        >
          <span className="hover" ref={tip}>0:00</span>
          <div className="bars">{bars}</div>
          <div className="bars fill" ref={fill} aria-hidden="true">{bars}</div>
        </div>
        <div className="time"><span>{clock(shown.now)}</span> <em>/</em> <span>{clock(shown.total || length())}</span></div>
        <div className="tools">
          <button type="button" className="loop" aria-pressed={loop} title="Loop this track" onClick={() => player.setLoop(!loop)}><IconLoop /></button>
          <input className="vol" type="range" min={0} max={100} value={volume} aria-label="Volume" onChange={(e) => player.setVolume(Number(e.target.value))} />
          <button type="button" className="x" aria-label="Close the player" onClick={player.close}>×</button>
        </div>
      </div>
    </div>
  );
}
