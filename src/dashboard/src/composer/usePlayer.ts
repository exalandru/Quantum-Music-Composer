import { useCallback, useEffect, useRef, useState } from "react";

import type { Track } from "./types";

/**
 * One `<audio>` for every track, so starting one replaces the other. It lives outside React's tree: a track card
 * that re-renders must never restart the sound.
 *
 * The track is kept as the snapshot taken when it started, so the bar still names it after the user has moved to
 * another project or filtered it out of the list.
 */
export function usePlayer() {
  const audio = useRef<HTMLAudioElement | null>(null);
  const [track, setTrack] = useState<Track | null>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [loop, setLoopState] = useState(() => localStorage.getItem("qmc-loop") === "1");
  const [volume, setVolumeState] = useState(() => Number(localStorage.getItem("qmc-volume") ?? 80));

  const element = useCallback(() => {
    if (audio.current) return audio.current;
    const a = new Audio();
    a.preload = "metadata";
    a.loop = loop;
    a.volume = volume / 100;
    const sync = () => setPlaying(!a.paused);
    for (const event of ["play", "pause", "ended"]) a.addEventListener(event, sync);
    a.addEventListener("error", () => setFailed(true));
    audio.current = a;
    return a;
    // The element is made once; later changes are applied by the setters below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const play = useCallback((a: HTMLAudioElement) => { void Promise.resolve(a.play()).catch(() => {}); }, []);

  const toggle = useCallback((t: Track) => {
    const a = element();
    if (track?.id === t.id) {
      if (a.paused) play(a); else a.pause();
      return;
    }
    a.pause(); // the previous track is replaced, never played over
    setFailed(false);
    setTrack(t);
    a.src = `/api/generations/${t.id}/audio`;
    a.currentTime = 0;
    play(a);
  }, [element, play, track]);

  const close = useCallback(() => {
    const a = audio.current;
    if (a) {
      a.pause();
      a.removeAttribute("src");
      a.load();
    }
    setTrack(null);
    setPlaying(false);
  }, []);

  const setLoop = (on: boolean) => {
    element().loop = on;
    setLoopState(on);
    localStorage.setItem("qmc-loop", on ? "1" : "0");
  };
  const setVolume = (v: number) => {
    element().volume = v / 100;
    setVolumeState(v);
    localStorage.setItem("qmc-volume", String(v));
  };

  useEffect(() => () => { audio.current?.pause(); }, []);

  return { audio, track, playing: track !== null && playing, failed, loop, volume, toggle, close, setLoop, setVolume };
}

export type PlayerHandle = ReturnType<typeof usePlayer>;
