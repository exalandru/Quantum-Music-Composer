/**
 * The server-owned download, polled once for the whole page.
 *
 * A download is a child of the server process, not of a React component, and survives the panel that started it. The
 * poll lives above the views for the reason the panels cannot provide themselves: switching to Logs and back would
 * unmount Models, stop its poll, and re-enter with nothing on screen until the next tick.
 */
import { useCallback, useEffect, useRef, useState } from "react";

import * as api from "./api";
import { messageOf } from "./api";
import type { DownloadJob } from "./types";

const POLL_MS = 1000;

export const isActive = (job: DownloadJob | null): boolean => job?.state === "running";

export type JobView = {
  job: DownloadJob | null;
  /** The server could not be asked. Not the same as "nothing is downloading". */
  error: string | null;
  active: boolean;
  refresh: () => Promise<void>;
  /** Fires when a download reaches a terminal state, so views can reload what it changed. */
  onSettled: (listener: (job: DownloadJob) => void) => () => void;
};

export function useJob(): JobView {
  const [job, setJob] = useState<DownloadJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const previous = useRef<DownloadJob | null>(null);
  const listeners = useRef(new Set<(job: DownloadJob) => void>());

  const refresh = useCallback(async () => {
    try {
      const status = await api.jobStatus();
      setJob(status);
      setError(null);
      // The edge, not the level: a finished download stays finished until the next one starts, and firing on every
      // tick would reload the catalogue forever.
      if (previous.current && isActive(previous.current) && !isActive(status)) {
        for (const listener of listeners.current) listener(status);
      }
      previous.current = status;
    } catch (cause) {
      setError(messageOf(cause));
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  const onSettled = useCallback((listener: (job: DownloadJob) => void) => {
    listeners.current.add(listener);
    return () => {
      listeners.current.delete(listener);
    };
  }, []);

  return { job, error, active: isActive(job), refresh, onSettled };
}
