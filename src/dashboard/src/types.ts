export type Overview = {
  version: string;
  configPath: string;
  dataDir: string;
  modelsDir: string;
  tracksDir: string;
  restartRequired: boolean;
  adminPasswordSet: boolean;
  composerPasswordSet: boolean;
  server: { host: string; port: number };
  /** Where it really listens: not `server.host` while the passwords that exposure needs are missing. */
  effectiveHost: string;
  exposed: boolean;
  /** This machine's addresses on a network, when it listens on one. */
  addresses: string[];
  /** What is wrong with the configuration, for the screen that repairs it. */
  issues: { code: string; field: string; message: string }[];
};

export type Memory = { activeGb?: number; peakGb?: number; cacheGb?: number };

export type Health = {
  status: string;
  version: string;
  loaded: string | null;
  idleUnloadS: number;
  memory: Memory;
};

/** What the worker is doing right now (`GET /api/status`). */
export type GenerationStatus = {
  state: "idle" | "running";
  trackId: string | null;
  engine: string | null;
  model: string | null;
  seed: number | null;
  stage: string | null;
  step: number;
  total: number;
  elapsedS: number | null;
  queued: number;
  loaded: string | null;
};

export type ModelInfo = {
  id: string;
  label: string;
  kind: "core" | "diffusion" | "language" | "generator" | "assistant";
  description: string;
  installed: boolean;
  sizeBytes: number;
  expectedBytes: number;
  removable: boolean;
  loaded: boolean;
};

export type EngineModels = {
  id: string;
  label: string;
  /** Why the engine cannot be used at all, or null. */
  unavailable: string | null;
  models: ModelInfo[];
};

export type ModelList = { engines: EngineModels[] };

export type DownloadState = "idle" | "running" | "done" | "failed" | "cancelled";

export type DownloadJob = {
  state: DownloadState;
  engine?: string;
  model?: string;
  label?: string;
  /** Bytes on disk now, against `expectedBytes`: the repository's known size. */
  bytes?: number;
  expectedBytes?: number;
  elapsedS?: number;
  error?: string | null;
};

/** When a password is asked for: only once the server is reachable from a network, or on this machine too. */
export type AuthScope = "network" | "always";

export type ConfigDocument = {
  server?: {
    port?: number;
    log_level?: string;
    idle_unload_s?: number;
    host?: string;
    api_key?: string | null;
    admin_auth_scope?: AuthScope;
    composer_auth_scope?: AuthScope;
  };
  storage?: { models_dir?: string; tracks_dir?: string };
  [key: string]: unknown;
};

/** What `GET /admin/config` answers when the file will not parse: the repair screen's input. */
export type UnparsedConfig = { unparsed: true; reason: string; text: string };

export type LogEntry = {
  seq: number;
  ts: string;
  level: string;
  logger: string;
  message: string;
  event?: string;
};

export type LogPage = { entries: LogEntry[]; lastSeq: number; dropped: number };

export function isUnparsed(config: ConfigDocument | UnparsedConfig): config is UnparsedConfig {
  return (config as UnparsedConfig).unparsed === true;
}
