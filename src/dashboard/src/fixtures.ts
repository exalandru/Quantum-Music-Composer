import type { DownloadJob, EngineModels, GenerationStatus, Health, ModelInfo, Overview } from "./types";

export const overview: Overview = {
  version: "0.3.0",
  configPath: "/data/server-config.json",
  dataDir: "/data",
  modelsDir: "/data/engines",
  tracksDir: "/data/tracks",
  restartRequired: false,
  adminPasswordSet: false,
  composerPasswordSet: false,
  effectiveHost: "127.0.0.1",
  exposed: false,
  addresses: [],
  issues: [],
  server: { host: "127.0.0.1", port: 8870 },
};

export const health: Health = {
  status: "ok",
  version: "0.3.0",
  loaded: null,
  idleUnloadS: 900,
  memory: { activeGb: 0, peakGb: 0, cacheGb: 0 },
};

export const idle: GenerationStatus = {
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

export const noJob: DownloadJob = { state: "idle" };

export const model = (over: Partial<ModelInfo> = {}): ModelInfo => ({
  id: "sft",
  label: "SFT diffusion model",
  kind: "diffusion",
  description: "Fine-tuned.",
  installed: true,
  sizeBytes: 4_790_000_000,
  expectedBytes: 4_790_000_000,
  removable: true,
  loaded: false,
  ...over,
});

export const engine = (models: ModelInfo[]): { engines: EngineModels[] } => ({
  engines: [{ id: "acestep-1.5", label: "ACE-Step 1.5", unavailable: null, models }],
});
