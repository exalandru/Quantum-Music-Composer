import type { Engine, Param, Project, Track } from "./types";

const param = (p: Partial<Param> & Pick<Param, "key" | "label" | "kind" | "default">): Param => ({
  help: "", min: null, max: null, step: null, choices: [], by_model: {}, only_models: [], labels: {}, descriptions: {}, ...p,
});

/** ACE-Step's catalogue, as `/api/engines` serves it (trimmed). */
export const acestep: Engine = {
  id: "acestep-1.5",
  label: "ACE-Step 1.5",
  unavailable: null,
  fields: ["lyrics", "instrumental", "bpm", "key", "duration", "language"],
  prompt: { label: "Style prompt", placeholder: "melancholic indie folk", help: "" },
  params: [
    param({
      key: "model", label: "Model", kind: "choice", default: "sft", choices: ["turbo", "sft", "base"],
      labels: { turbo: "XL Turbo", sft: "XL SFT", base: "XL Base" },
      descriptions: { turbo: "8 steps: the fastest", sft: "32 steps, with guidance", base: "50 steps, with guidance" },
    }),
    param({ key: "steps", label: "Diffusion steps", kind: "int", default: 32, min: 1, max: 100, step: 1, help: "Number of denoising steps.", by_model: { turbo: 8, sft: 32, base: 50 } }),
    param({ key: "guidance", label: "Guidance (CFG)", kind: "float", default: 4, min: 1, max: 15, step: 0.5, only_models: ["sft", "base"], by_model: { sft: 4, base: 7 } }),
    param({ key: "shift", label: "Timestep shift", kind: "float", default: 3, min: 1, max: 5, step: 0.1 }),
    param({ key: "thinking", label: "Plan with the language model", kind: "bool", default: true }),
    param({ key: "format", label: "Output format", kind: "choice", default: "wav", choices: ["wav", "flac", "mp3"] }),
  ],
};

export const project: Project = { id: "p1", title: "Folk songs", count: 2, updated_at: Date.now() / 1000, cover_seed: 7 };

export function track(o: {
  id: string; lyrics?: string; instrumental?: boolean; model?: string; favorite?: boolean; status?: Track["status"];
  prompt?: string; written?: string;
}): Track {
  return {
    id: o.id,
    status: o.status ?? "done",
    progress: "",
    error: null,
    engine: "acestep-1.5",
    project_id: "p1",
    favorite: o.favorite ?? false,
    request: {
      prompt: o.prompt ?? `song ${o.id}`, lyrics: o.lyrics ?? "", instrumental: o.instrumental ?? false, bpm: null, key: "",
      duration: 20, language: "en", seed: 1234, params: { model: o.model ?? "sft", steps: 32 },
    },
    meta: { duration: 20, lyrics: o.written ?? "" },
  };
}
