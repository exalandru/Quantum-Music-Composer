/** What the server says about engines, tracks and projects (`/api/engines`, `/api/generations`, `/api/projects`). */

export type ParamKind = "int" | "float" | "bool" | "choice" | "text";

export type ParamValue = string | boolean;

export type Param = {
  key: string;
  label: string;
  kind: ParamKind;
  default: string | number | boolean;
  help: string;
  min: number | null;
  max: number | null;
  step: number | null;
  choices: string[];
  /** The default of this control for a given model; overrides `default`. */
  by_model: Record<string, string | number | boolean>;
  /** The models that use this control; empty = all of them. */
  only_models: string[];
  labels: Record<string, string>;
  descriptions: Record<string, string>;
};

export type Engine = {
  id: string;
  label: string;
  /** Why the engine cannot run here, or null. */
  unavailable: string | null;
  /** The common controls this engine understands; the page hides the rest. */
  fields: string[];
  params: Param[];
  prompt: { label: string; placeholder: string; help: string };
};

export type TrackStatus = "queued" | "running" | "done" | "failed" | "cancelled";

export type Track = {
  id: string;
  status: TrackStatus;
  progress: string;
  error?: string | null;
  engine: string;
  project_id: string;
  favorite?: boolean;
  request: {
    prompt: string;
    lyrics: string;
    instrumental: boolean;
    bpm: number | null;
    key: string;
    duration: number | null;
    language: string;
    seed: number;
    params: Record<string, string | number | boolean>;
  };
  meta?: { bpm?: number; keyscale?: string; duration?: number; lyrics?: string } | null;
};

export type Project = {
  id: string;
  title: string;
  count: number;
  updated_at: number;
  cover_seed: number | null;
};

export type ServerStatus = { state: string; queued?: number; stage?: string };

export type Voice = "all" | "instrumental" | "vocal";
export type Filters = { model: string; voice: Voice; favorites: boolean };

/** The common controls of the form, as the user typed them (numbers stay text so a field can be empty). */
export type Draft = {
  prompt: string;
  lyrics: string;
  instrumental: boolean;
  bpm: string;
  key: string;
  duration: string;
  language: string;
  seed: string;
};
