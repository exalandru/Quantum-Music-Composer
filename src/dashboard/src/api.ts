/**
 * One channel: HTTP to the server that served this page.
 *
 * **Same-origin, so no address is configured anywhere.** The page is served from `/dashboard` by the very server it
 * talks to, so every request here is a relative path. That is not only convenience: the control plane refuses
 * cross-origin requests, which is what protects a passwordless loopback install from any page the user happens to
 * have open.
 *
 * Nothing is stored in this browser. The password is typed once and exchanged for a session the server keeps; the
 * cookie carrying it is `HttpOnly`, so no script on this page can read it.
 */
import type {
  ConfigDocument,
  DownloadJob,
  GenerationStatus,
  Health,
  LogPage,
  ModelList,
  Overview,
  UnparsedConfig,
} from "./types";

/** Thrown for a 401, so the shell can ask for the password instead of erroring. */
export class Unauthorized extends Error {
  constructor(message = "This server requires the admin password.") {
    super(message);
    this.name = "Unauthorized";
  }
}

/** Thrown for a 429, so the shell can say "wait" rather than "wrong". */
export class TooManyAttempts extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TooManyAttempts";
  }
}

export function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause);
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init.headers as Record<string, string>) },
    // The session cookie is same-origin, and this is what sends it.
    credentials: "same-origin",
  });
  if (response.ok) {
    return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
  }
  const body = (await response.json().catch(() => ({}))) as {
    error?: { message?: string; code?: string };
    detail?: string;
  };
  const message = body.error?.message ?? body.detail ?? `${response.status} ${response.statusText}`;
  if (response.status === 401 && body.error?.code === "admin_login_required") throw new Unauthorized(message);
  if (response.status === 429) throw new TooManyAttempts(message);
  throw new Error(message);
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

// ── Session ────────────────────────────────────────────────────────────────

export type SessionStatus = { passwordSet: boolean; authenticated: boolean };

export const sessionStatus = () => request<SessionStatus>("/admin/session");
export const logIn = (password: string) => post<void>("/admin/session", { password });
export const logOut = () => request<void>("/admin/session", { method: "DELETE" });
export const setPassword = (value: string, current?: string) =>
  post<{ ok: boolean; loggedOut: boolean }>("/admin/password", { new: value, current });
export const clearPassword = () => request<{ ok: boolean }>("/admin/password", { method: "DELETE" });
/** The composer's own password: set by the admin, with no need to know the old one. */
export const setComposerPassword = (value: string) => post<{ ok: boolean }>("/admin/composer/password", { new: value });
export const clearComposerPassword = () => request<{ ok: boolean }>("/admin/composer/password", { method: "DELETE" });

// ── Reads ──────────────────────────────────────────────────────────────────

export const overview = () => request<Overview>("/admin/overview");
export const health = () => request<Health>("/health");
export const generationStatus = () => request<GenerationStatus>("/api/status");
export const models = () => request<ModelList>("/admin/models");
export const logsAfter = (after: number) => request<LogPage>(`/admin/logs?after=${after}`);
export const configRead = () => request<ConfigDocument | UnparsedConfig>("/admin/config");

// ── Actions ────────────────────────────────────────────────────────────────

export const configWrite = (document: ConfigDocument) =>
  request<{ ok: boolean; restartRequired: boolean }>("/admin/config", {
    method: "PUT",
    body: JSON.stringify(document),
  });
export const jobStatus = () => request<DownloadJob>("/admin/jobs");
export const install = (engine: string, model: string) =>
  post<DownloadJob>("/admin/jobs/install", { engine, model });
export const cancelJob = () => post<DownloadJob>("/admin/jobs/cancel");
export const removeModel = (engine: string, model: string) =>
  request<{ ok: boolean }>(`/admin/models/${encodeURIComponent(engine)}/${encodeURIComponent(model)}`, {
    method: "DELETE",
  });
export const cancelGeneration = () => post<{ ok: boolean }>("/admin/cancel-generation");
export const freeMemory = () => post<{ ok: boolean; freed: string | null }>("/admin/free-memory");
export const serverRestart = () => post<{ ok: boolean }>("/admin/restart");
