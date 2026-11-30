/** Sent when the server says the composer wants its password: the page shows the lock screen. */
export const LOCKED_EVENT = "qmc:locked";

/** The composer's one channel: HTTP to the server that served the page, under `/api`. */
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch("/api" + path, {
    ...init,
    headers: init.body ? { "Content-Type": "application/json", ...(init.headers as Record<string, string>) } : init.headers,
    credentials: "same-origin",
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { error?: { message?: string; code?: string }; detail?: string };
    if (response.status === 401 && body.error?.code === "composer_login_required") window.dispatchEvent(new Event(LOCKED_EVENT));
    throw new Error(body.error?.message || body.detail || response.statusText);
  }
  return (response.status === 204 ? null : await response.json()) as T;
}

export const send = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });

export function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause);
}
