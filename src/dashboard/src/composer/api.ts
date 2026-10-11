/** The composer's one channel: HTTP to the server that served the page, under `/api`. */
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch("/api" + path, {
    ...init,
    headers: init.body ? { "Content-Type": "application/json", ...(init.headers as Record<string, string>) } : init.headers,
    credentials: "same-origin",
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { error?: { message?: string }; detail?: string };
    throw new Error(body.error?.message || body.detail || response.statusText);
  }
  return (response.status === 204 ? null : await response.json()) as T;
}

export const send = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });

export function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause);
}
