/**
 * The one seam: `fetch`. A route table in, a call log out, so a test states what the server says and asserts what the
 * page asked, and nothing about the page's own wiring is stubbed.
 */
import { vi } from "vitest";

export type Reply = { status?: number; body?: unknown };
export type Routes = Record<string, Reply | ((init: RequestInit | undefined) => Reply)>;

export type Call = { method: string; path: string; body: unknown };

export function serve(routes: Routes) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      calls.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      const route = routes[`${method} ${path.split("?")[0]}`];
      if (!route) return new Response(JSON.stringify({ error: { message: `no route ${method} ${path}` } }), { status: 404 });
      const reply = typeof route === "function" ? route(init) : route;
      const status = reply.status ?? 200;
      return new Response(status === 204 ? null : JSON.stringify(reply.body ?? {}), {
        status,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
  return calls;
}
