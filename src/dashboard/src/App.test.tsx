import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "./App";
import { engine, health, idle, model, noJob, overview } from "./fixtures";
import { serve, type Routes } from "./test-server";

const base: Routes = {
  "GET /admin/overview": { body: overview },
  "GET /health": { body: health },
  "GET /api/status": { body: idle },
  "GET /admin/jobs": { body: noJob },
  "GET /admin/logs": { body: { entries: [], lastSeq: 0, dropped: 0 } },
  "GET /admin/config": { body: { server: { port: 8870 }, custom: { keep: "me" } } },
  "GET /admin/models": { body: engine([model({ id: "core", kind: "core", label: "Core", removable: false })]) },
};

beforeEach(() => window.history.replaceState(null, "", "/dashboard/"));
afterEach(() => vi.unstubAllGlobals());

describe("the shell", () => {
  it("shows the four views and the endpoint", async () => {
    serve(base);
    render(<App />);
    expect(await screen.findByText("127.0.0.1:8870", { selector: "code" })).toBeTruthy();
    for (const name of ["Dashboard", "Models", "Configuration", "Logs"]) {
      expect(screen.getByRole("tab", { name })).toBeTruthy();
    }
  });

  it("keeps the view in the URL", async () => {
    serve(base);
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Models" }));
    expect(window.location.search).toBe("?view=models");
  });

  it("asks for the password after a 401, and only then", async () => {
    serve({
      ...base,
      "GET /admin/overview": { status: 401, body: { error: { code: "admin_login_required", message: "login" } } },
      "GET /admin/session": { body: { passwordSet: true, authenticated: false } },
    });
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Admin password" })).toBeTruthy();
  });

  it("says how to start the server when it does not answer", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("Failed to fetch"))));
    render(<App />);
    expect(await screen.findByText("qmc serve")).toBeTruthy();
  });
});

describe("the dashboard", () => {
  it("shows live step progress and enables Cancel only while something runs", async () => {
    serve({
      ...base,
      "GET /api/status": {
        body: { ...idle, state: "running", model: "sft", step: 11, total: 50, seed: 7, elapsedS: 4.2, stage: "Composing" },
      },
    });
    render(<App />);
    expect(await screen.findByText(/step 12\/50/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Cancel generation" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("disables Cancel and Free memory when idle with nothing loaded", async () => {
    serve(base);
    render(<App />);
    await screen.findByText("No generation running.");
    expect((screen.getByRole("button", { name: "Cancel generation" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Free memory" }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("models", () => {
  async function open(routes: Routes) {
    const calls = serve({ ...base, ...routes });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Models" }));
    return calls;
  }

  it("asks twice before deleting weights", async () => {
    const calls = await open({
      "GET /admin/models": { body: engine([model()]) },
      "DELETE /admin/models/acestep-1.5/sft": { body: { ok: true } },
    });
    await userEvent.click(await screen.findByRole("button", { name: "Remove" }));
    expect(calls.some((c) => c.method === "DELETE")).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(calls.some((c) => c.method === "DELETE")).toBe(true));
  });

  it("keeps the first answer: Keep cancels the deletion", async () => {
    const calls = await open({ "GET /admin/models": { body: engine([model()]) } });
    await userEvent.click(await screen.findByRole("button", { name: "Remove" }));
    await userEvent.click(screen.getByRole("button", { name: "Keep" }));
    expect(calls.some((c) => c.method === "DELETE")).toBe(false);
    expect(screen.getByRole("button", { name: "Remove" })).toBeTruthy();
  });

  it("will not remove what is loaded, nor what the app requires", async () => {
    await open({
      "GET /admin/models": {
        body: engine([model({ loaded: true }), model({ id: "core", kind: "core", label: "Core", removable: false })]),
      },
    });
    expect((await screen.findByRole("button", { name: "Remove" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText("required")).toBeTruthy();
  });

  it("offers one download at a time", async () => {
    await open({
      "GET /admin/models": { body: engine([model({ installed: false, sizeBytes: 0 })]) },
      "GET /admin/jobs": { body: { state: "running", label: "Base", bytes: 1e9, expectedBytes: 4.79e9, engine: "acestep-1.5", model: "base" } },
    });
    expect((await screen.findByRole("button", { name: "Download" }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("configuration", () => {
  it("saves the whole document, keeping keys the form does not know", async () => {
    const calls = serve({ ...base, "PUT /admin/config": { body: { ok: true, restartRequired: true } } });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    const port = await screen.findByLabelText("Port");
    await userEvent.clear(port);
    await userEvent.type(port, "9001");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(calls.some((c) => c.method === "PUT")).toBe(true));
    const put = calls.find((c) => c.method === "PUT")!;
    expect(put.body).toMatchObject({ custom: { keep: "me" }, server: { port: 9001 } });
  });

  it("refuses a port the server would refuse", async () => {
    serve(base);
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    const port = await screen.findByLabelText("Port");
    await userEvent.clear(port);
    await userEvent.type(port, "80");
    expect(screen.getByText(/1024 to 65535/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Save" }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("access and the network", () => {
  const withPasswords = (admin: boolean, composer: boolean): Routes => ({
    ...base,
    "GET /admin/overview": { body: { ...overview, adminPasswordSet: admin, composerPasswordSet: composer } },
  });

  it("does not offer the network until both passwords exist", async () => {
    serve(withPasswords(true, false));
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    const lan = await screen.findByRole("switch", { name: "Reachable from the local network" });
    expect((lan as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/Set a composer password first/)).toBeTruthy();
  });

  it("saves the host, the key and when each password is asked for", async () => {
    const calls = serve({ ...withPasswords(true, true), "PUT /admin/config": { body: { ok: true, restartRequired: true } } });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    const lan = await screen.findByRole("switch", { name: "Reachable from the local network" });
    expect((lan as HTMLButtonElement).disabled).toBe(false);
    await userEvent.click(lan);
    expect(screen.getByText(/plain HTTP/)).toBeTruthy();
    await userEvent.type(screen.getByLabelText("API key"), "a-long-api-key-0123456789");
    await userEvent.selectOptions(screen.getByLabelText("When the composer password applies"), "always");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(calls.some((c) => c.method === "PUT")).toBe(true));
    const sent = calls.find((c) => c.method === "PUT")!.body as { server: Record<string, unknown> };
    expect(sent.server).toMatchObject({
      host: "0.0.0.0", api_key: "a-long-api-key-0123456789", composer_auth_scope: "always", admin_auth_scope: "network",
    });
  });

  it("leaves the key out of the file when there is none", async () => {
    const calls = serve({
      ...withPasswords(true, true),
      "GET /admin/config": { body: { server: { port: 8870, api_key: "old-key-0123456789" } } },
      "PUT /admin/config": { body: { ok: true, restartRequired: true } },
    });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    await userEvent.clear(await screen.findByLabelText("API key"));
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(calls.some((c) => c.method === "PUT")).toBe(true));
    expect((calls.find((c) => c.method === "PUT")!.body as { server: object }).server).not.toHaveProperty("api_key");
  });

  it("sets the composer password without asking for the old one", async () => {
    const calls = serve({ ...withPasswords(false, true), "POST /admin/composer/password": { body: { ok: true } } });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    await userEvent.type(await screen.findByLabelText("Composer password", { selector: "input" }), "another-password");
    await userEvent.click(screen.getByRole("button", { name: "Change" }));
    await waitFor(() => expect(calls.find((c) => c.method === "POST" && c.path === "/admin/composer/password")?.body).toEqual({ new: "another-password" }));
  });

  it("does not offer to remove a password the network depends on", async () => {
    serve({
      ...withPasswords(true, true),
      "GET /admin/config": { body: { server: { port: 8870, host: "0.0.0.0" } } },
    });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    await screen.findByRole("switch", { name: "Reachable from the local network" });
    expect(screen.queryByRole("button", { name: "Remove password" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull();
  });

  it("says why the network is not listening yet", async () => {
    serve({
      ...base,
      "GET /admin/overview": {
        body: { ...overview, issues: [{ code: "unauthenticated_admin", field: "admin password", message: "an admin password is mandatory" }] },
      },
    });
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Configuration" }));
    expect(await screen.findByText(/Not reachable from the network yet/)).toBeTruthy();
  });
});

