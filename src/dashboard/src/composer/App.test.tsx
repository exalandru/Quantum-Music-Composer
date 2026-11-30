import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { serve, type Routes } from "../test-server";
import { App } from "./App";
import { acestep, project, track } from "./fixtures";

const tracks = [track({ id: "t1", prompt: "melancholic indie folk", lyrics: "la la" }), track({ id: "t2", prompt: "ambient drone", model: "turbo" })];

const base: Routes = {
  "GET /api/engines": { body: [acestep] },
  "GET /api/keys": { body: ["C major", "A minor"] },
  "GET /api/projects": { body: [project] },
  "GET /api/generations": { body: tracks },
  "GET /api/status": { body: { state: "idle" } },
  "GET /api/generations/t1/peaks": { body: { peaks: [0.2, 0.5] } },
};

beforeEach(() => {
  localStorage.clear();
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => {});
});
afterEach(() => { vi.unstubAllGlobals(); });

describe("the tracks", () => {
  it("lists the open project's tracks", async () => {
    serve(base);
    render(<App />);
    expect(await screen.findByText("melancholic indie folk")).toBeTruthy();
    expect(screen.getByText("ambient drone")).toBeTruthy();
    expect(screen.getByText("2 tracks")).toBeTruthy();
  });

  it("asks before deleting a track, and deletes nothing until it is confirmed", async () => {
    const calls = serve({ ...base, "DELETE /api/generations/t1": { status: 204 } });
    render(<App />);
    const card = (await screen.findByText("melancholic indie folk")).closest(".track") as HTMLElement;
    await userEvent.click(within(card).getByRole("button", { name: "Delete" }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Delete this track?")).toBeTruthy();
    expect(calls.some((c) => c.method === "DELETE")).toBe(false);

    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(calls.some((c) => c.method === "DELETE")).toBe(false);

    await userEvent.click(within(card).getByRole("button", { name: "Delete" }));
    await userEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete track" }));
    await waitFor(() => expect(calls.filter((c) => c.method === "DELETE").map((c) => c.path)).toEqual(["/api/generations/t1"]));
  });

  it("puts the focus on Cancel, so Enter never deletes", async () => {
    serve(base);
    render(<App />);
    const card = (await screen.findByText("melancholic indie folk")).closest(".track") as HTMLElement;
    await userEvent.click(within(card).getByRole("button", { name: "Delete" }));
    expect(document.activeElement).toBe(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }));
  });

  it("filters by voice", async () => {
    serve(base);
    render(<App />);
    await screen.findByText("melancholic indie folk");
    await userEvent.click(screen.getByRole("button", { name: "Instrumental" }));
    expect(screen.queryByText("melancholic indie folk")).toBeNull();
    expect(screen.getByText("ambient drone")).toBeTruthy();
    expect(screen.getByText("1 of 2 tracks")).toBeTruthy();
  });

  it("stars a track at once and puts the star back when the server refuses", async () => {
    serve({ ...base, "PUT /api/generations/t1/favorite": { status: 500, body: { detail: "disk full" } } });
    render(<App />);
    const star = (await screen.findAllByTitle("Add to favorites"))[0]!;
    await userEvent.click(star);
    expect(await screen.findByText("disk full")).toBeTruthy();
    expect(screen.getAllByTitle("Add to favorites")).toHaveLength(2);
  });

  it("starts the player on a track and names it", async () => {
    serve(base);
    render(<App />);
    const card = (await screen.findByText("melancholic indie folk")).closest(".track") as HTMLElement;
    await userEvent.click(card.querySelector(".thumb") as HTMLElement);
    const player = await screen.findByLabelText("Player");
    expect(within(player).getByText("melancholic indie folk")).toBeTruthy();
    expect(within(player).getByText(/XL SFT/)).toBeTruthy();
    await userEvent.click(within(player).getByRole("button", { name: "Close the player" }));
    expect(screen.queryByLabelText("Player")).toBeNull();
  });
});

describe("the form", () => {
  it("keeps the engine's own controls in a popup", async () => {
    serve(base);
    render(<App />);
    expect(screen.queryByLabelText("Diffusion steps")).toBeNull();
    await userEvent.click(await screen.findByRole("button", { name: /Advanced settings/ }));
    const dialog = await screen.findByRole("dialog", { name: "Advanced settings" });
    expect(within(dialog).getByLabelText("Diffusion steps")).toHaveProperty("value", "32");
    expect(within(dialog).getByLabelText("Guidance (CFG)")).toHaveProperty("value", "4");
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("re-seeds a model's defaults and hides the controls it ignores", async () => {
    serve(base);
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "Model" }));
    await userEvent.click(within(screen.getByRole("listbox")).getByRole("option", { name: /XL Turbo/ }));
    await userEvent.click(screen.getByRole("button", { name: /Advanced settings/ }));
    const dialog = await screen.findByRole("dialog", { name: "Advanced settings" });
    expect(within(dialog).getByLabelText("Diffusion steps")).toHaveProperty("value", "8");
    expect(within(dialog).queryByLabelText("Guidance (CFG)")).toBeNull();
  });

  it("sends what the form holds, and only the controls the model uses", async () => {
    const calls = serve({ ...base, "POST /api/generations": { body: track({ id: "t3" }) } });
    render(<App />);
    await userEvent.type(await screen.findByLabelText("Style prompt"), "dream pop");
    await userEvent.click(screen.getByRole("button", { name: "Model" }));
    await userEvent.click(within(screen.getByRole("listbox")).getByRole("option", { name: /XL Turbo/ }));
    await userEvent.click(screen.getByRole("button", { name: /Generate/ }));

    await waitFor(() => expect(calls.some((c) => c.method === "POST")).toBe(true));
    const sent = calls.find((c) => c.method === "POST")!.body as Record<string, unknown>;
    expect(sent).toMatchObject({ engine: "acestep-1.5", project_id: "p1", prompt: "dream pop", seed: null, bpm: null });
    expect(sent.params).toEqual({ model: "turbo", steps: 8, shift: 3, thinking: true, format: "wav" });
  });

  it("takes a track's settings back into the form", async () => {
    serve({ ...base, "GET /api/generations/t2": { body: track({ id: "t2", prompt: "ambient drone", model: "turbo" }) } });
    render(<App />);
    const card = (await screen.findByText("ambient drone")).closest(".track") as HTMLElement;
    await userEvent.click(within(card).getByRole("button", { name: "Reuse settings" }));
    await waitFor(() => expect(screen.getByLabelText("Style prompt")).toHaveProperty("value", "ambient drone"));
    expect(screen.getByLabelText("Seed")).toHaveProperty("value", "1234");
    expect(screen.getByRole("button", { name: "Model" }).textContent).toContain("XL Turbo");
  });
});

describe("the projects", () => {
  it("asks before deleting a project", async () => {
    const calls = serve({ ...base, "DELETE /api/projects/p1": { status: 204 } });
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "Delete Folk songs" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/2 tracks and their audio/)).toBeTruthy();
    expect(calls.some((c) => c.method === "DELETE")).toBe(false);
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete project" }));
    await waitFor(() => expect(calls.some((c) => c.method === "DELETE" && c.path === "/api/projects/p1")).toBe(true));
  });

  it("creates one by name", async () => {
    const calls = serve({ ...base, "POST /api/projects": { body: { ...project, id: "p2", title: "Jazz" } } });
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "New project" }));
    await userEvent.type(await screen.findByLabelText("Project name"), "Jazz{Enter}");
    await waitFor(() => expect(calls.find((c) => c.method === "POST")?.body).toEqual({ title: "Jazz" }));
  });
});

describe("the composer's password", () => {
  it("asks for it before loading anything, and loads nothing meanwhile", async () => {
    const calls = serve({ ...base, "GET /api/composer/session": { body: { required: true, authenticated: false } } });
    render(<App />);
    expect(await screen.findByLabelText("Composer password")).toBeTruthy();
    expect(calls.map((c) => c.path)).toEqual(["/api/composer/session"]);
  });

  it("sends the password it was given, and says when it is wrong", async () => {
    const calls = serve({
      ...base,
      "GET /api/composer/session": { body: { required: true, authenticated: false } },
      "POST /api/composer/session": { status: 401, body: { error: { message: "Incorrect password.", code: "invalid_password" } } },
    });
    render(<App />);
    await userEvent.type(await screen.findByLabelText("Composer password"), "nope{Enter}");
    expect(await screen.findByText("Incorrect password.")).toBeTruthy();
    expect(calls.find((c) => c.method === "POST")?.body).toEqual({ password: "nope" });
  });

  it("opens straight onto the composer when it is not asked for", async () => {
    serve({ ...base, "GET /api/composer/session": { body: { required: false, authenticated: true } } });
    render(<App />);
    expect(await screen.findByText("melancholic indie folk")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Lock the composer" })).toBeNull();
  });

  it("offers to lock it again once it is protected", async () => {
    serve({ ...base, "GET /api/composer/session": { body: { required: true, authenticated: true } } });
    render(<App />);
    expect(await screen.findByRole("button", { name: "Lock the composer" })).toBeTruthy();
  });

  it("falls back to the lock screen when the server refuses a request later", async () => {
    serve({
      ...base,
      "GET /api/composer/session": { body: { required: false, authenticated: true } },
      "DELETE /api/generations/t1": { status: 401, body: { error: { message: "locked", code: "composer_login_required" } } },
    });
    render(<App />);
    const card = (await screen.findByText("melancholic indie folk")).closest(".track") as HTMLElement;
    await userEvent.click(within(card).getByRole("button", { name: "Delete" }));
    await userEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete track" }));
    expect(await screen.findByLabelText("Composer password")).toBeTruthy();
  });
});

