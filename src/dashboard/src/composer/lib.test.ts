import { describe, expect, it } from "vitest";

import { ago, collectParams, filtersActive, gradient, isInstrumental, isVisible, lyricsOf, modelLabel, NO_FILTERS, paramsFor, passes, titleOf } from "./lib";
import { acestep, track } from "./fixtures";

describe("titleOf", () => {
  it("names a track by its first line", () => {
    expect(titleOf("indie folk\nwarm vocals")).toBe("indie folk");
  });
  it("prefers the line that says what the music is in a structured caption", () => {
    expect(titleOf("Intro: x\nBasic Attributes: Ambient drone\nMore: y")).toBe("Ambient drone");
  });
  it("cuts a very long line", () => {
    expect(titleOf("a".repeat(300))).toHaveLength(108);
  });
  it("says so when there is nothing to name", () => {
    expect(titleOf("  ")).toBe("Lyrics only");
  });
});

describe("gradient", () => {
  it("is the same for the same seed and differs between seeds", () => {
    expect(gradient(42)).toBe(gradient(42));
    expect(gradient(42)).not.toBe(gradient(43));
  });
});

describe("ago", () => {
  it("is coarse", () => {
    expect(ago(1000, 1030)).toBe("just now");
    expect(ago(1000, 1000 + 5 * 60)).toBe("5m ago");
    expect(ago(1000, 1000 + 3 * 3600)).toBe("3h ago");
    expect(ago(1000, 1000 + 2 * 86400)).toBe("2d ago");
  });
});

describe("an engine's controls", () => {
  it("opens each model on its own defaults", () => {
    expect(paramsFor(acestep, "turbo")).toMatchObject({ steps: "8", thinking: true });
    expect(paramsFor(acestep, "sft")).toMatchObject({ steps: "32", guidance: "4" });
    expect(paramsFor(acestep, "base")).toMatchObject({ steps: "50", guidance: "7" });
  });

  it("keeps what the user set when the model has no default of its own for it", () => {
    const now = { ...paramsFor(acestep, "sft"), shift: "2.5", thinking: false };
    const next = paramsFor(acestep, "base", now);
    expect(next.shift).toBe("2.5");
    expect(next.thinking).toBe(false);
    expect(next.steps).toBe("50");
  });

  it("hides a control from the models that ignore it, and does not send it", () => {
    const guidance = acestep.params.find((p) => p.key === "guidance")!;
    expect(isVisible(guidance, "turbo")).toBe(false);
    expect(isVisible(guidance, "sft")).toBe(true);
    const sent = collectParams(acestep, "turbo", paramsFor(acestep, "turbo"));
    expect(sent).not.toHaveProperty("guidance");
    expect(sent).toMatchObject({ model: "turbo", steps: 8, thinking: true, format: "wav" });
  });

  it("sends numbers as numbers", () => {
    expect(collectParams(acestep, "sft", paramsFor(acestep, "sft"))).toMatchObject({ steps: 32, guidance: 4, shift: 3 });
  });
});

describe("the filters", () => {
  const engines = [acestep];
  const sung = track({ id: "a", lyrics: "la la", model: "sft", favorite: true });
  const instrumental = track({ id: "b", lyrics: "", model: "turbo" });
  const running = track({ id: "c", lyrics: "", model: "base", status: "running" });

  it("knows an instrumental by the toggle or by having no words", () => {
    expect(isInstrumental(sung, engines)).toBe(false);
    expect(isInstrumental(instrumental, engines)).toBe(true);
    expect(isInstrumental(track({ id: "d", lyrics: "words", instrumental: true }), engines)).toBe(true);
  });

  it("filters by model, voice and favorite", () => {
    expect(passes(sung, { ...NO_FILTERS, model: "acestep-1.5|sft" }, engines)).toBe(true);
    expect(passes(instrumental, { ...NO_FILTERS, model: "acestep-1.5|sft" }, engines)).toBe(false);
    expect(passes(instrumental, { ...NO_FILTERS, model: "acestep-1.5|" }, engines)).toBe(true);
    expect(passes(sung, { ...NO_FILTERS, voice: "instrumental" }, engines)).toBe(false);
    expect(passes(instrumental, { ...NO_FILTERS, voice: "vocal" }, engines)).toBe(false);
    expect(passes(instrumental, { ...NO_FILTERS, favorites: true }, engines)).toBe(false);
  });

  it("never filters away what is being made", () => {
    expect(passes(running, { model: "acestep-1.5|sft", voice: "vocal", favorites: true }, engines)).toBe(true);
  });

  it("knows when it is filtering", () => {
    expect(filtersActive(NO_FILTERS)).toBe(false);
    expect(filtersActive({ ...NO_FILTERS, favorites: true })).toBe(true);
  });
});

describe("lyrics", () => {
  it("shows what was typed, else what the model wrote, and nothing for an instrumental", () => {
    expect(lyricsOf(track({ id: "a", lyrics: "typed" }))).toEqual({ text: "typed", written: false });
    expect(lyricsOf(track({ id: "a", lyrics: "", written: "from the model" }))).toEqual({ text: "from the model", written: true });
    expect(lyricsOf(track({ id: "a", lyrics: "", written: "[Instrumental]" }))).toBeNull();
  });
});

describe("modelLabel", () => {
  it("reads the engine's own label for a model", () => {
    expect(modelLabel([acestep], "acestep-1.5", "sft")).toBe("XL SFT");
  });
});
