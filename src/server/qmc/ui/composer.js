const $ = (id) => document.getElementById(id);
let engine = null;
let allEngines = [];
const watching = new Set();

async function api(path, opts) {
  const r = await fetch("/api" + path, opts);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(body.error?.message || body.detail || r.statusText);
  }
  return r.status === 204 ? null : r.json();
}

// Switch: role=switch + aria-checked, like QDS. State lives in the attribute.
function switchRow(id, label, on, help) {
  const wrap = document.createElement("div");
  wrap.className = "field";
  wrap.innerHTML = `<div class="switch-row"><span>${label}</span><button type="button" role="switch" class="switch" id="${id}" aria-checked="${!!on}" aria-label="${label}"></button></div>` +
    (help ? `<div class="help">${help}</div>` : "");
  return wrap;
}
const isOn = (id) => $(id).getAttribute("aria-checked") === "true";
const setOn = (id, v) => $(id).setAttribute("aria-checked", String(!!v));
document.addEventListener("click", (e) => {
  const sw = e.target.closest(".switch");
  if (!sw) return;
  setOn(sw.id, !isOn(sw.id));
  sw.dispatchEvent(new Event("change", { bubbles: true }));
});

function paramControl(p) {
  const id = "p-" + p.key;
  if (p.kind === "bool") return switchRow(id, p.label, p.default, p.help);
  const wrap = document.createElement("div");
  wrap.className = "field";
  wrap.dataset.param = p.key;
  if (p.kind === "choice") {
    wrap.innerHTML = `<label for="${id}">${p.label}</label><select id="${id}">${p.choices.map(c => `<option ${c === p.default ? "selected" : ""}>${c}</option>`).join("")}</select>`;
  } else if (p.kind === "text") {
    wrap.innerHTML = `<label for="${id}">${p.label}</label><input id="${id}" type="text" value="${esc(p.default)}" maxlength="256">`;
  } else {
    wrap.innerHTML = `<label for="${id}">${p.label}</label><input id="${id}" type="number" value="${p.default}" min="${p.min ?? ""}" max="${p.max ?? ""}" step="${p.step ?? "any"}">`;
  }
  if (p.help) wrap.insertAdjacentHTML("beforeend", `<div class="help">${p.help}</div>`);
  return wrap;
}

const modelParam = () => engine.params.find((p) => p.key === "model");
const currentModel = () => (modelParam() ? $("p-model").value : null);
const visible = (p) => !p.only_models.length || p.only_models.includes(currentModel());
const ctl = (p) => $("p-" + p.key);
const setParam = (p, v) => (p.kind === "bool" ? setOn("p-" + p.key, v) : (ctl(p).value = v));

// A model change re-seeds its own defaults and hides the controls it has no use for.
function applyModel() {
  const m = currentModel();
  for (const p of engine.params) {
    if (p.key !== "model" && m in p.by_model) setParam(p, p.by_model[m]);
    const node = ctl(p).closest(".field");
    node.hidden = !visible(p);
  }
}

function collectParams() {
  const out = {};
  for (const p of engine.params) {
    if (!visible(p)) continue;
    out[p.key] = p.kind === "bool" ? isOn("p-" + p.key) : p.kind === "choice" || p.kind === "text" ? ctl(p).value : Number(ctl(p).value);
  }
  return out;
}

// A control the engine does not understand is hidden, and what it holds must not be sent.
const used = (field) => engine.fields.includes(field);
const num = (id) => ($(id).value === "" ? null : Number($(id).value));

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("go").disabled = true;
  try {
    const track = await api("/generations", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        engine: engine.id, prompt: $("prompt").value, lyrics: used("lyrics") ? $("lyrics").value : "",
        instrumental: used("instrumental") && isOn("instrumental"), bpm: used("bpm") ? num("bpm") : null,
        key: used("key") ? $("key").value : "", duration: used("duration") ? num("duration") : null,
        language: used("language") ? $("language").value : "unknown", seed: num("seed"), params: collectParams(),
      }),
    });
    watch(track.id);
    await refresh();
  } catch (err) {
    $("banner").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  } finally { $("go").disabled = false; }
});

$("dice").onclick = () => { $("seed").value = ""; };


function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// What the user typed, else what the language model wrote for them. Instrumentals have none to show.
function lyricsBlock(t) {
  const typed = (t.request.lyrics || "").trim();
  const written = (t.meta?.lyrics || "").trim();
  const text = typed || (/^\[instrumental\]$/i.test(written) ? "" : written);
  if (!text) return "";
  const note = typed ? "" : " (written by the model)";
  return `<details class="lyrics-view"><summary>Lyrics${note}</summary><pre>${esc(text)}</pre></details>`;
}

// A structured caption runs to thousands of characters: past a few lines it folds, and the card stays a card.
function promptBlock(text) {
  const t = (text || "").trim();
  if (!t) return `<div class="prompt"><i>lyrics only</i></div>`;
  if (t.length <= 240) return `<div class="prompt">${esc(t)}</div>`;
  const head = t.replace(/\s+/g, " ").slice(0, 160);
  return `<details class="prompt long"><summary>${esc(head)}…</summary><pre>${esc(t)}</pre></details>`;
}

function render(tracks) {
  $("count").textContent = tracks.length ? `${tracks.length} track${tracks.length > 1 ? "s" : ""}` : "";
  if (!tracks.length) { $("tracks").innerHTML = `<div class="empty">Nothing yet. Describe a song on the left.</div>`; return; }
  // Rebuild only what changed: re-rendering an <audio> mid-playback would cut it off.
  const existing = new Map([...$("tracks").children].map((n) => [n.dataset.id, n]));
  const frag = [];
  for (const t of tracks) {
    const sig = t.status + t.progress;
    let node = existing.get(t.id);
    if (!node || node.dataset.sig !== sig) {
      node = document.createElement("div");
      node.className = "track " + t.status;
      node.dataset.id = t.id; node.dataset.sig = sig;
      const r = t.request, m = t.meta || {};
      const tags = [
        [null, allEngines.find((e) => e.id === t.engine)?.label], [null, r.params.model],
        ["bpm", m.bpm ?? r.bpm], ["key", m.keyscale || r.key], ["length", m.duration ? Math.round(m.duration) + "s" : r.duration && r.duration + "s"],
        ["lang", r.language !== "unknown" && r.language], [null, r.instrumental && "instrumental"],
      ].filter(([, v]) => v).map(([k, v]) => `<span class="tag">${k ? k + " " : ""}${esc(v)}</span>`).join("");
      node.innerHTML = `
        <div class="top">${promptBlock(r.prompt)}</div>
        <div class="tags">${tags}<span class="tag seed" title="Click to reuse this seed" data-seed="${r.seed}">seed ${r.seed}</span></div>
        ${t.status === "done" ? `<audio controls preload="metadata" src="/api/generations/${t.id}/audio"></audio>` :
          `<div class="status"><span class="dot"></span>${esc(t.progress)}</div>`}
        ${t.error ? `<div class="err">${esc(t.error)}</div>` : ""}
        ${lyricsBlock(t)}
        <div class="actions">
          <button type="button" data-reuse="${t.id}">Reuse settings</button>
          ${t.status === "done" ? `<a href="/api/generations/${t.id}/audio" download>Download</a>` : ""}
          ${t.status === "queued" || t.status === "running" ? `<button type="button" data-cancel="${t.id}">Cancel</button>` : ""}
          ${t.status === "done" || t.status === "failed" || t.status === "cancelled" ? `<button type="button" class="danger" data-del="${t.id}">Delete</button>` : ""}
        </div>`;
    }
    frag.push(node);
  }
  $("tracks").replaceChildren(...frag);
}

$("tracks").addEventListener("click", async (e) => {
  const seed = e.target.closest("[data-seed]"), reuse = e.target.closest("[data-reuse]"), del = e.target.closest("[data-del]");
  const cancel = e.target.closest("[data-cancel]");
  if (cancel) { await api("/generations/" + cancel.dataset.cancel + "/cancel", { method: "POST" }).catch(() => {}); refresh(); }
  if (seed) $("seed").value = seed.dataset.seed;
  if (reuse) {
    const t = (await api("/generations/" + reuse.dataset.reuse)), r = t.request;
    if (t.engine !== engine.id) selectEngine(t.engine);
    $("prompt").value = r.prompt; $("lyrics").value = r.lyrics; setOn("instrumental", r.instrumental);
    $("bpm").value = r.bpm ?? ""; $("key").value = r.key; $("duration").value = r.duration ?? "";
    $("language").value = r.language; $("seed").value = r.seed; $("lyrics").disabled = r.instrumental;
    updateCount();
    if (r.params.model && modelParam()) { $("p-model").value = r.params.model; applyModel(); }
    for (const p of engine.params) if (p.key in r.params) setParam(p, r.params[p.key]);
  }
  if (del) { await api("/generations/" + del.dataset.del, { method: "DELETE" }); refresh(); }
});

async function refresh() {
  const tracks = await api("/generations");
  render(tracks);
  for (const t of tracks) if (t.status === "queued" || t.status === "running") watch(t.id);
}

// The list endpoint reads the disk snapshot, which the worker rewrites on every
// progress change, so a plain poll is enough for a single-user local composer.
function watch(id) {
  if (watching.has(id)) return;
  watching.add(id);
  const tick = async () => {
    try {
      const t = await api("/generations/" + id);
      if (t.status === "done" || t.status === "failed" || t.status === "cancelled") { watching.delete(id); return refresh(); }
      await refresh_one();
    } catch { watching.delete(id); return; }
    setTimeout(tick, 1500);
  };
  setTimeout(tick, 1500);
}
async function refresh_one() { render(await api("/generations")); }

// Everything that depends on the engine: its own controls, which common controls apply, how the prompt is asked for.
function selectEngine(id) {
  engine = allEngines.find((e) => e.id === id);
  $("engine").value = id;
  $("model-slot").replaceChildren();
  $("params").replaceChildren();
  engine.params.forEach((p) => (p.key === "model" ? $("model-slot") : $("params")).appendChild(paramControl(p)));
  if (modelParam()) { $("p-model").addEventListener("change", applyModel); applyModel(); }
  for (const node of document.querySelectorAll("[data-field]")) node.hidden = !used(node.dataset.field);
  $("prompt-label").textContent = engine.prompt.label;
  $("prompt").placeholder = engine.prompt.placeholder;
  $("prompt-help").textContent = engine.prompt.help;
  $("prompt-help").hidden = !engine.prompt.help;
  enhanceNote("", false);
  $("enhance-undo").hidden = true;
  $("banner").innerHTML = engine.unavailable ? `<div class="banner">${esc(engine.unavailable)}</div>` : "";
}

// ── The description box: length, and the enhancer ──────────────────────────
const PROMPT_LIMIT = 1000;
let beforeEnhance = null;

function updateCount() {
  const n = $("prompt").value.length;
  $("prompt-count").textContent = `${n}/${PROMPT_LIMIT}`;
  $("prompt-count").classList.toggle("full", n >= PROMPT_LIMIT);
  $("enhance").disabled = !$("prompt").value.trim();
}

function enhanceNote(text, isError) {
  $("enhance-note").textContent = text;
  $("enhance-note").hidden = !text;
  $("enhance-note").classList.toggle("error", Boolean(isError));
}

async function enhance() {
  const button = $("enhance");
  const original = $("prompt").value;
  button.disabled = true;
  button.classList.add("busy");
  enhanceNote("Rewriting…", false);
  try {
    const r = await fetch("/api/enhance", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({
        engine: engine.id, prompt: original, instrumental: isOn("instrumental"),
        has_lyrics: $("lyrics").value.trim().length > 0, language: $("language").value,
      }),
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || body.error?.message || `The enhancer failed (${r.status})`);
    if (body.changed) {
      beforeEnhance = original;
      $("prompt").value = body.prompt;
      $("enhance-undo").hidden = false;
    }
    enhanceNote(body.note || "", false);
  } catch (e) {
    enhanceNote(e.message, true);
  } finally {
    button.classList.remove("busy");
    updateCount();
  }
}

$("prompt").addEventListener("input", () => { updateCount(); $("enhance-undo").hidden = true; beforeEnhance = null; });
$("enhance").addEventListener("click", enhance);
$("enhance-undo").addEventListener("click", () => {
  if (beforeEnhance !== null) $("prompt").value = beforeEnhance;
  beforeEnhance = null;
  $("enhance-undo").hidden = true;
  enhanceNote("", false);
  updateCount();
});
updateCount();

(async () => {
  const [engines, keys] = await Promise.all([api("/engines"), api("/keys")]);
  allEngines = engines;
  $("key").insertAdjacentHTML("beforeend", keys.map((k) => `<option>${k}</option>`).join(""));
  $("instrumental-slot").appendChild(switchRow("instrumental", "Instrumental (ignore lyrics)", false));
  $("instrumental").addEventListener("change", () => { $("lyrics").disabled = isOn("instrumental"); });
  $("engine").innerHTML = engines.map((e) => `<option value="${esc(e.id)}">${esc(e.label)}</option>`).join("");
  $("engine").addEventListener("change", () => selectEngine($("engine").value));
  selectEngine(engines[0].id);
  refresh();
})();
