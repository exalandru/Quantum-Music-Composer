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


// ── The player: one <audio> for every track, so starting one replaces the other ─────────────────────────
const ICON_PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24"><path d="M6 5h4v14H6zM14 5h4v14h-4z"/></svg>';
const audio = new Audio();
audio.preload = "metadata";
const player = { id: null, peaks: [], seeking: false };
let trackById = new Map();

const clock = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "0:00");

// A gradient from the seed: the same song always has the same colours, and two seeds rarely look alike.
function gradient(seed) {
  const n = Math.abs(Math.imul(Number(seed) || 0, 2654435761)) >>> 0;
  const a = n % 360, b = (a + 40 + ((n >>> 9) % 90)) % 360;
  return `linear-gradient(135deg, hsl(${a} 60% 38%), hsl(${b} 65% 24%))`;
}

// What a track is called: its description, or for a structured caption the line that says what the music is.
function titleOf(prompt) {
  const text = (prompt || "").trim();
  const line = text.match(/^Basic Attributes:\s*(.+)$/m)?.[1] || text.split("\n")[0] || "Lyrics only";
  return line.length > 110 ? line.slice(0, 107) + "…" : line;
}

function drawWave(progress) {
  const bars = $("wave").children;
  const done = Math.floor(progress * (bars.length - 1));  // the hover label is child 0
  for (let i = 1; i < bars.length; i++) bars[i].classList.toggle("done", i <= done);
}

function buildWave(peaks) {
  player.peaks = peaks;
  const bars = peaks.map((v) => `<div class="bar" style="height:${Math.round(Math.max(0.06, v) * 100)}%"></div>`);
  $("wave").innerHTML = `<span class="hover" id="wave-hover">0:00</span>` + bars.join("");
  drawWave(position());
}

const length = () => (Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : trackById.get(player.id)?.meta?.duration || 0);
const position = () => (length() ? Math.min(1, audio.currentTime / length()) : 0);

function syncPlayer() {
  const playing = player.id !== null && !audio.paused;
  for (const card of $("tracks").children) {
    const mine = card.dataset.id === player.id;
    card.classList.toggle("playing", mine);
    card.classList.toggle("sounding", mine && playing);
    const icon = card.querySelector(".thumb .play span");
    if (icon) icon.innerHTML = mine && playing ? ICON_PAUSE : ICON_PLAY;
  }
  $("player-play").innerHTML = playing ? ICON_PAUSE : ICON_PLAY;
  document.body.classList.toggle("has-player", player.id !== null);
}

function paintTime() {
  $("player-cur").textContent = clock(audio.currentTime);
  $("player-total").textContent = clock(length());
  drawWave(position());
}

function togglePlay(id) {
  if (id === player.id) { audio.paused ? audio.play().catch(() => {}) : audio.pause(); return; }
  const t = trackById.get(id);
  if (!t) return;
  audio.pause();  // the previous track is replaced, never played over
  player.id = id;
  audio.src = `/api/generations/${id}/audio`;
  audio.currentTime = 0;
  $("player").hidden = false;
  $("player-art").style.background = gradient(t.request.seed);
  $("player-title").textContent = titleOf(t.request.prompt);
  $("player-sub").textContent = [allEngines.find((e) => e.id === t.engine)?.label, t.request.params.model,
    t.meta?.bpm && t.meta.bpm + " bpm", t.meta?.keyscale].filter(Boolean).join(" · ");
  buildWave(Array(200).fill(0.12));  // a flat one until the real one arrives
  paintTime();
  audio.play().catch(() => {});
  api(`/generations/${id}/peaks`).then((r) => { if (player.id === id) buildWave(r.peaks); }).catch(() => {});
  syncPlayer();
}

function closePlayer() {
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  player.id = null;
  $("player").hidden = true;
  syncPlayer();
}

function seekTo(event) {
  if (player.id === null || !length()) return;
  const box = $("wave").getBoundingClientRect();
  audio.currentTime = Math.max(0, Math.min(1, (event.clientX - box.left) / box.width)) * length();
  paintTime();
}

$("wave").addEventListener("pointerdown", (e) => { player.seeking = true; $("wave").setPointerCapture(e.pointerId); seekTo(e); });
$("wave").addEventListener("pointermove", (e) => {
  if (player.seeking) seekTo(e);
  const box = $("wave").getBoundingClientRect(), f = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
  const tip = $("wave-hover");
  if (tip) { tip.style.left = e.clientX - box.left + "px"; tip.textContent = clock(f * length()); }
});
$("wave").addEventListener("pointerup", () => { player.seeking = false; });
$("wave").addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") { audio.currentTime = Math.max(0, audio.currentTime + (e.key === "ArrowRight" ? 5 : -5)); paintTime(); e.preventDefault(); }
});
$("player-play").addEventListener("click", () => player.id !== null && togglePlay(player.id));
$("player-close").addEventListener("click", closePlayer);
$("player-loop").addEventListener("click", () => {
  audio.loop = !audio.loop;
  $("player-loop").setAttribute("aria-pressed", String(audio.loop));
  localStorage.setItem("qmc-loop", audio.loop ? "1" : "0");
});
$("player-vol").addEventListener("input", () => {
  audio.volume = $("player-vol").value / 100;
  localStorage.setItem("qmc-volume", $("player-vol").value);
});
audio.loop = localStorage.getItem("qmc-loop") === "1";
$("player-loop").setAttribute("aria-pressed", String(audio.loop));
$("player-vol").value = localStorage.getItem("qmc-volume") ?? 80;
audio.volume = $("player-vol").value / 100;
for (const event of ["play", "pause", "ended"]) audio.addEventListener(event, syncPlayer);
audio.addEventListener("loadedmetadata", paintTime);
audio.addEventListener("seeked", paintTime);
audio.addEventListener("error", () => { if (player.id !== null) $("player-sub").textContent = "This track's audio could not be played"; });
// The bar follows the sound once per frame while it plays; an event every 250 ms would draw it in steps.
(function frame() { if (player.id !== null && !audio.paused) paintTime(); requestAnimationFrame(frame); })();
document.addEventListener("keydown", (e) => {
  const from = e.target instanceof Element ? e.target : document.body;
  if (e.code !== "Space" || player.id === null || from.closest("input, textarea, select, button, [contenteditable]")) return;
  e.preventDefault();
  togglePlay(player.id);
});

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
  trackById = new Map(tracks.map((t) => [t.id, t]));
  // Rebuild only what changed: a card that is playing keeps its place and its state until its own status changes.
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
      const length = t.meta?.duration || r.duration;
      node.innerHTML = `
        <div class="thumb" style="background:${gradient(r.seed)}">
          ${t.status === "done" ? `<div class="play"><span>${ICON_PLAY}</span></div><div class="eq"><i></i><i></i><i></i></div>` : ""}
          ${length ? `<span class="dur">${clock(length)}</span>` : ""}
        </div>
        <div class="body">
          <div class="top">${promptBlock(r.prompt)}</div>
          <div class="tags">${tags}<span class="tag seed" title="Click to reuse this seed" data-seed="${r.seed}">seed ${r.seed}</span></div>
          ${t.status === "done" ? "" : `<div class="status"><span class="dot"></span>${esc(t.progress)}</div>`}
          ${t.error ? `<div class="err">${esc(t.error)}</div>` : ""}
          ${lyricsBlock(t)}
          <div class="actions">
            <button type="button" data-reuse="${t.id}">Reuse settings</button>
            ${t.status === "done" ? `<a href="/api/generations/${t.id}/audio" download>Download</a>` : ""}
            ${t.status === "queued" || t.status === "running" ? `<button type="button" data-cancel="${t.id}">Cancel</button>` : ""}
            ${t.status === "done" || t.status === "failed" || t.status === "cancelled" ? `<button type="button" class="danger" data-del="${t.id}">Delete</button>` : ""}
          </div>
        </div>`;
    }
    frag.push(node);
  }
  $("tracks").replaceChildren(...frag);
  syncPlayer();
}

$("tracks").addEventListener("click", async (e) => {
  const seed = e.target.closest("[data-seed]"), reuse = e.target.closest("[data-reuse]"), del = e.target.closest("[data-del]");
  const cancel = e.target.closest("[data-cancel]");
  const thumb = e.target.closest(".track.done .thumb");
  if (thumb) togglePlay(thumb.closest(".track").dataset.id);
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
  if (del) {
    if (player.id === del.dataset.del) closePlayer();
    await api("/generations/" + del.dataset.del, { method: "DELETE" });
    refresh();
  }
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
