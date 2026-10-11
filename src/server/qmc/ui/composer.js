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
        engine: engine.id, project_id: projectId, prompt: $("prompt").value, lyrics: used("lyrics") ? $("lyrics").value : "",
        instrumental: used("instrumental") && isOn("instrumental"), bpm: used("bpm") ? num("bpm") : null,
        key: used("key") ? $("key").value : "", duration: used("duration") ? num("duration") : null,
        language: used("language") ? $("language").value : "unknown", seed: num("seed"), params: collectParams(),
      }),
    });
    watch(track.id);
    await refresh();
    loadProjects();
  } catch (err) {
    $("banner").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  } finally { $("go").disabled = false; }
});

$("dice").onclick = () => { $("seed").value = ""; };


// ── Projects: the rail, and the song's home ──────────────────────────────────────────────────────────────
let projects = [];
let projectId = localStorage.getItem("qmc-project");

const ICON_EDIT = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>';
const ICON_TRASH = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>';

// "3m ago", coarsely: a row in a sidebar, not a timestamp anybody reads twice.
function ago(seconds) {
  const elapsed = Date.now() / 1000 - seconds;
  if (elapsed < 60) return "just now";
  if (elapsed < 3600) return `${Math.floor(elapsed / 60)}m ago`;
  if (elapsed < 86400) return `${Math.floor(elapsed / 3600)}h ago`;
  return `${Math.floor(elapsed / 86400)}d ago`;
}

// The picture of a project: the gradient of its latest track, or its first letter when it has none.
function markOf(p) {
  if (p.cover_seed !== null && p.cover_seed !== undefined) return `<div class="mark" style="background:${gradient(p.cover_seed)}"></div>`;
  let n = 0;
  for (const c of p.id) n = (n * 31 + c.charCodeAt(0)) % 100000;
  return `<div class="mark" style="background:${gradient(n)}">${esc((p.title.trim()[0] || "·").toUpperCase())}</div>`;
}

function drawRail() {
  $("projects").innerHTML = projects.map((p) => `
    <div class="proj ${p.id === projectId ? "active" : ""}" data-id="${esc(p.id)}" role="button" tabindex="0" title="${esc(p.title)}" aria-current="${p.id === projectId}">
      ${markOf(p)}
      <div class="rail-text"><b>${esc(p.title)}</b><span class="rail-meta">${p.count} track${p.count === 1 ? "" : "s"} · ${ago(p.updated_at)}</span></div>
      <div class="rail-actions">
        <button type="button" data-act="rename" aria-label="Rename ${esc(p.title)}" title="Rename">${ICON_EDIT}</button>
        <button type="button" class="del" data-act="delete" aria-label="Delete ${esc(p.title)}" title="Delete">${ICON_TRASH}</button>
      </div>
    </div>`).join("");
  const open = projects.find((p) => p.id === projectId);
  $("project-title").textContent = open?.title ?? "";
  $("feed-title").textContent = open?.title ?? "Tracks";
  $("go-label").textContent = open ? `Generate in “${open.title}”` : "Generate";
  $("go").title = open ? `Generate in “${open.title}”` : "";
}

async function loadProjects() {
  try {
    projects = await api("/projects");
  } catch { return; }
  if (!projects.some((p) => p.id === projectId)) {
    projectId = projects[0]?.id ?? null;
    if (projectId) localStorage.setItem("qmc-project", projectId);
    drawRail();
    refresh();
    return;
  }
  drawRail();
}

function selectProject(id) {
  if (id === projectId) return;
  projectId = id;
  localStorage.setItem("qmc-project", id);
  trackById = new Map();
  allTracks = [];
  render([]);
  drawRail();
  refresh();
}

function setRailCollapsed(collapsed) {
  $("rail").classList.toggle("collapsed", collapsed);
  $("rail-chevron").innerHTML = collapsed ? '<path d="m9 18 6-6-6-6"/>' : '<path d="m15 18-6-6 6-6"/>';
  $("rail-toggle").setAttribute("aria-label", collapsed ? "Expand the sidebar" : "Collapse the sidebar");
  $("rail-toggle").title = collapsed ? "Expand the sidebar" : "Collapse the sidebar";
  localStorage.setItem("qmc-rail", collapsed ? "1" : "0");
}

// What the server is doing, in the rail's foot.
async function pollStatus() {
  try {
    const s = await api("/status");
    const busy = s.state === "running";
    $("pill").classList.toggle("busy", busy);
    $("pill-text").textContent = busy ? `Generating${s.queued ? ` +${s.queued}` : ""}` : "Idle";
    $("pill").title = busy ? [s.stage, s.queued ? `${s.queued} waiting` : ""].filter(Boolean).join(" · ") : "Nothing is being made";
  } catch { $("pill-text").textContent = "Offline"; }
}

// Dialogs. One at a time, closed by Escape or a click outside.
let closeDialog = () => {};
function openDialog(html, wire) {
  $("dialog").innerHTML = html;
  $("scrim").hidden = false;
  const previous = document.activeElement;
  closeDialog = () => { $("scrim").hidden = true; $("dialog").replaceChildren(); closeDialog = () => {}; previous?.focus?.(); };
  wire();
}
$("scrim").addEventListener("click", (e) => { if (e.target === $("scrim")) closeDialog(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("scrim").hidden) closeDialog(); });

// Advanced settings: the engine's own controls live in a modal. They stay in the DOM while it is closed, so
// collectParams reads them the same either way; nothing is applied or cancelled, the values are read on Generate.
const advOpen = () => { $("adv-scrim").hidden = false; $("adv-close").focus(); };
const advClose = () => { $("adv-scrim").hidden = true; $("adv-open").focus(); };
$("adv-open").addEventListener("click", advOpen);
$("adv-close").addEventListener("click", advClose);
$("adv-scrim").addEventListener("click", (e) => { if (e.target === $("adv-scrim")) advClose(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("adv-scrim").hidden) advClose(); });

function trackDeleteDialog(id, title, done) {
  openDialog(`<h2>Delete this track?</h2><p>${esc(title)} and its audio will be deleted. This cannot be undone.</p>
    <div class="dialog-error" id="dialog-error" hidden></div>
    <div class="btns"><button type="button" id="dialog-no">Cancel</button><button type="button" class="danger" id="dialog-yes">Delete track</button></div>`, () => {
    $("dialog-no").focus();
    $("dialog-no").onclick = () => closeDialog();
    $("dialog-yes").onclick = async () => {
      try { await api("/generations/" + id, { method: "DELETE" }); closeDialog(); done(); }
      catch (err) { $("dialog-error").textContent = err.message; $("dialog-error").hidden = false; }
    };
  });
}

function nameDialog(title, value, save) {
  openDialog(`<h2>${esc(title)}</h2><input id="dialog-name" maxlength="80" placeholder="Project name" value="${esc(value)}" aria-label="Project name">
    <div class="dialog-error" id="dialog-error" hidden></div>
    <div class="btns"><button type="button" id="dialog-no">Cancel</button><button type="button" class="primary" id="dialog-yes">Save</button></div>`, () => {
    const input = $("dialog-name");
    input.focus();
    input.select();
    const go = async () => {
      if (!input.value.trim()) return;
      try { await save(input.value.trim()); closeDialog(); } catch (err) { $("dialog-error").textContent = err.message; $("dialog-error").hidden = false; }
    };
    $("dialog-yes").onclick = go;
    $("dialog-no").onclick = () => closeDialog();
    input.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); go(); } };
  });
}

function deleteDialog(p) {
  const what = p.count ? `Its ${p.count} track${p.count === 1 ? "" : "s"} and their audio will be deleted with it.` : "It is empty.";
  openDialog(`<h2>Delete “${esc(p.title)}”?</h2><p>${what} This cannot be undone.</p>
    <div class="dialog-error" id="dialog-error" hidden></div>
    <div class="btns"><button type="button" id="dialog-no">Cancel</button><button type="button" class="danger" id="dialog-yes">Delete project</button></div>`, () => {
    $("dialog-no").focus();
    $("dialog-no").onclick = () => closeDialog();
    $("dialog-yes").onclick = async () => {
      try {
        await api(`/projects/${p.id}`, { method: "DELETE" });
        if (player.id !== null && player.project === p.id) closePlayer();
        closeDialog();
        await loadProjects();
        if (p.id === projectId) { projectId = null; await loadProjects(); }
      } catch (err) { $("dialog-error").textContent = err.message; $("dialog-error").hidden = false; }
    };
  });
}

$("rail-toggle").addEventListener("click", () => setRailCollapsed(!$("rail").classList.contains("collapsed")));
$("rail-new").addEventListener("click", () => nameDialog("New project", "", async (title) => {
  const made = await api("/projects", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) });
  await loadProjects();
  selectProject(made.id);
}));
$("projects").addEventListener("click", (e) => {
  const row = e.target.closest(".proj");
  if (!row) return;
  const p = projects.find((x) => x.id === row.dataset.id);
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (act === "rename") nameDialog("Rename project", p.title, async (title) => {
    await api(`/projects/${p.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) });
    await loadProjects();
  });
  else if (act === "delete") deleteDialog(p);
  else selectProject(p.id);
});
$("projects").addEventListener("keydown", (e) => {
  const row = e.target.closest(".proj");
  if (row && e.target === row && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); selectProject(row.dataset.id); }
});

// ── The model picker: engines as titles, their models as the choices ───────────────────────────────────
const ICON_STAR = '<svg viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.9L12 16.9 6.8 19.7l1-5.9L3.5 9.7l5.9-.8z"/></svg>';
const ICON_CHECK = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>';
let allTracks = [];

function modelsOf(e) {
  const p = e.params.find((x) => x.key === "model");
  return p ? p.choices.map((id) => ({ id, label: p.labels?.[id] || id, description: p.descriptions?.[id] || "" })) : [{ id: "", label: e.label, description: "" }];
}
const modelLabel = (engineId, id) => modelsOf(allEngines.find((e) => e.id === engineId) || { params: [], label: "" }).find((m) => m.id === id)?.label || id;

function buildPicker() {
  $("picker-menu").innerHTML = allEngines.map((e) => `
    <div class="picker-group" role="group" aria-label="${esc(e.label)}">
      <div class="picker-title">${esc(e.label)}${e.unavailable ? `<em>unavailable</em>` : ""}</div>
      ${modelsOf(e).map((m) => `<button type="button" class="picker-item" role="option" data-engine="${esc(e.id)}" data-model="${esc(m.id)}" ${e.unavailable ? `disabled title="${esc(e.unavailable)}"` : ""}>
        <span><b>${esc(m.label)}</b>${m.description ? `<small>${esc(m.description)}</small>` : ""}</span>${ICON_CHECK}</button>`).join("")}
    </div>`).join("");
}

function updatePicker() {
  const model = currentModel();
  const m = modelsOf(engine).find((x) => x.id === (model ?? "")) || modelsOf(engine)[0];
  $("picker-engine").textContent = engine.label;
  $("picker-model").textContent = m.label;
  for (const item of $("picker-menu").querySelectorAll(".picker-item")) {
    const on = item.dataset.engine === engine.id && item.dataset.model === (model ?? "");
    item.setAttribute("aria-selected", String(on));
    item.classList.toggle("active", on);
  }
}

function pick(engineId, model) {
  if (!engine || engine.id !== engineId) selectEngine(engineId);
  if (modelParam() && model && modelParam().choices.includes(model)) { $("p-model").value = model; applyModel(); }
  updatePicker();
  localStorage.setItem("qmc-pick", JSON.stringify([engine.id, currentModel()]));
}

function setPickerOpen(open) {
  $("picker-menu").hidden = !open;
  $("picker-trigger").setAttribute("aria-expanded", String(open));
  if (open) ($("picker-menu").querySelector(".picker-item.active") || $("picker-menu").querySelector(".picker-item:not(:disabled)"))?.focus();
}
$("picker-trigger").addEventListener("click", () => setPickerOpen($("picker-menu").hidden));
$("picker-menu").addEventListener("click", (e) => {
  const item = e.target.closest(".picker-item");
  if (!item || item.disabled) return;
  pick(item.dataset.engine, item.dataset.model);
  setPickerOpen(false);
  $("picker-trigger").focus();
});
document.addEventListener("click", (e) => { if (!$("picker").contains(e.target)) setPickerOpen(false); });
$("picker").addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("picker-menu").hidden) { setPickerOpen(false); $("picker-trigger").focus(); return; }
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  e.preventDefault();
  if ($("picker-menu").hidden) { setPickerOpen(true); return; }
  const items = [...$("picker-menu").querySelectorAll(".picker-item:not(:disabled)")];
  const at = items.indexOf(document.activeElement);
  items[(at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length]?.focus();
});

// ── Favorites and the filters over the list ────────────────────────────────────────────────────────────
const filters = Object.assign({ model: "", voice: "all", favorites: false }, JSON.parse(localStorage.getItem("qmc-filters") || "{}"));
const filtersActive = () => Boolean(filters.model) || filters.voice !== "all" || filters.favorites;

// A song without sung words: the toggle, no lyrics, or an engine that does not sing at all.
function isInstrumental(t) {
  const r = t.request, e = allEngines.find((x) => x.id === t.engine);
  return Boolean(r.instrumental) || !(r.lyrics || "").trim() || (e && !e.fields.includes("lyrics"));
}

function passes(t) {
  if (t.status === "queued" || t.status === "running") return true;  // what is being made is never filtered away
  if (filters.model) {
    const [engineId, model] = filters.model.split("|");
    if (t.engine !== engineId || (model && t.request.params.model !== model)) return false;
  }
  if (filters.voice === "instrumental" && !isInstrumental(t)) return false;
  if (filters.voice === "vocal" && isInstrumental(t)) return false;
  if (filters.favorites && !t.favorite) return false;
  return true;
}

function syncFilters() {
  $("f-model").value = filters.model;
  for (const b of $("f-voice").children) b.setAttribute("aria-pressed", String(b.dataset.voice === filters.voice));
  $("f-fav").setAttribute("aria-pressed", String(filters.favorites));
  localStorage.setItem("qmc-filters", JSON.stringify(filters));
}

function clearFilters() {
  Object.assign(filters, { model: "", voice: "all", favorites: false });
  syncFilters();
  render(allTracks);
}

function buildFilters() {
  // "Engine · Model", since a closed select shows only the chosen line; an engine with several models also has "all of it".
  $("f-model").innerHTML = `<option value="">All models</option>` + allEngines.map((e) => {
    const models = modelsOf(e);
    const all = models.length > 1 ? `<option value="${esc(e.id)}|">${esc(e.label)} (all)</option>` : "";
    return all + models.map((m) => `<option value="${esc(e.id)}|${esc(m.id)}">${esc(e.label)} · ${esc(m.label)}</option>`).join("");
  }).join("");
  if (![...$("f-model").options].some((o) => o.value === filters.model)) filters.model = "";
  $("f-model").addEventListener("change", () => { filters.model = $("f-model").value; syncFilters(); render(allTracks); });
  $("f-voice").addEventListener("click", (e) => {
    const b = e.target.closest("[data-voice]");
    if (b) { filters.voice = b.dataset.voice; syncFilters(); render(allTracks); }
  });
  $("f-fav").addEventListener("click", () => { filters.favorites = !filters.favorites; syncFilters(); render(allTracks); });
  $("f-clear").addEventListener("click", clearFilters);
  syncFilters();
}

async function toggleFavorite(id) {
  const t = trackById.get(id);
  if (!t) return;
  const was = Boolean(t.favorite);
  t.favorite = !was;  // at once; the server confirms, or it is put back
  render(allTracks);
  try {
    await api(`/generations/${id}/favorite`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ favorite: !was }) });
  } catch (err) {
    t.favorite = was;
    render(allTracks);
    $("banner").innerHTML = `<div class="banner">${esc(err.message)}</div>`;
  }
}

// ── The player: one <audio> for every track, so starting one replaces the other ─────────────────────────
const ICON_PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24"><path d="M6 5h4v14H6zM14 5h4v14h-4z"/></svg>';
const audio = new Audio();
audio.preload = "metadata";
const player = { id: null, project: null, peaks: [], seeking: false };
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
  player.project = t.project_id;
  audio.src = `/api/generations/${id}/audio`;
  audio.currentTime = 0;
  $("player").hidden = false;
  $("player-art").style.background = gradient(t.request.seed);
  $("player-title").textContent = titleOf(t.request.prompt);
  $("player-sub").textContent = [allEngines.find((e) => e.id === t.engine)?.label, modelLabel(t.engine, t.request.params.model),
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

function render(all) {
  allTracks = all;
  trackById = new Map(all.map((t) => [t.id, t]));
  const tracks = all.filter(passes);
  $("filters").hidden = all.length === 0;
  const filtered = filtersActive();
  $("f-clear").hidden = !filtered;
  $("count").textContent = !all.length ? "" : filtered ? `${tracks.length} of ${all.length} tracks` : `${all.length} track${all.length > 1 ? "s" : ""}`;
  if (!all.length) { $("tracks").innerHTML = `<div class="empty">This project is empty. Describe a song on the left: it will be made here.</div>`; syncPlayer(); return; }
  if (!tracks.length) {
    $("tracks").innerHTML = `<div class="empty">No track matches these filters.<br><button type="button" id="empty-clear">Clear filters</button></div>`;
    $("empty-clear").onclick = clearFilters;
    syncPlayer();
    return;
  }
  // Rebuild only what changed: a card that is playing keeps its place and its state until its own status changes.
  const existing = new Map([...$("tracks").children].map((n) => [n.dataset.id, n]));
  const frag = [];
  for (const t of tracks) {
    const sig = t.status + t.progress + (t.favorite ? "*" : "");
    let node = existing.get(t.id);
    if (!node || node.dataset.sig !== sig) {
      node = document.createElement("div");
      node.className = "track " + t.status;
      node.dataset.id = t.id; node.dataset.sig = sig;
      const r = t.request, m = t.meta || {};
      const tags = [
        [null, allEngines.find((e) => e.id === t.engine)?.label], [null, modelLabel(t.engine, r.params.model)],
        ["bpm", m.bpm ?? r.bpm], ["key", m.keyscale || r.key], ["length", m.duration ? Math.round(m.duration) + "s" : r.duration && r.duration + "s"],
        ["lang", r.language !== "unknown" && r.language], [null, r.instrumental && "instrumental"],
      ].filter(([, v]) => v).map(([k, v]) => `<span class="tag">${k ? k + " " : ""}${esc(v)}</span>`).join("");
      const length = t.meta?.duration || r.duration;
      node.innerHTML = `
        <div class="thumb" style="background:${gradient(r.seed)}">
          ${t.status === "done" ? `<div class="play"><span>${ICON_PLAY}</span></div><div class="eq"><i></i><i></i><i></i></div>` : ""}
          ${length ? `<span class="dur">${clock(length)}</span>` : ""}
        </div>
        ${t.status === "done" ? `<button type="button" class="fav ${t.favorite ? "on" : ""}" data-fav="${t.id}" aria-pressed="${!!t.favorite}" title="${t.favorite ? "Remove from favorites" : "Add to favorites"}">${ICON_STAR}</button>` : ""}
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
  const star = e.target.closest("[data-fav]");
  if (star) toggleFavorite(star.dataset.fav);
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
    updatePicker();
    localStorage.setItem("qmc-pick", JSON.stringify([engine.id, currentModel()]));
  }
  if (del) {
    const id = del.dataset.del;
    const track = trackById.get(id);
    const title = track ? `“${titleOf(track.request.prompt)}”` : "This track";
    trackDeleteDialog(id, title, () => { if (player.id === id) closePlayer(); refresh(); });
  }
});

async function refresh() {
  if (!projectId) return;
  const asked = projectId;
  const tracks = await api("/generations?project=" + encodeURIComponent(asked));
  if (asked !== projectId) return;  // the user moved to another project while this was on its way
  render(tracks);
  for (const t of tracks) if (t.status === "queued" || t.status === "running") watch(t.id);
  loadProjects();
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
async function refresh_one() {
  const asked = projectId;
  const tracks = await api("/generations?project=" + encodeURIComponent(asked));
  if (asked === projectId) render(tracks);
}

// Everything that depends on the engine: its own controls, which common controls apply, how the prompt is asked for.
function selectEngine(id) {
  engine = allEngines.find((e) => e.id === id);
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
  updatePicker();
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
  const saved = JSON.parse(localStorage.getItem("qmc-pick") || "null");
  const start = saved && engines.find((e) => e.id === saved[0] && !e.unavailable) || engines.find((e) => !e.unavailable) || engines[0];
  buildPicker();
  buildFilters();
  pick(start.id, saved && saved[0] === start.id ? saved[1] : null);
  setRailCollapsed(localStorage.getItem("qmc-rail") === "1");
  await loadProjects();
  refresh();
  setInterval(() => { pollStatus(); }, 2000);
  setInterval(() => { loadProjects(); }, 8000);
  pollStatus();
})();
