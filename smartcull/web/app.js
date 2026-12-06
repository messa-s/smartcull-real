/* SmartCull AI - browser UI (vanilla JS, no build step). Talks to the FastAPI backend on the same origin. */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const q = o => Object.entries(o).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join("&");
const fmt = s => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60; return h ? `${h}:${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}` : `${m}:${String(x).padStart(2, "0")}`; };
const clock = s => { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
const pctColor = v => v >= 0.6 ? "" : v >= 0.35 ? "a" : "r";
const scoreCls = s => s >= 70 ? "b-green" : s >= 50 ? "b-amber" : "b-red";
const sleep = ms => new Promise(r => setTimeout(r, ms));
const THEME_KEY = "smartcull-theme";
function setTheme(theme, persist = false) {
  const dark = theme === "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  const button = $("#theme-toggle");
  button.textContent = dark ? "Light mode" : "Dark mode";
  button.setAttribute("aria-label", `Switch to ${dark ? "light" : "dark"} mode`);
  button.setAttribute("aria-pressed", String(dark));
  if (persist) localStorage.setItem(THEME_KEY, dark ? "dark" : "light");
}
setTheme(localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light");
$("#theme-toggle").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);

async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.method = o.method || "POST"; o.headers = { "Content-Type": "application/json" }; o.body = JSON.stringify(o.json); delete o.json; }
  let r;
  try { r = await fetch(path, o); } catch (e) { throw new Error("Cannot reach the SmartCull backend."); }
  if (!r.ok) {
    let d = r.statusText;
    try { const j = await r.json(); d = j.detail ?? d; } catch (_) {}
    throw new Error(typeof d === "string" ? d : JSON.stringify(d));
  }
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r;
}
let toastTimer;
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (err ? " err" : "");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add("hidden"), err ? 6000 : 2600);
}
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message, true); } };

/* ------------------------------------------------------------------ state */
const S = {
  step: "import", view: "list",              // view: list | video
  loaded: null, summary: {}, counts: {}, settings: null, prefs: {},
  filters: { view: "all", hide_blurry: false, hide_closed_eyes: false, hide_exposure: false, people: "any", exposure: "any", angle: "any", sort: "name" },
  tiles: [], total: 0, loadingTiles: false, selected: null,
  search: null, moments: [], selMoment: 0,
  vv: null, kept: [], job: null, exporting: false,
};
const PAGE = 120;

/* ------------------------------------------------------------------ navigation */
function updateStepper() {
  const ok = !!S.counts.analyzed;
  $$("#stepper button").forEach(b => {
    const s = b.dataset.step;
    b.classList.toggle("active", s === S.step);
    b.disabled = (s === "analyze" && !S.job) || ((s === "review" || s === "export") && !ok);
  });
}
function go(step, view = "list") {
  S.step = step; S.view = view;
  const screen = step === "review" && view === "video" ? "video" : step;
  $$(".screen").forEach(el => el.classList.toggle("hidden", el.id !== "screen-" + screen));
  $("#bar-import").classList.toggle("hidden", step !== "import");
  $("#bar-review").classList.toggle("hidden", step !== "review");
  updateStepper();
  if (step === "import") { loadRecent(); renderImportStatus(); }
  if (step === "review" && view === "list") loadReview();
  if (step === "export") renderExport();
}
$("#stepper").addEventListener("click", e => { const b = e.target.closest("button"); if (b && !b.disabled) go(b.dataset.step); });

/* ------------------------------------------------------------------ folder picker modal */
function modal(html) { const m = $("#modal"); m.innerHTML = html; m.classList.remove("hidden"); return m; }
function closeModal() { $("#modal").classList.add("hidden"); $("#modal").innerHTML = ""; }
$("#modal").addEventListener("mousedown", e => { if (e.target.id === "modal") closeModal(); });

const desktop = window.smartcullDesktop || null;
async function pickFolder({ title = "Choose a folder", start = "", create = false } = {}) {
  if (desktop?.pickFolder) return desktop.pickFolder({ title, defaultPath: start, create });
  return new Promise(resolve => {
    let cur = start;
    const m = modal(`<div class="dialog"><header>${esc(title)}</header><div class="body">
      <div class="fs-top"><button class="btn" id="fs-up">&uarr; Up</button><input type="text" id="fs-path"></div>
      <div class="fs-sc" id="fs-sc"></div><div id="fs-list"></div></div>
      <footer><span class="info" id="fs-info"></span>${create ? '<button class="btn" id="fs-new">New folder</button>' : ""}
      <button class="btn" id="fs-cancel">Cancel</button><button class="btn primary" id="fs-ok">Select this folder</button></footer></div>`);
    let parent = null;
    const done = v => { closeModal(); resolve(v); };
    async function load(p) {
      try {
        const d = await api("/api/fs/list?" + q({ path: p }));
        cur = d.path; parent = d.parent;
        $("#fs-path", m).value = cur;
        $("#fs-info", m).textContent = `${d.photos} photos · ${d.videos} videos here`;
        $("#fs-sc", m).innerHTML = d.shortcuts.map(s => `<button data-p="${esc(s.path)}">${esc(s.name)}</button>`).join("");
        $("#fs-list", m).innerHTML = d.dirs.length ? d.dirs.map(x => `<div class="fs-item" data-p="${esc(x.path)}">&#128193; ${esc(x.name)}<span>${x.photos || x.videos ? `${x.photos} photos · ${x.videos} videos` : ""}</span></div>`).join("") : '<div class="muted" style="padding:10px">No subfolders</div>';
      } catch (e) { toast(e.message, true); }
    }
    m.onclick = e => {
      const t = e.target.closest("[data-p]"); if (t) load(t.dataset.p);
      if (e.target.id === "fs-up" && parent) load(parent);
      if (e.target.id === "fs-cancel") done(null);
      if (e.target.id === "fs-ok") done(cur);
      if (e.target.id === "fs-new") { const n = prompt("New folder name"); if (n) api("/api/fs/mkdir", { json: { path: cur, name: n } }).then(r => load(r.path)).catch(x => toast(x.message, true)); }
    };
    $("#fs-path", m).onkeydown = e => { if (e.key === "Enter") load(e.target.value); };
    load(cur);
  });
}

/* ------------------------------------------------------------------ 1 IMPORT */
function renderImportStatus() {
  const l = S.loaded, s = S.summary, el = $("#import-status");
  if (!l) { el.textContent = "No media loaded yet"; $("#btn-start").disabled = true; $("#btn-goto-review").classList.add("hidden"); return; }
  el.innerHTML = `${l.photos.toLocaleString()} photos · ${l.videos.toLocaleString()} videos loaded from <b>${esc(l.folder.split(/[\\/]/).pop() || l.folder)}</b>` +
    (l.skipped?.length ? ` · <a href="#" id="skip-link" style="color:var(--amber)">${l.skipped.length} skipped (view report)</a>` : "");
  $("#btn-start").disabled = false;
  $("#btn-goto-review").classList.toggle("hidden", !S.counts.analyzed);
  const a = $("#skip-link"); if (a) a.onclick = e => { e.preventDefault(); showSkipped(); };
}
function showSkipped() {
  const m = modal(`<div class="dialog"><header>Skipped files report</header><div class="body">${S.loaded.skipped.map(s => `<div class="skip-row">${esc(s.path)}<span>${esc(s.reason)}</span></div>`).join("")}</div><footer><button class="btn primary" id="x">Close</button></footer></div>`);
  $("#x", m).onclick = closeModal;
}
async function loadRecent() {
  const r = await api("/api/recent").catch(() => []);
  $("#recent-list").innerHTML = r.length ? r.map(x => `<div class="item"><span class="n" title="${esc(x.path)}">${esc(x.name)}</span><button data-p="${esc(x.path)}">Reopen</button></div>`).join("") : '<span class="muted small">Nothing yet</span>';
}
$("#recent-list").addEventListener("click", e => { const b = e.target.closest("button[data-p]"); if (b) openFolder(b.dataset.p); });

const openFolder = guard(async path => {
  $("#import-status").textContent = "Scanning and validating files…";
  S.loaded = await api("/api/library/open", { json: { folder: path } });
  S.videoCache = {};
  await refreshCounts();
  renderImportStatus(); loadRecent(); updateStepper();
  if (S.counts.analyzed) toast("Folder already analysed - results reused from the cache.");
});
$("#btn-open-folder").onclick = guard(async () => {
  const start = S.loaded?.folder?.split(/[\\/]/).slice(0, -1).join("/") || S.prefs.last_folder || "";
  const p = await pickFolder({ title: "Open a folder of photos and videos", start });
  if (p) { S.prefs.last_folder = p; api("/api/prefs", { method: "PUT", json: { last_folder: p } }); await openFolder(p); }
});
$("#btn-select-files").onclick = () => $("#file-input").click();
$("#file-input").onchange = e => { const fs = [...e.target.files].map(f => ({ file: f, rel: f.webkitRelativePath || f.name })); e.target.value = ""; uploadAndOpen(fs, "selected-files-" + Date.now()); };

const MEDIA_RE = /\.(jpe?g|png|webp|bmp|tiff?|mp4|mov|mkv|avi|webm|m4v)$/i;
async function collectDropped(dt) {
  const entries = [...dt.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);   // read synchronously
  const out = []; let folderName = null;
  async function walk(en, prefix) {
    if (en.isFile) { const f = await new Promise((res, rej) => en.file(res, rej)); out.push({ file: f, rel: prefix + en.name }); }
    else { const rd = en.createReader(); let batch;
      do { batch = await new Promise((res, rej) => rd.readEntries(res, rej)); for (const c of batch) await walk(c, prefix + en.name + "/"); } while (batch.length); }
  }
  for (const en of entries) { if (en.isDirectory && !folderName) folderName = en.name; await walk(en, ""); }
  return { files: out, folderName };
}
const dz = $("#dropzone");
["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", guard(async e => {
  const droppedPaths = desktop?.getDroppedPaths ? desktop.getDroppedPaths(e.dataTransfer.files).filter(Boolean) : [];
  if (droppedPaths.length === 1 && desktop?.statPaths) {
    const stats = await desktop.statPaths(droppedPaths);
    if (stats[0]?.isDirectory) return openFolder(stats[0].path);
  }
  const { files, folderName } = await collectDropped(e.dataTransfer);
  await uploadAndOpen(files, folderName || "dropped-files-" + Date.now());
}));

async function uploadAndOpen(files, session) {
  const media = files.filter(f => MEDIA_RE.test(f.file.name));
  if (!media.length) return toast("No supported photos or videos in that selection.", true);
  const el = $("#import-status"); let sent = 0, batch = [], bytes = 0, last = null;
  const flush = async () => {
    if (!batch.length) return;
    const fd = new FormData(); fd.append("session", session);
    batch.forEach(b => { fd.append("files", b.file, b.file.name); fd.append("paths", b.rel); });
    last = await api("/api/library/upload", { method: "POST", body: fd });
    sent += batch.length; batch = []; bytes = 0;
    el.textContent = `Copying files… ${sent}/${media.length}`;
  };
  try {
    el.textContent = `Copying files… 0/${media.length}`;
    for (const m of media) { batch.push(m); bytes += m.file.size; if (batch.length >= 20 || bytes > 60e6) await flush(); }
    await flush();
    await openFolder(last.dir);
    if (files.length > media.length) toast(`${files.length - media.length} non-media file(s) ignored.`);
  } catch (e) { toast(e.message, true); renderImportStatus(); }
}

function readOptions() {
  return { opt_quality: $("#opt-quality").checked, opt_duplicates: $("#opt-dups").checked, opt_faces: $("#opt-faces").checked, opt_text_index: $("#opt-text").checked,
    video_sample_fps: parseFloat($("#opt-fps").value), use_gpu: $("#opt-gpu").checked };
}
function fillOptions(ix) {
  $("#opt-quality").checked = ix.opt_quality !== false;
  $("#opt-dups").checked = ix.opt_duplicates; $("#opt-faces").checked = ix.opt_faces; $("#opt-text").checked = ix.opt_text_index;
  $("#opt-gpu").checked = ix.use_gpu;
  const sel = $("#opt-fps"); const want = String(ix.video_sample_fps);
  if (![...sel.options].some(o => o.value === want)) sel.add(new Option(`${ix.video_sample_fps} frames/sec`, want));
  sel.value = want;
}
$("#btn-start").onclick = guard(async () => {
  await api("/api/settings?rebuild=false", { method: "PUT", json: { th: {}, index: readOptions() } });
  S.job = await api("/api/library/analyze", { method: "POST" });
  go("analyze"); pollJob();
});
$("#btn-goto-review").onclick = () => go("review");

/* ------------------------------------------------------------------ 2 ANALYZE */
async function pollJob() {
  const t0 = Date.now(); $("#an-cancel").classList.remove("hidden"); $("#an-back").classList.add("hidden");
  $("#an-title").textContent = "Analyzing your media";
  while (S.job) {
    let j;
    try { j = await api("/api/jobs/" + S.job.id); } catch (e) { toast(e.message, true); break; }
    const pct = j.total ? Math.round(100 * j.done / j.total) : (j.state === "running" ? 0 : 100);
    $("#an-bar").style.width = pct + "%"; $("#an-pct").textContent = pct + "%";
    $("#an-count").textContent = `${j.done.toLocaleString()} / ${j.total.toLocaleString()} files`;
    $("#an-file").textContent = j.message || ""; $("#an-time").textContent = `Elapsed ${fmt((Date.now() - t0) / 1000)}`;
    if (j.state !== "running") {
      const job = j; S.job = null;
      S.videoCache = {};
      await refreshCounts();
      if (job.state === "done") {
        const failures = job.result?.failed || [];
        const firstFailure = failures[0]?.replace(/\s+/g, " ").slice(0, 200);
        if (S.counts.analyzed) {
          toast(failures.length ? `Analysis finished - ${failures.length} file(s) could not be analysed. First: ${firstFailure}` : "Analysis finished.", !!failures.length);
          S.filters.view = "all"; go("review");
        } else {
          $("#an-title").textContent = failures.length ? "Analysis completed with failures" : "No files were analyzed";
          $("#an-file").textContent = failures.length ? `${failures.length} file(s) could not be analysed. First failure: ${firstFailure}` : "No media files were available for analysis.";
          $("#an-cancel").classList.add("hidden"); $("#an-back").classList.remove("hidden"); updateStepper();
        }
      } else {
        $("#an-title").textContent = job.state === "cancelled" ? "Analysis cancelled" : "Analysis failed";
        $("#an-file").textContent = job.error || ""; $("#an-cancel").classList.add("hidden"); $("#an-back").classList.remove("hidden"); updateStepper();
      }
      return;
    }
    await sleep(500);
  }
}
$("#an-cancel").onclick = guard(async () => { if (S.job) { await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }); $("#an-file").textContent = "Cancelling…"; } });
$("#an-back").onclick = () => go("import");

/* ------------------------------------------------------------------ 3 REVIEW: counts, sidebar, grid */
async function refreshCounts() { S.counts = await api("/api/review/counts"); renderBar(); renderSidebar(); updateStepper(); }
function renderBar() { $("#keep-count").innerHTML = `<b>${(S.counts.keep_total || 0).toLocaleString()}</b> selected for export`; }
const LIBS = [["all", "All media", "all"], ["recommended", "Recommended", "recommended"], ["rejected", "Rejected", "rejected"], ["duplicates", "Duplicate groups", "duplicates"], ["videos", "Videos", "videos"]];
function renderSidebar() {
  $("#lib-nav").innerHTML = LIBS.map(([k, label, c]) => `<a data-v="${k}" class="${S.filters.view === k ? "active" : ""}">${label}<span>${(S.counts[c] ?? "").toLocaleString?.() ?? ""}</span></a>`).join("");
}
$("#lib-nav").addEventListener("click", e => { const a = e.target.closest("a[data-v]"); if (!a) return; S.filters.view = a.dataset.v; renderSidebar(); refreshGrid(); });
const FMAP = { "#f-blurry": "hide_blurry", "#f-eyes": "hide_closed_eyes", "#f-exp": "hide_exposure" };
for (const [sel, key] of Object.entries(FMAP)) $(sel).onchange = e => { S.filters[key] = e.target.checked; refreshGrid(); };
for (const [sel, key] of [["#f-people", "people"], ["#f-exposure", "exposure"], ["#f-angle", "angle"], ["#f-sort", "sort"]]) $(sel).onchange = e => { S.filters[key] = e.target.value; refreshGrid(); };

const loadReview = guard(async () => { await refreshCounts(); await refreshGrid(); });
const refreshGrid = guard(async () => { if (S.search) return runSearch(S.search); return loadTiles(true); });

async function loadTiles(reset) {
  if (S.loadingTiles) return; S.loadingTiles = true;
  try {
    if (reset) { S.tiles = []; $("#grid").innerHTML = ""; $("#moments-panel").classList.add("hidden"); }
    const r = await api("/api/review/items?" + q({ ...S.filters, offset: S.tiles.length, limit: PAGE }));
    S.total = r.total;
    const from = S.tiles.length; S.tiles.push(...r.items);
    $("#grid").insertAdjacentHTML("beforeend", r.items.map(tileHtml).join(""));
    emptyState();
    if (reset && S.tiles.length && !S.tiles.find(t => t.id === S.selected)) select(S.tiles[0].id); else renderDetail();
  } finally { S.loadingTiles = false; }
}
new IntersectionObserver(es => { if (es[0].isIntersecting && S.step === "review" && S.view === "list" && !S.search && S.tiles.length < S.total) guard(loadTiles)(false); }, { root: $(".centercol") }).observe($("#sentinel"));

function emptyState() {
  const e = $("#grid-empty"); e.classList.toggle("hidden", S.tiles.length > 0);
  e.textContent = S.counts.analyzed ? (S.search ? "No matches for that search." : "Nothing matches these filters.") : "No analysed media yet.";
}
function tileHtml(t) {
  const badge = t.kind === "video" ? `<span class="badge b-teal">${esc(t.badge)}</span>` : `<span class="badge ${scoreCls(t.score)}">${esc(t.badge)}</span>`;
  const mark = t.status === "keep" ? '<span class="mark">&#10003;</span>' : '<span class="mark x">&#10005;</span>';
  return `<div class="tile ${t.status === "reject" ? "rej" : ""} ${t.id === S.selected ? "sel" : ""}" data-id="${esc(t.id)}" tabindex="-1">
    <img loading="lazy" decoding="async" src="/api/thumb/${esc(t.id)}?size=360" alt="">${badge}${mark}<span class="lbl-chip tone-${t.tone}">${esc(t.label)}</span></div>`;
}
const byId = id => S.tiles.find(t => t.id === id);
function select(id, scroll = false) {
  S.selected = id;
  $$(".tile.sel").forEach(el => el.classList.remove("sel"));
  const el = $(`.tile[data-id="${CSS.escape(id)}"]`); if (el) { el.classList.add("sel"); if (scroll) el.scrollIntoView({ block: "nearest" }); }
  renderDetail();
}
$("#grid").addEventListener("click", e => { const t = e.target.closest(".tile"); if (t) select(t.dataset.id); });
$("#grid").addEventListener("dblclick", e => {
  const el = e.target.closest(".tile"); if (!el) return; const t = byId(el.dataset.id);
  if (t.kind === "video") openVideo(t.id); else { const lb = document.createElement("div"); lb.className = "lightbox"; lb.innerHTML = `<img src="/api/media/${esc(t.id)}">`; lb.onclick = () => lb.remove(); document.body.append(lb); }
});

/* detail panel */
const bar = (label, v) => `<div class="bar"><span>${label}</span><div class="track"><i class="${pctColor(v)}" style="width:${Math.round(Math.max(0.03, Math.min(1, v)) * 100)}%"></i></div></div>`;
function renderDetail() {
  const d = $("#detail"), t = byId(S.selected);
  if (!t) { d.innerHTML = '<div class="d-empty">Select a photo or video<br>to see its details</div>'; return; }
  const bars = t.kind === "photo" ? bar("Sharpness", t.q_sharp) + bar("Exposure", t.q_exposure) + bar("Eyes open", t.q_eyes)
    : bar("Camera stability", t.stability) + bar("Sharpness", t.q_sharp) + bar("Exposure", t.q_exposure);
  const dup = t.dup_group ? `<div class="d-note">Duplicate group #${t.dup_group}</div>` : "";
  d.innerHTML = `<div class="d-prev"><img src="/api/thumb/${esc(t.id)}?size=800" alt=""></div>
    <h3>${esc(t.name)}</h3>${bars}<div class="d-note">${esc(t.reason)}${t.decided ? " · your decision" : ""}</div>${dup}
    ${t.kind === "video" ? '<button class="btn wide" id="d-open-video" style="margin-bottom:8px">Open in video view</button>' : ""}
    <div class="d-actions"><button class="btn ${t.status === "keep" ? "on" : ""}" id="d-keep">Keep</button><button class="btn ${t.status === "reject" ? "on-bad" : ""}" id="d-reject">Reject</button></div>`;
  $("#d-keep").onclick = () => decide(t.id, "keep"); $("#d-reject").onclick = () => decide(t.id, "reject");
  const ov = $("#d-open-video"); if (ov) ov.onclick = () => openVideo(t.id);
}
const decide = guard(async (id, state) => {
  const t = byId(id); if (!t) return;
  t.status = state; t.decided = true;
  const el = $(`.tile[data-id="${CSS.escape(id)}"]`);
  if (el) {
    el.classList.toggle("rej", state === "reject");
    const mk = $(".mark", el);
    if (mk) {
      mk.classList.toggle("x", state === "reject");
      mk.innerHTML = state === "reject" ? "&#10005;" : "&#10003;";
    }
  }
  renderDetail();
  await api("/api/review/decide", { json: { ids: [id], state } });
  const c = await api("/api/review/counts"); S.counts = c; renderBar(); renderSidebar();
});

/* keyboard: arrows move, K keep, R reject, Enter opens video */
document.addEventListener("keydown", e => {
  if (S.step !== "review" || S.view !== "list" || !$("#modal").classList.contains("hidden")) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  const i = S.tiles.findIndex(t => t.id === S.selected); if (i < 0) return;
  const cols = getComputedStyle($("#grid")).gridTemplateColumns.split(" ").length;
  const mv = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: cols, ArrowUp: -cols }[e.key];
  if (mv !== undefined) { e.preventDefault(); const n = S.tiles[Math.max(0, Math.min(S.tiles.length - 1, i + mv))]; select(n.id, true); }
  else if (e.key === "k" || e.key === "K") decide(S.selected, "keep");
  else if (e.key === "r" || e.key === "R" || e.key === "x") decide(S.selected, "reject");
  else if (e.key === "Enter" && S.tiles[i].kind === "video") openVideo(S.selected);
});

/* search (text and person) */
const runSearch = guard(async spec => {
  S.search = spec;
  const body = { ...S.filters, view: "all", text: spec.text || null, ref_path: spec.ref || null };
  $("#grid").innerHTML = '<div class="empty">Searching…</div>';
  const r = await api("/api/review/search", { json: body });
  S.tiles = r.items; S.total = r.items.length; S.moments = r.moments; S.selMoment = 0;
  $("#grid").innerHTML = r.items.map(tileHtml).join(""); emptyState(); renderMoments();
  const chip = $("#search-chip"); chip.classList.remove("hidden");
  chip.innerHTML = (spec.ref ? `<img src="/api/query/ref-image?${q({ path: spec.ref, size: 80 })}" alt="">Photos of this person` : `Results for “${esc(spec.text)}”`) +
    ` · ${r.items.length} photo(s), ${r.moments.length} video moment(s)<button id="clear-search">Clear search</button>`;
  $("#clear-search").onclick = clearSearch;
  if (S.tiles.length) select(S.tiles[0].id); else { S.selected = null; renderDetail(); }
});
function clearSearch() { S.search = null; S.moments = []; $("#search-chip").classList.add("hidden"); $("#moments-panel").classList.add("hidden"); $("#ref-chip").classList.add("hidden"); $("#q").value = ""; loadTiles(true); }
const doSearch = () => { const t = $("#q").value.trim(); if (!t) return toast("Describe what you want to find first.", true); $("#ref-chip").classList.add("hidden"); runSearch({ text: t }); };
$("#btn-search").onclick = doSearch;
$("#q").onkeydown = e => { if (e.key === "Enter") doSearch(); };
$("#btn-ref").onclick = () => $("#ref-input").click();
$("#ref-input").onchange = guard(async e => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const r = await api("/api/refs/upload", { method: "POST", body: fd });
  const c = $("#ref-chip"); c.classList.remove("hidden");
  c.innerHTML = `<img src="/api/query/ref-image?${q({ path: r.path, size: 80 })}" alt=""><span>${esc(f.name)}</span><button id="ref-x">&times;</button>`;
  $("#ref-x").onclick = () => { c.classList.add("hidden"); if (S.search?.ref) clearSearch(); };
  $("#q").value = ""; await runSearch({ ref: r.path });
});

function renderMoments() {
  const p = $("#moments-panel");
  p.classList.toggle("hidden", !S.moments.length);
  $("#moment-cards").innerHTML = S.moments.map((m, i) => `<div class="mcard ${i === S.selMoment ? "sel" : ""}" data-i="${i}">
    <div class="mthumb-wrap"><img class="mthumb" loading="lazy" decoding="async" src="/api/frame/${encodeURIComponent(m.video_id)}?${q({ t: m.peak_t, size: 480 })}" alt=""><span class="mthumb-time">${fmt(m.peak_t)}</span></div>
    <div class="mcard-info"><b>${fmt(m.start)} – ${fmt(m.end)} · ${Math.round(m.score * 100)}%</b><span title="${esc(m.video)}">${esc(m.video)}</span></div>
  </div>`).join("");
}
$("#moment-cards").addEventListener("click", e => { const c = e.target.closest(".mcard"); if (!c) return; S.selMoment = +c.dataset.i; renderMoments(); openVideo(S.moments[S.selMoment].video_id, S.moments[S.selMoment]); });
$("#btn-open-video").onclick = () => { const m = S.moments[S.selMoment]; if (m) openVideo(m.video_id, m); };

/* ------------------------------------------------------------------ 3b VIDEO MOMENT VIEW */
const vid = $("#v-video");
let playRange = null;
const openVideo = guard(async (id, moment = null) => {
  S.videoCache = S.videoCache || {};
  const [d, kept] = await Promise.all([
    S.videoCache[id] ? Promise.resolve(S.videoCache[id]) : api("/api/videos/" + id).then(v => (S.videoCache[id] = v)),
    api("/api/review/clips"),
  ]);
  S.kept = kept;
  const mine = S.moments.filter(m => m.video_id === id);
  S.vv = { id, d, moments: mine, sel: null };
  S.vv.sel = moment ? { start: moment.start, end: moment.end, peak: moment.peak_t, label: "moment" } : (mine[0] ? { start: mine[0].start, end: mine[0].end, peak: mine[0].peak_t, label: "moment" } : null);
  $("#v-query").value = S.search?.text || $("#q").value || "";
  go("review", "video");
  vid.src = "/api/media/" + id; vid.currentTime = 0;
  vid.onloadedmetadata = () => { if (S.vv.sel) vid.currentTime = S.vv.sel.start; paintVideo(); };
  $("#vplayer").classList.remove("playing");
  renderVideoPanels();
});
function bestMoment() { const m = S.vv.moments.slice().sort((a, b) => b.score - a.score)[0]; return m || null; }
function renderVideoPanels() {
  const { d, moments, sel } = S.vv, dur = d.duration || vid.duration || 1, best = bestMoment();
  // timeline
  const spans = d.spans?.length ? d.spans : [{ start: 0, end: dur, state: "usable" }];
  $("#tl-bar").innerHTML = spans.map(s => `<div class="seg ${s.state}" style="flex:${Math.max(0.01, s.end - s.start)}" title="${fmt(s.start)} – ${fmt(s.end)} · ${s.state}"></div>`).join("") + '<div class="sel-box hidden" id="sel-box"></div><div class="playhead" id="playhead" style="left:0"></div>';
  $("#tl-start").textContent = "0:00"; $("#tl-end").textContent = fmt(dur);
  $("#tl-best").textContent = best ? `Best match ${fmt(best.peak_t)}` : "";
  paintSel();
  // moments
  $("#v-moments").innerHTML = moments.length ? moments.map((m, i) => {
    const kept = S.kept.some(k => k.video_id === m.video_id && Math.abs(k.start - m.start) < .05);
    const cls = sel && Math.abs(sel.start - m.start) < .05 && Math.abs(sel.end - m.end) < .05 ? "sel" : "";
    const col = m.score >= 0.1 ? "var(--green)" : "var(--amber)";
    return `<div class="mrow ${cls}" data-i="${i}"><span>${fmt(m.start)} – ${fmt(m.end)}${kept ? " &#10003;" : ""}</span><span class="pct" style="color:${col}">${Math.round(m.score * 100)}%</span></div>`;
  }).join("") : '<div class="none">Describe a moment above and press “Find moment”.</div>';
  // spans
  $("#v-spans").innerHTML = spans.map((s, i) => {
    const hasBest = best && best.peak_t >= s.start && best.peak_t < s.end + 0.001;
    const lbl = { usable: "Usable", shaky: "Shaky", blurred: "Blurred" }[s.state] + (hasBest ? ` · best match ${fmt(best.peak_t)}` : "");
    const on = sel && Math.abs(sel.start - s.start) < .05 && Math.abs(sel.end - s.end) < .05 && sel.label === "span";
    return `<div class="srow ${on ? "sel" : ""}" data-i="${i}"><span class="l"><i class="dot-${s.state}"></i>${fmt(s.start)} – ${fmt(s.end)}</span><span class="st">${lbl}</span></div>`;
  }).join("");
  $("#v-health").innerHTML = bar("Camera stability", d.stability) + bar("Sharpness", d.q_sharp);
  const k = sel && S.kept.some(c => c.video_id === S.vv.id && Math.abs(c.start - sel.start) < .05 && Math.abs(c.end - sel.end) < .05);
  $("#v-keep").classList.toggle("on", !!k); $("#v-keep").textContent = k ? "Kept ✓" : "Keep segment";
  $("#v-keep").disabled = $("#v-reject").disabled = !sel;
}
function paintSel() {
  const box = $("#sel-box"), dur = S.vv.d.duration || vid.duration || 1, s = S.vv.sel;
  if (!box) return;
  box.classList.toggle("hidden", !s);
  if (s) { box.style.left = (100 * s.start / dur) + "%"; box.style.width = (100 * Math.max(0.5, s.end - s.start) / dur) + "%"; }
}
function paintVideo() {
  const dur = vid.duration || S.vv.d.duration || 0, t = vid.currentTime || 0;
  $("#v-label").textContent = `${S.vv.d.name} · ${clock(t)} / ${clock(dur)}`;
  const ph = $("#playhead"); if (ph && dur) ph.style.left = (100 * t / dur) + "%";
  if (playRange && t >= playRange.end) { vid.pause(); playRange = null; }
}
vid.ontimeupdate = paintVideo;
vid.onplay = () => $("#vplayer").classList.add("playing"); vid.onpause = () => $("#vplayer").classList.remove("playing"); vid.onended = vid.onpause;
$("#vplayer").onclick = () => { if (vid.paused) vid.play(); else vid.pause(); };
$("#tl-bar").addEventListener("click", e => { const r = $("#tl-bar").getBoundingClientRect(); const dur = vid.duration || S.vv.d.duration; vid.currentTime = Math.max(0, Math.min(dur, dur * (e.clientX - r.left) / r.width)); playRange = null; paintVideo(); });
$("#v-moments").addEventListener("click", e => {
  const r = e.target.closest(".mrow"); if (!r) return; const m = S.vv.moments[+r.dataset.i];
  S.vv.sel = { start: m.start, end: m.end, peak: m.peak_t, label: "moment" }; vid.currentTime = m.start; playRange = { end: m.end }; vid.play(); renderVideoPanels();
});
$("#v-spans").addEventListener("click", e => {
  const r = e.target.closest(".srow"); if (!r) return; const s = S.vv.d.spans[+r.dataset.i]; if (!s) return;
  S.vv.sel = { start: s.start, end: s.end, label: "span" }; vid.currentTime = s.start; playRange = { end: s.end }; vid.play(); renderVideoPanels();
});
$("#v-back").onclick = () => { vid.pause(); go("review"); };
const findMoment = guard(async () => {
  const text = $("#v-query").value.trim(); if (!text) return toast("Describe a moment first.", true);
  const r = await api("/api/videos/search/moment", { json: { query: text, videos: [S.vv.id] } });
  S.vv.moments = r.clips.map(c => ({ video_id: c.video_id, video: c.video, start: c.start, end: c.end, peak_t: c.peak_t, score: c.score, tier: c.tier }));
  S.vv.sel = S.vv.moments[0] ? { start: S.vv.moments[0].start, end: S.vv.moments[0].end, peak: S.vv.moments[0].peak_t, label: "moment" } : null;
  if (!S.vv.moments.length) toast("No moments matched. Try different words or describe the action more specifically.");
  else { vid.currentTime = S.vv.sel.start; }
  renderVideoPanels();
});
$("#v-find").onclick = findMoment; $("#v-query").onkeydown = e => { if (e.key === "Enter") findMoment(); };
const clipAction = guard(async action => {
  const s = S.vv.sel; if (!s) return;
  S.kept = await api("/api/review/clips", { json: { action, clip: { video_id: S.vv.id, start: s.start, end: s.end, label: s.label } } });
  await refreshCounts(); renderVideoPanels(); toast(action === "add" ? "Segment kept - it will be cut into the export." : "Segment removed.");
});
$("#v-keep").onclick = () => clipAction("add"); $("#v-reject").onclick = () => clipAction("remove");
document.addEventListener("keydown", e => {
  if (S.view !== "video" || S.step !== "review" || ["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.key === " ") { e.preventDefault(); vid.paused ? vid.play() : vid.pause(); }
  if (e.key === "ArrowRight") vid.currentTime += 5; if (e.key === "ArrowLeft") vid.currentTime -= 5;
});

/* ------------------------------------------------------------------ 4 EXPORT */
function renderExport() {
  const c = S.counts;
  $("#ex-sub").textContent = "Everything marked keep is copied (photos, whole videos) or cut (kept segments) into the folder below. Originals are never touched.";
  $("#ex-summary").innerHTML = `<div><b>${c.keep_photos || 0}</b>photos</div><div><b>${c.keep_clips || 0}</b>clips</div><div><b>${c.keep_videos || 0}</b>videos</div>`;
  if (!$("#ex-dir").value) $("#ex-dir").value = S.prefs.export_dir || $("#bar-dir").value || "";
}
async function browseInto(inputs) {
  const p = await pickFolder({ title: "Choose export folder", start: inputs[0].value || S.prefs.export_dir || "", create: true });
  if (p) { inputs.forEach(i => i.value = p); S.prefs.export_dir = p; api("/api/prefs", { method: "PUT", json: { export_dir: p } }); }
}
$("#bar-browse").onclick = guard(() => browseInto([$("#bar-dir"), $("#ex-dir")]));
$("#ex-browse").onclick = guard(() => browseInto([$("#ex-dir"), $("#bar-dir")]));
$("#bar-dir").oninput = e => $("#ex-dir").value = e.target.value; $("#ex-dir").oninput = e => $("#bar-dir").value = e.target.value;
const startExport = guard(async () => {
  const dir = ($("#ex-dir").value || $("#bar-dir").value).trim();
  if (!dir) { toast("Choose an export folder first.", true); if (S.step === "review") $("#bar-dir").focus(); else $("#ex-dir").focus(); return; }
  S.prefs.export_dir = dir; api("/api/prefs", { method: "PUT", json: { export_dir: dir } });
  $("#ex-dir").value = $("#bar-dir").value = dir;
  const job = await api("/api/review/export", { json: { out_dir: dir, subfolder: $("#ex-sub-name").value.trim() || null, reencode: $("#ex-reencode").checked } });
  go("export"); $("#ex-open").classList.add("hidden"); $("#ex-progress").classList.remove("hidden"); $("#ex-go").disabled = true;
  while (true) {
    const j = await api("/api/jobs/" + job.id);
    const pct = j.total ? Math.round(100 * j.done / j.total) : 0;
    $("#ex-bar").style.width = pct + "%"; $("#ex-status").textContent = j.state === "running" ? `Exporting ${j.done}/${j.total}  ${j.message}` : "";
    if (j.state !== "running") {
      $("#ex-go").disabled = false;
      if (j.state === "done" && j.result) {
        const r = j.result; $("#ex-bar").style.width = "100%";
        $("#ex-status").textContent = `Exported ${r.photos} photos, ${r.clips} clips, ${r.videos} videos to ${r.out_dir}` + (r.failed.length ? ` · ${r.failed.length} failed: ${r.failed.slice(0, 3).join("; ")}` : "");
        $("#ex-open").classList.remove("hidden");
        $("#ex-open").onclick = guard(async () => {
          if (desktop?.openPath) {
            const res = await desktop.openPath(r.out_dir);
            if (res?.ok) return;
          }
          await api("/api/open-path", { json: { path: r.out_dir } });
        });
      } else $("#ex-status").textContent = j.error || "Export " + j.state;
      break;
    }
    await sleep(400);
  }
});
$("#bar-export").onclick = startExport; $("#ex-go").onclick = startExport; $("#ex-back").onclick = () => go("review");

/* ------------------------------------------------------------------ init */
(async function init() {
  if (desktop?.isElectron) {
    const sh = $("#dropzone .hint.small");
    if (sh) sh.textContent = "Drop a folder to open it in place, or drop individual files to copy into SmartCull's import folder.";
    desktop.onMenuOpenFolder?.(() => { go("import"); $("#btn-open-folder").click(); });
  }
  try {
    S.settings = await api("/api/settings"); fillOptions(S.settings.index);
    S.prefs = await api("/api/prefs"); $("#bar-dir").value = $("#ex-dir").value = S.prefs.export_dir || "";
    S.summary = await api("/api/library/summary");
    const jobs = await api("/api/jobs"); const running = jobs.find(j => j.kind === "analyze" && j.state === "running");
    await refreshCounts();
    if (S.summary.folder) S.loaded = { folder: S.summary.folder, photos: S.summary.photos, videos: S.summary.videos, skipped: [] };
    if (running) { S.job = running; go("analyze"); pollJob(); }
    else if (S.counts.analyzed) go("review"); else go("import");
  } catch (e) { go("import"); toast(e.message, true); }
})();
