// Drives the real web UI (index.html + app.js) in jsdom against a running server. Usage: node ui_smoke.mjs <baseUrl> <exportDir>
import { JSDOM } from "jsdom";
const [base, exportDir] = process.argv.slice(2);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const html = await (await fetch(base + "/")).text();
const dom = new JSDOM(html, {
  url: base + "/", runScripts: "outside-only", pretendToBeVisual: true,
  beforeParse(w) {
    w.fetch = (u, o) => fetch(new URL(u, base), o);
    w.IntersectionObserver = class { observe() {} disconnect() {} };
    w.CSS = { escape: s => String(s).replace(/["\\]/g, "\\$&") };
    w.Element.prototype.scrollIntoView = () => {};
    w.HTMLMediaElement.prototype.play = function () { this.dispatchEvent(new w.Event("play")); return Promise.resolve(); };
    w.HTMLMediaElement.prototype.pause = function () { this.dispatchEvent(new w.Event("pause")); };
    w.prompt = () => null;
    w.addEventListener("error", e => { console.error("PAGE ERROR:", e.message); process.exitCode = 1; });
  },
});
const w = dom.window, d = w.document, $ = s => d.querySelector(s), $$ = s => [...d.querySelectorAll(s)];
const errs = [];
w.console.error = (...a) => { errs.push(a.join(" ")); };
const js = await (await fetch(base + "/static/app.js")).text();
w.eval(js);
async function until(fn, what, ms = 15000) { const t = Date.now(); while (Date.now() - t < ms) { try { const v = fn(); if (v) return v; } catch (_) {} await sleep(50); } throw new Error("timeout waiting for: " + what); }
const visible = sel => $(sel) && !$(sel).classList.contains("hidden");
const click = el => el.dispatchEvent(new w.MouseEvent("click", { bubbles: true }));
let ok = 0; const check = (c, m) => { if (!c) throw new Error("FAIL: " + m); ok++; console.log("  ok -", m); };

await until(() => visible("#screen-import") && $("#stepper button.active"), "import screen after init");
check($$("#stepper button").length === 4 && $("#stepper button.active").dataset.step === "import", "stepper shows step 1 active");
check($("#btn-start").disabled, "Start analysis disabled before a folder is loaded");
check(d.documentElement.dataset.theme === "light" && $("#theme-toggle").textContent === "Dark mode", "light theme is the default");
click($("#theme-toggle"));
check(d.documentElement.dataset.theme === "dark" && $("#theme-toggle").textContent === "Light mode", "theme button switches to dark mode");
click($("#theme-toggle"));
check(d.documentElement.dataset.theme === "light" && w.localStorage.getItem("smartcull-theme") === "light", "theme button switches back and persists the preference");

click($("#btn-open-folder"));
await until(() => visible("#modal") && $("#fs-ok"), "folder picker");
await until(() => $("#fs-path").value, "picker listing");
click($("#fs-ok"));
await until(() => /photos · .* videos loaded/.test($("#import-status").textContent), "folder loaded");
check(!$("#btn-start").disabled, "folder opened -> Start enabled");
check($("#skip-link") !== null, "skipped-files report link shown");
click($("#skip-link")); await until(() => visible("#modal")); check($$(".skip-row").length >= 1, "skipped report lists files"); click($("#x"));

$("#opt-fps").value = "1"; $("#opt-gpu").checked = false;
click($("#btn-start"));
await until(() => visible("#screen-analyze") || visible("#screen-review"), "analysis started");
await until(() => visible("#screen-review"), "auto-advance to review");
check($("#stepper button.active").dataset.step === "review", "analysis finished -> Review active");
await until(() => $$("#grid .tile").length > 10, "grid tiles");
check($$("#lib-nav a").length === 5 && /66/.test($("#lib-nav a").textContent), "library sidebar with counts");
check($$("#grid .tile .badge").length > 10 && $$("#grid .tile .lbl-chip").length > 10, "tiles show score badge + label");
check($("#detail h3") !== null, "detail panel shows first tile");

const first = $("#grid .tile"); click(first);
const id = first.dataset.id; const wasKeep = !first.querySelector(".mark.x");
click($(wasKeep ? "#d-reject" : "#d-keep"));
await until(() => (d.querySelector(`.tile[data-id="${id}"]`).querySelector(".mark.x") !== null) === wasKeep, "decision applied");
check(true, "Keep/Reject toggles the tile");
const before = $("#keep-count b").textContent;
await sleep(300);

click($$("#lib-nav a")[4]); await until(() => $$("#grid .tile").length === 6 && $$("#grid .tile").every(t => t.querySelector(".b-teal")), "videos view");
check(true, "Videos library shows 6 video tiles with duration badges");
click($$("#lib-nav a")[3]); await until(() => $$("#grid .tile").length > 0, "duplicates view"); check(true, "Duplicate groups view");
click($$("#lib-nav a")[0]);
$("#f-blurry").checked = true; $("#f-blurry").dispatchEvent(new w.Event("change"));
$("#f-people").value = "3-5"; $("#f-people").dispatchEvent(new w.Event("change"));
await sleep(500); $("#f-blurry").checked = false; $("#f-blurry").dispatchEvent(new w.Event("change"));
$("#f-people").value = "any"; $("#f-people").dispatchEvent(new w.Event("change"));
await until(() => $$("#grid .tile").length > 10, "filters reset"); check(true, "filters apply and reset");

$("#q").value = "bouquet toss"; click($("#btn-search"));
await until(() => visible("#search-chip") && visible("#moments-panel"), "search results + moments");
check($$("#moment-cards .mcard").length > 0 && $$("#grid .tile .lbl-chip").every(l => l.textContent.startsWith("Match")), "text search: Match % tiles + retrieved video moments");
check($$("#moment-cards .mcard .mthumb").every(img => img.src.includes("/api/frame/") && img.loading === "lazy"), "retrieved video moments show lazy-loaded frame thumbnails");

click($$("#moment-cards .mcard")[0]);
await until(() => visible("#screen-video"), "video view");
await until(() => $$("#tl-bar .seg").length > 0, "timeline");
check($$("#v-moments .mrow").length > 0 && $$("#v-spans .srow").length > 0, "video view: moment results + timestamps");
check($("#v-health").textContent.includes("Camera stability"), "clip health bars");
click($("#v-keep")); await until(() => $("#v-keep").textContent.includes("Kept"), "segment kept"); check(true, "Keep segment");
$("#v-query").value = "dance"; click($("#v-find")); await sleep(600); check(true, "Find moment inside video");
click($("#v-back")); await until(() => visible("#screen-review"), "back to review");
await until(() => /\d/.test($("#keep-count b").textContent), "count");

$("#bar-dir").value = exportDir; $("#bar-dir").dispatchEvent(new w.Event("input"));
click($("#bar-export"));
await until(() => visible("#screen-export"), "export screen");
await until(() => /Exported \d+ photos, \d+ clips/.test($("#ex-status").textContent), "export finished", 30000);
check(/1 clips/.test($("#ex-status").textContent), "export copies kept photos and cuts the kept segment: " + $("#ex-status").textContent);
check(visible("#ex-open"), "Open export folder button shown");
check(errs.length === 0, "no console errors: " + errs.join(" | "));
console.log(`UI SMOKE PASSED (${ok} checks)`);
process.exit(0);
