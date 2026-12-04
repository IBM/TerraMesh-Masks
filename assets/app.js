import { loadRGB, loadMask } from "./loader.js";

const $ = id => document.getElementById(id);
const J = p => fetch(p).then(r => { if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`); return r.json(); });
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = n => n.toLocaleString("en-US");
const pick = a => a[Math.floor(Math.random() * a.length)];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;  // sentence case for labels
const where = s => [s.country, `${Math.abs(s.lat).toFixed(1)}°${s.lat < 0 ? "S" : "N"} ${Math.abs(s.lon).toFixed(1)}°${s.lon < 0 ? "W" : "E"}`].filter(Boolean).join(" · ");

// Paper order and colours (water blues, land greens/browns, built-up warm and violet hues)
const GROUP_COLORS = {
  "Inland water": "#1192e8", "Coastal water": "#0043ce", "Coastal land": "#08bdba", "Forest & wetland": "#198038",
  "Grass & shrubland": "#6fdc8c", "Agriculture": "#d2a106", "Barren terrain": "#8a3800", "Airport": "#8a3ffc",
  "Transport": "#a56eff", "Utilities": "#ff832b", "Industry": "#da1e28", "Settlements": "#9f1853",
  "Civic & Institutional": "#ee538b", "Recreation": "#f1c21b",
};
const GROUPS = Object.keys(GROUP_COLORS);
// Model colours from the paper figures (TM-OVS-B/S are not in the paper: two further IBM blues)
const MODEL_COLORS = {
  "TM-OVS-L (S2)": "#0f62fe", "TM-OVS-L": "#82cfff", "TM-OVS-B": "#4589ff", "TM-OVS-S": "#a6c8ff",
  "DINOv3.txt": "#a56eff", "GeoPixel": "#d02670", "SAM-3": "#009d9a", "RemoteSAM": "#003a6d",
  "SegEarth-OV": "#005d5d", "DINO Soars": "#1192e8",
};
const TM = ["TM-OVS-L (S2)", "TM-OVS-L", "TM-OVS-B", "TM-OVS-S"];
const ovlSrc = (src, color, cls = "fill") => `<div class="ov ${cls}" style="background:${color};-webkit-mask-image:url(${src});mask-image:url(${src})"></div>`;
const ovl = (b64, color, cls) => ovlSrc(`data:image/png;base64,${b64}`, color, cls);

// Auto-advance that stops once the user picks something in its scope; the button resumes it.
function autoplay(btn, scope, ms, step, [onTxt, offTxt]) {
  let timer = null;
  const set = on => {
    clearInterval(timer); timer = on ? setInterval(() => document.hidden || step(), ms) : null;
    btn.setAttribute("aria-pressed", on); btn.textContent = on ? onTxt : offTxt;
  };
  btn.onclick = () => set(!timer);
  const stop = e => { if (!btn.contains(e.target)) set(false); };
  scope.addEventListener("pointerdown", stop); scope.addEventListener("keydown", stop);
  set(true);
  return { stop: () => set(false) };
}

// ---------- Light/dark switch (stored per browser; canvases redraw via the observer at the bottom)
$("theme").onclick = () => {
  const root = document.documentElement, dark = getComputedStyle(root).colorScheme.includes("dark");  // what is rendered now
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
};

// ---------- Eval data (shared by hero, explore and benchmark)
const evalIdx = await J("data/eval/index.json");
const EVAL = evalIdx.samples, MODELS = evalIdx.models;
const sampleCache = new Map();
const evalSample = id => { if (!sampleCache.has(id)) sampleCache.set(id, J(`data/eval/s/${id}.json`)); return sampleCache.get(id); };

function evalCard(s, tag = "") {
  const el = document.createElement("button");
  el.type = "button"; el.className = "card"; el.dataset.id = s.id;
  el.innerHTML = `<div class="img"><img alt="" src="data:image/jpeg;base64,${s.thumb}">${tag ? `<span class="tag">${tag}</span>` : ""}</div>
    <b>${esc(cap(s.label))}</b><span>${esc(where(s))}</span>`;
  el.title = `${cap(s.label)} · ${s.group} · ${s.country}`;
  evalSample(s.id).then(d => { el.querySelector(".img img").src = `data:image/jpeg;base64,${d.rgb}`;
    el.querySelector(".img").insertAdjacentHTML("beforeend", ovl(d.gt, "var(--gt)") + ovl(d.gtl, "var(--gt)", "line")); });
  el.onclick = () => openEval(s.id);
  return el;
}

// ---------- Hero strip: one card changes about every 1.5 s, pauses on hover
{
  const strip = $("strip"), n = 14, shown = new Set();
  const fresh = () => { let s; do s = pick(EVAL); while (shown.has(s.id)); shown.add(s.id); return s; };
  for (let i = 0; i < n; i++) strip.append(evalCard(fresh()));
  let hover = false, slot = 0;
  strip.onpointerenter = () => hover = true; strip.onpointerleave = () => hover = false;
  setInterval(() => {
    if (hover || document.hidden) return;
    const old = strip.children[slot]; shown.delete(old.dataset.id); old.replaceWith(evalCard(fresh()));
    slot = (slot + 1 + Math.floor(Math.random() * 3)) % n;
  }, 1500);
}

// ---------- Explore: world map + vocabulary map + gallery
const [grid, vocab, trainMeta, LOCAL] = await Promise.all([J("data/train/grid.json"), J("data/vocab.json"), J("data/train/meta.json").catch(() => null), J("data/train/local.json")]);
const fnv = s => { let h = 0x811c9dc5; for (const c of new TextEncoder().encode(s)) h = Math.imul(h ^ c, 0x01000193) >>> 0; return h; };
const bucketCache = new Map();
const bucket = path => { if (!bucketCache.has(path)) bucketCache.set(path, J(path).catch(() => ({}))); return bucketCache.get(path); };
const trainByLabel = async l => trainMeta ? ((await bucket(`data/train/label/${fnv(l) % trainMeta.label_buckets}.json`))[l] || []) : [];
const LOCAL_LABELS = new Set(LOCAL.map(r => r.l));
// Local preview set (data/train/local, served with the site): samples in the 1° cell first, then the nearest ones
const nearest = (lon, lat, n) => LOCAL.map(r => [r, (r.lon - lon) ** 2 * Math.cos(lat * Math.PI / 180) ** 2 + (r.lat - lat) ** 2])
  .sort((a, b) => a[1] - b[1]).slice(0, n).map(a => a[0]);

let state = { kind: "tour", value: null }, src = "both", highlight = { ev: [], tr: [] };

let active = 0; const queue = [];  // at most 8 parallel Hugging Face range requests
const run = () => { while (active < 8 && queue.length) { const job = queue.shift(); active++; job().finally(() => { active--; run(); }); } };
const enqueue = job => { queue.push(job); run(); };
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

function trainCard(r) {
  if (r.id != null) {  // local preview: RGB jpg + mask and outline PNGs, drawn like the eval cards
    const el = document.createElement("div"), b = `data/train/local/${r.id}`;
    el.className = "card"; el.title = `${cap(r.l)} · ${r.k}`;
    el.innerHTML = `<div class="img"><img alt="" src="${b}.jpg">${ovlSrc(`${b}_m.png`, "var(--gt)")}${ovlSrc(`${b}_o.png`, "var(--gt)", "line")}<span class="tag">train</span></div>
      <b>${esc(cap(r.l))}</b><span>${esc(where({ country: r.c, lat: r.lat, lon: r.lon }))}</span>`;
    return el;
  }
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<div class="img"><div class="loading"></div><span class="tag">train</span><span class="hfnote">Loading from Hugging Face</span></div><b>${esc(cap(r.l))}</b><span>${esc(where({ country: r.c, lat: r.lat, lon: r.lon }))}</span>`;
  el.title = `${cap(r.l)} · ${r.k}`;
  const t0 = Date.now();  // the note stays at least 2 s, so people see where the image comes from
  const done = () => setTimeout(() => el.querySelector(".hfnote")?.remove(), Math.max(0, 2000 - (Date.now() - t0)));
  enqueue(async () => {
    if (!el.isConnected) return;
    try {
      const [img, mask] = await Promise.all([loadRGB(trainMeta.rgb + r.t, r.ro, r.rs), loadMask(trainMeta.mask + r.mt, r.mo, r.ms, r.i)]);
      const cv = document.createElement("canvas"); cv.width = cv.height = 264;
      const [R, G, B] = hex(css("--gt"));
      for (let i = 0; i < mask.length; i++) if (mask[i]) {  // blend the mask colour into the image
        const p = 4 * i; img.data[p] = (img.data[p] + R) / 2; img.data[p + 1] = (img.data[p + 1] + G) / 2; img.data[p + 2] = (img.data[p + 2] + B) / 2;
      }
      cv.getContext("2d").putImageData(img, 0, 0);
      el.querySelector(".loading").replaceWith(cv); done();
    } catch { el.querySelector(".loading").outerHTML = `<div class="missing">Could not load from Hugging Face</div>`; el.querySelector(".hfnote")?.remove(); }
  });
  return el;
}

async function select(kind, value, fromTour = false) {
  state = { kind, value };
  if (!fromTour) tour.stop();
  const title = $("sel-title"), info = $("sel-info");
  let ev = [], tr = [];
  if (kind === "label" || kind === "tour") {
    const l = value.toLowerCase();
    ev = EVAL.filter(s => s.label.toLowerCase() === l);
    tr = LOCAL.filter(r => r.l === value);
    if (!tr.length && kind === "label") tr = await trainByLabel(value);  // searched or clicked label without a local preview
    const n = vocab.points.find(p => p.l === value)?.n;
    title.textContent = `${kind === "tour" ? "Tour · " : ""}${cap(value)}`;
    info.textContent = [n ? `${fmt(n)} training masks` : null, ev.length ? `${ev.length} eval sample${ev.length > 1 ? "s" : ""} (${ev[0].group})` : null].filter(Boolean).join(" · ");
  } else if (kind === "group") {
    ev = EVAL.filter(s => s.group === value);
    title.textContent = value; info.textContent = `${ev.length} eval samples, ${new Set(ev.map(s => s.label)).size} labels`;
  } else if (kind === "cell") {
    const [cx, cy] = value;
    ev = EVAL.filter(s => Math.floor(s.lon) === cx && Math.floor(s.lat) === cy);
    tr = nearest(cx + .5, cy + .5, 12);
    const c = gridIndex.get(`${cx},${cy}`);
    title.textContent = `${Math.abs(cy)}–${Math.abs(cy) + 1}°${cy < 0 ? "S" : "N"}, ${Math.abs(cx)}–${Math.abs(cx) + 1}°${cx < 0 ? "W" : "E"}`;
    info.textContent = `${c ? `${fmt(c[2])} training samples, ${fmt(c[3])} masks in this cell` : "No training samples in this cell"} · nearest preview samples below`;
  }
  if (state.value !== value) return;  // a newer selection arrived meanwhile
  highlight = { ev, tr };
  document.querySelectorAll("#glegend button").forEach(b => b.setAttribute("aria-pressed", kind === "group" && b.dataset.g === value));
  drawWorld(); drawVocab();
  const g = $("gallery"); g.scrollLeft = 0;
  g.replaceChildren(...[...(src !== "train" ? ev.slice(0, kind === "group" ? 24 : 12).map(s => evalCard(s, "eval")) : []),
                        ...(src !== "eval" ? tr.slice(0, 12).map(trainCard) : [])]);
  if (!g.children.length) g.innerHTML = `<p class="empty">${!trainMeta && src !== "eval" ? "Training samples appear here once the training index is published." : "No samples for this selection. Try Train + eval."}</p>`;
}

// Group legend (click to show a group's eval samples)
$("glegend").innerHTML = `<span class="lab">Evaluation groups</span>` + GROUPS.map(g => `<button type="button" data-g="${esc(g)}" aria-pressed="false"><i class="sw dot" style="background:${GROUP_COLORS[g]}"></i>${esc(g)}</button>`).join("");
$("glegend").onclick = e => { const b = e.target.closest("button"); if (b) select("group", b.dataset.g); };

// World map (equirectangular, 60°S–84°N)
const world = $("world"), wctx = world.getContext("2d"), WW = 1200, WH = 600, LAT0 = 84, LAT1 = -60;
const dpr = Math.min(devicePixelRatio || 1, 2);
world.width = WW * dpr; world.height = WH * dpr; wctx.scale(dpr, dpr);
const px = lon => (lon + 180) / 360 * WW, py = lat => (LAT0 - lat) / (LAT0 - LAT1) * WH, cw = WW / 360, ch = WH / (LAT0 - LAT1);
const gridIndex = new Map(grid.map(c => [`${c[0]},${c[1]}`, c]));
const maxLog = Math.log10(Math.max(...grid.map(c => c[2])));
let land = null;
fetch("https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/land-110m.json").then(r => r.json()).then(t => { land = topojson.feature(t, t.objects.land); drawWorld(); }).catch(() => {});
const geoproj = d3.geoEquirectangular().scale(WW / (2 * Math.PI)).translate([WW / 2, py(0)]);

function drawWorld() {
  const c = wctx; c.clearRect(0, 0, WW, WH);
  if (land) { c.beginPath(); d3.geoPath(geoproj, c)(land); c.fillStyle = css("--sunk"); c.fill(); }
  c.fillStyle = css("--train");
  for (const [x, y, n] of grid) { c.globalAlpha = .15 + .65 * Math.log10(n) / maxLog; c.fillRect(px(x), py(y + 1), cw + .3, ch + .3); }
  c.globalAlpha = 1;
  const sel = new Set(highlight.ev.map(s => s.id)), dim = state.kind === "group", ring = css("--surface"), fg = css("--fg");
  const focus = !dim && (sel.size || highlight.tr.length);  // a label or cell: other eval points fade
  for (const s of EVAL) {
    if (dim || (focus && sel.has(s.id))) continue;
    c.globalAlpha = focus ? .3 : 1;
    c.beginPath(); c.arc(px(s.lon), py(s.lat), focus ? 3 : 3.8, 0, 7);
    c.fillStyle = GROUP_COLORS[s.group]; c.fill(); c.lineWidth = 1.5; c.strokeStyle = ring; c.stroke();
  }
  c.globalAlpha = 1;
  const halo = (x, y) => { c.beginPath(); c.arc(x, y, 14, 0, 7); c.fillStyle = css("--accent"); c.globalAlpha = .22; c.fill(); c.globalAlpha = 1; };
  for (const r of highlight.tr) halo(px(r.lon), py(r.lat));
  for (const s of EVAL) if (sel.has(s.id) && !dim) halo(px(s.lon), py(s.lat));
  c.strokeStyle = fg; c.lineWidth = 2;
  for (const r of highlight.tr) { c.beginPath(); c.arc(px(r.lon), py(r.lat), 5.5, 0, 7); c.fillStyle = ring; c.fill(); c.stroke(); }
  for (const s of EVAL) if (sel.has(s.id)) {
    c.beginPath(); c.arc(px(s.lon), py(s.lat), dim ? 4.5 : 7, 0, 7);
    c.fillStyle = GROUP_COLORS[s.group]; c.fill(); c.lineWidth = dim ? 1.5 : 2.5; c.strokeStyle = dim ? ring : fg; c.stroke();
  }
  if (state.kind === "cell") { const [x, y] = state.value; c.strokeStyle = css("--accent"); c.lineWidth = 2; c.strokeRect(px(x) - 2, py(y + 1) - 2, cw + 4, ch + 4); }
}

// Vocabulary map, drawn at its CSS size so labels stay 12px on every screen
const voc = $("vocab"), vctx = voc.getContext("2d"), VP = 18;
let VW = 0, VH = 0, ds = -1;  // -1 hides the external datasets; set 0 and uncomment #datasets code to bring them back
const PTS = vocab.points.map(p => ({ ...p, r: p.n ? .8 + Math.log10(p.n) * .75 : 0 }));
function sizeVocab() {
  const w = Math.round(voc.parentElement.clientWidth); if (!w || w === VW) return;
  // side by side with the world map: same height as the map; stacked: taller for the labels
  VW = w; VH = Math.round(matchMedia("(min-width: 901px)").matches ? world.clientHeight : Math.max(460, w * .58));
  voc.width = VW * dpr; voc.height = VH * dpr; voc.style.height = VH + "px"; vctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  for (const p of PTS) { p.px = VP + p.x * (VW - 2 * VP); p.py = VP + (1 - p.y) * (VH - 2 * VP); }
  drawVocab();
}
function placeLabels(c, items) {  // greedy in priority order, skip overlaps
  const boxes = [];
  for (const it of items) {
    c.font = it.font; const w = c.measureText(it.text).width + it.pad * 2, b = [it.x + 7, it.y - 9, it.x + 7 + w, it.y + 8];
    if (b[2] > VW - 4 || boxes.some(o => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])) continue;
    boxes.push(b); it.draw(b);
  }
}
function drawVocab() {
  if (!VW) return;
  const c = vctx; c.clearRect(0, 0, VW, VH);
  c.fillStyle = css("--train"); c.globalAlpha = .38;
  for (const p of PTS) if (p.n && !p.g) { c.beginPath(); c.arc(p.px, p.py, p.r, 0, 7); c.fill(); }
  c.globalAlpha = 1;
  const sel = state.kind === "label" || state.kind === "tour" ? state.value : null, grp = state.kind === "group" ? state.value : null;
  const ring = css("--surface"), fg = css("--fg"), bg = css("--bg"), font = css("--f-body");
  const ev = PTS.filter(p => p.g).sort((a, b) => b.n - a.n), dsPts = PTS.filter(p => p.d.includes(ds));
  for (const p of ev) {
    c.globalAlpha = (grp && p.g !== grp) || (sel && p.l !== sel) ? .3 : 1;
    c.beginPath(); c.arc(p.px, p.py, p.l === sel ? 7 : 4.2, 0, 7); c.fillStyle = GROUP_COLORS[p.g]; c.fill(); c.lineWidth = 1.5; c.strokeStyle = ring; c.stroke();
  }
  c.globalAlpha = 1;
  for (const p of dsPts) { c.fillStyle = fg; c.fillRect(p.px - 5, p.py - 5, 10, 10); c.strokeStyle = ring; c.lineWidth = 2; c.strokeRect(p.px - 5, p.py - 5, 10, 10); }
  const text = (p, weight) => ({ text: cap(p.l), x: p.px, y: p.py, pad: 0, font: `${weight} 12px ${font}`, draw: b => {
    c.font = `${weight} 12px ${font}`; c.lineWidth = 3; c.strokeStyle = ring; c.fillStyle = fg; c.strokeText(cap(p.l), b[0], b[3] - 4); c.fillText(cap(p.l), b[0], b[3] - 4); } });
  const pill = p => ({ text: cap(p.l), x: p.px, y: p.py, pad: 5, font: `600 12px ${font}`, draw: b => {
    c.fillStyle = fg; c.beginPath(); c.roundRect(b[0], b[1], b[2] - b[0], b[3] - b[1], 4); c.fill();
    c.font = `600 12px ${font}`; c.fillStyle = bg; c.fillText(cap(p.l), b[0] + 5, b[3] - 4); } });
  const selP = PTS.find(p => p.l === sel);
  placeLabels(c, [...(selP ? [pill(selP)] : []), ...dsPts.map(pill), ...ev.filter(p => !grp || p.g === grp).slice(0, grp ? 40 : selP ? 10 : 25).map(p => text(p, 400))]);
  if (selP && !selP.g) { c.beginPath(); c.arc(selP.px, selP.py, 7, 0, 7); c.strokeStyle = css("--accent"); c.lineWidth = 2; c.stroke(); }
  // document.querySelectorAll("#datasets button").forEach((b, i) => b.setAttribute("aria-pressed", i === ds));
}
// Redraw in the next frame: resizing inside the observer callback changes the observed box again, and Chrome
// then drops the following notifications (stale, stretched canvas after shrinking the window)
const vro = new ResizeObserver(() => requestAnimationFrame(sizeVocab));
vro.observe(voc.parentElement);
addEventListener("resize", () => requestAnimationFrame(sizeVocab));
// $("datasets").innerHTML = vocab.datasets.map(d => `<button type="button" aria-pressed="false">${esc(d)}</button>`).join("");
// $("datasets").onclick = e => { const b = e.target.closest("button"); if (!b) return; ds = [...b.parentElement.children].indexOf(b); drawVocab(); };

// Hover + click for both canvases
function canvasPos(cv, e, W, H) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height, e.clientX - r.left, e.clientY - r.top, r]; }
function showTip(cv, html, x, y, r) {
  const t = cv.nextElementSibling; t.hidden = !html; if (!html) return;
  t.innerHTML = html; t.style.left = Math.min(x + 12, r.width - t.offsetWidth - 4) + "px"; t.style.top = Math.min(y + 12, r.height - t.offsetHeight - 4) + "px";
}
function worldHit(e) {
  const [x, y, cx, cy, r] = canvasPos(world, e, WW, WH);
  let best = null, bd = 64;
  for (const s of EVAL) { const d = (px(s.lon) - x) ** 2 + (py(s.lat) - y) ** 2; if (d < bd) { bd = d; best = s; } }
  return { best, cell: [Math.floor(x / WW * 360 - 180), Math.floor(LAT0 - y / WH * (LAT0 - LAT1))], cx, cy, r };
}
world.onmousemove = e => { const h = worldHit(e), c = gridIndex.get(h.cell.join(","));
  showTip(world, h.best ? `<b>${esc(cap(h.best.label))}</b><br>${esc(h.best.group)} · ${esc(h.best.country)}` :
    c ? `${fmt(c[2])} samples · ${fmt(c[3])} masks<br>${h.cell[1]}°, ${h.cell[0]}°` : "", h.cx, h.cy, h.r); };
world.onmouseleave = () => showTip(world, "");
world.onclick = e => { const h = worldHit(e); h.best ? select("label", h.best.label) : select("cell", h.cell); };
function vocabHit(e) {
  const [x, y, cx, cy, r] = canvasPos(voc, e, VW, VH);
  let best = null, bd = Infinity;  // nearest label that has local preview images or eval samples
  for (const p of PTS) { if (!(LOCAL_LABELS.has(p.l) || p.g)) continue; const d = (p.px - x) ** 2 + (p.py - y) ** 2; if (d < bd) { bd = d; best = p; } }
  return { best, cx, cy, r };
}
voc.onmousemove = e => { const { best: p, cx, cy, r } = vocabHit(e);
  showTip(voc, p ? `<b>${esc(cap(p.l))}</b><br>${[p.n ? `${fmt(p.n)} training masks` : "Not in the training set", p.g ? `Eval · ${esc(p.g)}` : null, ds >= 0 && p.d.length ? p.d.map(i => vocab.datasets[i]).join(", ") : null].filter(Boolean).join("<br>")}` : "", cx, cy, r); };
voc.onmouseleave = () => showTip(voc, "");
voc.onclick = e => { const p = vocabHit(e).best; if (p) select("label", p.l); };

// Search with suggestions from all training labels (loaded on first use)
let allLabels = null;
$("q").addEventListener("focus", async () => { allLabels ??= (await J("data/train/labels.json")).map(d => d.label).filter(Boolean); }, { once: true });
$("q").oninput = e => {
  const q = e.target.value.trim().toLowerCase(); if (!q || !allLabels) return;
  $("labels-dl").innerHTML = allLabels.filter(l => l.toLowerCase().includes(q)).slice(0, 30).map(l => `<option value="${esc(l)}">`).join("");
  const exact = allLabels.find(l => l.toLowerCase() === q); if (exact) select("label", exact);
};
$("q").onkeydown = e => { if (e.key !== "Enter" || !allLabels) return;
  const q = e.target.value.trim().toLowerCase(), l = allLabels.find(x => x.toLowerCase().includes(q)); if (l) { e.target.value = l; select("label", l); } };

document.querySelectorAll("[data-src]").forEach(b => b.onclick = () => {
  src = b.dataset.src; document.querySelectorAll("[data-src]").forEach(x => x.setAttribute("aria-pressed", x === b));
  select(state.kind === "tour" ? "label" : state.kind, state.value);
});

// Gallery arrows scroll by one card
// Tour: a new eval label every 2.5 s, no sliding (external-dataset rotation disabled: ds = (ds + 1) % vocab.datasets.length)
// The tour walks a shuffled list of eval labels; the arrows step through the same list
const tourLabels = [...new Set(EVAL.map(s => s.label))].sort(() => Math.random() - .5);
let tourIdx = 0;
const tour = autoplay($("tour"), $("explore"), 2500, () => select("tour", tourLabels[tourIdx = (tourIdx + 1) % tourLabels.length], true), ["Pause", "Play"]);
const gstep = dir => select("label", tourLabels[tourIdx = (tourIdx + dir + tourLabels.length) % tourLabels.length]);
$("gprev").onclick = () => gstep(-1); $("gnext").onclick = () => gstep(1);
select("tour", tourLabels[0], true);

// ---------- Benchmark bars: overall by default, a group chip switches all bars
const bench = await J("data/bench.json");
let metric = "miou", bgroup = "Overall";
const ORDER = [...bench.models].sort((a, b) => bench.results.Overall[b].miou[0] - bench.results.Overall[a].miou[0]);
$("bgroups").innerHTML = ["Overall", ...GROUPS].map(g => `<button type="button" data-g="${esc(g)}" aria-pressed="${g === "Overall"}">${g === "Overall" ? "" : `<i class="sw dot" style="background:${GROUP_COLORS[g]}"></i>`}${esc(g)}${g === "Overall" ? "" : ` <span class="muted">${bench.groups[g]}</span>`}</button>`).join("");
$("bars").innerHTML = ORDER.map(m => `<span class="name ${TM.includes(m) ? "tm" : ""}">${esc(m)}</span>
  <div class="track"><div class="fill" style="background:${MODEL_COLORS[m]}"></div><div class="ci"></div></div><span class="v"></span>`).join("");
function drawBars() {
  const R = bench.results[bgroup], max = Math.max(...ORDER.map(m => R[m][metric][0] + R[m][metric][1]), 1) * 1.05;
  const tracks = $("bars").querySelectorAll(".track"), vals = $("bars").querySelectorAll(".v");
  const O = bench.results.Overall, rank = Object.fromEntries([...ORDER].sort((a, b) => O[b][metric][0] - O[a][metric][0]).map((m, k) => [m, k]));
  const cells = $("bars").children;
  ORDER.forEach((m, i) => { const [v, ci] = R[m][metric];
    for (let k = 0; k < 3; k++) cells[3 * i + k].style.order = 3 * rank[m] + k;  // order of Overall, kept for every group
    tracks[i].querySelector(".fill").style.width = `${v / max * 100}%`;
    Object.assign(tracks[i].querySelector(".ci").style, { left: `${Math.max(0, v - ci) / max * 100}%`, width: `${(Math.min(v + ci, max) - Math.max(0, v - ci)) / max * 100}%` });
    vals[i].innerHTML = `<b>${v.toFixed(1)}</b> ± ${ci.toFixed(1)}`; });
  document.querySelectorAll("#bgroups button").forEach(b => b.setAttribute("aria-pressed", b.dataset.g === bgroup));
  $("bscope").textContent = `${bgroup} · ${bgroup === "Overall" ? EVAL.length : bench.groups[bgroup]} samples`;
}
$("bgroups").onclick = e => { const b = e.target.closest("button"); if (!b) return;
  bgroup = b.dataset.g; drawBars(); $("grp").value = bgroup === "Overall" ? "" : bgroup; filterEval(); };
document.querySelectorAll("[data-metric]").forEach(b => b.onclick = () => {
  metric = b.dataset.metric; document.querySelectorAll("[data-metric]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawBars();
});

// ---------- Radar plots: per-label mIoU, sorted per model (supplementary figure); hover links all plots
J("data/radar.json").then(({ labels: L }) => {
  const ORD = {};  // per model: rank -> label index
  const RAD = ["TM-OVS-L (S2)", "SAM-3", "RemoteSAM", "DINOv3.txt", "DINO Soars", "SegEarth-OV", "GeoPixel"];
  const plot = (m, S) => {
    const r0 = S / 2 - 4, col = MODEL_COLORS[m], pos = [];
    ORD[m] = [...L.keys()].sort((a, b) => L[b].v[m] - L[a].v[m]);
    [...L.keys()].sort((a, b) => L[b].v[m] - L[a].v[m]).forEach((i, k) => {
      const a = 2 * Math.PI * k / L.length - Math.PI / 2, r = r0 * L[i].v[m] / 100; pos[i] = [S / 2 + r * Math.cos(a), S / 2 + r * Math.sin(a), k]; });
    const poly = [...L.keys()].sort((a, b) => pos[a][2] - pos[b][2]).map(i => pos[i].slice(0, 2).map(v => v.toFixed(1)).join(",")).join(" ");
    return `<div class="radar" data-m="${esc(m)}"><svg viewBox="0 0 ${S} ${S}" role="img" aria-label="${esc(m)} per-label mIoU">
      ${[.25, .5, .75, 1].map(f => `<circle class="grid" cx="${S / 2}" cy="${S / 2}" r="${r0 * f}"/>`).join("")}
      <polygon points="${poly}" fill="${col}" fill-opacity=".15"/>
      ${pos.map(([x, y], i) => `<circle class="pt" data-i="${i}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${S > 300 ? 3.2 : 4}" fill="${col}"/>`).join("")}
      </svg><b>${esc(m)}</b><span class="val"></span></div>`;
  };
  $("radars").innerHTML = plot(RAD[0], 420) + `<div class="small">${RAD.slice(1).map(m => plot(m, 220)).join("")}</div>`;
  const focus = i => { const l = L[i];
    $("rlabel").innerHTML = `<i class="sw dot" style="background:${GROUP_COLORS[l.g]}"></i>${esc(cap(l.l))}`;
    $("rinfo").textContent = `${l.g} · ${l.n} eval sample${l.n > 1 ? "s" : ""}`;
    $("radars").querySelectorAll(".radar").forEach(r => { const pt = r.querySelector(`.pt[data-i="${i}"]`);
      r.querySelector(".pt.hit")?.classList.remove("hit"); pt.classList.add("hit"); pt.parentNode.append(pt);
      r.querySelector(".val").textContent = `${l.v[r.dataset.m].toFixed(1)}% mIoU`; }); };
  // Play: walk the TM-OVS-L (S2) ranking clockwise, 3 labels per step; moving over a plot pauses it
  let rank = 0;
  const rplay = autoplay($("rplay"), $("radars"), 1200, () => { rank = (rank + 3) % L.length; focus(ORD[RAD[0]][rank]); }, ["Pause", "Play"]);
  // While playing, the pointer has to rest ~0.5 s on a plot before it pauses (a quick pass does nothing)
  let dwell = null, playing = () => $("rplay").getAttribute("aria-pressed") === "true";
  $("radars").onpointerleave = () => { clearTimeout(dwell); dwell = null; };
  $("radars").onpointermove = e => { const svg = e.target.closest("svg"); if (!svg) return;  // the label at the cursor angle
    if (playing()) { if (!dwell) dwell = setTimeout(() => { dwell = null; rplay.stop(); }, 500); return; }
    const b = svg.getBoundingClientRect(), a = Math.atan2(e.clientY - b.top - b.height / 2, e.clientX - b.left - b.width / 2) + Math.PI / 2;
    const o = ORD[svg.parentNode.dataset.m]; focus(o[Math.round((a + 2 * Math.PI) % (2 * Math.PI) / (2 * Math.PI) * o.length) % o.length]); };
  focus(L.findIndex(l => l.l === "athletic running track"));  // a label where the models differ strongly
});

// ---------- Eval explorer
$("grp").innerHTML += GROUPS.map(g => `<option>${esc(g)}</option>`).join("");
let list = [], cur = 0;
// 2 px inner outline of a prediction mask (none along the tile border), cached as a data URL
const edgeCache = new Map();
const edge = b64 => { if (!edgeCache.has(b64)) edgeCache.set(b64, new Promise(done => { const im = new Image(); im.onload = () => {
  const cv = document.createElement("canvas"); cv.width = cv.height = 256; const x = cv.getContext("2d"); x.drawImage(im, 0, 0);
  const d = x.getImageData(0, 0, 256, 256), a = d.data, m = new Uint8Array(65536);
  for (let i = 0; i < 65536; i++) m[i] = a[4 * i + 3] > 127;
  for (let i = 0; i < 65536; i++) { let e = false; const y = i >> 8, xx = i & 255;
    if (m[i]) for (let dy = -2; dy <= 2 && !e; dy++) for (let dx = -2; dx <= 2; dx++) {
      const yy = y + dy, xs = xx + dx; if (yy >= 0 && yy < 256 && xs >= 0 && xs < 256 && !m[yy * 256 + xs]) { e = true; break; } }
    a[4 * i + 3] = e ? 255 : 0; }
  x.putImageData(d, 0, 0); done(cv.toDataURL()); }; im.src = `data:image/png;base64,${b64}`; })); return edgeCache.get(b64); };
const lighten = h => { const c = hex(h); return (.2126 * c[0] + .7152 * c[1] + .0722 * c[2]) / 255 < .35 ? `rgb(${c.map(v => Math.round(v + (255 - v) * .55))})` : h; };
const tmBest = s => Math.max(...TM.map(m => s.iou[m] ?? 0));
const spread = s => { const v = Object.values(s.iou); return Math.max(...v) - Math.min(...v); };
function filterEval() {
  const g = $("grp").value, q = $("eq").value.trim().toLowerCase(), so = $("sort").value;
  list = EVAL.filter(s => (!g || s.group === g) && (!q || s.label.toLowerCase().includes(q) || s.syn.some(x => x.toLowerCase().includes(q))));
  if (so === "best") list.sort((a, b) => tmBest(b) - tmBest(a));
  if (so === "worst") list.sort((a, b) => tmBest(a) - tmBest(b));
  if (so === "gap") list.sort((a, b) => spread(b) - spread(a));
  $("rail").innerHTML = list.map((s, i) => `<button type="button" data-i="${i}" aria-label="${esc(cap(s.label))}, ${esc(s.country)}"><img loading="lazy" alt="${esc(cap(s.label))}" src="data:image/jpeg;base64,${s.thumb}"></button>`).join("");
  show(0);
}
async function show(i) {
  if (!list.length) { $("panels").innerHTML = '<p class="muted">No sample matches this filter.</p>'; $("elbl").textContent = $("einfo").textContent = $("ecount").textContent = ""; return; }
  cur = (i + list.length) % list.length;
  const s = list[cur], rail = $("rail");
  rail.querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-current", j === cur));
  const btn = rail.children[cur]; if (btn) rail.scrollTo({ left: btn.offsetLeft - rail.clientWidth / 2 + 30, behavior: "smooth" });
  $("ecount").textContent = `${cur + 1} / ${list.length}`;
  $("elbl").textContent = cap(s.label);
  $("einfo").innerHTML = `<i class="sw dot" style="background:${GROUP_COLORS[s.group]}"></i>${esc(s.group)}<span class="nophone"> · ${esc(where(s))} · ${esc(s.source)} · ${s.date}</span>`;
  const d = await evalSample(s.id); if (list[cur] !== s) return;
  const edges = Object.fromEntries(await Promise.all(MODELS.filter(m => d.pred[m]).map(async m => [m, await edge(d.pred[m])]))); if (list[cur] !== s) return;
  const img = `<img alt="" src="data:image/jpeg;base64,${d.rgb}">`, line = ovl(d.gtl, "var(--gt)", "line"), ref = ovl(d.gtl, "var(--gt)", "line ref");
  $("panels").innerHTML = `<div class="panel"><div class="img">${img}</div><div class="cap"><b>Sentinel-2 RGB</b></div></div>
    <div class="panel"><div class="img">${img}${ovl(d.gt, "var(--gt)")}${line}</div><div class="cap"><b><i class="sw" style="background:var(--gt)"></i>Reference</b></div></div>` +
    MODELS.map(m => { const v = s.iou[m], p = d.pred[m];
      return `<div class="panel"><div class="img" style="box-shadow:inset 0 0 0 3px ${MODEL_COLORS[m]}">${img}${p ? ovl(p, MODEL_COLORS[m]) + ovlSrc(edges[m], lighten(MODEL_COLORS[m]), "edge") + ref : '<div class="missing">Prediction not published yet</div>'}</div>
      <div class="cap"><b><i class="sw" style="background:${MODEL_COLORS[m]}"></i>${esc(m)}</b><span class="iou">${v == null ? "–" : v.toFixed(1)}</span></div><div class="ioubar"><i style="width:${v ?? 0}%;background:${MODEL_COLORS[m]}"></i></div></div>`; }).join("");
}
function openEval(id) {
  $("grp").value = ""; $("eq").value = ""; filterEval();
  show(list.findIndex(s => s.id === id)); eplay.stop();
  $("explorer").scrollIntoView({ behavior: "smooth", block: "start" });
}
// Quick label tooltip for the sample strip (the native title tooltip appears too late)
const rtip = Object.assign(document.createElement("div"), { className: "tip fixed", hidden: true }); document.body.append(rtip);
$("rail").onmouseover = e => { const b = e.target.closest("button"); if (!b) return; const s = list[+b.dataset.i], r = b.getBoundingClientRect();
  rtip.innerHTML = `<b>${esc(cap(s.label))}</b><br>${esc(s.group)} · ${esc(s.country)}`; rtip.hidden = false;
  rtip.style.left = Math.min(r.left, innerWidth - rtip.offsetWidth - 8) + "px"; rtip.style.top = r.bottom + 6 + "px"; };
$("rail").onmouseleave = () => rtip.hidden = true;
$("rail").addEventListener("scroll", () => rtip.hidden = true);
$("rail").onclick = e => { const b = e.target.closest("button"); if (b) show(+b.dataset.i); };
$("prev").onclick = () => show(cur - 1); $("next").onclick = () => show(cur + 1);
$("explorer").addEventListener("keydown", e => { if (e.target.matches("input, select")) return;
  if (e.key === "ArrowLeft") show(cur - 1); if (e.key === "ArrowRight") show(cur + 1); });
["grp", "sort"].forEach(id => $(id).onchange = filterEval); $("eq").oninput = filterEval;
$("op").oninput = e => document.documentElement.style.setProperty("--op", e.target.value / 100);
const eplay = autoplay($("eplay"), $("explorer"), 3500, () => show(cur + 1), ["Pause", "Play"]);
drawBars(); filterEval();

// ---------- Dataset steps: cycle every 6 s; hover previews and pauses, click stops
J("data/method/steps.json").then(steps => {
  let curStep = 0, hovering = false, stopped = false;
  const sl = $("steplist");
  sl.innerHTML = steps.map((s, i) => `<li><button type="button" data-i="${i}"><b>${esc(s.title)}</b><span>${esc(s.short ?? "")}</span></button></li>`).join("");
  const badge = b => /discard|reject|drop/i.test(b) ? "bad" : /kept|sampled/i.test(b) ? "good" : /downweight/i.test(b) ? "mid" : "";
  const showStep = i => {
    curStep = i; const s = steps[i];
    sl.querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-current", j === i));
    $("stepbox").innerHTML = `<h3>${esc(s.title)}</h3><p class="prose">${esc(s.text)}</p><div class="ex">${s.examples.map(x => `<figure>
      <img src="${esc(x.img)}" alt=""><figcaption>${x.badge ? `<span class="badge ${badge(x.badge)}">${esc(x.badge)}</span>` : ""}<span title="${esc(x.caption)}">${esc(x.caption)}</span></figcaption></figure>`).join("")}</div>`;
  };
  sl.onpointerover = e => { const b = e.target.closest("button"); if (b) { hovering = true; showStep(+b.dataset.i); } };
  sl.onpointerleave = () => hovering = false;
  sl.onclick = e => { const b = e.target.closest("button"); if (b) { stopped = true; showStep(+b.dataset.i); } };
  $("stepbox").onpointerenter = () => hovering = true; $("stepbox").onpointerleave = () => hovering = false;
  setInterval(() => { if (!stopped && !hovering && !document.hidden) showStep((curStep + 1) % steps.length); }, 6000);
  showStep(0);
}).catch(() => { $("method").querySelector(".steps").hidden = true; });

// Burger menu: close after picking a link
document.querySelector(".burger .drop").onclick = e => { if (e.target.closest("a")) e.currentTarget.parentNode.open = false; };

// ---------- Theme changes, citation
const redraw = () => { drawWorld(); drawVocab(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
$("copy").onclick = () => navigator.clipboard.writeText($("bib").textContent)
  .then(() => $("copy").textContent = "Copied").catch(() => getSelection().selectAllChildren($("bib")));
