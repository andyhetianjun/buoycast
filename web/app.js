// Map page. It runs in two modes:
//  - server mode: reads the FastAPI endpoints (buoycast-serve)
//  - static mode: reads precomputed JSON files in data/ (buoycast-site), no server needed
const STATIC = !!window.BUOYCAST_STATIC;
const SITE = window.BUOYCAST_SITE || {};
const LIVE = SITE.mode === "live";
const state = { station: null, stations: [], meta: null, cache: {}, view: null, req: 0, selLabel: null };
const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const HOUR = 3600000;
const WINDOW_HOURS = 72;

const map = L.map("map").setView([45.5, -100], 3);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 12,
  attribution: "&copy; OpenStreetMap contributors",
}).addTo(map);

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// <input type="datetime-local"> wants "YYYY-MM-DDTHH:MM" and we treat it as UTC.
const toInput = (iso) => iso.slice(0, 16);
const toApi = (v) => v + ":00Z";
const fmtTime = (iso) => iso.replace("T", " ").slice(0, 16);
const fmt = (x) => (x == null ? "n/a" : x.toFixed(2) + " m");
const pct = (x) => (x == null ? "n/a" : (x >= 0 ? "+" : "") + (x * 100).toFixed(1) + "%");
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const fmtDay = (ms) => { const d = new Date(ms); return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`; };
const fmtHour = (ms) => `${fmtDay(ms)} ${new Date(ms).toISOString().slice(11, 16)}`;

function el(name, attrs, text) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}

function html(tag, props, text) {
  const e = document.createElement(tag);
  Object.assign(e, props || {});
  if (text != null) e.textContent = text;
  return e;
}

// ---------- data access ----------

async function loadStations() {
  if (STATIC) {
    state.meta = await getJSON("data/index.json");
    return state.meta.stations.map((s) => ({
      ...s,
      first_obs: s.start,
      last_obs: new Date(Date.parse(s.start) + (s.hours - 1) * HOUR).toISOString(),
    }));
  }
  return getJSON("/stations");
}

async function stationData(id) {
  if (!state.cache[id]) state.cache[id] = await getJSON(`data/${id}.json`);
  return state.cache[id];
}

// What the chart and tables need for one station, window end and lead time.
async function loadView(s, endIso, horizon) {
  if (!STATIC) {
    const [fc, bt, qc] = await Promise.all([
      getJSON(`/forecast/${s.id}?as_of=${endIso}`).catch(() => null),
      getJSON(`/backtest/${s.id}?horizon=${horizon}&hours=${WINDOW_HOURS}&end=${endIso}`),
      getJSON(`/qc/${s.id}?hours=${WINDOW_HOURS}&end=${endIso}`).catch(() => null),
    ]);
    const strips = {};
    if (qc) for (const v of ["wvht", "wspd", "pres", "wtmp"]) strips[v] = qc.rows.map((r) => ({ time: r.time, flag: r[`${v}_overall`] }));
    return { fc, rows: bt.rows, strips, hasForecast: true };
  }
  const d = await stationData(s.id);
  const t0 = Date.parse(d.start);
  const e = Math.round((Date.parse(endIso) - t0) / HOUR);
  const f = d.forecast;
  const at = (arr, i) => (arr && i >= 0 && i < arr.length ? arr[i] : null);
  const fAt = (lead, m, i) => (f ? at(f[`h${lead}`]?.[m], i - f.offset) : null);
  const rows = [];
  const strips = { wvht: [], wspd: [], pres: [], wtmp: [] };
  for (let i = e - WINDOW_HOURS + 1; i <= e; i++) {
    if (i < 0 || i >= d.hours) continue;
    const time = new Date(t0 + i * HOUR).toISOString();
    rows.push({
      valid_time: time,
      observed: d.wvht[i],
      mlp: fAt(horizon, "mlp", i),
      linear: fAt(horizon, "linear", i),
      persistence: fAt(horizon, "persistence", i),
    });
    for (const v of Object.keys(strips)) strips[v].push({ time, flag: Number(d.qc[v][i]) });
  }
  if (LIVE && e === d.hours - 1) {
    // The newest forecast reaches past the last reading: show that stretch too.
    for (let i = e + 1; i <= e + horizon; i++) {
      rows.push({
        valid_time: new Date(t0 + i * HOUR).toISOString(),
        observed: null,
        mlp: fAt(horizon, "mlp", i),
        linear: fAt(horizon, "linear", i),
        persistence: fAt(horizon, "persistence", i),
      });
    }
  }
  const forecasts = [];
  for (const lead of [3, 6]) {
    const j = e + lead;
    const mlp = fAt(lead, "mlp", j);
    if (mlp == null) continue;
    forecasts.push({
      horizon_hours: lead,
      valid_time: new Date(t0 + j * HOUR).toISOString(),
      mlp,
      linear: fAt(lead, "linear", j),
      persistence: at(d.wvht, e),
    });
  }
  return { fc: forecasts.length ? { forecasts } : null, rows, strips, hasForecast: !!f };
}

// ---------- map ----------

function distanceKm(lat1, lon1, lat2, lon2) {
  const r = Math.PI / 180;
  const a = Math.sin(((lat2 - lat1) * r) / 2) ** 2 +
    Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(((lon2 - lon1) * r) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(a));
}

function nearestStation(lat, lon) {
  let best = null;
  for (const s of state.stations) {
    const d = distanceKm(lat, lon, s.lat, s.lon);
    if (!best || d < best.d) best = { s, d };
  }
  return best;
}

const MARK = {
  normal: { radius: 7, color: "#fff", weight: 2, fillColor: "#0b7a75", fillOpacity: 1 },
  offline: { radius: 6, color: "#fff", weight: 2, fillColor: "#8a97a3", fillOpacity: 0.9 },
  selected: { radius: 10, color: "#1c2733", weight: 3, fillColor: "#0b7a75", fillOpacity: 1 },
};
const markStyle = (s) => (s.online === false ? MARK.offline : MARK.normal);

function stationLabel(s) {
  return `${s.id}: ${s.name}` + (s.online === false ? " (no recent reading)" : "");
}

function setBanner() {
  if (!STATIC) return;
  const b = $("banner");
  b.hidden = false;
  if (LIVE) {
    b.textContent = `Live data: NOAA buoy readings fetched ${SITE.built_utc} UTC, rebuilt every hour. ` +
      "Forecasts made then by a model trained on 2022 to 2023 data (no server).";
    // The hourly rebuild can stall. Say so instead of calling old readings "live".
    const built = Date.parse(SITE.built_utc.replace(" ", "T") + ":00Z");
    const age = (Date.now() - built) / HOUR;
    if (age > 3) {
      b.classList.add("warn");
      b.textContent = `This copy is ${age < 48 ? Math.round(age) + " hours" : Math.round(age / 24) + " days"} old: the hourly rebuild has not run since. ` + b.textContent;
    }
  } else {
    const why = SITE.mode === "sample-fallback"
      ? "The live NOAA files could not be reached when this page was built, so this is the committed sample instead. "
      : "";
    b.textContent = `${why}Demo: precomputed from the 2022 to 2024 sample committed to the repository (built ${SITE.built}), not live. ` +
      "Forecasts and quality flags were calculated once at build time (no server).";
  }
}

// The opening station: a buoy with a current forecast, preferring one the model was trained on.
function defaultStation() {
  const ok = state.stations.filter((s) => s.current_forecast && s.online !== false);
  return ok.find((s) => s.id === "46041") || ok.find((s) => s.trained) || ok[0] || state.stations[0];
}

async function init() {
  setBanner();
  state.stations = await loadStations();
  const pts = [];
  const picker = $("station");
  picker.replaceChildren();
  for (const s of state.stations) {
    const m = L.circleMarker([s.lat, s.lon], markStyle(s)).addTo(map);
    m.bindTooltip(stationLabel(s), { direction: "top", offset: [0, -6] });
    s.marker = m;
    m.on("click", (ev) => { L.DomEvent.stopPropagation(ev); select(s); });
    pts.push([s.lat, s.lon]);
    picker.appendChild(html("option", { value: s.id }, stationLabel(s)));
  }
  picker.disabled = false;
  picker.addEventListener("change", () => {
    const s = state.stations.find((x) => x.id === picker.value);
    if (s) { select(s); map.panTo(s.marker.getLatLng()); }
  });
  map.fitBounds(pts, { padding: [30, 30] });
  if (STATIC) renderLiveReport();
  map.on("click", (ev) => {
    const n = nearestStation(ev.latlng.lat, ev.latlng.lng);
    const box = html("div", { className: "near-popup" }, `Nearest buoy: ${n.s.id}, ${Math.round(n.d)} km away`);
    const go = html("button", { type: "button" }, `Show ${n.s.id}`);
    go.addEventListener("click", () => { map.closePopup(); select(n.s); });
    box.append(html("br"), go);
    L.popup().setLatLng(ev.latlng).setContent(box).openOn(map);
  });
  if (STATIC) drawDrifters();
  $("horizon").addEventListener("change", refresh);
  $("end").addEventListener("change", refresh);
  $("vlead").addEventListener("change", renderVerification);
  let t;
  window.addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(() => { if (state.view) { renderChart(state.view); renderStrips(state.view.strips); } }, 150);
  });
  loadReport();
  $("hint").textContent = "Pick a buoy on the map or from the list.";
  const first = defaultStation();
  if (first) select(first);
}

function drawDrifters() {
  for (const d of state.meta.drifters) {
    const line = L.polyline(d.coords, { color: "#7a4fb0", weight: 2, opacity: 0.8 }).addTo(map);
    line.bindTooltip(`Drifting buoy ${d.id}: ${d.fixes} positions, ${d.flagged} flagged`);
  }
}

function highlight(s) {
  for (const x of state.stations) x.marker.setStyle(x === s ? MARK.selected : markStyle(x));
  s.marker.bringToFront();
  if (state.selLabel) state.selLabel.remove();
  state.selLabel = L.tooltip({ permanent: true, direction: "right", offset: [10, 0], className: "sel-label", interactive: false })
    .setLatLng(s.marker.getLatLng())
    .setContent(s.id)
    .addTo(map);
}

function select(s) {
  state.station = s;
  $("station").value = s.id;
  highlight(s);
  $("hint").hidden = true;
  $("detail").hidden = false;
  $("name").textContent = `${s.id}: ${s.name}`;
  const meta = $("meta");
  meta.replaceChildren();
  if (LIVE) {
    const stale = s.online === false;
    meta.appendChild(html("span", { className: "pill" + (stale ? " stale" : "") }, stale ? "No recent reading" : "Reporting"));
    if (!s.trained) meta.appendChild(html("span", { className: "pill untrained" }, "Not in training data"));
    const ago = s.age_hours < 1 ? "less than an hour ago" : `${Math.round(s.age_hours)} h before the page was built`;
    meta.append(`Latest wave reading ${fmtTime(s.last_obs)} UTC (${ago}). ` + (s.trained
      ? "The model was trained on this buoy."
      : "This buoy was not in the training data, so its forecast is less reliable."));
  } else {
    meta.textContent = `Data from ${s.first_obs.slice(0, 10)} to ${s.last_obs.slice(0, 10)} (UTC)`;
  }
  // The precomputed forecasts need their outcome to exist, so the last few hours are not offered
  // (except live, where the newest forecast is the point and has no outcome yet).
  const lastEnd = STATIC && !LIVE ? new Date(Date.parse(s.last_obs) - 6 * HOUR).toISOString() : s.last_obs;
  $("end").value = toInput(lastEnd);
  $("end").min = toInput(s.first_obs);
  $("end").max = toInput(lastEnd);
  if (STATIC) loadEvents(s);
  refresh();
  renderVerification();
}

async function refresh() {
  const s = state.station;
  if (!s || !$("end").value) return;
  const end = toApi($("end").value);
  const h = Number($("horizon").value);
  const req = ++state.req;
  $("detail").setAttribute("aria-busy", "true");
  try {
    const view = await loadView(s, end, h);
    if (req !== state.req) return; // a newer selection is already loading
    view.end = Date.parse(end);
    view.horizon = h;
    state.view = view;
    renderForecast(view.fc, s);
    renderChart(view);
    renderStrips(view.strips);
  } catch (e) {
    if (req !== state.req) return;
    $("note").textContent = "Could not load data: " + e.message;
  } finally {
    if (req === state.req) $("detail").removeAttribute("aria-busy");
  }
}

// ---------- forecast table and chart ----------

function renderForecast(fc, s) {
  const body = document.querySelector("#fc tbody");
  body.replaceChildren();
  if (!fc) {
    const tr = body.insertRow();
    const td = tr.insertCell();
    td.colSpan = 4;
    td.textContent = LIVE
      ? "No forecast for this hour (the model needs 24 hours of readings before it)."
      : "No forecast for this hour (forecasts exist for July to December 2024 only).";
    return;
  }
  if (LIVE && s.online === false) {
    const tr = body.insertRow();
    const td = tr.insertCell();
    td.colSpan = 4;
    td.textContent = "This buoy has not reported recently, so these forecasts are old.";
  }
  for (const f of fc.forecasts) {
    const tr = body.insertRow();
    [`${fmtTime(f.valid_time)} (+${f.horizon_hours} h)`, fmt(f.mlp), fmt(f.linear), fmt(f.persistence)]
      .forEach((t) => (tr.insertCell().textContent = t));
  }
}

// A round tick step that gives about four or five gridlines.
function niceStep(max) {
  for (const s of [0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5]) if (max / s <= 5) return s;
  return 10;
}

const SERIES = [["observed", "obs", "observed"], ["mlp", "mlp", "model"], ["persistence", "per", "persistence"]];

function renderChart(view) {
  const rows = view.rows;
  const svg = $("chart");
  svg.replaceChildren();
  // Draw in real pixels so text stays readable at any width (no scaling of the viewBox).
  const W = Math.max(280, Math.round(svg.getBoundingClientRect().width) || 640);
  const H = W < 500 ? 230 : 280;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const m = { l: 40, r: 14, t: 22, b: 26 };
  if (!rows.length) {
    svg.appendChild(el("text", { x: 20, y: 30 }, "No readings in this window."));
    $("readout").textContent = " ";
    return;
  }
  const times = rows.map((r) => Date.parse(r.valid_time));
  const vals = rows.flatMap((r) => [r.observed, r.mlp, r.persistence]).filter((v) => v != null);
  const x0 = Math.min(...times), x1 = Math.max(...times);
  const step = niceStep(Math.max(0.5, ...vals) * 1.05);
  const y1 = Math.ceil((Math.max(0.5, ...vals) * 1.05) / step) * step;
  const X = (t) => m.l + ((t - x0) / Math.max(1, x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - (v / y1) * (H - m.t - m.b);

  // Hours after the end of the window have no observation yet: shade them as "ahead".
  if (view.end < x1) {
    svg.appendChild(el("rect", { class: "ahead", x: X(view.end), y: m.t, width: X(x1) - X(view.end), height: H - m.t - m.b }));
  }
  for (let v = 0; v <= y1 + 1e-9; v += step) {
    svg.appendChild(el("line", { class: v === 0 ? "base" : "grid", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
    svg.appendChild(el("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, String(+v.toFixed(2))));
  }
  svg.appendChild(el("text", { class: "axis-title", x: 4, y: 13 }, "Wave height (m)"));
  // One label per day at 00:00 UTC.
  const firstDay = Math.ceil(x0 / (24 * HOUR)) * 24 * HOUR;
  for (let t = firstDay; t <= x1; t += 24 * HOUR) {
    svg.appendChild(el("line", { class: "grid", x1: X(t), x2: X(t), y1: m.t, y2: H - m.b }));
    const x = X(t);
    const anchor = x < m.l + 30 ? "start" : x > W - m.r - 30 ? "end" : "middle";
    svg.appendChild(el("text", { x, y: H - 8, "text-anchor": anchor }, fmtDay(t)));
  }
  if (view.end >= x0 && view.end <= x1) {
    svg.appendChild(el("line", { class: "now", x1: X(view.end), x2: X(view.end), y1: m.t, y2: H - m.b }));
    const label = LIVE && view.end < x1 ? "latest reading" : "window end";
    const right = X(view.end) > W - 110;
    svg.appendChild(el("text", { x: X(view.end) + (right ? -4 : 4), y: m.t + 12, "text-anchor": right ? "end" : "start" }, label));
  }
  const line = (key, cls) => {
    // Break the line where a value is missing instead of drawing across the gap.
    let d = "", pen = false;
    rows.forEach((r, i) => {
      if (r[key] == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${X(times[i]).toFixed(1)},${Y(r[key]).toFixed(1)}`;
      pen = true;
    });
    if (d) svg.appendChild(el("path", { class: "l " + cls, d }));
  };
  line("persistence", "per");
  line("mlp", "mlp");
  line("observed", "obs");
  // Observed readings the quality checks did not like (their legend entries only show when present).
  const flags = view.strips.wvht || [];
  const has = (f) => flags.some((x, i) => x.flag === f && rows[i] && rows[i].observed != null);
  document.querySelector("#legend .dot.suspect").parentElement.hidden = !has(3);
  document.querySelector("#legend .dot.fail").parentElement.hidden = !has(4);
  flags.forEach((f, i) => {
    if ((f.flag === 3 || f.flag === 4) && rows[i] && rows[i].observed != null) {
      svg.appendChild(el("circle", { cx: X(times[i]), cy: Y(rows[i].observed), r: 5, class: "pt " + (f.flag === 4 ? "fail" : "suspect") }));
    }
  });

  // Crosshair: hover, tap, or arrow keys read the values at one hour.
  const cross = el("g", { visibility: "hidden" });
  const vline = el("line", { class: "cross", y1: m.t, y2: H - m.b });
  cross.appendChild(vline);
  const dots = {};
  for (const [key, cls] of SERIES) {
    dots[key] = el("circle", { r: 4, class: "cdot", style: `fill: var(--${cls})` });
    cross.appendChild(dots[key]);
  }
  svg.appendChild(cross);
  const hit = el("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b });
  svg.appendChild(hit);
  // Start on the hour at the end of the window (the forecast's issue time), or the last row.
  let cur = times.findIndex((t) => t >= view.end);
  if (cur < 0) cur = rows.length - 1;
  const show = (i, visible) => {
    cur = Math.max(0, Math.min(rows.length - 1, i));
    const r = rows[cur], x = X(times[cur]);
    vline.setAttribute("x1", x); vline.setAttribute("x2", x);
    for (const [key] of SERIES) {
      const v = r[key];
      dots[key].setAttribute("visibility", v == null ? "hidden" : "inherit");
      if (v != null) { dots[key].setAttribute("cx", x); dots[key].setAttribute("cy", Y(v)); }
    }
    cross.setAttribute("visibility", visible ? "visible" : "hidden");
    const out = $("readout");
    out.replaceChildren(html("b", {}, `${fmtHour(times[cur])} UTC:`), " ");
    for (const [key, , name] of SERIES) {
      const v = key === "observed" && r[key] == null && times[cur] > view.end ? "not yet" : fmt(r[key]);
      out.append(html("span", { className: "v" }, `${name} ${v}`), " ");
    }
  };
  const fromEvent = (ev) => {
    const box = svg.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * W;
    const t = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
    return Math.round((t - x0) / HOUR);
  };
  hit.addEventListener("pointermove", (ev) => show(fromEvent(ev), true));
  hit.addEventListener("pointerdown", (ev) => show(fromEvent(ev), true));
  hit.addEventListener("pointerleave", () => show(cur, false));
  svg.onkeydown = (ev) => {
    const d = { ArrowLeft: -1, ArrowRight: 1, Home: -1e6, End: 1e6 }[ev.key];
    if (d == null) return;
    ev.preventDefault();
    show(cur + d, true);
  };
  svg.onblur = () => show(cur, false);
  show(cur, false);

  $("note").textContent = view.hasForecast && rows.some((r) => r.mlp != null)
    ? `Each forecast is plotted at the time it is for, and was made ${view.horizon} hours earlier. Hover or tap the chart (or use the arrow keys) to read the values.` +
      (LIVE && rows.some((r) => r.observed == null && r.mlp != null) ? " The shaded hours have no observation yet: that is the newest forecast." : "")
    : LIVE
      ? "No earlier forecasts to compare: a forecast needs 24 hours of readings first, and this buoy's file only holds the last 24 hours."
      : "No forecasts in this window: they exist for July to December 2024 only (the test period), and not at all for buoys with no data then.";
}

// ---------- quality flags ----------

const FLAG_CLASS = { 1: "pass", 2: "pass", 3: "suspect", 4: "fail", 9: "missing" };
const VAR_LABEL = { wvht: "wave height", wspd: "wind speed", pres: "pressure", wtmp: "water temp" };
const EVENT_LABEL = { ...VAR_LABEL, gst: "gust", atmp: "air temp", dpd: "wave period" };
const EVENTS_SHOWN = 8;

function renderStrips(strips) {
  const svg = $("qcstrip");
  svg.replaceChildren();
  const vars = Object.keys(strips).filter((v) => strips[v].length);
  if (!vars.length) {
    svg.setAttribute("viewBox", "0 0 640 50");
    svg.appendChild(el("text", { x: 20, y: 30 }, "No quality flags for this window."));
    return;
  }
  const W = Math.max(280, Math.round(svg.getBoundingClientRect().width) || 640);
  const left = 84, right = 10, rowH = 18;
  svg.setAttribute("viewBox", `0 0 ${W} ${vars.length * (rowH + 6) + 4}`);
  vars.forEach((v, r) => {
    const y = 4 + r * (rowH + 6);
    svg.appendChild(el("text", { x: left - 8, y: y + 13, "text-anchor": "end" }, VAR_LABEL[v]));
    const cells = strips[v];
    const w = (W - left - right) / cells.length;
    cells.forEach((c, i) => {
      svg.appendChild(el("rect", { x: left + i * w, y, width: Math.max(w, 1), height: rowH, class: "cell " + FLAG_CLASS[c.flag] }));
    });
  });
}

async function loadEvents(s) {
  const d = await stationData(s.id);
  if (state.station !== s) return;
  $("events-box").hidden = false;
  $("events-title").textContent = LIVE
    ? "Flagged stretches at this station (recent readings)"
    : "Flagged stretches at this station (2022 to 2024)";
  const ul = $("events");
  ul.replaceChildren();
  $("events-note").textContent = d.n_events
    ? `${d.n_events} ${d.n_events === 1 ? "stretch" : "stretches"} flagged by at least one test; showing the ${d.events.length === 1 ? "one" : "worst " + d.events.length}. Click one to move the window there.`
    : "No readings flagged at this station.";
  const t0 = Date.parse(d.start);
  d.events.forEach((ev, k) => {
    const from = new Date(t0 + ev.start * HOUR);
    const to = new Date(t0 + (ev.start + ev.hours - 1) * HOUR);
    const li = html("li");
    li.hidden = k >= EVENTS_SHOWN;
    const btn = html("button", { type: "button", className: "link" },
      `${from.toISOString().slice(0, 16).replace("T", " ")}: ${EVENT_LABEL[ev.var] || ev.var}, ${ev.test}, ${ev.flag === 4 ? "fail" : "suspect"} (${ev.hours} h)`);
    btn.addEventListener("click", () => {
      // Show the window that ends a day after the start of the stretch (or at its end).
      const endMs = Math.min(Math.max(to.getTime(), from.getTime() + 36 * HOUR), t0 + (d.hours - 1) * HOUR);
      $("end").value = toInput(new Date(endMs).toISOString());
      refresh();
      $("chart-title").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    li.appendChild(btn);
    ul.appendChild(li);
  });
  const more = $("events-more");
  more.hidden = d.events.length <= EVENTS_SHOWN;
  more.textContent = `Show all ${d.events.length}`;
  more.onclick = () => {
    for (const li of ul.children) li.hidden = false;
    more.hidden = true;
  };
}

// ---------- report: verification and quality-check summary ----------

async function loadReport() {
  try {
    if (STATIC) {
      state.verification = state.meta.verification;
      state.qc = state.meta.qc;
      state.operational = state.meta.operational;
    } else {
      state.operational = await getJSON("/operational").catch(() => null);
      [state.verification, state.qc] = await Promise.all([getJSON("/verification"), getJSON("/qc/summary")]);
    }
  } catch (e) {
    $("verification").textContent = "Could not load the report: " + e.message;
    return;
  }
  renderHeadline();
  renderVerification();
  renderQcSummary();
  renderOperational();
}

// The one-line result in the header, from the same numbers as the score card.
function renderHeadline() {
  const g = state.verification.leads["3"]?.overall;
  if (!g) return;
  const m = g.methods.mlp, p = g.methods.persistence;
  const box = $("headline");
  box.replaceChildren(html("b", {}, "Closer to the black line is better."),
    ` On months it never saw, its 3 hour forecasts missed by ${m.mae.toFixed(3)} m on average, ` +
    `vs ${p.mae.toFixed(3)} m for "no change" (${(m.skill_mae * 100).toFixed(1)}% less). `,
    html("a", { href: "#report" }, "Score card"));
}

function renderOperational() {
  const op = state.operational;
  if (!op) return;
  $("operational").hidden = false;
  const table = $("optable");
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  ["Ahead", "Group", "Forecasts", "Persistence", "buoycast", "GFS-Wave", "Winner"]
    .forEach((t) => head.appendChild(html("th", {}, t)));
  const body = table.createTBody();
  for (const [lead, d] of Object.entries(op.leads)) {
    const rows = [["All three buoys", d.overall], ...d.by_station.map((g) => [g.station, g])];
    for (const [name, g] of rows) {
      const m = g.methods;
      const [lo, hi] = g.mlp_skill_vs_gfswave_95;
      const winner = lo > 0 ? "buoycast" : hi < 0 ? "GFS-Wave" : "no clear difference";
      const r = body.insertRow();
      if (name.startsWith("All")) r.className = "group-row";
      [`${lead} h`, name, g.n.toLocaleString("en-US"), m.persistence.mae.toFixed(3), m.mlp.mae.toFixed(3), m.gfswave.mae.toFixed(3), winner]
        .forEach((t) => (r.insertCell().textContent = t));
    }
  }
  $("opnote").textContent = "The winner column uses the 95% range from resampling days. buoycast reads the buoy's last 24 hours; GFS-Wave does not see the buoy at all.";
}

function renderLiveReport() {
  const h = state.meta.hindcast;
  if (!LIVE || !h || !Object.keys(h).length) return;
  $("live-report").hidden = false;
  const body = $("hindcast").createTBody();
  for (const lead of ["3", "6"]) {
    if (!h[lead]) continue;
    const rows = [["All buoys below", h[lead]], ...Object.entries(h[lead].stations).map(([id, g]) => [id, g])];
    for (const [name, g] of rows) {
      const r = body.insertRow();
      if (name.startsWith("All")) r.className = "group-row";
      [`${lead} h`, name, g.n.toLocaleString("en-US"), g.persistence.toFixed(3), g.linear.toFixed(3), g.mlp.toFixed(3)]
        .forEach((t) => (r.insertCell().textContent = t));
    }
  }
}

function skillBar(lo, hi, skill) {
  // Scale from -10% to +40% skill.
  const a = -0.1, b = 0.4, w = 140;
  const X = (v) => Math.max(0, Math.min(w, ((v - a) / (b - a)) * w));
  const svg = el("svg", { viewBox: `0 0 ${w} 14`, class: "skillbar", role: "img", "aria-label": "skill range" });
  svg.appendChild(el("line", { x1: X(0), x2: X(0), y1: 0, y2: 14, class: "zero" }));
  svg.appendChild(el("rect", { x: X(lo), y: 4, width: Math.max(2, X(hi) - X(lo)), height: 6, class: "range" }));
  if (skill != null) svg.appendChild(el("circle", { cx: X(skill), cy: 7, r: 3.5, class: "est" }));
  return svg;
}

function renderVerification() {
  const box = $("verification");
  if (!state.verification) return;
  const lead = state.verification.leads[$("vlead").value];
  box.replaceChildren();
  const groups = [
    ["All forecasts", [{ name: "All stations and heights", g: lead.overall }]],
    ["By wave height when the forecast was issued", lead.by_height.map((g) => ({ name: g.bin, g }))],
    ["By station", lead.by_station.map((g) => ({ name: g.station, g, id: g.station }))],
  ];
  const table = html("table", { className: "vtable" });
  const head = table.createTHead().insertRow();
  ["", "Forecasts", "Persistence error", "MLP error", "MLP bias", "Skill vs persistence", "Verdict"]
    .forEach((t) => head.appendChild(html("th", {}, t)));
  const body = table.createTBody();
  for (const [title, rows] of groups) {
    const tr = body.insertRow();
    const th = html("th", { colSpan: 7, className: "group" }, title);
    tr.appendChild(th);
    for (const { name, g, id } of rows) {
      const r = body.insertRow();
      if (id && state.station && state.station.id === id) r.className = "selected";
      const m = g.methods.mlp, p = g.methods.persistence;
      const [lo, hi] = g.mlp_skill_mae_95;
      r.insertCell().textContent = name;
      r.insertCell().textContent = g.n.toLocaleString("en-US");
      r.insertCell().textContent = p.mae.toFixed(3) + " m";
      r.insertCell().textContent = m.mae.toFixed(3) + " m";
      r.insertCell().textContent = (m.bias >= 0 ? "+" : "") + m.bias.toFixed(3) + " m";
      const c = r.insertCell();
      c.appendChild(skillBar(lo, hi, m.skill_mae));
      c.appendChild(html("span", { className: "muted" }, ` ${pct(m.skill_mae)} (${pct(lo)} to ${pct(hi)})`));
      r.insertCell().textContent = g.verdict;
    }
  }
  box.appendChild(table);
  box.appendChild(html("p", { className: "muted" },
    "Error is the average miss in metres (MAE). Bias is forecast minus observed, so negative means too low. " +
    "The dot is the skill, the bar its 95% range, the vertical line is zero (no better than persistence)."));
}

function renderQcSummary() {
  const rows = state.qc.stations.by_test.filter((r) => r.test && r.test !== "overall");
  const tests = ["gross_range", "spike", "rate_of_change", "flat_line", "gap"];
  const names = { gross_range: "Gross range", spike: "Spike", rate_of_change: "Rate of change", flat_line: "Flat line", gap: "Gap" };
  const vars = [...new Set(rows.map((r) => r.variable))];
  const d = state.qc.drifters;
  const driftFlagged = d.by_test.filter((r) => r.test !== "overall").reduce((a, r) => a + r.n_suspect + r.n_fail, 0);
  $("qcnote").textContent =
    `Readings flagged suspect or failed, out of ${state.qc.stations.rows.toLocaleString("en-US")} station-hours from 2022 to 2024. ` +
    `The ${d.rows.toLocaleString("en-US")} positions of the five drifting buoys (purple lines on the map, where the position changes every row) had ${driftFlagged} flagged: their data was already quality controlled by its publisher. ` +
    `When I planted known faults, the tests found ${Object.values(state.qc.injection_test.detected).reduce((a, b) => a + b, 0)} of ${Object.values(state.qc.injection_test.planted).reduce((a, b) => a + b, 0)} on the buoys and ` +
    `${Object.values(state.qc.injection_test.drifter_detected).reduce((a, b) => a + b, 0)} of ${Object.values(state.qc.injection_test.drifter_planted).reduce((a, b) => a + b, 0)} on the drifter tracks (obvious faults only).`;
  const table = html("table", { className: "vtable" });
  const head = table.createTHead().insertRow();
  ["Variable", ...tests.map((t) => names[t])].forEach((t) => head.appendChild(html("th", {}, t)));
  const body = table.createTBody();
  for (const v of vars) {
    const r = body.insertRow();
    r.insertCell().textContent = VAR_LABEL[v] || { gst: "gust", dpd: "wave period", atmp: "air temp" }[v] || v;
    for (const t of tests) {
      const x = rows.find((q) => q.variable === v && q.test === t);
      const n = x ? x.n_suspect + x.n_fail : 0;
      r.insertCell().textContent = n.toLocaleString("en-US");
    }
  }
  $("qctable").replaceChildren(table);
}

init().catch((e) => {
  const hint = $("hint");
  hint.hidden = false;
  hint.className = "status error";
  hint.textContent = "Could not load the buoys: " + e.message + ". Try reloading the page.";
});
