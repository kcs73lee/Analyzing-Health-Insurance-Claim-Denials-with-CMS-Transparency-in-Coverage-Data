// ## Fills the simple dashboard from DATA (data.js): key numbers, four charts with tables, and the plain-language text.
// ## Every chart has a text finding above it and a data table below it, so nothing depends on seeing colour or the picture.
const NS = "http://www.w3.org/2000/svg";
const TEAL = "var(--teal)", CORAL = "var(--coral)";   // colours come from CSS variables so the light and dark themes both work

// ## Short helpers: look up an element, format percents and numbers.
const $ = id => document.getElementById(id);
// ## Format a fraction as a percent string (pct) and a number with thousands separators (num).
const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
const num = x => Math.round(x).toLocaleString("en-US");

// ## Create an SVG element with attributes inside a parent.
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) {
    const v = String(attrs[k]);
    if (v.startsWith("var(")) e.style.setProperty(k, v); else e.setAttribute(k, v);   // CSS variables need style, not attributes
  }
  if (parent) parent.appendChild(e);
  return e;
}
// ## Size an svg to its container width, clear it, and keep its accessible title and description.
function box(id, h) {
  const svg = $(id), W = Math.max(280, Math.floor(svg.parentElement.clientWidth));
  [...svg.children].forEach(c => { if (c.tagName !== "title" && c.tagName !== "desc") svg.removeChild(c); });
  svg.setAttribute("viewBox", `0 0 ${W} ${h}`); svg.setAttribute("height", h);
  return { svg, W, H: h };
}
// ## Linear scale from a data range to a pixel range.
const scale = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
// ## Build an accessible data table (caption, column headers, right-aligned numbers) into the element with this id.
function table(id, caption, head, rows) {
  $(id).innerHTML = `<caption>${caption}</caption><thead><tr>${head.map((h, i) => `<th scope="col" class="${i ? "n" : ""}">${h}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map(r => `<tr><th scope="row">${r[0]}</th>${r.slice(1).map(c => `<td class="n">${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
}
// ## Build a list of horizontal bars (label, bar, value); the bar is decoration, the number is always printed.
function bars(id, items, color, max) {
  $(id).innerHTML = items.map(i => `<li><span class="l">${i.label}</span><span class="bar" aria-hidden="true"><i style="width:${Math.max(1, i.v / max * 100)}%;background:${color}"></i></span><span class="v">${i.text}</span></li>`).join("");
}

// ## Three key numbers at the top.
function glance() {
  const last = DATA.trend[DATA.trend.length - 1], c = DATA.counts;
  const items = [[pct(last.rate), `of claims were denied in the latest data year (${last.data_year})`],
    [(c.issuer_claims / 1e9).toFixed(2) + " billion", `claims reported by ${c.issuers} insurers, ${DATA.trend[0].data_year} to ${last.data_year}`],
    [num(c.plan_rows), `plan records with usable denial counts, across ${c.states} states`]];
  $("glance").innerHTML = items.map(i => `<li><strong>${i[0]}</strong><span>${i[1]}</span></li>`).join("");
}

// ## Section 1: denial rate by year as a line with every point labelled.
function trend() {
  const t = DATA.trend, first = t[0], last = t[t.length - 1], peak = t.reduce((a, b) => b.rate > a.rate ? b : a);
  $("oftenFinding").textContent = `About 1 in 5 claims is denied. The rate was ${pct(first.rate)} in ${first.data_year}, peaked at ${pct(peak.rate)} in ${peak.data_year}, and was ${pct(last.rate)} in ${last.data_year}.`;
  document.querySelector("#trendD").textContent = "Line chart. " + t.map(r => `${r.data_year}: ${pct(r.rate, 1)}`).join("; ") + ". Full table below.";
  const { svg, W, H } = box("trendChart", 300), m = { l: 52, r: 28, t: 32, b: 44 };
  const narrow = W < 460;   // on small screens use shorter labels so nothing overlaps
  if (narrow) { m.l = 44; m.r = 16; }
  const x = scale(0, t.length - 1, m.l + (narrow ? 24 : 44), W - m.r - (narrow ? 20 : 30)), y = scale(0, .25, H - m.b, m.t);
  [0, .05, .1, .15, .2, .25].forEach(v => {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid-l" }, svg);
    el("text", { x: m.l - 8, y: y(v) + 5, "text-anchor": "end" }, svg).textContent = pct(v);
  });
  el("line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), class: "axis-l" }, svg);
  el("polyline", { points: t.map((r, i) => `${x(i)},${y(r.rate)}`).join(" "), fill: "none", stroke: TEAL, "stroke-width": 3.5, "stroke-linejoin": "round" }, svg);
  t.forEach((r, i) => {
    el("circle", { cx: x(i), cy: y(r.rate), r: 6.5, fill: TEAL, stroke: "var(--panel)", "stroke-width": 2 }, svg);
    el("text", { x: x(i), y: y(r.rate) - 14, "text-anchor": "middle", class: "val" }, svg).textContent = pct(r.rate, narrow ? 0 : 1);
    el("text", { x: x(i), y: H - 16, "text-anchor": "middle" }, svg).textContent = narrow ? "'" + String(r.data_year).slice(2) : r.data_year;
  });
  el("text", { x: (m.l + W - m.r) / 2, y: H - 0, "text-anchor": "middle" }, svg).textContent = "";
  table("trendTable", "Share of claims denied, by data year", ["Data year", "Insurers reporting", "Claims received", "Claims denied", "Denial rate"],
    t.map(r => [r.data_year, num(r.issuers), num(r.claims), num(r.denied), pct(r.rate, 1)]));
}

// ## Section 2: reasons for denial, top six plus the rest combined, as bars with printed percentages.
function reasons() {
  const r = DATA.reasons, top = r.slice(0, 6), rest = r.slice(6), restShare = rest.reduce((s, x) => s + x.share, 0);
  const items = top.map(x => ({ label: x.reason, v: x.share, text: pct(x.share) })).concat([{ label: `All ${rest.length} remaining reasons combined`, v: restShare, text: pct(restShare) }]);
  const named = r.filter(x => x.reason !== "Other reason")[0];
  $("whyFinding").textContent = `The largest group, "${r[0].reason.toLowerCase()}", is ${pct(r[0].share)} of denials, which says little. The most common named reasons are "${named.reason.toLowerCase()}" (${pct(named.share)}) and "${r.filter(x => x.reason !== "Other reason")[1].reason.toLowerCase()}" (${pct(r.filter(x => x.reason !== "Other reason")[1].share)}).`;
  bars("reasonBars", items, CORAL, Math.max(...items.map(i => i.v)));
  table("reasonTable", "Share of denied claims by reason (plans with complete reason counts, 2024 to 2026 releases)", ["Reason", "Share of denials", "Claims"],
    r.map(x => [x.reason, pct(x.share, 1), num(x.claims)]));
}

// ## Section 3: how many plans fall in each 5-point range of denial rate, with the typical plan marked.
function spread() {
  const s = DATA.spread, bins = s.bins, n = bins.length;
  $("differFinding").textContent = `Plans differ a lot: a typical plan denies ${pct(s.median)} of claims, but one in ten denies under ${pct(s.p10)} and one in ten denies over ${pct(s.p90)}.`;
  document.querySelector("#spreadD").textContent = "Column chart of plan counts by denial rate. " + bins.map(b => `${pct(b.lo)} to ${pct(b.hi)}: ${b.plans} plans`).join("; ") + ".";
  const { svg, W, H } = box("spreadChart", 340), m = { l: 56, r: 16, t: 52, b: 50 };
  const max = Math.max(...bins.map(b => b.plans)), top = Math.ceil(max * 1.12 / 500) * 500;   // headroom so labels never touch the top
  const x = scale(0, 0.65, m.l, W - m.r), y = scale(0, top, H - m.b, m.t);
  for (let v = 0; v <= top; v += 500) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid-l" }, svg);
    el("text", { x: m.l - 8, y: y(v) + 5, "text-anchor": "end" }, svg).textContent = num(v);
  }
  const colW = x(0.05) - x(0);
  bins.forEach(b => el("rect", { x: x(b.lo) + 1.5, y: y(b.plans), width: colW - 3, height: y(0) - y(b.plans), fill: TEAL }, svg));
  // ## The typical-plan marker is drawn on top of the columns, with a surface-coloured outline so it stays visible over teal.
  el("line", { x1: x(s.median), x2: x(s.median), y1: m.t - 26, y2: y(0), stroke: "var(--panel)", "stroke-width": 7 }, svg);
  el("line", { x1: x(s.median), x2: x(s.median), y1: m.t - 26, y2: y(0), stroke: CORAL, "stroke-width": 3, "stroke-dasharray": "7 4" }, svg);
  el("text", { x: Math.min(x(s.median) + 8, W - 150), y: m.t - 20, class: "val", fill: CORAL }, svg).textContent = `Typical plan ${pct(s.median, 1)}`;
  bins.forEach(b => { if (colW >= 40 && b.plans > 0) el("text", { x: x(b.lo) + colW / 2, y: y(b.plans) - 6, "text-anchor": "middle", class: "val" }, svg).textContent = num(b.plans); });
  for (let v = 0; v <= 0.6; v += 0.1) el("text", { x: x(v), y: H - 28, "text-anchor": "middle" }, svg).textContent = pct(v) + (v > 0.59 ? "+" : "");
  el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, svg).textContent = "Share of claims denied (plan level)";
  table("spreadTable", `Number of plans by denial rate (${num(s.n)} plans with at least 1,000 claims)`, ["Denial rate", "Plans"],
    bins.map((b, i) => [i === n - 1 ? `${pct(b.lo)} or more` : `${pct(b.lo)} to under ${pct(b.hi)}`, num(b.plans)]));
}

// ## Section 4: share of internal appeals that were overturned, by year.
function appeals() {
  const a = DATA.appeals, lo = a.reduce((p, q) => q.rate < p.rate ? q : p), hi = a.reduce((p, q) => q.rate > p.rate ? q : p);
  $("appealsFinding").textContent = `Appeals often work: between ${pct(lo.rate)} and ${pct(hi.rate)} of internal appeals ended with the denial reversed, depending on the year.`;
  bars("appealBars", a.map(r => ({ label: `Data year ${r.data_year}`, v: r.rate, text: pct(r.rate) })), TEAL, 1);
  table("appealTable", "Internal appeals filed and overturned, by data year", ["Data year", "Appeals filed", "Overturned", "Share overturned"],
    a.map(r => [r.data_year, num(r.filed), num(r.over), pct(r.rate, 1)]));
}

// ## Build one model comparison table: name, what it is, typical miss with range and bar, R squared.
function modelTable(id, caption, rows) {
  const best = rows.reduce((p, q) => q.mae < p.mae ? q : p), max = Math.max(...rows.map(r => r.mae));
  $(id).innerHTML = `<caption>${caption}</caption><thead><tr><th scope="col">Model</th><th scope="col">What it is</th><th scope="col" class="n">Typical miss, in points (95% range)</th><th scope="col" class="n">R squared</th></tr></thead><tbody>` +
    rows.map(r => `<tr class="${r === best ? "best" : ""}"><th scope="row">${r.model}${r.kind === "Machine learning" ? "" : " <small>(guess)</small>"}${r === best ? '<span class="tag">lowest miss</span>' : ""}</th><td>${r.what}</td>` +
      `<td class="n"><span class="mini" aria-hidden="true"><i style="width:${r.mae / max * 100}%"></i></span>${r.mae.toFixed(2)} (${r.mae_ci[0].toFixed(2)} to ${r.mae_ci[1].toFixed(2)})</td><td class="n">${r.r2.toFixed(3)}</td></tr>`).join("") + "</tbody>";
}

// ## Section 5: which machine learning models were used, how they scored, and what it means in plain words.
function predict() {
  const A = DATA.unseen, B = DATA.forecast, v = DATA.versions;
  // ## Find one model row by name in a result table.
  const get = (t, name) => t.rows.find(r => r.model === name);
  $("predictFinding").textContent = "Not reliably. Plan details alone did no better than guessing the average, and the small gain from adding the insurer's previous-year rate is within the margin of error.";
  $("modelTerms").innerHTML = [["LightGBM", `Many small decision trees added one after another (gradient boosting). Version ${v.lightgbm}.`],
    ["XGBoost", `Another gradient-boosted trees library, a close cousin of LightGBM. Version ${v.xgboost}.`],
    ["Ridge regression", `A straight-line model with a penalty that keeps it simple (scikit-learn ${v.scikit_learn}). A useful check: if a simple model ties the complex ones, the extra complexity is not helping.`]]
    .map(r => `<dt>${r[0]}</dt><dd>${r[1]}</dd>`).join("");
  modelTable("modelA", `Test A: ${num(A.n_plans)} plans from ${A.n_insurers} insurers, data years 2020 to 2024`, A.rows);
  modelTable("modelB", `Test B: ${num(B.n_train)} plans for training (2021 and 2022), ${num(B.n_test)} plans for testing (2023 and 2024)`, B.rows);
  const a1 = get(A, "Overall average"), aL = get(A, "LightGBM"), b1 = get(B, "Overall average"), bL = get(B, "LightGBM"), bp = get(B, "Insurer's rate last year");
  $("predictBody").textContent = `In Test A the best learning model missed by ${Math.min(...A.rows.filter(r => r.kind === "Machine learning").map(r => r.mae)).toFixed(1)} points, while guessing the overall average missed by ${a1.mae.toFixed(1)}; the tree models (LightGBM ${aL.mae.toFixed(1)}) did worse. In Test B, LightGBM with the insurer's previous-year rate missed by ${bL.mae.toFixed(1)} points against ${b1.mae.toFixed(1)} for the overall average, a small gain, but the 95% ranges overlap a lot, so it may be noise. Simply repeating the insurer's previous-year rate was worse (${bp.mae.toFixed(1)}), because insurers' rates move a lot from year to year. Knowing only which insurer and year a plan belongs to describes about ${pct(DATA.issuer_year_share)} of the differences between plans in this data, but that is a description of the past, not a forecast. This does not prove prediction is impossible: tuned models, more years of data and more informative plan details may do better, but that was not tested here, and a practical predictor would most likely need claim-level data, which is private.`;
}

// ## Limits and cautions, with the real counts filled in.
function limits() {
  const c = DATA.counts;
  const items = [
    "<b>Totals, not individual claims.</b> The data has no procedure, diagnosis or patient details, so it cannot show which kinds of claims get denied. Real claim-level denial data is private, so it is not used here.",
    `<b>Not all records are usable.</b> ${num(c.plan_rows)} of ${num(c.medical_plan_records)} medical plan records have usable denial counts (the rest are hidden for small numbers or not reported). The yearly charts use ${num(c.issuer_rows)} insurer-year records.`,
    `<b>Narrow slice of coverage.</b> Only plans sold on HealthCare.gov-style exchanges in ${c.states} states. Not employer plans, Medicare or Medicaid.`,
    `<b>The reasons chart is partial.</b> Only ${num(c.reason_rows_used)} of ${num(c.reason_rows_total)} plans in the 2024 to 2026 releases have reason counts that add up to their denials, and "other reason" is the largest group. Earlier releases use a different reason list, so they are not mixed in.`,
    "<b>Years are approximate labels.</b> Data year is the CMS release year minus 2, as CMS describes on its data page. I did not find that stated inside the files themselves.",
    "<b>Counting changed.</b> From the 2024 release, in-network and out-of-network claims are reported separately and added together here. Small changes between years may reflect that.",
    "<b>Self-reported, not audited.</b> Insurers reported these numbers to CMS. Appeals are internal appeals counted at insurer level."];
  $("limitList").innerHTML = items.map(i => `<li>${i}</li>`).join("");
}

// ## Draw the size-dependent charts; called at load and whenever the window width changes.
function drawCharts() { trend(); spread(); }


// ## Light and dark theme switch. The button shows the icon and name of the mode that is on now; the choice is remembered.
function theme() {
  const b = $("themeBtn"), root = document.documentElement;
  // ## Update the visible name and the hidden instruction (the accessible name starts with the visible text).
  const label = () => {
    const dark = root.dataset.theme === "dark";
    $("themeLabel").textContent = dark ? "Dark mode" : "Light mode";
    $("themeHint").textContent = dark ? " is on. Activate to switch to light mode." : " is on. Activate to switch to dark mode.";
  };
  label();
  b.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* storage may be blocked; the choice then lasts for this visit only */ }
    label();
  });
}
// ## Keep scroll offsets in step with the fixed header height, and mark the page link for the section being read.
function headerAndNav() {
  const hdr = document.querySelector("header.site"), links = [...document.querySelectorAll("#nav a")];
  // ## Record the header height when it is fixed (0 when it scrolls away on small screens).
  const setH = () => document.documentElement.style.setProperty("--hdr", (getComputedStyle(hdr).position === "sticky" ? hdr.offsetHeight : 0) + "px");
  // ## Mark the last section whose top has passed just under the header.
  const mark = () => {
    const line = hdr.getBoundingClientRect().bottom + 40;
    let cur = links[0];
    links.forEach(a => { const s = $(a.getAttribute("href").slice(1)); if (s && s.getBoundingClientRect().top <= line) cur = a; });
    links.forEach(a => a === cur ? a.setAttribute("aria-current", "location") : a.removeAttribute("aria-current"));
  };
  setH(); mark();
  window.addEventListener("scroll", () => requestAnimationFrame(mark), { passive: true });
  window.addEventListener("resize", () => { setH(); mark(); });
}

theme(); glance(); reasons(); appeals(); predict(); limits(); drawCharts(); headerAndNav();
let rz; window.addEventListener("resize", () => { cancelAnimationFrame(rz); rz = requestAnimationFrame(drawCharts); });
