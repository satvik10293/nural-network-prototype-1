"use strict";
// NEUROGENESIS dashboard front end. Read-only: it only issues GET requests to the local server.
// Every number shown comes from the API, which reads result files; missing values render as "unavailable".

const POLL_MS = 3000;
let ST = null, RUN = null, CMP = null, lastKey = "";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const NA = '<span class="na">unavailable</span>';
const short = (s, n = 8) => (s ? esc(String(s).slice(0, n)) : NA);

function fmt(v, kind) {
  if (v === null || v === undefined) return NA;
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "string") return esc(v);
  if (typeof v !== "number") return `<code>${esc(JSON.stringify(v))}</code>`;
  switch (kind) {
    case "int": return String(Math.round(v));
    case "f3": return v.toFixed(3);
    case "f4": return v.toFixed(4);
    case "f5": return v.toFixed(5);
    case "sci": return v.toExponential(2);
    case "pct": return (100 * v).toFixed(1) + "%";
    default: return Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(3) : String(+v.toFixed(4));
  }
}
const dur = (s) => (s === null || s === undefined ? NA : s < 120 ? `${s.toFixed(0)} s` : s < 7200 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(2)} h`);
const chip = (t, cls) => `<span class="chip ${cls}">${esc(t)}</span>`;
const lifeChip = (l) => chip((l || "unknown").replace("_", " "), "l-" + (l || "none"));
function integrityHtml(i) {
  if (!i) return NA;
  if (i.ok) return chip("log complete", "l-completed");
  const bits = [];
  if (i.telemetry_failed_writes) bits.push(chip(`telemetry failure: ${i.telemetry_failed_writes} write(s) lost`, "l-telemetry_failure"));
  if (i.bad_lines) bits.push(chip(`corrupted log: ${i.bad_lines} unparseable line(s)`, "l-corrupted_log"));
  if (!i.rows_complete) bits.push(chip("rows.jsonl incomplete", "l-failed"));
  return bits.join(" ");
}
function filesHtml(e) {
  if (!e.files) return "";
  const lr = e.latest_run, lok = e.last_completed_run;
  const runLink = (id) => id ? `<a href="#/run/${encodeURIComponent(id)}">${esc(id)}</a>` : NA;
  return `<div class="kv small"><div>latest run</div><div>${lr ? `${runLink(lr.run_id)} ${lifeChip(lr.status)}` : NA}</div>
    <div>last completed run</div><div>${lok ? runLink(lok.run_id) : NA}</div>
    ${Object.values(e.files).map((f) => `<div>result ${esc(f.stage)}</div><div>${f.exists ? `${raw(f.path)} · produced by ${f.produced_by_run ? runLink(f.produced_by_run) : '<span class="na">no telemetry run recorded</span>'}${lr && f.produced_by_run && f.produced_by_run !== lr.run_id ? ` ${chip("not from the latest run", "c-inconclusive")}` : ""} · sha256 <span class="mono">${short(f.sha256, 12)}</span> ${f.matches_manifest === true ? '<span class="verified">✓ matches manifest</span>' : f.matches_manifest === false ? chip("does not match manifest", "c-fail") : '<span class="na">no recorded hash</span>'}${f.inputs && Object.keys(f.inputs).length ? `<br>consumed: ${Object.entries(f.inputs).map(([k, v]) => `${esc(k)} <span class="mono">${short(v.sha256, 12)}</span>`).join(", ")}` : ""}` : '<span class="na">not written</span>'}</div>`).join("")}</div>`;
}
function verdictHtml(v) {
  if (!v) return chip("no verdict yet", "c-none");
  const mark = v.verified ? '<span class="verified">✓ quoted from source</span>' : '<span class="unverified">UNVERIFIED quote</span>';
  return `${chip(v.text ?? "unavailable", "c-" + (v.category || "none"))} ${mark}`;
}
const raw = (rel, label) => `<a href="/raw/${encodeURI(rel)}" target="_blank" rel="noopener">${esc(label || rel)}</a>`;
const commit = (sha) => (sha && ST && ST.repository ? `<a class="mono" href="https://github.com/${esc(ST.repository)}/commit/${esc(sha)}" target="_blank" rel="noopener">${esc(sha.slice(0, 10))}</a>` : sha ? `<code>${esc(sha.slice(0, 10))}</code>` : NA);

async function api(path) {
  const r = await fetch(path, { method: "GET", cache: "no-store" });
  return r.json();
}

// ---------- charts (inline SVG, no external libraries) ----------
function scale(d0, d1, r0, r1) { return (v) => (d1 === d0 ? (r0 + r1) / 2 : r0 + ((v - d0) / (d1 - d0)) * (r1 - r0)); }
function ticks(a, b, n = 5) { const out = []; for (let i = 0; i <= n; i++) out.push(a + ((b - a) * i) / n); return out; }

function lineChart({ series, yMin = 0, yMax = 1, xLabel = "", yLabel = "", refs = [], w = 520, h = 220 }) {
  const pts = series.flatMap((s) => s.points);
  if (!pts.length) return `<p class="na">No measurements recorded yet.</p>`;
  const xs = pts.map((p) => p[0]); const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const L = 40, R = 10, T = 8, B = 28;
  const X = scale(x0, x1, L, w - R), Y = scale(yMin, yMax, h - B, T);
  let g = "";
  for (const t of ticks(yMin, yMax, 4)) g += `<line class="grid" x1="${L}" x2="${w - R}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${L - 4}" y="${Y(t) + 3}" text-anchor="end">${+t.toFixed(2)}</text>`;
  for (const t of ticks(x0, x1, 5)) g += `<text x="${X(t)}" y="${h - B + 12}" text-anchor="middle">${+t.toFixed(0)}</text>`;
  for (const r of refs) g += `<line class="ref" x1="${L}" x2="${w - R}" y1="${Y(r.y)}" y2="${Y(r.y)}"/><text x="${w - R}" y="${Y(r.y) - 3}" text-anchor="end">${esc(r.label)}</text>`;
  const lines = series.map((s) => `<polyline class="line s${s.cls % 6}" opacity="${s.opacity ?? 1}" points="${s.points.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}"><title>${esc(s.name)}</title></polyline>`).join("");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${esc(yLabel)} vs ${esc(xLabel)}">
    <line class="axis" x1="${L}" x2="${L}" y1="${T}" y2="${h - B}"/><line class="axis" x1="${L}" x2="${w - R}" y1="${h - B}" y2="${h - B}"/>${g}${lines}
    <text x="${(L + w - R) / 2}" y="${h - 3}" text-anchor="middle">${esc(xLabel)}</text>
    <text x="10" y="${(T + h - B) / 2}" text-anchor="middle" transform="rotate(-90 10 ${(T + h - B) / 2})">${esc(yLabel)}</text></svg>`;
}

function stripChart({ groups, yMin = 0, yMax = 1, yLabel = "", refs = [], w = 520, h = 220 }) {
  if (!groups.length || !groups.some((g) => g.values.length)) return `<p class="na">No measurements recorded yet.</p>`;
  const L = 40, R = 10, T = 8, B = 40;
  const band = (w - L - R) / groups.length, Y = scale(yMin, yMax, h - B, T);
  let g = "";
  for (const t of ticks(yMin, yMax, 4)) g += `<line class="grid" x1="${L}" x2="${w - R}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${L - 4}" y="${Y(t) + 3}" text-anchor="end">${+t.toFixed(2)}</text>`;
  for (const r of refs) g += `<line class="ref" x1="${L}" x2="${w - R}" y1="${Y(r.y)}" y2="${Y(r.y)}"/><text x="${w - R}" y="${Y(r.y) - 3}" text-anchor="end">${esc(r.label)}</text>`;
  groups.forEach((gr, i) => {
    const cx = L + band * (i + 0.5);
    gr.values.forEach((v, j) => {
      if (v === null || v === undefined || typeof v !== "number") return;
      const jitter = ((j * 37) % 17) / 17 - 0.5;
      g += `<circle class="s${i % 6}" cx="${(cx + jitter * band * 0.5).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="2.6" opacity=".8"><title>${esc(gr.name)}: ${v}</title></circle>`;
    });
    g += `<text x="${cx}" y="${h - B + 13}" text-anchor="middle">${esc(gr.name)}</text><text x="${cx}" y="${h - B + 25}" text-anchor="middle">n=${gr.values.filter((v) => typeof v === "number").length}</text>`;
  });
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${esc(yLabel)}"><line class="axis" x1="${L}" x2="${L}" y1="${T}" y2="${h - B}"/>${g}
    <text x="10" y="${(T + h - B) / 2}" text-anchor="middle" transform="rotate(-90 10 ${(T + h - B) / 2})">${esc(yLabel)}</text></svg>`;
}

function progressBar(frac, label) {
  if (frac === null || frac === undefined) return `<div>Progress: ${NA} <span class="muted small">(no job count recorded yet)</span></div>`;
  const w = 300;
  return `<svg class="pbar" viewBox="0 0 ${w} 14" preserveAspectRatio="none" role="img" aria-label="execution progress ${(100 * frac).toFixed(0)}%"><rect class="bar-bg" x="0" y="0" width="${w}" height="14" rx="3"/><rect class="bar-fg" x="0" y="0" width="${(w * Math.min(1, frac)).toFixed(1)}" height="14" rx="3"/></svg> <b>${(100 * frac).toFixed(1)}%</b> <span class="muted">${esc(label || "")}</span>`;
}

// ---------- views ----------
function renderMeta() {
  const g = ST.git || {};
  document.getElementById("meta").innerHTML = `
    <span>data: <b>${ST.mode === "fixture" ? "TEST FIXTURE" : "real results"}</b></span>
    <span>branch <b>${esc(g.branch || "?")}</b> @ ${commit(g.commit)}</span>
    <span>005 lock ${commit(ST.lock_commit)}</span>
    <span>updated <b>${esc(ST.generated_utc)}</b> · polling ${POLL_MS / 1000} s</span>`;
  document.getElementById("fixture-banner").hidden = ST.mode !== "fixture";
  document.getElementById("warnings").innerHTML = (ST.warnings || []).map((w) => `<div class="warn">${esc(w)}</div>`).join("");
}

const latestRun = (exp) => (ST.runs || []).find((r) => (exp.stages || []).includes(r.stage));

function renderOverview() {
  const o = ST.overview;
  const tiles = [["Experiments", o.total], ["Completed", o.completed], ["Running", o.running], ["Pending", o.pending], ["Blocked", o.blocked],
    ["Passed", o.passed], ["Failed", o.failed], ["Inconclusive", o.inconclusive], ["Iterate", o.iterate],
    ["Interrupted / failed runs", o.interrupted + o.failed_runs], ["Proposed / draft", o.proposed + o.draft]];
  const g5 = ST.experiments.filter((e) => e.group === "005");
  const pipe = g5.map((e) => {
    const r = latestRun(e);
    return `<div class="stage"><div class="id"><a href="#/exp/${encodeURIComponent(e.id)}">${esc(e.id.replace("005.", ""))}</a></div><div class="small">${esc(e.title)}</div>
      <div class="chips">${lifeChip(e.lifecycle)}${e.verdict ? chip(e.verdict.text || "", "c-" + e.verdict.category) : ""}</div>
      <div class="small muted">${esc(e.lifecycle_basis || "")}</div>${r && r.status === "running" ? progressBar(r.progress) : ""}</div>`;
  }).join('<div class="arrow">→</div>');
  const cards = ST.experiments.map(card).join("");
  return `<h2>Status overview</h2><div class="tiles">${tiles.map(([l, n]) => `<div class="tile"><div class="n">${n}</div><div class="l">${esc(l)}</div></div>`).join("")}</div>
    <p class="muted small">Counts come from the registered verdicts quoted below (lifecycle and verdict are separate axes). "Iterate" is neither pass nor fail.</p>
    <h2>Experiment 005 gated pipeline</h2><div class="pipeline">${pipe}</div>
    <h2>Experiments</h2><div class="grid">${cards}</div>`;
}

function card(e) {
  const r = latestRun(e);
  const ms = (e.metrics || []).slice(0, 4).map((m) => `<div>${esc(m.label)}</div><div class="mono">${fmt(m.value, m.fmt)}</div>`).join("");
  let live = "";
  if (r) {
    live = `<div class="kv small"><div>latest run</div><div><a href="#/run/${encodeURIComponent(r.run_id)}">${esc(r.stage)}</a> ${lifeChip(r.status)}${r.integrity && !r.integrity.ok ? " " + integrityHtml(r.integrity) : ""}</div>
      ${e.last_completed_run && e.last_completed_run.run_id !== r.run_id ? `<div>last completed</div><div><a href="#/run/${encodeURIComponent(e.last_completed_run.run_id)}">${esc(e.last_completed_run.stage)}</a></div>` : ""}
      <div>started</div><div>${esc(r.started_utc || "")}</div><div>elapsed</div><div>${dur(r.elapsed_s)}</div>
      <div>jobs</div><div>${r.jobs_done ?? NA} / ${r.jobs_total ?? NA}</div>
      <div>seeds with a completed job</div><div>${r.seeds_with_completed_job.length}${e.seeds ? " / " + (e.seeds === "dev" ? 5 : 20) : ""}</div>
      <div>errors</div><div class="${r.errors.length ? "err" : ""}">${r.errors.length}</div></div>${progressBar(r.progress)}`;
  }
  return `<div class="card"><div class="head"><h3><a href="#/exp/${encodeURIComponent(e.id)}">${esc(e.id)}</a> · ${esc(e.title)}</h3></div>
    <div class="chips">${lifeChip(e.lifecycle)} ${verdictHtml(e.verdict)}</div>
    <div class="obj">${esc(e.objective)}</div>${ms ? `<div class="kv small">${ms}</div>` : ""}${live}
    ${e.verdict_note ? `<div class="small muted">${esc(e.verdict_note)}</div>` : ""}</div>`;
}

function list(items) { return items && items.length ? `<ul>${items.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : `<p>${NA}</p>`; }

function renderExp(id) {
  const e = ST.experiments.find((x) => x.id === id);
  if (!e) return `<p>Unknown experiment ${esc(id)}.</p>`;
  const p = e.protocol || {};
  const runs = (ST.runs || []).filter((r) => (e.stages || []).includes(r.stage));
  const metrics = (e.metrics || []).map((m) => `<tr><td>${esc(m.label)}</td><td class="num">${fmt(m.value, m.fmt)}</td><td class="mono small">${raw(m.source.file)} <span class="muted">${esc(m.source.pointer)}</span></td></tr>`).join("");
  const checks = (e.verdict && e.verdict.checks || []).map((c) => `<li>${c.ok ? "✓" : "✗"} ${c.kind === "file" ? `${raw(c.file)} <code>${esc(c.pointer)}</code> = <code>${esc(JSON.stringify(c.value))}</code>` : `${raw(c.file)} contains “${esc(c.quote)}”`}</li>`).join("");
  const man = e.manifest_record;
  const runRows = runs.map((r) => `<tr><td><a href="#/run/${encodeURIComponent(r.run_id)}">${esc(r.run_id)}</a>${r.fixture ? " " + chip("FIXTURE", "c-fail") : ""}</td><td>${lifeChip(r.status)}</td><td>${esc(r.started_utc || "")}</td><td class="num">${r.jobs_done ?? "–"}/${r.jobs_total ?? "–"}</td><td>${commit(r.protocol.lock_commit)}</td><td class="mono">${short(r.protocol.config_sha256, 12)}</td></tr>`).join("");
  return `<p><a href="#/">← Overview</a></p><h2>${esc(e.id)} · ${esc(e.title)}</h2>
  <div class="cols">
    <div class="panel"><div class="ptitle">1. Objective and hypothesis</div><p>${esc(e.objective)}</p><p class="muted">${esc(e.hypothesis || "")}</p></div>
    <div class="panel"><div class="ptitle">2. Frozen protocol reference</div><div class="kv">
      <div>document</div><div>${p.doc ? raw(p.doc) : NA}${p.section ? " §" + esc(p.section) : ""}</div>
      ${p.lock_commit ? `<div>lock commit</div><div>${commit(p.lock_commit)}</div>` : `<div>freeze commit</div><div>${p.freeze_commit ? commit(p.freeze_commit) : '<span class="na">none (not frozen)</span>'}</div>`}
      <div>results document</div><div>${e.results_doc ? raw(e.results_doc) : NA}</div>
      <div>results commit</div><div>${e.results_commit ? commit(e.results_commit.sha) + " " + esc(e.results_commit.date) : NA}</div>
      <div>lifecycle</div><div>${lifeChip(e.lifecycle)} <span class="muted small">${esc(e.lifecycle_basis || "")}</span></div></div></div>
    <div class="panel"><div class="ptitle">3. Experimental conditions</div>${list(e.conditions)}</div>
    <div class="panel"><div class="ptitle">4. Control groups</div>${list(e.controls)}</div>
    <div class="panel"><div class="ptitle">5. Registered metrics</div>${list(e.registered_metrics)}</div>
    <div class="panel"><div class="ptitle">6. Acceptance and rejection criteria</div>${list(e.criteria)}</div>
  </div>
  <div class="panel sci"><div class="ptitle">7. Results (read from files)</div>
    ${metrics ? `<table><tr><th>measure</th><th>value</th><th>source</th></tr>${metrics}</table>` : ""}
    ${runs.length ? `<table><tr><th>run</th><th>status</th><th>started (UTC)</th><th>jobs</th><th>lock</th><th>CONFIG sha256</th></tr>${runRows}</table>` : e.stages ? `<p class="muted">No run of this gate exists.</p>` : ""}
    ${!metrics && !runs.length && !e.stages ? `<p>${NA}</p>` : ""}</div>
  <div class="panel"><div class="ptitle">8. Seed-by-seed breakdown</div>${e.stages ? (runs.length ? `<p>Per-seed rows are on each run page (job keys include the seed).</p>` : `<p>${NA}: not run.</p>`) : `<p class="muted">Per-seed records are in the result files: ${man && man.file ? raw(man.file, "manifest") : NA}${e.results_doc ? " · " + raw(e.results_doc, "results document") : ""}.</p>`}</div>
  <div class="panel stat"><div class="ptitle">9. Statistical analysis</div>${e.verdict && e.verdict.fields ? `<pre>${esc(JSON.stringify(e.verdict.fields, null, 1))}</pre>` : `<p class="muted">${esc(e.verdict_note || "See the results document.")}</p>`}</div>
  <div class="panel dec"><div class="ptitle">10. Registered decision</div><div>${verdictHtml(e.verdict)}</div>${checks ? `<ul class="small">${checks}</ul>` : ""}${e.verdict && e.verdict.source ? `<div class="small">source: ${raw(e.verdict.source)}</div>` : ""}</div>
  <div class="panel"><div class="ptitle">11. Files, logs and commits</div>
    ${filesHtml(e)}
    ${e.stage_files ? `<div class="kv small">${Object.entries(e.stage_files).map(([st, ok]) => `<div>stage ${esc(st)}</div><div>${ok ? raw("results/experiment_005/" + st + ".json") : `<span class="na">results/experiment_005/${esc(st)}.json: not written</span>`}</div>`).join("")}</div>` : ""}
    ${e.runs && e.runs.length ? `<p class="small">Run logs: ${e.runs.map((r) => (typeof r === "string" ? r : r.run_id)).map((id) => `<a href="#/run/${encodeURIComponent(id)}">${esc(id)}</a>`).join(", ")}</p>` : ""}
    ${man ? `<div class="kv small"><div>manifest</div><div>${man.available ? raw(man.file) : NA}</div><div>code commit at run</div><div>${commit(man.source && man.source.commit)}</div><div>seeds</div><div>${man.seeds ? esc(man.seeds.length + " (" + man.seeds[0] + "–" + man.seeds[man.seeds.length - 1] + ")") : NA}</div><div>runtime</div><div>${dur(man.runtime_seconds)}</div></div>` : ""}
    ${(e.plots || []).length ? `<div class="plots">${e.plots.map((pl) => pl.available ? `<a href="/raw/${encodeURI(pl.file)}" target="_blank" rel="noopener"><img src="/raw/${encodeURI(pl.file)}" alt="${esc(pl.file)}"></a>` : `<div class="na">${esc(pl.file)}: unavailable</div>`).join("")}</div>` : ""}
  </div>`;
}

function renderRuns() {
  const runs = ST.runs || [];
  if (!runs.length) return `<h2>Experiment 005 runs</h2><p>No Experiment 005 stage has been run${ST.mode === "real" ? " (no run logs in results/experiment_005/runs/)" : ""}. Runs appear here only when the approved CLI writes telemetry.</p>`;
  return `<h2>Experiment 005 runs</h2><table><tr><th>run</th><th>stage</th><th>status</th><th>basis</th><th>progress</th><th>started (UTC)</th><th>elapsed</th><th>errors</th></tr>
  ${runs.map((r) => `<tr><td><a href="#/run/${encodeURIComponent(r.run_id)}">${esc(r.run_id)}</a>${r.fixture ? " " + chip("FIXTURE", "c-fail") : ""}</td><td>${esc(r.stage)}</td><td>${lifeChip(r.status)}</td><td class="small muted">${esc(r.status_basis)}</td>
  <td class="num">${r.progress === null ? NA : (100 * r.progress).toFixed(1) + "% (" + r.jobs_done + "/" + r.jobs_total + ")"}</td><td>${esc(r.started_utc || "")}</td><td>${dur(r.elapsed_s)}</td><td class="num ${r.errors.length ? "err" : ""}">${r.errors.length}</td></tr>`).join("")}</table>`;
}

const LEARN = new Set(["g3_dev", "g3", "g5_dev", "g5"]);

function scientific(run) {
  const jobs = run.jobs || [];
  if (!jobs.length) return `<p class="na">No job has completed yet, so no measurement exists.</p>`;
  const S = (j) => j.summary || {};
  let charts = "";
  if (LEARN.has(run.stage)) {
    const arms = [...new Set(jobs.map((j) => S(j).arm))];
    const series = jobs.filter((j) => Array.isArray(S(j).curve)).map((j) => ({ name: `${S(j).arm} seed ${S(j).seed} η=${S(j).eta} σ=${S(j).sigma}`, cls: arms.indexOf(S(j).arm), opacity: 0.55, points: S(j).curve }));
    charts += `<div><h3>Learning curves (noise-free evaluation accuracy, one line per job)</h3>${lineChart({ series, xLabel: "training trial", yLabel: "accuracy", refs: [{ y: 0.25, label: "chance 0.25" }, { y: 0.9, label: "0.90" }] })}
      <div class="legend">${arms.map((a, i) => `<span><i class="s${i % 6}"></i>${esc(a)}</span>`).join("")}</div></div>`;
    const groups = arms.map((a) => ({ name: a, values: jobs.filter((j) => S(j).arm === a).map((j) => S(j).final_acc) }));
    charts += `<div><h3>Final accuracy per job, by arm</h3>${stripChart({ groups, yLabel: "final accuracy", refs: [{ y: 0.25, label: "chance" }, { y: 0.9, label: "0.90" }] })}</div>`;
  } else if (run.stage === "g2" || run.stage === "g2_planted") {
    const keys = [...new Set(jobs.map((j) => `${S(j).memory}:${S(j).level}`))];
    charts += `<div><h3>Held-out accuracy per seed (8 trials)</h3>${stripChart({ groups: keys.map((k) => ({ name: k, values: jobs.filter((j) => `${S(j).memory}:${S(j).level}` === k).map((j) => S(j).heldout_acc) })), yLabel: "held-out accuracy", refs: [{ y: 0.9, label: "PASS seed ≥ 0.9" }, { y: 0.5, label: "FAIL seed < 0.5" }] })}</div>`;
    charts += `<div><h3>Training accuracy per seed (12 trials)</h3>${stripChart({ groups: keys.map((k) => ({ name: k, values: jobs.filter((j) => `${S(j).memory}:${S(j).level}` === k).map((j) => S(j).train_acc) })), yLabel: "train accuracy", refs: [{ y: 0.9, label: "fit ≥ 0.9" }] })}</div>`;
  } else if (run.stage === "g4") {
    const keys = [...new Set(jobs.map((j) => `${S(j).memory} σ=${S(j).sigma}`))];
    charts += `<div><h3>Reward rate per seed</h3>${stripChart({ groups: keys.map((k) => ({ name: k, values: jobs.filter((j) => `${S(j).memory} σ=${S(j).sigma}` === k).map((j) => S(j).reward_rate) })), yLabel: "reward rate", refs: [{ y: 0.25, label: "chance" }] })}</div>`;
    const mi = jobs.map((j) => S(j).mi_minus_shuffle).filter((v) => typeof v === "number");
    charts += `<div><h3>MI(cue; choice) minus shuffle, bits</h3>${stripChart({ groups: keys.map((k) => ({ name: k, values: jobs.filter((j) => `${S(j).memory} σ=${S(j).sigma}` === k).map((j) => S(j).mi_minus_shuffle) })), yMin: Math.min(0, ...mi), yMax: Math.max(0.05, ...mi), yLabel: "bits" })}</div>`;
  }
  const cols = [...new Set(jobs.flatMap((j) => Object.keys(S(j)).filter((k) => !Array.isArray(S(j)[k]))))].slice(0, 12);
  const table = `<table><tr><th>job</th>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}<th>wall</th></tr>${jobs.map((j) => `<tr><td class="num">${j.idx}</td>${cols.map((c) => `<td class="num">${fmt(S(j)[c])}</td>`).join("")}<td class="num">${dur(j.wall_s)}</td></tr>`).join("")}</table>`;
  return `${charts ? `<div class="cols">${charts}</div>` : ""}<h3>Seed-by-seed records (job_done summaries)</h3><div class="scroll">${table}</div>`;
}

function renderRun() {
  const r = RUN;
  if (!r) return `<p>Loading run…</p>`;
  if (r.error) return `<p class="err">${esc(r.error)}</p>`;
  const hb = r.heartbeat || {};
  const inflight = r.in_flight.length ? `<table><tr><th>job</th><th>key</th><th>worker</th><th>running for</th></tr>${r.in_flight.map((j) => `<tr><td class="num">${j.idx}</td><td class="mono small">${esc(JSON.stringify(j.key))}</td><td class="num">${esc(j.worker_pid)}</td><td class="num">${dur(j.running_s)}</td></tr>`).join("")}</table>` : (r.status === "running" ? `<p class="muted">No job in flight.</p>` : `<p class="muted">No job in flight (run is ${esc(r.status)}).</p>`)
    + (r.unfinished && r.unfinished.length ? `<p class="small">Started but never finished (${r.unfinished.length}): ${r.unfinished.map((j) => `#${j.idx} <span class="mono">${esc(JSON.stringify(j.key))}</span>`).join(", ")}</p>` : "");
  const lc = r.last_completed;
  return `<p><a href="#/runs">← Runs</a></p><h2>Run ${esc(r.run_id)} ${r.fixture ? chip("TEST FIXTURE", "c-fail") : ""}</h2>
  <div class="panel exec"><div class="ptitle">Execution progress</div><div class="pnote">How far the computation has got. This is not evidence for or against the hypothesis.</div>
    <div class="kv"><div>status</div><div>${lifeChip(r.status)} <span class="muted small">${esc(r.status_basis)}</span></div>
    <div>stage</div><div>${esc(r.stage)}</div><div>phase</div><div>${r.phase ? esc(r.phase) : NA}</div>
    <div>started / ended (UTC)</div><div>${esc(r.started_utc || "")} / ${r.ended_utc ? esc(r.ended_utc) : NA}</div>
    <div>elapsed</div><div>${dur(r.elapsed_s)}</div><div>last event</div><div>${dur(r.last_event_age_s)} ago</div>
    <div>jobs completed</div><div>${r.jobs_done ?? NA} / ${r.jobs_total ?? NA}</div>
    <div>seeds with a completed job</div><div>${r.seeds_with_completed_job.length ? esc(r.seeds_with_completed_job.join(", ")) : NA}</div>
    <div>last completed job</div><div class="mono small">${lc ? esc(JSON.stringify(lc.key)) : NA}</div>
    <div>CPU of completed jobs</div><div>${dur(hb.cpu_s_done)}</div><div>main process peak RSS</div><div>${hb.main_peak_rss_mb != null ? hb.main_peak_rss_mb.toFixed(0) + " MB" : NA}</div>
    <div>load average</div><div>${hb.loadavg ? esc(hb.loadavg.map((x) => x.toFixed(2)).join(" ")) : NA}</div></div>
    <div>event-log integrity</div><div>${integrityHtml(r.integrity)}${r.integrity && r.integrity.final_status_source && r.integrity.final_status_source !== "run_end event" ? ` <span class="small muted">${esc(r.integrity.final_status_source)}</span>` : ""}</div></div>
    <div class="mt">${progressBar(r.progress, r.jobs_total ? `${r.jobs_done} of ${r.jobs_total} jobs` : "")}</div>${inflight}
    ${r.integrity && r.integrity.telemetry_errors && r.integrity.telemetry_errors.length ? `<p class="small err">Telemetry write failures (the computation is unaffected; the log is incomplete):</p><ul class="small">${r.integrity.telemetry_errors.map((t) => `<li>${esc(t.utc || "")} ${esc(t.target || "")} ${esc(t.kind || "")}: ${esc(t.error || "")}</li>`).join("")}</ul>` : ""}</div>
  <div class="panel sci"><div class="ptitle">Scientific measurements (recorded per job)</div><div class="pnote">Values copied from each job's result as it completed. Individual jobs are not decisions; only the registered analysis of the full stage is.</div>${scientific(r)}</div>
  <div class="panel stat"><div class="ptitle">Statistical analysis and confidence</div>${r.outcome ? `<pre>${esc(JSON.stringify(r.outcome, null, 1))}</pre>` : `<p class="muted">${NA}: written only when the stage completes (run_end).</p>`}</div>
  <div class="panel dec"><div class="ptitle">Final registered decision</div>${r.recorded_verdict ? verdictHtml({ ...r.recorded_verdict, verified: true }) + `<div class="small">quoted from ${raw(`results/experiment_005/runs/${r.run_id}/result.json`, "result.json")}</div>` : `<p>${NA}${r.status === "running" ? " (run in progress)" : r.status === "completed" ? "" : " (the run did not complete)"}</p>`}</div>
  ${r.errors.length || r.end_message ? `<div class="panel"><div class="ptitle err">Errors and warnings</div>${r.end_message ? `<p>run_end: <code>${esc(r.end_message)}</code></p>` : ""}${r.errors.map((e) => `<p><b>job ${esc(e.idx)}</b> <code>${esc(JSON.stringify(e.key))}</code> ${esc(e.error_type)}: ${esc(e.message)}</p><pre>${esc(e.traceback || "")}</pre>`).join("")}</div>` : ""}
  <div class="cols"><div class="panel"><div class="ptitle">Latest log events</div><pre>${esc(r.log.map((e) => `${e.utc || ""}  ${e.kind}${e.idx !== undefined ? " #" + e.idx : ""}${e.key ? " " + JSON.stringify(e.key) : ""}${e.status ? " status=" + e.status : ""}${e.name ? " " + e.name : ""}${e.message ? " " + e.message : ""}`).reverse().join("\n"))}</pre></div>
  <div class="panel"><div class="ptitle">Protocol identity and files</div><div class="kv small"><div>lock commit</div><div>${commit(r.protocol.lock_commit)}</div><div>CONFIG sha256</div><div class="mono">${short(r.protocol.config_sha256, 16)}</div>
    <div>code commit</div><div>${commit(r.protocol.source && r.protocol.source.commit)}${r.protocol.source && r.protocol.source.source_dirty ? " " + chip("dirty tree", "c-fail") : ""}</div><div>model hashes match</div><div>${fmt(r.protocol.model_hashes_match)}</div>
    <div>versions</div><div>Python ${esc(r.protocol.python || "?")}, NumPy ${esc(r.protocol.numpy || "?")}, cma ${esc(r.protocol.cma || "?")}</div><div>workers</div><div>${fmt(r.protocol.workers)}</div>
    <div>events</div><div>${r.n_events}${r.bad_lines ? ` <span class="err">(${r.bad_lines} unparseable lines skipped)</span>` : ""}</div>
    <div>preflight</div><div>${r.protocol.preflight ? esc(r.protocol.preflight) : NA}</div>
    <div>upstream inputs (as recorded at start)</div><div>${r.protocol.inputs == null ? NA : Object.keys(r.protocol.inputs).length ? Object.entries(r.protocol.inputs).map(([k, v]) => `${esc(k)}: ${raw(v.path)} <span class="mono">${short(v.sha256, 16)}</span>${v.produced_by_run ? ` (run ${esc(v.produced_by_run)})` : ""}`).join("<br>") : "none (this stage reads no earlier stage)"}</div>
    <div>result sha256</div><div class="mono">${r.result_sha256 ? short(r.result_sha256, 16) : NA}</div></div>
    <ul class="small">${r.files.map((f) => `<li>${raw(f)}</li>`).join("")}</ul></div></div>`;
}

function renderHistory() {
  const rows = [];
  for (const e of ST.experiments) {
    if (e.results_commit) rows.push({ t: e.results_commit.date, html: `<tr><td>${esc(e.results_commit.date)}</td><td><a href="#/exp/${encodeURIComponent(e.id)}">${esc(e.id)}</a></td><td>historical</td><td>${e.protocol && e.protocol.doc ? raw(e.protocol.doc, e.protocol.doc.replace("docs/", "")) : NA}</td><td>${commit(e.protocol && e.protocol.freeze_commit)}</td><td>${commit(e.manifest_record && e.manifest_record.source && e.manifest_record.source.commit)}</td><td class="num">${e.manifest_record && e.manifest_record.seeds ? e.manifest_record.seeds.length : NA}</td><td>${verdictHtml(e.verdict)}</td></tr>` });
  }
  for (const r of ST.runs || []) {
    rows.push({ t: r.started_utc || "", html: `<tr><td>${esc(r.started_utc || "")}</td><td><a href="#/run/${encodeURIComponent(r.run_id)}">005 · ${esc(r.stage)}</a>${r.fixture ? " " + chip("FIXTURE", "c-fail") : ""}</td><td>${lifeChip(r.status)}</td><td>prereg lock</td><td>${commit(r.protocol.lock_commit)}</td><td>${commit(r.protocol.source && r.protocol.source.commit)}</td><td class="mono small">cfg ${short(r.protocol.config_sha256, 10)}</td><td>${r.outcome ? "recorded (see run)" : NA}</td></tr>` });
  }
  rows.sort((a, b) => (a.t < b.t ? 1 : -1));
  return `<h2>Research history</h2><p class="muted small">Historical experiments: results commit date, protocol freeze commit and code commit from the manifest. Experiment 005 runs: one row per execution, identified by lock commit and CONFIG hash; reruns are kept, never overwritten.</p>
  <table><tr><th>time (UTC)</th><th>experiment / stage</th><th>status</th><th>protocol</th><th>freeze / lock</th><th>code commit</th><th>seeds / config</th><th>decision</th></tr>${rows.map((r) => r.html).join("")}</table>`;
}

function renderCompare(params) {
  const runs = ST.runs || [];
  if (runs.length < 2) return `<h2>Compare runs</h2><p>At least two Experiment 005 runs are needed. ${runs.length} exist.</p>`;
  const opt = (sel) => runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === sel ? "selected" : ""}>${esc(r.stage)} · ${esc(r.started_utc || "")} · ${esc(r.status)}${r.fixture ? " · FIXTURE" : ""}</option>`).join("");
  let body = `<p class="muted">Only runs of the same stage with the same lock commit and CONFIG hash can be compared.</p>`;
  if (CMP) {
    if (!CMP.comparable) body = `<div class="warn"><b>Not comparable.</b> ${esc(CMP.reasons.join("; "))}. The dashboard refuses to place these results side by side.</div>`;
    else {
      const ks = [...new Set(CMP.rows.flatMap((r) => Object.keys(r.a || {}).concat(Object.keys(r.b || {}))).filter((k) => !["curve", "restart_fbest", "restart_evals", "cpu_s"].includes(k)))].slice(0, 8);
      body = `<table><tr><th>job key</th>${ks.map((k) => `<th>${esc(k)} A</th><th>${esc(k)} B</th>`).join("")}</tr>${CMP.rows.map((r) => `<tr><td class="mono small">${esc(JSON.stringify(r.key))}</td>${ks.map((k) => `<td class="num">${fmt((r.a || {})[k])}</td><td class="num">${fmt((r.b || {})[k])}</td>`).join("")}</tr>`).join("")}</table>`;
    }
  }
  return `<h2>Compare runs</h2><div class="panel">A: <select id="cmp-a">${opt(params.a)}</select> &nbsp; B: <select id="cmp-b">${opt(params.b)}</select></div>${body}`;
}

// ---------- routing and polling ----------
function route() {
  const h = location.hash.replace(/^#\/?/, "");
  const [path, qs] = h.split("?");
  const parts = path.split("/").map(decodeURIComponent);
  const params = Object.fromEntries(new URLSearchParams(qs || ""));
  return { name: parts[0] || "overview", arg: parts[1], params };
}

async function refresh(force) {
  try {
    ST = await api("/api/state");
    const rt = route();
    if (rt.name === "run" && rt.arg) RUN = await api("/api/run?id=" + encodeURIComponent(rt.arg));
    if (rt.name === "compare" && rt.params.a && rt.params.b) CMP = await api(`/api/compare?a=${encodeURIComponent(rt.params.a)}&b=${encodeURIComponent(rt.params.b)}`);
    else CMP = null;
    const key = JSON.stringify([rt, { ...ST, generated_utc: 0, runs: (ST.runs || []).map((r) => ({ ...r, last_event_age_s: 0, elapsed_s: 0 })) }, RUN, CMP]);
    renderMeta();
    if (!force && key === lastKey) return;
    lastKey = key;
    render(rt);
  } catch (err) {
    document.getElementById("view").innerHTML = `<p class="err">Cannot reach the dashboard server: ${esc(err)}</p>`;
  }
}

function render(rt) {
  document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === (rt.name === "exp" ? "overview" : rt.name === "run" ? "runs" : rt.name)));
  const v = document.getElementById("view");
  v.innerHTML = rt.name === "exp" ? renderExp(rt.arg) : rt.name === "runs" ? renderRuns() : rt.name === "run" ? renderRun() : rt.name === "history" ? renderHistory() : rt.name === "compare" ? renderCompare(rt.params) : renderOverview();
  const a = document.getElementById("cmp-a"), b = document.getElementById("cmp-b");
  if (a && b) { const go = () => { location.hash = `#/compare?a=${encodeURIComponent(a.value)}&b=${encodeURIComponent(b.value)}`; }; a.onchange = go; b.onchange = go; }
}

function initTheme() {
  const saved = localStorage.getItem("ng-theme");
  const dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  document.getElementById("theme").onclick = () => {
    const d = document.documentElement.dataset.theme !== "dark";
    document.documentElement.dataset.theme = d ? "dark" : "light";
    localStorage.setItem("ng-theme", d ? "dark" : "light");
  };
}

window.addEventListener("hashchange", () => { RUN = null; refresh(true); });
window.addEventListener("DOMContentLoaded", () => { initTheme(); refresh(true); setInterval(() => refresh(false), POLL_MS); });
