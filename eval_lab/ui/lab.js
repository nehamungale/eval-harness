const $ = (id) => document.getElementById(id);
const pct = (x) => x == null ? "n/a" : Math.round(x * 100) + "%";
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
}[ch]));

document.querySelectorAll("nav button").forEach(btn => btn.onclick = () => {
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-selected", b === btn));
  ["observe","compare","pipeline","picked"].forEach(id => $(id).hidden = id !== btn.dataset.tab);
});

async function load() {
  const observe = await (await fetch("/api/observe")).json();
  const picked = await (await fetch("/api/picked")).json();
  renderPipeline(await (await fetch("/api/pipeline")).json());
  renderObserve(observe);
  renderCompare(picked);
  renderPicked(picked);
}

function renderObserve(data) {
  const runs = data.runs || [];
  const hist = data.history || [];
  const rows = runs.map(r => `<tr><td>${esc(r.run_id)}</td><td>${esc(r.agent)}</td><td>${esc(r.arm)}</td><td>${esc(pct(r.accuracy))}</td><td>${esc(pct(r.pair_consistency))}</td><td>${esc(r.n_items || 0)}</td></tr>`).join("");
  const regs = hist.map(h => `<tr><td>${esc(h.run_id)}</td><td>${esc(h.metric)}</td><td>${esc(pct(h.score))}</td><td>${h.previous == null ? "—" : esc(pct(h.previous))}</td><td class="${h.ok ? "ok" : "bad"}">${h.ok ? "ok" : esc((h.failures || []).join("; "))}</td></tr>`).join("");
  $("observe").innerHTML = `<div class="card"><h2>Runs and scores</h2>
    <p class="mute">Pinned: ${data.pinned ? (esc(data.pinned.agent) + " / " + esc(data.pinned.arm)) : "none yet"}</p>
    <table><thead><tr><th>Run</th><th>Agent</th><th>Arm</th><th>Accuracy</th><th>Pair consistency</th><th>Items</th></tr></thead><tbody>${rows || "<tr><td colspan=6>No runs yet. Use lab compare --offline.</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Regressions over time</h2>
    <table><thead><tr><th>Run</th><th>Metric</th><th>Score</th><th>Previous</th><th>Gate</th></tr></thead><tbody>${regs || "<tr><td colspan=5>No check runs yet.</td></tr>"}</tbody></table></div>`;
}

function renderCompare(data) {
  const s1 = data.stage1 || [];
  const rows = s1.map(r => `<tr><td>${esc(r.agent)}</td><td>${esc(pct(r.pair_consistency))}</td><td>${esc(r.price ?? "")}</td></tr>`).join("");
  $("compare").innerHTML = `<div class="card"><h2>Compare</h2>
    <p class="mute">Stage 1 direct scores. Winner is pinned by the rule written before the run.</p>
    <table><thead><tr><th>Agent</th><th>Pair consistency</th><th>Price</th></tr></thead><tbody>${rows || "<tr><td colspan=3>Run lab compare first.</td></tr>"}</tbody></table></div>`;
}

const money = (x) => x == null ? "n/a" : "$" + x.toFixed(2);

function renderPipeline(data) {
  if (!data.pick) {
    $("pipeline").innerHTML = `<div class="card"><h2>Pipeline</h2><p>No pipeline results yet. Add <code>pipeline.stages</code> to lab.yaml, then run <code>lab compare</code>.</p></div>`;
    return;
  }
  const { pick, best_single_model: single, metric, stages } = data;
  const wrong = Object.values(pick.first_fault || {}).reduce((a, b) => a + b, 0);
  const gains = Object.fromEntries((data.ceiling || []).map(c => [c.stage, c[metric]]));
  const stageRows = stages.map(s => `<tr><td>${esc(s)}</td><td>${esc(pick.models[s])}</td><td>${esc(pct((pick.by_stage || {})[s]))}</td><td>${esc((pick.first_fault || {})[s] || 0)}</td><td>${esc(gains[s] == null ? "—" : pct(gains[s]))}</td><td>${esc((pick.stage_tokens || {})[s] ?? "n/a")}</td></tr>`).join("");
  const unexplained = (pick.first_fault || {})["none flagged"];
  const mixes = data.combinations.map(c => `<tr class="${c.status === "picked" ? "picked" : ""}">${stages.map(s => `<td>${esc(c.models[s])}</td>`).join("")}<td>${esc(pct(c[metric]))}</td><td>${esc(money(c.cost_per_1000))}</td><td>${esc(c.status)}</td></tr>`).join("");
  $("pipeline").innerHTML = `<div class="card"><h2>Whole pipeline</h2>
    <div class="stats">
      <div><div class="mute">Picked mix, end to end</div><div class="big">${esc(pct(pick[metric]))}</div><div>${esc(money(pick.cost_per_1000))} per 1,000 cases</div></div>
      <div><div class="mute">Best single model: ${esc(single.models[stages[0]])}</div><div class="big">${esc(pct(single[metric]))}</div><div>${esc(money(single.cost_per_1000))} per 1,000 cases</div></div>
    </div>
    <p class="mute">Score: ${esc(metric.replaceAll("_", " "))}. ${pick.outcome === "picked" ? "" : esc(pick.outcome) + "."}</p></div>
    <div class="card"><h2>Stage by stage</h2>
    <p class="mute">A later stage can score low only because it was handed a wrong input. "Failed first" counts wrong answers by where the error started. This mix had ${esc(wrong)} wrong.</p>
    <div class="scroll"><table><thead><tr><th>Stage</th><th>Model</th><th>Right</th><th>Failed first</th><th>End to end if this were perfect</th><th>Tokens</th></tr></thead><tbody>${stageRows}</tbody></table></div>
    ${unexplained ? `<p>${esc(unexplained)} wrong answers had no wrong stage flagged.</p>` : ""}</div>
    <div class="card"><h2>Mixes tried</h2>
    <p class="mute">${esc(data.runs)} runs in total. Trying every mix would take ${esc(data.runs_if_every_mix)}.</p>
    <div class="scroll"><table><thead><tr>${stages.map(s => `<th>${esc(s)}</th>`).join("")}<th>End to end</th><th>Cost per 1,000</th><th>Result</th></tr></thead><tbody>${mixes}</tbody></table></div></div>`;
}

function renderPicked(data) {
  const funnel = data.funnel || {};
  const drops = (funnel.drops || []).map(d => `<li><b>${esc(d.agent)}</b> left at stage ${esc(d.stage)}: ${esc(d.reason)}. Evidence: wins/losses ${esc((d.evidence || {}).wins ?? "—")}/${esc((d.evidence || {}).losses ?? "—")}, margin ${esc((d.evidence || {}).margin ?? "—")}. Tokens so far: ${esc(d.tokens_so_far ?? data.spend?.tokens ?? 0)}</li>`).join("");
  const grid = (data.head_to_head || []).map(g => `<tr><td>${esc(g.a)} vs ${esc(g.b)}</td><td>${esc(g.wins)}</td><td>${esc(g.losses)}</td><td>${esc(g.ties)}</td><td>${g.decided ? "decided" : "tied"}</td></tr>`).join("");
  const spend = data.spend || {};
  const pick = data.pick || {};
  const gens = {};
  ((data.summaries || {}).stage1 || []).forEach(s => { gens[s.agent] = s.by_gen || {}; });
  const genRows = Object.entries(gens).map(([agent, by]) => `<tr><td>${esc(agent)}</td><td>${esc(Object.entries(by).map(([k, v]) => k + ": " + pct(v)).join(", "))}</td></tr>`).join("");
  $("picked").innerHTML = `<div class="card"><h2>How it was picked</h2>
    <p>Winner: <b>${esc(pick.agent || "—")}</b> / ${esc(pick.arm || "—")} (${esc(pick.outcome || "")})</p>
    <div class="funnel">
      <div class="stage"><b>Stage 0</b> scripted oracle and bait<br>${(funnel.stage0 || []).map(x => esc(x.agent) + " " + esc(pct(x.pair_consistency))).join(" · ") || "—"}</div>
      <div class="stage"><b>Stage 1</b> every candidate, direct<br>${(funnel.stage1 || []).map(x => esc(x.agent) + " " + esc(pct(x.pair_consistency))).join(" · ") || "—"}</div>
      <div class="stage"><b>Stage 2</b> finalists, plan arms<br>${(funnel.stage2 || []).map(x => esc(x.agent) + (x.arm ? " / " + esc(x.arm) : "") + " " + esc(pct(x.pair_consistency))).join(" · ") || "—"}</div>
    </div>
    <h3>Who left, and why</h3><ul>${drops || "<li>No drops recorded.</li>"}</ul></div>
    <div class="card"><h2>Head to head</h2>
    <p class="mute">Only pairs where the models differed. Tied is a valid outcome.</p>
    <table><thead><tr><th>Pairing</th><th>Wins</th><th>Losses</th><th>Ties</th><th>Gap</th></tr></thead><tbody>${grid || "<tr><td colspan=5>—</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Scores per generator / trap kind</h2>
    <table><thead><tr><th>Agent</th><th>By kind</th></tr></thead><tbody>${genRows || "<tr><td colspan=2>—</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Spend</h2>
    <p>Tokens this selection: <b>${esc(spend.tokens ?? 0)}</b>. If every candidate ran every arm twice: <b>${esc(spend.if_ran_everything ?? 0)}</b>.</p>
    <div class="bar"><span style="width:${spend.if_ran_everything ? Math.min(100, 100 * (spend.tokens || 0) / spend.if_ran_everything) : 0}%"></span></div></div>`;
}

load().catch(err => $("status").textContent = String(err));
