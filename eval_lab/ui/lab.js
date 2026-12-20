const $ = (id) => document.getElementById(id);
const pct = (x) => x == null ? "n/a" : Math.round(x * 100) + "%";
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
}[ch]));
const ci = (interval) => {
  if (!interval || interval.low == null || interval.high == null) return "";
  return " [" + pct(interval.low) + "–" + pct(interval.high) + "]";
};
const scoreCi = (score, interval) => pct(score) + ci(interval);
const cost = (row) => {
  const tokens = row.cost_tokens ?? ((row.tokens_in || 0) + (row.tokens_out || 0));
  const price = row.price;
  const bits = [];
  if (price != null && price !== "") bits.push("$" + price);
  bits.push(tokens + " tok");
  return bits.join(" · ");
};

document.querySelectorAll("nav button").forEach(btn => btn.onclick = () => {
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-selected", b === btn));
  ["observe","compare","picked"].forEach(id => $(id).hidden = id !== btn.dataset.tab);
});

async function load() {
  const observe = await (await fetch("/api/observe")).json();
  const picked = await (await fetch("/api/picked")).json();
  renderObserve(observe);
  renderCompare(picked);
  renderPicked(picked);
}

function renderObserve(data) {
  const runs = data.runs || [];
  const hist = data.history || [];
  const rows = runs.map(r => `<tr><td>${esc(r.run_id)}</td><td>${esc(r.agent)}</td><td>${esc(r.arm)}</td><td>${esc(pct(r.accuracy))}</td><td>${esc(scoreCi(r.pair_consistency, r.pair_consistency_ci))}</td><td>${esc(pct(r.both_correct))}</td><td>${esc(pct(r.relation_consistent))}</td><td>${esc(r.n_items || 0)}</td></tr>`).join("");
  const regs = hist.map(h => {
    const verdict = h.verdict || (h.ok ? "PASS" : "FAIL");
    const klass = verdict === "PASS" ? "ok" : (verdict === "INCONCLUSIVE" ? "mute" : "bad");
    const detail = verdict === "PASS" ? "PASS" : esc((h.failures || h.notes || []).join("; ") || verdict);
    return `<tr><td>${esc(h.run_id)}</td><td>${esc(h.metric)}</td><td>${esc(scoreCi(h.score, h.interval))}</td><td>${h.previous == null ? "—" : esc(pct(h.previous))}</td><td>${h.baseline == null ? "—" : esc(pct(h.baseline))}</td><td class="${klass}">${detail}</td></tr>`;
  }).join("");
  $("observe").innerHTML = `<div class="card"><h2>Runs and scores</h2>
    <p class="mute">Pinned: ${data.pinned ? (esc(data.pinned.agent) + " / " + esc(data.pinned.arm)) : "none yet"}</p>
    <table><thead><tr><th>Run</th><th>Agent</th><th>Arm</th><th>Accuracy</th><th>Pair consistency</th><th>Both correct</th><th>Relation consistent</th><th>Items</th></tr></thead><tbody>${rows || "<tr><td colspan=8>No runs yet. Use lab compare --offline.</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Regressions over time</h2>
    <p class="mute">Check verdicts compare against the score recorded at pinning time. Previous is shown for drift, and is not the gate.</p>
    <table><thead><tr><th>Run</th><th>Metric</th><th>Score</th><th>Previous</th><th>Pinned baseline</th><th>Gate</th></tr></thead><tbody>${regs || "<tr><td colspan=6>No check runs yet.</td></tr>"}</tbody></table></div>`;
}

function renderCompare(data) {
  const s1 = data.stage1 || [];
  const rows = s1.map(r => `<tr><td>${esc(r.agent)}</td><td>${esc(scoreCi(r.pair_consistency, r.pair_consistency_ci))}</td><td>${esc(cost(r))}</td></tr>`).join("");
  $("compare").innerHTML = `<div class="card"><h2>Compare</h2>
    <p class="mute">Stage 1 direct scores with Wilson intervals clustered by matter. Cost is list price and tokens next to pair consistency.</p>
    <table><thead><tr><th>Agent</th><th>Pair consistency</th><th>Cost</th></tr></thead><tbody>${rows || "<tr><td colspan=3>Run lab compare first.</td></tr>"}</tbody></table></div>`;
}

function renderPicked(data) {
  const funnel = data.funnel || {};
  const drops = (funnel.drops || []).map(d => `<li><b>${esc(d.agent)}</b> left at stage ${esc(d.stage)}: ${esc(d.reason)}. Evidence: wins/losses ${esc((d.evidence || {}).wins ?? "—")}/${esc((d.evidence || {}).losses ?? "—")}, p ${esc((d.evidence || {}).p_value ?? "—")}. Tokens so far: ${esc(d.tokens_so_far ?? data.spend?.tokens ?? 0)}</li>`).join("");
  const grid = (data.head_to_head || []).map(g => `<tr><td>${esc(g.a)} vs ${esc(g.b)}</td><td>${esc(g.wins)}</td><td>${esc(g.losses)}</td><td>${esc(g.ties)}</td><td>${esc(g.p_value == null ? "—" : Number(g.p_value).toFixed(3))}</td><td>${g.decided ? "decided" : "tied"}</td></tr>`).join("");
  const spend = data.spend || {};
  const pick = data.pick || {};
  const gens = {};
  ((data.summaries || {}).stage1 || []).forEach(s => { gens[s.agent] = s.by_gen || {}; });
  const genRows = Object.entries(gens).map(([agent, by]) => `<tr><td>${esc(agent)}</td><td>${esc(Object.entries(by).map(([k, v]) => k + ": " + pct(v)).join(", "))}</td></tr>`).join("");
  const confirm = data.confirmation || {};
  const confirmRows = (confirm.sets || []).map(s => `<tr><td>${esc(s.name)}</td><td>${s.skipped ? esc(s.reason || "skipped") : esc(scoreCi(s.pair_consistency, s.pair_consistency_ci))}</td></tr>`).join("");
  $("picked").innerHTML = `<div class="card"><h2>How it was picked</h2>
    <p>Winner: <b>${esc(pick.agent || "—")}</b> / ${esc(pick.arm || "—")} (${esc(pick.outcome || "")}) ${esc(scoreCi(pick.pair_consistency, pick.pair_consistency_ci))}</p>
    <div class="funnel">
      <div class="stage"><b>Stage 0</b> scripted oracle and bait<br>${(funnel.stage0 || []).map(x => esc(x.agent) + " " + esc(pct(x.pair_consistency))).join(" · ") || "—"}</div>
      <div class="stage"><b>Stage 1</b> every candidate, direct<br>${(funnel.stage1 || []).map(x => esc(x.agent) + " " + esc(scoreCi(x.pair_consistency, x.pair_consistency_ci))).join(" · ") || "—"}</div>
      <div class="stage"><b>Stage 2</b> finalists, plan arms<br>${(funnel.stage2 || []).map(x => esc(x.agent) + " " + esc(pct(x.pair_consistency))).join(" · ") || "—"}</div>
    </div>
    <h3>Who left, and why</h3><ul>${drops || "<li>No drops recorded.</li>"}</ul></div>
    <div class="card"><h2>Head to head</h2>
    <p class="mute">Paired test on discordant pairs, clustered by matter. Tied is a valid outcome.</p>
    <table><thead><tr><th>Pairing</th><th>Wins</th><th>Losses</th><th>Ties</th><th>p</th><th>Gap</th></tr></thead><tbody>${grid || "<tr><td colspan=6>—</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Scores per generator / trap kind</h2>
    <table><thead><tr><th>Agent</th><th>By kind</th></tr></thead><tbody>${genRows || "<tr><td colspan=2>—</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Confirmation sets</h2>
    <p class="mute">Held-out and fresh sets are scored after the pick. Selection never sees them.</p>
    <table><thead><tr><th>Set</th><th>Pair consistency</th></tr></thead><tbody>${confirmRows || "<tr><td colspan=2>No confirmation sets configured, or they were skipped.</td></tr>"}</tbody></table></div>
    <div class="card"><h2>Spend</h2>
    <p>Tokens this selection: <b>${esc(spend.tokens ?? 0)}</b>. If every candidate ran every arm twice: <b>${esc(spend.if_ran_everything ?? 0)}</b>.</p>
    <div class="bar"><span style="width:${spend.if_ran_everything ? Math.min(100, 100 * (spend.tokens || 0) / spend.if_ran_everything) : 0}%"></span></div></div>`;
}

load().catch(err => $("status").textContent = String(err));
