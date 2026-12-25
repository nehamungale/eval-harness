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
