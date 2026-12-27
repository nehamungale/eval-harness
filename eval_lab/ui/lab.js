const $ = (id) => document.getElementById(id);
const pct = (x) => x == null ? "n/a" : Math.round(x * 100) + "%";
const money = (x) => x == null ? "n/a" : "$" + x.toFixed(2);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
}[ch]));
const TABS = ["observe", "compare", "pipeline", "picked"];

function show(tab) {
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  TABS.forEach(id => { $(id).hidden = id !== tab; });
}
document.querySelectorAll("nav button").forEach(b => { b.onclick = () => { location.hash = b.dataset.tab; }; });
const fromHash = () => { const tab = location.hash.slice(1); show(TABS.includes(tab) ? tab : "observe"); };
addEventListener("hashchange", fromHash);
fromHash();

const top_ = (title, lead) => `<div class="top"><h1>${esc(title)}</h1><p>${lead}</p></div>`;
const table = (heads, rows, empty) => `<div class="scroll"><table><thead><tr>${heads.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows || `<tr><td colspan="${heads.length}" class="mute">${empty}</td></tr>`}</tbody></table></div>`;
// A pipeline spec names a model per stage; show them as a list, not one long string.
const agentName = (agent) => String(agent ?? "").startsWith("pipeline:")
  ? "Pipeline<small>" + agent.slice(9).split(",").map(esc).join("<br>") + "</small>" : esc(agent);
// The page's security policy blocks style attributes, so positions are set from data-left and data-width.
function place(root) {
  root.querySelectorAll("[data-left]").forEach(el => { el.style.left = el.dataset.left + "%"; });
  root.querySelectorAll("[data-width]").forEach(el => { el.style.width = el.dataset.width + "%"; });
}

async function load() {
  const [observe, picked, pipeline] = await Promise.all(
    ["/api/observe", "/api/picked", "/api/pipeline"].map(async url => (await fetch(url)).json()));
  $("project").textContent = observe.project || "";
  const last = (observe.history || []).at(-1);
  $("status").textContent = last ? (last.ok ? "Last check passed" : "Last check failed") : "No checks yet";
  $("pill").className = "pill" + (last ? (last.ok ? " ok" : " bad") : "");
  renderObserve(observe);
  renderCompare(picked);
  renderPipeline(pipeline);
  renderPicked(picked);
  place(document);
}

function renderObserve(data) {
  const runs = (data.runs || []).slice().reverse();
  const hist = (data.history || []).slice().reverse();
  const rows = runs.map(r => `<tr><td>${agentName(r.agent)}</td><td>${esc(r.arm)}</td><td class="num">${esc(pct(r.pair_consistency))}</td><td class="num">${esc(pct(r.accuracy))}</td><td class="num">${esc(r.n_items || 0)}</td><td><small>${esc(r.run_id)}</small></td></tr>`).join("");
  const regs = hist.map(h => `<tr><td><span class="chip ${h.ok ? "ok" : "bad"}">${h.ok ? "passed" : "failed"}</span></td><td class="num">${esc(pct(h.score))}</td><td class="num">${h.previous == null ? "—" : esc(pct(h.previous))}</td><td>${esc((h.failures || []).join("; "))}<small>${esc(h.run_id)}</small></td></tr>`).join("");
  $("observe").innerHTML = top_("Runs and checks", data.pinned ? "The chosen setup is what each check tests again." : "No setup has been chosen yet. Run <code>lab compare</code> to choose one.")
    + (data.pinned ? `<div class="card"><h2>Chosen setup</h2>${agentName(data.pinned.agent)}<p class="note">Workflow: ${esc(data.pinned.arm)}</p></div>` : "")
    + `<div class="card"><h2>Checks</h2>${table(["Result", "Score", "Before", "Details"], regs, "No checks yet. Run <code>lab check</code>.")}</div>`
    + `<div class="card"><h2>Runs</h2>${table(["Model", "Workflow", "Pair consistency", "Accuracy", "Cases", "Run"], rows, "No runs yet. Run <code>lab compare --offline</code>.")}</div>`;
}

function renderCompare(data) {
  const rows = (data.stage1 || []).map(r => `<div class="row"><div class="name">${esc(r.agent)}</div><div class="trk"><i data-left="${100 * (r.pair_consistency || 0)}"></i></div><div>${esc(pct(r.pair_consistency))}<small>${r.price == null ? "" : esc(money(r.price)) + " per million tokens, on average"}</small></div></div>`).join("");
  $("compare").innerHTML = top_("One model at a time", "How each model scored with a single prompt. The rule that picks the winner was written before the run.")
    + `<div class="card"><h2>Pair consistency</h2>${rows || `<p class="mute">Nothing here yet. Run <code>lab compare</code>. Pipelines are on the Pipeline page.</p>`}</div>`;
}

function renderPipeline(data) {
  const head = top_("Which model for which stage", "Each stage can use its own model. The mix is judged on the final answer, because one early mistake carries through.");
  if (!data.pick) {
    $("pipeline").innerHTML = head + `<div class="card"><p class="mute">No pipeline results yet. Add <code>pipeline.stages</code> to lab.yaml, then run <code>lab compare</code>.</p></div>`;
    return;
  }
  const { pick, best_single_model: single, metric, stages } = data;
  const faults = pick.first_fault || {};
  const perfect = Object.fromEntries((data.ceiling || []).map(c => [c.stage, c[metric]]));
  const stageRows = stages.map(s => {
    const right = (pick.by_stage || {})[s];
    const used = (pick.stage_usage || {})[s];
    const notes = [
      used ? `${(used.in + used.out).toLocaleString()} tokens` : "",
      perfect[s] == null ? "" : `if perfect, the final score would be ${pct(perfect[s])}`,
    ].filter(Boolean).join("; ");
    return `<div class="row"><div class="name">${esc(s)}<small>${esc(pick.models[s])}</small></div>
      ${right == null ? `<div class="mute">not scored</div>` : `<div class="trk"><i class="${faults[s] ? "bad" : ""}" data-left="${100 * right}"></i></div>`}
      <div>${right == null ? "" : esc(pct(right)) + " right "}<span class="chip ${faults[s] ? "bad" : "ok"}">${faults[s] ? `failed first in ${esc(faults[s])}` : "caused no failures"}</span><small>${esc(notes)}</small></div></div>`;
  }).join("");
  const chip = (c) => `<span class="chip ${c.status === "picked" ? "ok" : c.status === "clearly worse" ? "bad" : ""}">${esc(c.status)}</span>`;
  const mixes = data.combinations.map(c => `<tr class="${c.status === "picked" ? "picked" : ""}">${stages.map(s => `<td>${esc(c.models[s])}</td>`).join("")}<td class="num">${esc(pct(c[metric]))}</td><td class="num">${esc(money(c.cost_per_1000))}</td><td>${chip(c)}</td></tr>`).join("");
  $("pipeline").innerHTML = head + `<div class="card"><h2>Whole pipeline</h2><div class="reads">
      <div><b>${esc(pct(pick[metric]))}</b>picked mix, final answer</div>
      <div><b>${esc(money(pick.cost_per_1000))}</b>picked mix, per 1,000 cases</div>
      <div><b>${esc(pct(single[metric]))}</b>${esc(single.models[stages[0]])} for every stage</div>
      <div><b>${esc(money(single.cost_per_1000))}</b>the same, per 1,000 cases</div></div>
      <p class="note">Score: ${esc(metric.replaceAll("_", " "))}.${pick.outcome === "picked" ? "" : " " + esc(pick.outcome) + "."}</p></div>
    <div class="card"><h2>Stage by stage</h2>${stageRows}
      <p class="note">A later stage can score low only because it was handed a wrong input. "Failed first" counts where each wrong answer started.${faults["none flagged"] ? ` ${esc(faults["none flagged"])} wrong answers had no wrong stage flagged.` : ""}</p></div>
    <div class="card"><h2>Mixes tried</h2>${table([...stages, "Final answer", "Cost per 1,000", "Result"], mixes, "")}
      <p class="note">${esc(data.runs)} runs in total. Trying every mix would take ${esc(data.runs_if_every_mix)}.${data.spent ? ` New spending: ${esc(money(data.spent.dollars))}.` : ""}</p></div>`;
}

function renderPicked(data) {
  const head = top_("How it was picked", "Every model that was dropped, and the evidence for it.");
  if (!data.pick) {
    $("picked").innerHTML = head + `<div class="card"><p class="mute">Nothing here yet. Run <code>lab compare</code>. Pipelines are on the Pipeline page.</p></div>`;
    return;
  }
  const { pick, funnel = {}, spend = {} } = data;
  const drops = (funnel.drops || []).map(d => `<li><b>${esc(d.agent)}</b> left at stage ${esc(d.stage)}: ${esc(d.reason)}. Wins and losses against it: ${esc((d.evidence || {}).wins ?? "—")} and ${esc((d.evidence || {}).losses ?? "—")}. Tokens so far: ${esc(d.tokens_so_far ?? spend.tokens ?? 0)}</li>`).join("");
  const stage = (title, rows) => `<div class="stage"><b>${title}</b><br>${(rows || []).map(x => esc(x.agent) + (x.arm ? " / " + esc(x.arm) : "") + " " + esc(pct(x.pair_consistency))).join("<br>") || "—"}</div>`;
  const grid = (data.head_to_head || []).map(g => `<tr><td>${esc(g.a)} vs ${esc(g.b)}</td><td class="num">${esc(g.wins)}</td><td class="num">${esc(g.losses)}</td><td class="num">${esc(g.ties)}</td><td><span class="chip ${g.decided ? "ok" : ""}">${g.decided ? "decided" : "tied"}</span></td></tr>`).join("");
  const gens = ((data.summaries || {}).stage1 || []).map(s => `<tr><td>${esc(s.agent)}</td><td>${Object.entries(s.by_gen || {}).map(([k, v]) => esc(k) + " " + esc(pct(v))).join(", ")}</td></tr>`).join("");
  const share = spend.if_ran_everything ? Math.min(100, 100 * (spend.tokens || 0) / spend.if_ran_everything) : 0;
  $("picked").innerHTML = head + `<div class="card"><h2>${esc(pick.agent)}</h2>
      <p class="note">Workflow: ${esc(pick.arm)}. Outcome: ${esc(pick.outcome)}.</p>
      <div class="funnel">${stage("1. Harness check", funnel.stage0)}${stage("2. Every model, one prompt", funnel.stage1)}${stage("3. Finalists, with a plan", funnel.stage2)}</div>
      ${drops ? `<ul>${drops}</ul>` : `<p class="note">No model was dropped.</p>`}</div>
    <div class="card"><h2>Head to head</h2>${table(["Models", "Wins", "Losses", "Ties", "Gap"], grid, "—")}
      <p class="note">Only pairs where the two models differed count. A tie is a valid result.</p></div>
    <div class="card"><h2>By kind of trap</h2>${table(["Model", "Accuracy by kind"], gens, "—")}</div>
    <div class="card"><h2>Tokens</h2><div class="reads"><div><b>${esc((spend.tokens ?? 0).toLocaleString())}</b>used by this comparison</div><div><b>${esc((spend.if_ran_everything ?? 0).toLocaleString())}</b>if every model ran everything twice</div>${data.spent ? `<div><b>${esc(money(data.spent.dollars))}</b>new spending</div>` : ""}</div>
      <div class="bar"><span data-width="${share}"></span></div></div>`;
}

load().catch(err => { $("status").textContent = String(err); $("pill").className = "pill bad"; });
