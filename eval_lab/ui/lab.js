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
const TABS = ["run", "runs", "analysis", "features", "observe", "compare", "pipeline", "picked"];
const onShow = {};  // run.js fills this in: what to load when a page opens

function show(tab) {
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  TABS.forEach(id => { $(id).hidden = id !== tab; });
  onShow[tab]?.();
}
document.querySelectorAll("nav button").forEach(b => { b.onclick = () => { location.hash = b.dataset.tab; }; });
const fromHash = () => {
  const button = document.querySelector(`nav button[data-tab="${CSS.escape(location.hash.slice(1))}"]`);
  show(button && !button.hidden ? button.dataset.tab : "run");
};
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

const Z2 = 1.96 ** 2;
// The likely range of the true score (95% Wilson interval), as legal-eval works it out.
function range([right, n]) {
  const p = right / n, mid = (p + Z2 / (2 * n)) / (1 + Z2 / n);
  const half = Math.sqrt(Z2 * (p * (1 - p) / n + Z2 / (4 * n * n))) / (1 + Z2 / n);
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}
const clears = (count, bar) => bar != null && count?.[1] > 0 && range(count)[0] >= bar;
function track(score, count, bar) {
  const kind = clears(count, bar) ? "clears" : "unsure";
  const [lo, hi] = count?.[1] ? range(count) : [score, score];
  return `<span class="trk"><i class="ax"></i><i class="ci ${kind}" data-left="${100 * lo}" data-width="${100 * (hi - lo)}"></i>${
    bar == null ? "" : `<i class="mark" data-left="${100 * bar}"></i>`}<i class="dot ${kind}" data-left="${100 * score}"></i></span>`;
}
// How much more evidence a score needs before its whole likely range can sit above the bar.
function verdict(count, bar, unit) {
  if (bar == null || !count?.[1]) return "";
  if (clears(count, bar)) return "Clears the bar";
  if (range(count)[1] < bar) return "Below the bar";
  const missing = bar < 1 ? Math.ceil(Z2 * bar / (1 - bar)) - count[1] : 0;
  if (missing > 0) return `Needs ${missing} more ${unit}`;
  return "Too close to the bar to be sure";
}
const legend = `<span class="legend"><i class="dot clears"></i>clears <i class="dot unsure"></i>below or unsure <i class="rng"></i>likely range <i class="mark"></i>bar</span>`;
const line = (name, score, count, bar, value) => `<div class="ln"><span>${esc(name)}</span>${track(score, count, bar)}<span class="vl">${value}</span></div>`;
const row = (name, under, middle, right, detail) => `<details class="fr"><summary><span><b>${esc(name)}</b><small>${under}</small></span>${middle}<span>${right}</span><span class="chev">›</span></summary><div class="fx">${detail}</div></details>`;
const more = (title, body) => `<details class="more card"><summary>${esc(title)}</summary>${body}</details>`;
const tally = (count) => count?.[1] ? `${count[0]}/${count[1]}` : "";

let checkPill = ["Loading", ""];
function pill(text, kind) {
  $("status").textContent = text;
  $("pill").className = "pill " + kind;
}

async function load() {
  const [observe, picked, pipeline] = await Promise.all(
    ["/api/observe", "/api/picked", "/api/pipeline"].map(async url => (await fetch(url)).json()));
  $("project").textContent = observe.project || "";
  const last = (observe.history || []).at(-1);
  checkPill = last ? (last.ok ? ["Last check passed", "ok"] : ["Last check failed", "bad"]) : ["No checks yet", ""];
  pill(...checkPill);
  // A project has either single models or a pipeline to show. Hide the pages with nothing on them.
  if (picked.pick || pipeline.pick) {
    const empty = { compare: !picked.pick, picked: !picked.pick, pipeline: !pipeline.pick };
    document.querySelectorAll("nav button").forEach(b => { b.hidden = !!empty[b.dataset.tab]; });
    fromHash();
  }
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
  const regs = hist.map(h => `<tr><td><span class="chip ${h.ok ? "ok" : "bad"}">${h.ok ? "passed" : "failed"}</span></td><td class="num">${esc(pct(h.score))}</td><td class="num">${h.previous == null ? "—" : esc(pct(h.previous))}</td><td class="num">${h.must_pass.length ? `${h.must_pass.filter(c => c.ok).length} of ${h.must_pass.length}` : "—"}</td><td>${esc((h.failures || []).join("; "))}${h.unsteady.length ? `<small>Right in some runs but not all: ${esc(h.unsteady.join(", "))}</small>` : ""}<small>${esc(h.run_id)}</small></td></tr>`).join("");
  const must = ((hist[0] || {}).must_pass || []).slice().sort((a, b) => a.ok - b.ok).map(c => `<tr><td><span class="chip ${c.ok ? "ok" : "bad"}">${c.ok ? "right" : "wrong"}</span></td><td>${esc(c.id)}</td><td>${esc(c.what_went_wrong || "—")}</td><td class="num">${esc(c.right_runs[0])} of ${esc(c.right_runs[1])} runs</td></tr>`).join("");
  $("observe").innerHTML = top_("Checks", data.pinned ? "The chosen setup is what each check tests again." : "No setup has been chosen yet. Run <code>lab compare</code> to choose one.")
    + (data.pinned ? `<div class="card"><h2>Chosen setup</h2>${agentName(data.pinned.agent)}<p class="note">Workflow: ${esc(data.pinned.arm)}</p></div>` : "")
    + `<div class="card"><h2>Checks</h2>${table(["Result", "Score", "Before", "Must-pass", "Details"], regs, "No checks yet. Run <code>lab check</code>.")}</div>`
    + (must.length ? `<div class="card"><h2>Must-pass cases, last check</h2>${table(["Result", "Case", "What went wrong before", "Right in"], must, "")}</div>` : "")
    + `${more(`Runs from the command line (${runs.length})`, table(["Model", "Workflow", "Pair consistency", "Accuracy", "Cases", "Run"], rows, "No runs yet. Run <code>lab compare --offline</code>."))}`;
}

function renderCompare(data) {
  const bar = data.bar;
  const prices = Object.fromEntries((data.stage1 || []).map(r => [r.agent, r.price]));
  const models = ((data.summaries || {}).stage1 || []).slice().sort((a, b) => (b.pair_consistency || 0) - (a.pair_consistency || 0));
  const rows = models.map(m => {
    const count = (m.counts || {}).final;
    const kinds = Object.entries(m.by_gen || {}).map(([kind, score]) => line(kind.replaceAll("_", " "), score, null, null, pct(score))).join("");
    return row(m.agent, prices[m.agent] ? `${esc(money(prices[m.agent]))} per million tokens, on average` : "free",
      track(m.pair_consistency || 0, count, bar),
      `${m.agent === data.pick.agent ? "<b>picked</b>" : `<span class="chip">not picked</span>`}<small>${esc(verdict(count, bar, "pairs"))}</small>`,
      `<p class="note">${esc(tally(count))} pairs right. Accuracy by kind of question:</p>${kinds}`);
  }).join("");
  const passing = models.filter(m => clears((m.counts || {}).final, bar)).length;
  $("compare").innerHTML = top_("Which model on its own", "How each model scored with a single prompt. The rule that picks the winner was written before the run.")
    + `<div class="card">${rows ? `<div class="fhead"><span>${bar == null ? "Pair consistency" : `<b>${passing} of ${models.length}</b> models clear the ${esc(pct(bar))} bar for pair consistency.`}</span>${legend}</div>${rows}` : `<p class="mute">Nothing here yet. Run <code>lab compare</code>.</p>`}</div>`;
}

function renderPipeline(data) {
  const head = top_("Which model for which stage", "Each stage can use its own model. The mix is judged on the final answer, because one early mistake carries through.");
  if (!data.pick) {
    $("pipeline").innerHTML = head + `<div class="card"><p class="mute">No pipeline results yet. Add <code>pipeline.stages</code> to lab.yaml, then run <code>lab compare</code>.</p></div>`;
    return;
  }
  const { pick, best_single_model: single, metric, stages, bar } = data;
  const unit = metric === "accuracy" ? "cases" : "pairs";
  const final = (mix) => (mix.counts || {}).final;
  const faults = pick.first_fault || {};
  const perfect = Object.fromEntries((data.ceiling || []).map(c => [c.stage, c[metric]]));
  const mixLine = (name, mix) => line(name, mix[metric], final(mix), bar, `${esc(tally(final(mix)) || pct(mix[metric]))} · ${esc(money(mix.cost_per_1000))}`);

  const singles = data.combinations.filter(c => new Set(Object.values(c.models)).size === 1);
  const whole = row("Whole pipeline", bar == null ? "final answer" : `final answer, bar ${esc(pct(bar))}`, track(pick[metric], final(pick), bar),
    `<b>${esc(pct(pick[metric]))} ${pick.outcome === "picked" ? "with the picked mix" : esc(pick.outcome)}</b><small>${esc(verdict(final(pick), bar, unit))}</small>`,
    `<p class="note">The picked mix against one model for everything. Score, then cost per 1,000 cases.</p>${mixLine("picked mix", pick)}${singles.map(c => mixLine(c.models[stages[0]] + " everywhere", c)).join("")}`);

  const stageRows = stages.map(s => {
    const right = (pick.by_stage || {})[s];
    const used = (pick.stage_usage || {})[s];
    // Combinations are sorted best first, so the first one with a model is that model's best.
    const best = {};
    data.combinations.forEach(c => { best[c.models[s]] ??= c; });
    return row(s, esc(pick.models[s]),
      right == null ? `<span class="mute">not scored</span>` : track(right, ((pick.counts || {}).stages || {})[s], null),
      `${faults[s] ? `<b>failed first in ${esc(faults[s])}</b>` : `<span class="chip">caused no failures</span>`}<small>${right == null ? "" : esc(pct(right)) + " right"}${used ? `, ${(used.in + used.out).toLocaleString()} tokens` : ""}</small>`,
      `<p class="note">The best final answer reached with each model at this stage.${perfect[s] == null ? "" : ` If this stage were perfect, the final score would be ${esc(pct(perfect[s]))}.`}</p>${
        Object.entries(best).map(([model, mix]) => mixLine(model, mix)).join("")}`);
  }).join("");

  const chip = (c) => `<span class="chip ${c.status === "picked" ? "ok" : ""}">${esc(c.status)}</span>`;
  const mixes = data.combinations.map(c => `<tr class="${c.status === "picked" ? "picked" : ""}">${stages.map(s => `<td>${esc(c.models[s])}</td>`).join("")}<td class="num">${esc(pct(c[metric]))}</td><td class="num">${esc(money(c.cost_per_1000))}</td><td>${chip(c)}</td></tr>`).join("");
  $("pipeline").innerHTML = head + `<div class="card"><div class="fhead"><span><b>${esc(money(pick.cost_per_1000))}</b> per 1,000 cases with the picked mix, <b>${esc(money(single.cost_per_1000))}</b> with ${esc(single.models[stages[0]])} everywhere.</span>${legend}</div>${whole}${stageRows}
      <p class="note">A later stage can score low only because it was handed a wrong input. "Failed first" counts where each wrong answer started.${faults["none flagged"] ? ` ${esc(faults["none flagged"])} wrong answers had no wrong stage flagged.` : ""}</p></div>`
    + more(`Mixes tried (${data.combinations.length})`, table([...stages, "Final answer", "Cost per 1,000", "Result"], mixes, "")
      + `<p class="note">${esc(data.runs)} runs in total. Trying every mix would take ${esc(data.runs_if_every_mix)}.${data.spent ? ` New spending: ${esc(money(data.spent.dollars))}.` : ""}</p>`);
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
  const share = spend.if_ran_everything ? Math.min(100, 100 * (spend.tokens || 0) / spend.if_ran_everything) : 0;
  $("picked").innerHTML = head + `<div class="card"><h2>${esc(pick.agent)}</h2>
      <p class="note">Workflow: ${esc(pick.arm)}. Outcome: ${esc(pick.outcome)}.</p>
      <div class="funnel">${stage("1. Harness check", funnel.stage0)}${stage("2. Every model, one prompt", funnel.stage1)}${stage("3. Finalists, with a plan", funnel.stage2)}</div>
      ${drops ? `<ul>${drops}</ul>` : `<p class="note">No model was dropped.</p>`}</div>`
    + more("Head to head", table(["Models", "Wins", "Losses", "Ties", "Gap"], grid, "—")
      + `<p class="note">Only pairs where the two models differed count. A tie is a valid result.</p>`)
    + more("Tokens and spending", `<div class="reads"><div><b>${esc((spend.tokens ?? 0).toLocaleString())}</b>used by this comparison</div><div><b>${esc((spend.if_ran_everything ?? 0).toLocaleString())}</b>if every model ran everything twice</div>${data.spent ? `<div><b>${esc(money(data.spent.dollars))}</b>new spending</div>` : ""}</div>
      <div class="bar"><span data-width="${share}"></span></div>`);
}

load().catch(err => pill(String(err), "bad"));
