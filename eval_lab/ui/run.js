// Run, Runs, Analysis and Features. Shares its helpers with lab.js, which loads first.
{
const get = async (route, query = {}) => answer(await fetch(`/api/lab/${route}?${new URLSearchParams(query)}`));
const post = async (route, body) => answer(await fetch(`/api/lab/${route}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }));
async function answer(response) {
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || response.status), data);
  return data;
}
const share = (x) => x == null ? "–" : pct(x);
const span = (s) => s == null || !isFinite(s) ? "–" : s < 10 ? s.toFixed(1) + " s" : s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h";
const cash = (x) => x == null ? "no price set" : x === 0 ? "$0" : x < 0.1 ? "$" + x.toFixed(3) : "$" + x.toFixed(2);
const say = (value) => value == null ? "nothing" : typeof value === "object" ? JSON.stringify(value) : String(value);
const started = (id) => { const d = new Date(id.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d).*/, "$1-$2-$3T$4:$5:$6Z")); return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }); };
const fill = (id, html) => { $(id).innerHTML = html; place($(id)); };
const busy = () => job.status === "running" || job.status === "stopping";
const OUTCOMES = [["right", "right"], ["lucky", "right, not every source cited"], ["abstained", "abstained"], ["none", "no answer"], ["wrong", "wrong"], ["severe", "wrong, severe"]];

let models, sets = [], items = {}, job = { status: "idle" };
let shown = null;      // the run on the Run page: {mode: "live" | "replay", start, order, questions, events, ends, current, seq, t}
let pinned = null, replay = null, traceOpen = false, notice = "";

/* ---------- setup ---------- */
const chosenSet = () => sets.find(s => s.id === $("qset").value);
const setName = (id) => sets.find(s => s.id === id)?.name || (id.startsWith("mine/") ? `Your set: ${id.slice(5)}` : id);
const options = (list, value, label) => list.map(x => `<option value="${esc(value(x))}">${esc(label(x))}</option>`).join("");
const keep = (id, html) => { const was = $(id).value; $(id).innerHTML = html; if ([...$(id).options].some(o => o.value === was && !o.disabled)) $(id).value = was; };

async function loadSets(select) {
  const data = await get("sets");
  sets = data.sets;
  keep("qset", options(sets, s => s.id, s => `${s.name} · ${s.n} questions${s.shareable ? "" : " (private)"}`));
  if (select) $("qset").value = select;
  $("est").dataset.problem = data.problem ? `The questions that come with ${data.project} aren't available on this computer, so only the sample and your own sets are listed.` : "";
  $("est").title = data.problem || "";
}

function drawSetup() {
  const set = chosenSet();
  keep("arm", options(set.workflows, w => w.id, w => w.name));
  const local = models.local.filter(m => !m.cloud), hosted = models.local.filter(m => m.cloud);
  const group = (label, html) => html ? `<optgroup label="${label}">${html}</optgroup>` : "";
  keep("model", group("Test agents (instant, no model)", options(models.test[set.target], m => m.spec, m => m.label))
    + group("On this computer (Ollama)", options(local, m => m.spec, m => `${m.label} · ${m.gb} GB`) || `<option disabled>Ollama is not running</option>`)
    + group("Ollama cloud", options(hosted, m => m.spec, m => m.label))
    + group("Cloud", models.cloud.map(c => `<option value="cloud:${esc(c.provider)}" ${c.ready ? "" : "disabled"}>${esc(c.provider)}: ${c.ready ? "choose a model id" : `add ${esc(c.key)} to .env`}</option>`).join("")));
  const provider = models.cloud.find(c => $("model").value === `cloud:${c.provider}`);
  $("cloudBox").hidden = !provider;
  if (provider) $("cloudKnown").innerHTML = options(provider.known, x => x, x => x);
  estimate();
  draw();
}
function spec() {
  const value = $("model").value;
  if (!value.startsWith("cloud:")) return value;
  const id = $("cloudId").value.trim();
  return id && `${value.slice(6)}:${id}`;
}
async function estimate() {
  const set = chosenSet(), agent = spec(), notes = [];
  if (!agent) notes.push("Name a model id to see an estimate.");
  else if (!models.test[set.target].some(m => m.spec === agent)) {
    const e = await get("estimate", { agent, arm: $("arm").value, set: set.id });
    notes.push(e.secs == null ? "No past run to estimate from." : `About ${span(e.secs * set.n)}${e.dollars ? ` and ${cash(e.dollars * set.n)}` : ""}, from past runs.`);
    if (!agent.startsWith("ollama:")) {
      notes.push(e.limit == null ? "No spending limit is set: add budget.max_dollars to lab.yaml." : `Pauses at $${e.limit} (budget in lab.yaml).`);
      if (!e.priced) notes.push("This model has no price in lab.yaml, so its cost won't show.");
    }
    if ($("seed").value !== "0" && /^(openai|anthropic):/.test(agent)) notes.push("Claude and GPT models don't take a temperature, so a repeat is simply another run.");
  }
  notes.push($("est").dataset.problem);
  $("est").textContent = notes.filter(Boolean).join(" ");
}
for (const id of ["qset", "model", "arm", "seed", "cloudId"]) $(id).addEventListener("change", () => { notice = ""; drawSetup(); });

$("upGo").addEventListener("click", async () => {
  const file = $("upFile").files[0], name = $("upName").value.trim().toLowerCase();
  const complain = (text, problems = []) => { $("upMsg").innerHTML = `<p class="msg">${esc(text)}</p>${problems.length ? `<ul class="note">${problems.map(p => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}`; };
  if (!name || !file) return complain("Name the set and choose a file.");
  if (file.size > 3.5e6) return complain("That file is over 3.5 MB.");
  $("upGo").disabled = true;
  try {
    const saved = await post("upload", { name, text: await file.text(), shareable: $("upShare").checked });
    await loadSets(`mine/${saved.name}`);
    drawSetup();
    $("upMsg").innerHTML = `Saved <b>${saved.n}</b> questions as “${esc(saved.name)}”${saved.renamed_from ? `, because “${esc(saved.renamed_from)}” was taken` : ""}. It is now selected under Questions.`;
  } catch (err) { complain(err.message, err.problems); }
  $("upGo").disabled = false;
});

/* ---------- the run being shown ---------- */
const blank = (mode) => ({ mode, start: null, order: [], questions: {}, events: {}, ends: {}, current: null, seq: 0, t: 0 });
async function take(run, e) {
  run.seq = e.seq; run.t = e.t;
  if (e.type === "run_start") {
    run.start = e;
    // If the set has been removed, the run still shows, without the question text.
    items[e.qset] ??= await get("items", { set: e.qset }).catch(() => []);
    run.questions = Object.fromEntries(items[e.qset].map(i => [i.id, i]));
    run.order = items[e.qset].map(i => i.id);
  }
  if (!e.item) return;
  if (!run.order.includes(e.item)) run.order.push(e.item);
  if (e.type === "item_start") { run.current = e.item; run.events[e.item] = []; delete run.ends[e.item]; }
  (run.events[e.item] ??= []).push(e);
  if (e.type === "item_end") run.ends[e.item] = e;
}
const outcome = (e) => e.outcome === "right" ? (e.sound === false ? "lucky" : "right") : e.outcome === "wrong" ? (e.severity === "severe" ? "severe" : "wrong") : e.outcome === "abstained" ? "abstained" : "none";
function steps(id) {
  const state = {}, note = {};
  for (const e of shown?.events[id] || []) {
    if (e.type === "node") state[e.node] = e.to;
    if (e.type === "contract") {
      note[e.node] = e.ok ? (e.attempt > 1 ? "passed on retry" : "check passed") : e.legal?.[0] || e.format?.[0] || e.msg || "check failed";
      if (!e.ok && e.name === "stage answer") state[e.node] = "failed";
    }
  }
  return { state, note };
}

function drawFlow() {
  const workflow = shown?.start?.workflow || chosenSet()?.workflows.find(w => w.id === $("arm").value);
  const id = pinned || shown?.current;
  const { state, note } = steps(id);
  $("flowTitle").textContent = workflow?.name || "Workflow";
  $("flow").innerHTML = (workflow?.nodes || []).map((n, i) => {
    const s = state[n.id] || "", text = note[n.id] || { skipped: "skipped: an earlier step stopped", running: "working…" }[s] || "";
    return `${i ? `<span class="arrow" aria-hidden="true">→</span>` : ""}<div class="node ${esc(s)}" title="${esc(n.tip)}"><b>${esc(n.name)}</b><small>${esc(text)}</small>${
      n.inside ? `<ol>${n.inside.map(x => `<li>${esc(x)}</li>`).join("")}</ol>` : ""}</div>`;
  }).join("");
  drawFollow(id);
}
function traceRow(e) {
  const [what, body] = e.type === "llm"
    ? [`try ${e.attempt} · ${span((e.ms || 0) / 1000)}`, `model output${e.truncated ? " (cut off)" : ""}${e.parse_error ? " (not readable as JSON)" : ""}<pre>${esc(e.output && Object.keys(e.output).length ? JSON.stringify(e.output, null, 1) : e.raw)}</pre>`]
    : e.type === "contract" ? [e.name, e.ok ? "passed" : esc([...(e.legal || []), ...(e.format || [])].join("; ") || e.msg)]
    : e.type === "slips_dropped" ? ["slips", `dropped: ${esc(e.dropped)}`] : ["stopped", esc(e.reason || e.error)];
  return `<div class="ev"><span>${esc(e.node || "")}</span><span>${esc(what)}</span><div>${body}</div></div>`;
}
function drawFollow(id) {
  if (!id) { $("follow").innerHTML = `<p class="note">${shown ? "Waiting for the first question…" : "The steps light up as each question passes through them."}</p>`; return; }
  const q = shown.questions[id] || {}, end = shown.ends[id], events = shown.events[id] || [];
  const trace = events.filter(e => ["llm", "contract", "slips_dropped", "run_paused", "run_error"].includes(e.type));
  const result = end ? `Expected <b>${esc(say(end.expected))}</b>, got <b class="${end.correct ? "good" : "wrong"}">${esc(say(end.answer))}</b>: ${esc(OUTCOMES.find(([k]) => k === outcome(end))[1])}${end.tag && !end.correct ? ` <span class="mute">(${esc(end.tag)})</span>` : ""}`
    : `<span class="mute">${events.length ? "Working on it…" : "Not reached yet."}</span>`;
  $("follow").innerHTML = `<div class="meta"><span>${pinned ? "Following" : "Now"}: ${esc(id)}</span><span>${esc(q.feature_name || (q.gen || "").replaceAll("_", " "))}</span>${
      q.variant ? `<span title="${esc(q.edit || "")}">twin ${esc(q.variant)}</span>` : ""}${pinned ? `<button class="link" id="unpin">${shown.mode === "live" ? "follow live" : "follow the replay"}</button>` : ""}</div>
    <div class="q">${esc(say(q.question ?? ""))}</div>${q.context ? `<div class="context">${esc(q.context)}</div>` : ""}<div>${result}</div>
    ${end && !end.correct ? `<div class="add"><button class="link" data-add="${esc(id)}" data-set="${esc(shown.start.qset)}" title="Copies this question into a set you can rerun after every fix.">Add to regressions set</button></div>` : ""}
    <details class="trace" ${traceOpen ? "open" : ""}><summary>Full step trace (${trace.filter(e => e.type === "llm").length} model calls)</summary>${trace.map(traceRow).join("") || `<p class="note">No model calls recorded.</p>`}</details>`;
  $("follow").querySelector(".trace").addEventListener("toggle", e => { traceOpen = e.target.open; });
}
function drawReads() {
  const ends = Object.values(shown?.ends || {}), done = ends.length, total = shown?.start?.n_items ?? chosenSet()?.n ?? 0;
  const pairs = Object.values(Object.groupBy ? Object.groupBy(ends, e => e.pair) : ends.reduce((all, e) => ((all[e.pair] ??= []).push(e), all), {})).filter(p => p.length === 2);
  const both = pairs.filter(p => p.every(e => e.correct)).length, right = ends.filter(e => e.correct).length;
  const each = done ? shown.t / done : null;
  const tile = (value, label, tip = "") => `<div title="${esc(tip)}"><b>${esc(value)}</b>${esc(label)}</div>`;
  $("reads").innerHTML = tile(shown ? `${done} / ${total}` : `– / ${total}`, "Questions finished")
    + (pairs.length ? tile(share(both / pairs.length), `Twin consistency, ${pairs.length} pairs`, "Pairs of near-identical questions where both answers are right.") : "")
    + tile(done ? share(right / done) : "–", "Accuracy so far")
    + tile(span(each), "Per question") + tile(!shown ? "–" : done >= total ? "done" : span(each == null ? null : each * (total - done)), "Time left")
    + (ends.some(e => typeof e.sound === "boolean") ? tile(`${ends.filter(e => e.sound).length} / ${done}`, "Sound", "Right, with every deciding source cited.") : "");
  const count = Object.fromEntries(OUTCOMES.map(([k]) => [k, ends.filter(e => outcome(e) === k).length]));
  fill("outcomes", OUTCOMES.filter(([k]) => count[k]).map(([k]) => `<span class="c-${k}" data-width="${100 * count[k] / Math.max(total, 1)}"></span>`).join(""));
  $("key").innerHTML = OUTCOMES.filter(([k]) => k !== "lucky" || count.lucky).map(([k, label]) => `<span><i class="c-${k}"></i>${label} <b>${count[k]}</b></span>`).join("");
  $("strip").innerHTML = (shown?.order || []).map(id => {
    const end = shown.ends[id];
    return `<button data-id="${esc(id)}" class="${end ? "c-" + outcome(end) : ""} ${id === shown.current && !end ? "cur" : ""} ${id === pinned ? "pin" : ""}" title="${esc(id)}${end ? ": " + esc(end.outcome) : ""}" aria-label="${esc(id)}${end ? ", " + esc(end.outcome) : ""}"></button>`;
  }).join("");
  $("stripNote").hidden = !shown;
}
function drawButtons() {
  const replaying = shown?.mode === "replay", go = $("go");
  $("setup").hidden = $("uploadBox").hidden = !!shown;
  $("exit").hidden = !shown || (busy() && !replaying);
  $("stopAfter").hidden = !(job.status === "running" && !job.stop_after && !replaying);
  $("speed").hidden = !replaying;
  go.disabled = !replaying && (job.status === "stopping" || (job.status === "running" && !!job.stop_after));
  go.hidden = shown?.mode === "live" && ["done", "already"].includes(job.status);
  go.textContent = replaying ? (replay.done ? "Replay again" : replay.paused ? "Resume replay" : "Pause replay")
    : job.status === "stopping" ? "Stopping…" : job.status === "running" ? (job.stop_after ? "Stopping after this question…" : "Pause")
    : shown && ["paused", "failed"].includes(job.status) ? "Resume" : "Run";
  if (busy()) pill(job.status === "stopping" ? "Stopping…" : `Running ${job.agent}`, "run");
  else if (replaying) pill(replay.done ? "Replay finished" : replay.paused ? "Replay paused" : "Replaying", replay.done ? "ok" : "run");
  else if (shown) pill(...({ paused: ["Paused", ""], failed: ["Failed", "bad"] }[job.status] || ["Done", "ok"]));
  else pill(...checkPill);
  $("msg").textContent = notice || (shown?.mode === "live" && !busy() ? job.message : "");
  const st = shown?.start;
  $("runTitle").textContent = st ? st.agent : shown ? "Starting…" : "Run a model through the eval";
  $("runSub").textContent = st ? `${replaying ? "Replay" : busy() ? "Live" : { paused: "Paused", failed: "Failed" }[job.status] || "Finished"}: ${setName(st.qset)}, ${st.workflow.name}, ${st.sampling.seed ? `repeat ${st.sampling.seed}` : "reference"}`
    : shown ? "" : "Pick the questions, a model and a workflow, then press Run. You can stop at any time and carry on later.";
}
const draw = () => { drawFlow(); drawReads(); drawButtons(); };

/* ---------- live ---------- */
let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const before = JSON.stringify(job);
    job = await get("job");
    let changed = JSON.stringify(job) !== before;
    if (busy() && !shown) { shown = blank("live"); changed = true; }
    if (shown?.mode === "live" && job.run_id) {
      const run = shown;
      const events = await get("events", { run: job.run_id, after: run.seq });
      for (const e of events) await take(run, e);
      changed ||= events.length > 0;
    }
    if (notice.startsWith("Lost the lab")) { notice = ""; changed = true; }
    if (changed) { draw(); if (!busy() && !$("runs").hidden) drawRuns(); }
  } catch (err) { notice = `Lost the lab server: ${err.message}`; drawButtons(); }
  polling = false;
}
async function start(body) {
  notice = "";
  try {
    job = await post("run", body);
    if (replay) replay.stop = true;
    shown = blank("live"); pinned = null;
    location.hash = "run";
  } catch (err) { notice = err.message; location.hash = "run"; }
  draw();
}
async function stop(now) {
  try { job = await post("stop", { now }); } catch (err) { notice = err.message; }
  draw();
}
$("go").addEventListener("click", () => {
  if (shown?.mode === "replay") { if (replay.done) startReplay(replay.id); else { replay.paused = !replay.paused; drawButtons(); } return; }
  if (job.status === "running") return stop(true);
  if (shown && job.run_id) return start({ resume: job.run_id });
  if (!spec()) { notice = "Name a model id first."; return drawButtons(); }
  start({ agent: spec(), arm: $("arm").value, qset: $("qset").value, seed: +$("seed").value });
});
$("stopAfter").addEventListener("click", () => stop(false));
$("exit").addEventListener("click", () => { if (replay) replay.stop = true; shown = pinned = replay = null; notice = ""; drawSetup(); });
$("strip").addEventListener("click", e => { const id = e.target.dataset.id; if (id) { pinned = pinned === id ? null : id; draw(); } });
$("follow").addEventListener("click", e => { if (e.target.id === "unpin") { pinned = null; draw(); } });
document.addEventListener("click", async e => {
  const button = e.target.closest("button[data-add]");
  if (!button) return;
  let text;
  try { const saved = await post("add", { item: button.dataset.add, qset: button.dataset.set }); text = `Added. “${saved.name}” now has ${saved.n}.`; await loadSets(); delete items[`mine/${saved.name}`]; }
  catch (err) { text = err.message === "already in that set" ? "Already in the regressions set." : err.message; }
  button.replaceWith(Object.assign(document.createElement("span"), { className: "note", textContent: text }));
});

/* ---------- replay ---------- */
async function startReplay(id) {
  if (busy()) { notice = "A run is going. Replay when it ends."; location.hash = "run"; return drawButtons(); }
  if (replay) replay.stop = true;
  const events = await get("events", { run: id });
  const run = blank("replay"), me = { id, paused: false, done: false, stop: false };
  await take(run, events[0]);
  shown = run; replay = me; pinned = null; notice = "";
  location.hash = "run"; draw();
  let next = 1, clock = 0, last = performance.now();
  const tick = async () => {
    if (me.stop) return;
    const now = performance.now();
    if (!me.paused) {
      clock += (now - last) / 1000 * +$("speed").value;
      const from = next;
      while (next < events.length && events[next].t <= clock) await take(run, events[next++]);
      me.done = next >= events.length;
      if (next > from && !me.stop) draw();
    }
    last = now;
    if (!me.done) setTimeout(tick, 60);
  };
  tick();
}

/* ---------- runs ---------- */
const openAgents = new Set();
let ticked = [], board = null;
const kindOf = (r) => r.test ? "test agent" : r.seed ? `repeat ${r.seed}` : "reference";
const headline = (r) => r.twin ?? r.accuracy;
function leaderboard(runs) {
  const real = runs.filter(r => !r.test && r.status === "finished"), refs = real.filter(r => !r.seed);
  const ids = [...new Set(refs.map(r => r.qset))];
  if (!ids.length) return `<p class="mute">No finished reference runs of a real model yet.</p>`;
  if (!ids.includes(board)) board = ids[0];
  const here = refs.filter(r => r.qset === board), arms = [...new Map(here.map(r => [r.arm, r.workflow]))];
  const rows = [...new Set(here.map(r => r.agent))].map(agent => `<tr><td>${esc(agent)}</td>${arms.map(([arm]) => {
    const r = here.find(x => x.agent === agent && x.arm === arm);
    if (!r) return `<td class="mute">not run</td>`;
    const again = real.filter(x => x.agent === agent && x.arm === arm && x.qset === board && x.seed).map(x => share(headline(x)));
    return `<td><span class="lead">${share(headline(r))}</span><small>${r.twin == null ? "accuracy" : "twin consistency"}, ${r.outcomes.right} of ${r.n_items} right${again.length ? `, repeats ${again.join(", ")}` : ""}</small></td>`;
  }).join("")}</tr>`).join("");
  return `<p><select class="pick" id="board" aria-label="Question set">${options(ids, x => x, setName)}</select></p>${table(["Model", ...arms.map(a => a[1])], rows, "")}`;
}
async function drawRuns() {
  const runs = await get("runs");
  const groups = new Map();
  runs.forEach(r => groups.set(r.agent, [...(groups.get(r.agent) || []), r]));
  const rows = [...groups].flatMap(([agent, list]) => list.map((r, i) => {
    const open = openAgents.has(agent), o = r.outcomes;
    return `<tr class="${i ? "sub" : ""}" ${i && !open ? "hidden" : ""}><td class="nowrap"><input type="checkbox" class="cmp" data-tick="${esc(r.run_id)}" aria-label="Compare this run" ${ticked.includes(r.run_id) ? "checked" : ""}> ${esc(started(r.run_id))}</td>
      <td>${esc(agent)}${!i && list.length > 1 ? ` <button class="link" data-group="${esc(agent)}" aria-expanded="${open}">${open ? "hide" : `${list.length - 1} more`}</button>` : ""}</td>
      <td>${esc(setName(r.qset))}<small>${esc(r.workflow)}</small></td><td><span class="chip ${kindOf(r) === "reference" ? "ok" : ""}">${esc(kindOf(r))}</span></td>
      <td class="num">${r.done}/${r.n_items}${r.status === "finished" ? "" : ` ${esc(r.status)}`}</td><td class="num">${share(r.twin)}</td><td class="num">${share(r.accuracy)}</td>
      <td class="num">${o.abstained} · ${o["no answer"]} · ${o.wrong}</td>
      <td class="nowrap">${r.status === "running" ? `<button class="ghost" data-watch>Watch</button>` : `<button class="ghost" data-replay="${esc(r.run_id)}">Replay</button>`}${r.status === "stopped" ? ` <button class="ghost" data-resume="${esc(r.run_id)}">Resume</button>` : ""}</td></tr>`;
  })).join("");
  fill("runs", top_("Runs", "Every run started from this page. Replay any of them, resume one that stopped, or tick two to compare.")
    + `<div class="card"><h2>Leaderboard</h2>${leaderboard(runs)}</div><div class="card" id="versus" hidden></div>
    <div class="card"><h2>All runs</h2>${table(["Started", "Model", "Questions", "Kind", "Progress", "Twins", "Accuracy", "Abstained · none · wrong", ""], rows, "No runs yet. Start one on the Run page.")}</div>`);
  if ($("board")) $("board").value = board;
  drawVersus(runs);
}
async function drawVersus(runs) {
  ticked = ticked.filter(id => runs.some(r => r.run_id === id));
  $("versus").hidden = !ticked.length;
  if (ticked.length < 2) { $("versus").innerHTML = `<p class="note">Tick one more run to compare.</p>`; return; }
  const [a, b] = ticked.map(id => runs.find(r => r.run_id === id)).sort((x, y) => x.run_id < y.run_id ? -1 : 1);
  const d = await get("compare", { a: a.run_id, b: b.run_id });
  const name = (r) => `<b>${esc(r.agent)}</b>, ${esc(r.workflow)}, ${esc(kindOf(r))}`;
  const column = (kind, title, add) => {
    const list = d.rows.filter(r => r.kind === kind);
    return `<div><h3>${title}: ${list.length}</h3>${list.map(r => `<details><summary>${esc(r.item)}${(r.b.severity || r.a.severity) === "severe" ? ` <span class="chip bad">severe</span>` : ""}</summary><p class="note">${esc(say(r.question ?? ""))}</p>
      <p class="note">Expected ${esc(say(r.expected))}. A said ${esc(say(r.a.answer))}, B said ${esc(say(r.b.answer))}.</p>${add ? `<button class="link" data-add="${esc(r.item)}" data-set="${esc(d.qset)}">Add to regressions set</button>` : ""}</details>`).join("") || `<p class="note">None.</p>`}</div>`;
  };
  $("versus").innerHTML = `<h2>Compare A and B</h2><p class="note">A: ${name(a)}. B: ${name(b)}. Changed: ${d.changed.length ? esc(d.changed.join(", ")) : "nothing, this is a rerun"}.${d.only_one ? ` ${d.only_one} questions are in only one of them and left out.` : ""}</p>${
    d.rows.length ? `<div class="cols">${column("fixed", "Fixed", false)}${column("broke", "Broke", true)}${column("still wrong", "Still wrong", true)}</div>
      <p class="note">${d.rows.filter(r => r.kind === "still right").length} right in both. A few flips either way can be chance: run a repeat to see how much a model varies.</p>` : `<p class="note">These runs share no questions, so there is nothing to compare.</p>`}`;
}
$("runs").addEventListener("change", e => {
  if (e.target.id === "board") board = e.target.value;
  const id = e.target.dataset.tick;
  if (id) ticked = e.target.checked ? [...ticked, id].slice(-2) : ticked.filter(x => x !== id);
  drawRuns();
});
$("runs").addEventListener("click", e => {
  const { group, replay: again, resume, watch } = e.target.closest("button")?.dataset || {};
  if (group) { openAgents.has(group) ? openAgents.delete(group) : openAgents.add(group); drawRuns(); }
  if (again) startReplay(again);
  if (resume) start({ resume });
  if (watch != null) location.hash = "run";
});

/* ---------- analysis: where wrong answers start ---------- */
let analysed = null, cell = null;
function firstFault(run, end) {
  // The first step whose last check failed; otherwise the answer itself.
  const last = {};
  for (const e of run.events[end.item]) if (e.type === "contract") last[e.node] = e.ok;
  const failed = run.start.workflow.nodes.find(n => last[n.id] === false);
  return end.halted_at || failed?.id || "answer";
}
async function drawAnalysis() {
  const runs = (await get("runs")).filter(r => r.done);
  const head = top_("Where it breaks", "Each kind of question against the step where wrong answers first went wrong.");
  if (!runs.length) return fill("analysis", head + `<div class="card"><p class="mute">No runs yet. Start one on the Run page.</p></div>`);
  if (!runs.some(r => r.run_id === analysed)) analysed = (runs.find(r => !r.test) || runs[0]).run_id;
  const run = blank("analysis");
  for (const e of await get("events", { run: analysed })) await take(run, e);
  const ends = Object.values(run.ends), kind = (e) => e.feature_name || (e.gen || "all questions").replaceAll("_", " ");
  const wrong = ends.filter(e => !e.correct).map(e => ({ ...e, kind: kind(e), step: firstFault(run, e) }));
  const columns = [...run.start.workflow.nodes.filter(n => n.id !== "answer"), { id: "answer", name: run.start.workflow.nodes.length > 1 ? "Answer wrong, checks passed" : "Answer wrong" }];
  const rows = [...new Set(ends.map(kind))].map(k => {
    const all = ends.filter(e => kind(e) === k);
    return `<tr><td>${esc(k)}</td><td class="num">${all.filter(e => e.correct).length}/${all.length}</td>${columns.map(c => {
      const n = wrong.filter(w => w.kind === k && w.step === c.id).length;
      return `<td>${n ? `<button class="cell" data-kind="${esc(k)}" data-step="${esc(c.id)}" aria-pressed="${cell?.kind === k && cell.step === c.id}">${n}</button>` : `<span class="mute">·</span>`}</td>`;
    }).join("")}</tr>`;
  }).join("");
  const listed = cell ? wrong.filter(w => w.kind === cell.kind && w.step === cell.step) : [];
  fill("analysis", head + `<div class="card"><p><select class="pick" id="analysed" aria-label="Run">${options(runs, r => r.run_id, r => `${r.agent}, ${setName(r.qset)}, ${r.workflow}, ${started(r.run_id)}`)}</select></p>${table(["Kind of question", "Right", ...columns.map(c => c.name)], rows, "")}</div>`
    + (listed.length ? `<div class="card"><h2>${esc(cell.kind)}: ${listed.length} wrong</h2>${listed.map(w => `<details class="trace"><summary>${esc(w.item)}: expected ${esc(say(w.expected))}, got ${esc(say(w.answer))}</summary><p class="q">${esc(say(run.questions[w.item]?.question ?? ""))}</p>${
      run.events[w.item].filter(e => ["llm", "contract", "slips_dropped"].includes(e.type)).map(traceRow).join("")}</details>`).join("")}</div>` : `<p class="note">Click a number to read those questions.</p>`));
  $("analysed").value = analysed;
}
$("analysis").addEventListener("change", e => { if (e.target.id === "analysed") { analysed = e.target.value; cell = null; drawAnalysis(); } });
$("analysis").addEventListener("click", e => { const { kind, step } = e.target.dataset; if (step) { cell = { kind, step }; drawAnalysis(); } });

/* ---------- features: which model for which feature ---------- */
let withTests = null;
const bars = {};  // changed here, not saved yet
const who = (r) => `${r.agent}, ${r.workflow}`;
function pick(f) {
  const cheapest = (a, b) => (a.cost_1k == null) - (b.cost_1k == null) || (a.cost_1k || 0) - (b.cost_1k || 0) || a.secs - b.secs;
  const passes = (r) => r.n >= f.min_n && r.severe <= f.max_severe && clears([r.right, r.n], f.bar);
  const passing = f.rows.filter(passes).sort(cheapest);
  return { best: passing[0] || [...f.rows].sort((a, b) => (b.n >= f.min_n) - (a.n >= f.min_n) || b.right / b.n - a.right / a.n)[0], passes: passing.length > 0, fallback: passing[1] };
}
async function drawFeatures() {
  const data = await get("features");
  const open = new Set([...$("features").querySelectorAll("details[open]")].map(d => d.dataset.key));
  withTests ??= !data.models.some(m => !m.test);  // until a real model has run, show the test agents
  const only = (rows) => rows.filter(r => withTests || !r.test);
  const feats = data.features.map(f => ({ ...f, bar: bars[f.id] ?? f.bar, rows: only(f.rows) })).map(f => ({ ...f, ...pick(f) }));
  const rows = feats.map(f => {
    const b = f.best, count = b && [b.right, b.n];
    const next = !b ? "Run a question set that covers it" : f.passes ? "Recheck when the model updates" : b.severe > f.max_severe ? `${b.severe} severe wrong ${b.severe === 1 ? "answer" : "answers"}` : verdict(count, f.bar, "questions");
    const lines = f.rows.map(r => line(who(r), r.right / r.n, [r.right, r.n], f.bar, `${r.right}/${r.n}${r.severe ? ` · ${r.severe} severe` : ""}`)).join("");
    return row(f.name, `bar ${esc(pct(f.bar))}`, b ? track(b.right / b.n, count, f.bar) : `<span class="mute">no runs yet</span>`,
      `${f.passes ? `<b>${esc(who(b))}</b>` : `<span class="chip">${b ? "nothing clears it yet" : "not tested"}</span>`}<small>${esc(next)}</small>`,
      `${f.why ? `<p class="note">${esc(f.why)}</p>` : ""}${lines}<div class="facts"><label>Bar <input type="number" min="50" max="100" value="${Math.round(f.bar * 100)}" data-bar="${esc(f.id)}">%</label><span>Severe wrong answers allowed: ${esc(f.max_severe)}</span>${
        b ? `<span>${esc(cash(b.cost_1k))}${b.cost_1k == null ? "" : " per 1,000 questions"}</span><span>${esc(span(b.secs))} per question</span>` : ""}<span>Fallback: ${f.fallback ? esc(who(f.fallback)) : "none yet"}</span></div>`)
      .replace("<details", `<details data-key="${esc(f.id)}"`);
  }).join("");
  const costs = only(data.models).map(m => `<tr><td>${esc(who(m))}</td><td class="num">${m.n}</td><td class="num">${Math.round(m.tokens_in).toLocaleString()} in · ${Math.round(m.tokens_out).toLocaleString()} out</td><td class="num">${esc(cash(m.cost_1k))}</td><td class="num">${esc(span(m.secs))}</td></tr>`).join("");
  fill("features", top_("Which model for which feature", "A model is picked once we're 95% sure it clears the feature's bar, with no more severe wrong answers than allowed. The cheapest such model wins.")
    + `<div class="card"><div class="fhead"><span><b>${feats.filter(f => f.passes).length} of ${feats.length}</b> features have a model that clears the bar.</span><label class="chk legend"><input type="checkbox" id="withTests" ${withTests ? "checked" : ""}> Test agents</label>${legend}</div>
      ${rows || `<p class="mute">Nothing here yet. Upload questions that name a feature, then run a model on them.</p>`}
      ${Object.keys(bars).length ? `<div class="btns"><button class="ghost" id="saveBars">Save bars</button><span class="note">Not saved yet.</span></div>` : ""}</div>`
    + more("Cost and speed", table(["Model and workflow", "Questions", "Tokens per question", "Per 1,000 questions", "Time per question"], costs, "No runs yet.")
      + `<p class="note">Cost is the tokens each provider reported, times the prices in lab.yaml.</p>`).replace("<details", `<details data-key="costs"`));
  $("features").querySelectorAll("details").forEach(d => { d.open = open.has(d.dataset.key); });
}
$("features").addEventListener("change", e => {
  if (e.target.id === "withTests") withTests = e.target.checked;
  if (e.target.dataset.bar) bars[e.target.dataset.bar] = Math.min(100, Math.max(50, +e.target.value || 50)) / 100;
  drawFeatures();
});
$("features").addEventListener("click", async e => {
  if (e.target.id !== "saveBars") return;
  await post("bars", { bars });
  Object.keys(bars).forEach(k => delete bars[k]);
  drawFeatures();
});

/* ---------- start ---------- */
const failed = (err) => { notice = err.message; drawButtons(); };
Object.assign(onShow, { runs: () => drawRuns().catch(failed), analysis: () => drawAnalysis().catch(failed), features: () => drawFeatures().catch(failed) });
(async () => {
  models = await get("models");
  await loadSets();
  drawSetup();
  await poll();
  setInterval(poll, 1000);
  fromHash();
})().catch(failed);
}
