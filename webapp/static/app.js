/* MarketMind AI: single-page UI. No build step; Chart.js is vendored. */
"use strict";

// ---------------------------------------------------------------- helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nul = (x) => x === null || x === undefined || (typeof x === "number" && !isFinite(x));
const pct = (x, d = 1) => (nul(x) ? "–" : (x * 100).toFixed(d) + "%");
const num = (x, d = 2) => (nul(x) ? "–" : Number(x).toFixed(d));
const int = (x) => (nul(x) ? "–" : Number(x).toLocaleString("en-IN"));
const inr = (x) => (nul(x) ? "–" : (x < 0 ? "−" : "") + "₹" + Math.abs(Math.round(x)).toLocaleString("en-IN"));
const bps = (x) => (nul(x) ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(0) + " bps");
const cls = (x) => (nul(x) ? "" : x < 0 ? "neg" : x > 0 ? "pos" : "");
const fmtBy = { pct, int, inr, num };
const dateShort = (s) => (s ? String(s).slice(0, 10) : "–");
const secs = (s) => (nul(s) ? "–" : s < 90 ? Math.round(s) + " s" : Math.round(s / 60) + " min");

const state = { world: localStorage.getItem("mm.world") || "real", model: null, models: null, strategies: null, symbols: null, charts: [] };

async function api(path, opts = {}) {
  const sep = path.includes("?") ? "&" : "?";
  const url = "/api" + path + (opts.noWorld ? "" : `${sep}world=${state.world}`);
  const res = await fetch(url, opts.body ? { method: opts.method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.body) } : { method: opts.method || "GET" });
  let data = null;
  try { data = await res.json(); } catch (e) { /* empty body */ }
  if (!res.ok) throw new Error((data && data.detail) || res.statusText);
  return data;
}
function toast(msg, bad = false) {
  const d = document.createElement("div");
  d.textContent = msg; if (bad) d.className = "bad";
  $("#toast").appendChild(d);
  setTimeout(() => d.remove(), bad ? 9000 : 3500);
}
function killCharts() { state.charts.forEach((c) => c.destroy()); state.charts = []; }
function chart(canvas, cfg) { const c = new Chart(canvas, cfg); state.charts.push(c); return c; }
Chart.defaults.font.family = '"Schibsted Grotesk", system-ui, sans-serif';
Chart.defaults.font.size = 12;
Chart.defaults.color = "#565C6E";
const INK = "#1B2233", BLUE = "#2A4A8D", RED = "#A8261C", GREEN = "#1B6648", GREY = "#9AA0B0", RULE = "#E4CEC8";
const axes = (yfmt) => ({
  x: { grid: { display: false }, ticks: { maxTicksLimit: 8, maxRotation: 0 } },
  y: { grid: { color: RULE }, border: { display: false }, ticks: { callback: yfmt || ((v) => v) } },
});
function stamp(kind, text) { return `<span class="stamp ${kind}">${esc(text)}</span>`; }
function verdictStamp(v) {
  if (/^(supported|passed)/.test(v)) return stamp("ok", v === "passed" ? "Passed" : "Supported");
  if (/^(not supported|failed)/.test(v)) return stamp("no", v.startsWith("failed") ? "Failed" : "Not supported");
  return stamp("wait", v.charAt(0).toUpperCase() + v.slice(1));
}
function empty(title, text, action = "") { return `<div class="empty"><b>${esc(title)}</b>${text}${action ? `<div class="gap">${action}</div>` : ""}</div>`; }
function heading(title, lede) { return `<h1>${esc(title)}</h1>${lede ? `<p class="lede">${lede}</p>` : ""}`; }
function busy(msg) { return `<p class="sub"><span class="spin"></span> ${esc(msg)}</p>`; }

// ---------------------------------------------------------------- shared pieces
async function ensureMeta() {
  if (!state.strategies) state.strategies = await api("/strategies", { noWorld: true });
  state.models = await api("/models");
  if (!state.model || !state.models.models.includes(state.model)) state.model = state.models.default;
  if (!state.symbols || state.symbols.world !== state.world) state.symbols = { world: state.world, list: await api("/symbols") };
}
function modelSelect(id = "model") {
  const opts = state.models.models.map((m) => `<option value="${esc(m)}" ${m === state.model ? "selected" : ""}>${esc(m === state.models.rule_model ? "rule-demo (word list, not an LLM)" : m)}</option>`).join("");
  return `<label class="f">Model<select id="${id}">${opts}</select></label>`;
}
function bindModel(el, id = "model", onchange) {
  const s = $("#" + id, el); if (!s) return;
  s.addEventListener("change", () => { state.model = s.value; if (onchange) onchange(); });
}
function highlight(text, quote) {
  let html = esc(text);
  if (!quote) return html;
  const frags = quote.split(/\.{2,}|…/).map((f) => f.trim()).filter(Boolean);
  let from = 0, out = "", rest = text;
  // mark each fragment, in order, tolerant of punctuation and spacing differences
  for (const f of frags) {
    const words = f.split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!words.length) continue;
    const re = new RegExp(words.join("[\\s\\W]+"), "i");
    const m = re.exec(rest.slice(from));
    if (!m) continue;
    const s = from + m.index, e = s + m[0].length;
    out += esc(rest.slice(from, s)) + "<mark>" + esc(rest.slice(s, e)) + "</mark>";
    from = e;
  }
  return out ? out + esc(rest.slice(from)) : html;
}
function evidenceItem(a) {
  const e = a.event;
  let verdict, extra = "", body;
  if (!e) { verdict = stamp("wait", "Not read yet"); body = esc(a.text); }
  else if (e.quote_ok === 1) { verdict = stamp("ok", "Quote found"); body = highlight(a.text, e.quote); }
  else if (e.quote_ok === 0) { verdict = stamp("no", "Not in article"); body = esc(a.text); extra = `<div class="claim"><small>The model claimed this quote, but it is not in the article</small>${esc(e.quote)}</div>`; }
  else { verdict = stamp("wait", "No quote given"); body = esc(a.text); }
  const read = e ? `Read as: ${esc(e.subject.replace(/_/g, " "))}${e.subject === "main_subject" ? `, ${esc(e.event_type.replace(/_/g, " "))}, ${esc(e.direction)}, ${esc(e.magnitude)} impact` : ""}` : "";
  return `<article class="evidence"><div><div class="title">${esc(a.title)}</div><div class="meta">${[a.company === a.symbol ? esc(a.symbol) : esc(a.company) + " (" + esc(a.symbol) + ")", a.source ? esc(a.source) : "", esc(dateShort(a.available_at))].filter(Boolean).join(" · ")}</div><div class="body">${body}</div>${extra}</div><div class="verdict">${verdict}</div>${read ? `<div class="read">${read}</div>` : ""}</article>`;
}
function funnelHtml(funnel) {
  const top = Math.max(...funnel.map((f) => f.n), 1);
  return `<div class="funnel">${funnel.map((f) => `<div class="f-row"><div>${esc(f.stage)}</div><div class="bar"><i style="width:${(f.n / top) * 100}%"></i></div><div class="n" style="text-align:right">${int(f.n)}</div>${f.note ? `<div class="note">${esc(f.note)}</div>` : ""}</div>`).join("")}</div>`;
}

// ---------------------------------------------------------------- tasks (update data)
let taskTimer = null;
async function runTask(name, logEl) {
  try { await api("/tasks/" + name, { method: "POST", noWorld: true }); } catch (e) { toast(e.message, true); return; }
  clearInterval(taskTimer);
  const tick = async () => {
    const t = await api("/tasks", { noWorld: true });
    if (logEl) { logEl.hidden = false; logEl.textContent = (t.log || []).join("\n") || "Starting…"; logEl.scrollTop = logEl.scrollHeight; }
    if (t.state !== "running") {
      clearInterval(taskTimer);
      toast(t.state === "finished" ? "Finished. Reloading the numbers." : "The task failed. Read the log below.", t.state !== "finished");
      if (t.state === "finished") route();
    }
  };
  taskTimer = setInterval(tick, 1200); tick();
}

// ---------------------------------------------------------------- pages
const pages = {};

pages.overview = async (view) => {
  const st = await api("/status");
  await ensureMeta();
  const hy = await api(`/hypotheses?model=${encodeURIComponent(state.model)}`);
  const p = st.prices, n = st.news;
  const lede = st.world === "demo"
    ? "Synthetic prices and news, made on the spot, so every screen works without your data. Use it to learn the app; none of its numbers say anything about real markets."
    : `Prices for ${p.symbols} stocks run to ${dateShort(p.last)}${p.stale_days > 4 ? `, which is ${p.stale_days} days old` : ""}. The database holds ${int(n.articles)} articles; ${int(n.tagged_articles)} are tagged to a Nifty 50 company.`;
  const notes = st.notes.map((x) => `<div class="note-line ${x.level}">${esc(x.text)}</div>`).join("");
  const mrows = st.models.map((m) => `<tr><td>${esc(m.model)}${m.model === "rule-demo" ? ' <span class="muted">(word list, not an LLM)</span>' : ""}</td><td class="n">${int(m.n)}</td><td class="n pos">${int(m.grounded)}</td><td class="n neg">${int(m.fabricated)}</td><td class="n">${int(m.empty)}</td><td>${esc(dateShort(m.last))}</td></tr>`).join("");
  const ol = st.ollama;
  const real = st.world === "real";
  view.innerHTML = heading("Overview", lede) + notes + `
  <h2>Data</h2>
  <table><thead><tr><th>Source</th><th>What is there</th><th></th></tr></thead><tbody>
    <tr><td>Prices</td><td>${p.symbols} stocks, ${int(p.bars)} daily bars, ${dateShort(p.first)} to ${dateShort(p.last)}</td><td class="n">${real ? '<button class="btn alt" data-task="fetch_prices">Update prices</button>' : ""}</td></tr>
    <tr><td>News</td><td>${int(n.articles)} articles available ${dateShort(n.first)} to ${dateShort(n.last)}; ${int(n.pairs)} article–company pairs; ${n.overlap_days} day(s) overlap with prices</td><td class="n">${real ? '<button class="btn alt" data-task="import_news">Import news</button>' : ""}</td></tr>
    <tr><td>Language model</td><td>${ol.running ? `Ollama is running with ${ol.models.length} model(s): ${esc(ol.models.join(", ") || "none installed")}` : `Ollama is not running${ol.error ? ` <span class="muted">(${esc(ol.error)})</span>` : ""}. Open the Ollama app to read articles with a real model.`}</td><td></td></tr>
  </tbody></table>
  <div class="log" id="tasklog" hidden></div>
  <p class="sub gap">“Import news” runs <code>git pull</code> first to fetch what GitHub Actions collected, then loads it and tags companies.</p>
  <h2>News arriving per day</h2>
  <div class="chart short"><canvas id="newsChart" aria-label="Articles per day"></canvas></div>
  <h2>What the model has read</h2>
  ${st.models.length ? `<div class="wrap"><table><thead><tr><th>Model</th><th class="n">Answers</th><th class="n">Quote found</th><th class="n">Not in article</th><th class="n">No quote</th><th>Last answer</th></tr></thead><tbody>${mrows}</tbody></table></div>` : empty("No answers stored yet", "The model has not read any articles. Reading is what turns headlines into trade signals.", '<a class="btn" href="#/read">Read articles</a>')}
  ${hy.funnel.length > 1 ? `<h2>From article to signal</h2><p class="sub">How many article–company pairs survive each check, for <b>${esc(state.model)}</b>.</p>${funnelHtml(hy.funnel)}` : ""}`;
  $$("[data-task]", view).forEach((b) => b.addEventListener("click", () => runTask(b.dataset.task, $("#tasklog"))));
  const days = n.per_day;
  if (days.length) chart($("#newsChart"), { type: "bar", data: { labels: days.map((d) => d.day.slice(5)), datasets: [{ data: days.map((d) => d.n), backgroundColor: INK }] }, options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: axes() } });
};

function runForm(settings) {
  const b = settings.backtest, r = settings.risk;
  const f = (id, label, val, step = "any", type = "number") => `<label class="f">${label}<input id="o_${id}" type="${type}" step="${step}" value="${esc(val ?? "")}"></label>`;
  return `<fieldset><legend>Period and costs</legend><div class="form-grid">
    ${f("start", "Start date", b.start, undefined, "date")}${f("end", "End date (blank = latest)", b.end, undefined, "date")}
    <label class="f">Holding style<select id="o_mode"><option value="delivery" ${b.mode === "delivery" ? "selected" : ""}>Delivery (hold days)</option><option value="intraday" ${b.mode === "intraday" ? "selected" : ""}>Intraday (sell at close)</option></select></label>
    ${f("hold_days", "Hold days", b.hold_days, 1)}${f("slippage_bps", "Slippage (bps)", b.slippage_bps)}${f("initial_capital", "Starting capital (₹)", b.initial_capital, 10000)}
  </div></fieldset>
  <fieldset><legend>Risk gate</legend><div class="form-grid">
    ${f("risk.per_position_weight", "Position size (share of capital)", r.per_position_weight, 0.01)}${f("risk.max_positions", "Max open positions", r.max_positions, 1)}${f("risk.max_new_trades_per_day", "Max new trades a day", r.max_new_trades_per_day, 1)}
    ${f("risk.max_gross_exposure", "Max invested share", r.max_gross_exposure, 0.05)}${f("risk.min_abs_score", "Minimum signal strength", r.min_abs_score, 0.05)}${f("risk.min_confidence", "Minimum confidence", r.min_confidence, 0.05)}
    ${f("risk.max_annual_vol", "Max yearly volatility", r.max_annual_vol, 0.05)}${f("risk.max_adv_pct", "Max share of daily volume", r.max_adv_pct, 0.005)}${f("risk.drawdown_halt", "Stop new trades after drawdown of", r.drawdown_halt, 0.01)}
  </div></fieldset>`;
}
function readOverrides(root, settings) {
  const o = {};
  $$("[id^=o_]", root).forEach((el) => {
    const k = el.id.slice(2); let v = el.value;
    if (v === "") return;
    if (el.type === "number") v = Number(v);
    if (k === "hold_days") { o[k] = v; return; }          // always explicit: each rule has its own default hold
    const def = k.startsWith("risk.") ? settings.risk[k.slice(5)] : settings.backtest[k];
    if (String(def ?? "") !== String(v)) o[k] = v;
  });
  return o;
}

pages.run = async (view) => {
  await ensureMeta();
  const settings = await api("/settings", { noWorld: true });
  const desc = {
    grounded_agent: "Trades only on articles where the model's quote is really in the article. This is the system.",
    ungrounded_llm: "Same model answers, but the quote is never checked. Shows what the evidence gate adds.",
    entity_swap_control: "The same answers attached to a random other company. It should find nothing.",
    naive_sentiment: "Counts positive and negative words. The simple rival the model must beat.",
    momentum: "Buys the five strongest 20-day performers. A news-free reference point.",
    hybrid_news_price: "Verified news, checked against the price trend: 60% news + 40% price. Cuts the score when price disagrees.",
    price_trend: "Previous prices only. Buys stocks whose 20 and 60-day gains are large for their usual volatility, above the 50-day average.",
    sma_cross: "Previous prices only. Buys when the 20-day average is above the 50-day average and price is above both.",
    ema_cross: "Same idea with exponential averages, which react faster.",
    macd: "Previous prices only. Buys while the MACD line is above its signal line and positive.",
    breakout_55: "Previous prices only. Buys a stock that has just closed above its highest price of the last 55 days.",
    rsi_reversion: "Previous prices only. Buys a sharp drop (RSI under 35) in a stock that is still above its 100-day average.",
    bollinger_reversion: "Previous prices only. Buys a stock more than two standard deviations below its 20-day average.",
    momentum_rotation: "Previous prices only. Holds the strongest 90-day performers, skipping the latest week.",
  };
  let lastGroup = "";
  const choices = state.strategies.map((s, i) => {
    const head = s.group !== lastGroup ? `<h3 style="margin-top:1.1rem">${esc(s.group)}</h3>` : ""; lastGroup = s.group;
    return `${head}<label class="choice"><input type="radio" name="strat" value="${s.id}" ${i === 0 ? "checked" : ""}><b>${esc(s.label)}</b><span>${esc(desc[s.id] || "")}${s.default_hold ? ` Default hold: ${s.default_hold} days.` : ""}</span></label>`;
  }).join("");
  view.innerHTML = heading("Run a backtest", "Replays history one morning at a time. Each day the strategy sees only prices before that day and news that had already arrived by 09:00 IST, then trades at the open.") + `
  <fieldset><legend>Strategy</legend>${choices}</fieldset>
  <div class="row gap" id="modelRow">${modelSelect()}<span class="sub" id="modelNote"></span></div>
  <div id="form">${runForm(settings)}</div>
  <div class="row gap"><button class="btn" id="go">Run backtest</button><button class="btn alt" id="goAll" title="News strategies, then the price rules and the blend, one after another">Run the comparison set</button><span id="runMsg" class="sub"></span></div>
  <div id="out"></div>`;
  bindModel(view);
  const sync = () => {
    const s = $("input[name=strat]:checked", view).value;
    const strat = state.strategies.find((x) => x.id === s), needs = strat.needs_model;
    $("#o_hold_days").value = strat.default_hold || settings.backtest.hold_days;
    $("#modelRow").style.display = needs ? "" : "none";
    const stored = (state.models.stored || []).find((m) => m.model === state.model);
    $("#modelNote").textContent = needs ? (stored ? `${int(stored.n)} stored answers for this model.` : "No stored answers for this model yet: read articles first, or this run will have no signals.") : "";
  };
  $$("input[name=strat]", view).forEach((r) => r.addEventListener("change", sync));
  $("#model", view)?.addEventListener("change", sync);
  sync();
  const go = async (ids) => {
    const o = readOverrides(view, settings);
    const out = $("#out"); $("#go").disabled = $("#goAll").disabled = true;
    let last = null;
    try {
      for (const id of ids) {
        $("#runMsg").innerHTML = `<span class="spin"></span> Running ${esc(state.strategies.find((x) => x.id === id).label)}…`;
        last = await api("/backtest", { body: { world: state.world, strategy: id, model: state.model, overrides: o } });
      }
      $("#runMsg").textContent = ids.length > 1 ? "Done. Open Results to compare them." : "Done.";
      killCharts(); out.innerHTML = "<h2>Result</h2>"; await renderRun(out, last, false);
    } catch (e) { $("#runMsg").textContent = ""; toast(e.message, true); }
    $("#go").disabled = $("#goAll").disabled = false;
  };
  $("#go").addEventListener("click", () => go([$("input[name=strat]:checked", view).value]));
  $("#goAll").addEventListener("click", () => go(["grounded_agent", "ungrounded_llm", "entity_swap_control", "naive_sentiment", "price_trend", "sma_cross", "macd", "breakout_55", "rsi_reversion", "bollinger_reversion", "momentum_rotation", "hybrid_news_price"]));
};

function metricRows(r) {
  const m = r.metrics, b = r.benchmark || {}, s = r.stats;
  const row = (label, a, bb, f, sign) => `<tr><td>${label}</td><td class="n ${sign ? cls(a) : ""}">${f(a)}</td><td class="n muted">${bb === undefined ? "" : f(bb)}</td></tr>`;
  return `<div class="metrics"><div><table><thead><tr><th>Return</th><th class="n">Strategy</th><th class="n">Equal-weight Nifty</th></tr></thead><tbody>
    ${row("Total return", m.total_return, b.total_return, pct, 1)}${row("Per year (CAGR)", m.cagr, b.cagr, pct, 1)}${row("Max drawdown", m.max_drawdown, b.max_drawdown, pct, 1)}
    ${row("Sharpe ratio", m.sharpe, b.sharpe, num)}${row("Sortino ratio", m.sortino, b.sortino, num)}${row("Yearly volatility", m.ann_vol, b.ann_vol, pct)}</tbody></table></div>
    <div><table><thead><tr><th>Trading</th><th class="n"></th><th></th></tr></thead><tbody>
    ${row("Trades", m.n_trades, undefined, int)}${row("Winning trades", m.hit_rate, undefined, pct)}${row("Average invested", m.avg_exposure, undefined, pct)}
    ${row("P&L before costs", m.gross_pnl, undefined, inr, 1)}${row("Costs paid", m.total_costs, undefined, inr)}${row("P&L after costs", m.net_pnl, undefined, inr, 1)}</tbody></table></div></div>`;
}
function luckLine(r) {
  const s = r.stats, [lo, hi] = s.sharpe_ci || [];
  if (nul(lo)) return `<div class="note-line warn">Only ${s.n_days} trading days: too few to put a confidence range on the Sharpe ratio.</div>`;
  const ok = lo > 0;
  const dsr = nul(s.deflated_sharpe) ? "" : ` After allowing for the ${s.n_trials} run(s) tried so far, the chance the true Sharpe is above zero (deflated Sharpe) is ${num(s.deflated_sharpe)}; 0.95 is the usual bar.`;
  return `<div class="note-line ${ok ? "" : "warn"}">Sharpe ${num(s.sharpe)}, 95% range ${num(lo)} to ${num(hi)} over ${s.n_days} days. ${ok ? "The range stays above zero." : "The range includes zero, so this cannot yet be told apart from luck."}${dsr}</div>`;
}
async function renderRun(root, r, allowAudit = true) {
  const name = esc(r.strategy_name || r.strategy);
  root.insertAdjacentHTML("beforeend", `<h2 style="margin-top:0.4rem">${name}</h2><p class="sub">${esc(r.start || "")} to ${esc(r.end || "")} · ${esc(r.mode || "")}, hold ${esc(r.hold_days ?? "")} day(s)${r.model ? ` · model ${esc(r.model)}` : ""} · ${r.world === "demo" ? "demo data" : "your data"} · ${esc(r.run_id)}</p>`);
  if (r.stats) root.insertAdjacentHTML("beforeend", luckLine(r));
  root.insertAdjacentHTML("beforeend", metricRows(r));
  const c = r.decision_counts || {};
  const reasons = Object.entries(c.reasons || {}).sort((a, b) => b[1] - a[1]);
  const tabs = allowAudit ? `<div class="tabs" role="tablist"><button role="tab" aria-selected="true" data-t="perf">Performance</button>${r.audit_available ? '<button role="tab" aria-selected="false" data-t="audit">Gate audit</button>' : ""}<button role="tab" aria-selected="false" data-t="trades">Trades</button></div>` : "";
  const box = document.createElement("div"); root.appendChild(box);
  const showPerf = () => {
    box.innerHTML = `<h3 class="gap">Account value</h3><div class="chart"><canvas id="eq"></canvas></div><h3 class="gap">Drawdown</h3><div class="chart short"><canvas id="dd"></canvas></div>
    <h3 class="gap">What the risk gate did with ${int(c.signals)} signals</h3><p class="sub">${int(c.executed)} became trades; ${int(c.blocked)} were blocked.</p>
    ${reasons.length ? `<table><thead><tr><th>Reason a signal was stopped</th><th class="n">Count</th></tr></thead><tbody>${reasons.map(([k, v]) => `<tr><td>${esc(k.replace(/_/g, " ").replace("blocked:", ""))}</td><td class="n">${int(v)}</td></tr>`).join("")}</tbody></table>` : ""}`;
    const e = r.equity;
    chart($("#eq", box), { type: "line", data: { labels: e.dates, datasets: [{ label: "Strategy", data: e.strategy, borderColor: INK, borderWidth: 2, pointRadius: 0 }, { label: "Equal-weight Nifty", data: e.benchmark, borderColor: GREY, borderWidth: 1.5, pointRadius: 0, borderDash: [4, 3] }] }, options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false }, scales: axes((v) => "₹" + (v / 1e5).toFixed(1) + "L") } });
    chart($("#dd", box), { type: "line", data: { labels: e.dates, datasets: [{ label: "Drawdown", data: e.drawdown, borderColor: RED, backgroundColor: "rgba(168,38,28,.15)", fill: true, borderWidth: 1.5, pointRadius: 0 }] }, options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: axes((v) => (v * 100).toFixed(0) + "%") } });
  };
  const showTrades = () => {
    box.innerHTML = r.trades.length ? `<p class="sub gap">Latest ${r.trades.length} of ${int(r.trade_count)} trades.</p><div class="wrap"><table><thead><tr><th>Stock</th><th>In</th><th>Out</th><th class="n">Shares</th><th class="n">Costs</th><th class="n">Net P&L</th><th>Why it exited</th></tr></thead><tbody>${[...r.trades].reverse().map((t) => `<tr><td>${esc(t.symbol)}</td><td>${esc(dateShort(t.entry_date))}</td><td>${esc(dateShort(t.exit_date))}</td><td class="n">${int(t.shares)}</td><td class="n">${inr(t.costs)}</td><td class="n ${cls(t.net_pnl)}">${inr(t.net_pnl)}</td><td>${esc(String(t.exit_reason).replace(/_/g, " "))}</td></tr>`).join("")}</tbody></table></div>` : empty("No trades", "This run made no trades. Check the data notes on Overview, and the strategy's inputs.");
  };
  const showAudit = async () => {
    box.innerHTML = busy("Measuring what each gate let through…");
    let h = Number(box.dataset.h || 1);
    const a = await api(`/runs/${encodeURIComponent(r.run_id)}/audit?horizon=${h}`);
    const sc = a.status_counts, lab = { used: "Passed the evidence gate", "blocked:quote_not_in_article": "Blocked: quote not in article", "abstain:no_quote": "Abstained: no quote given", "skip:not_main_subject": "Skipped: not about the company", "skip:neutral": "Skipped: no direction" };
    box.innerHTML = `<div class="row gap"><label class="f">Look at the next<select id="hsel">${[1, 3, 5].map((x) => `<option value="${x}" ${x === h ? "selected" : ""}>${x} trading day${x > 1 ? "s" : ""}</option>`).join("")}</select></label></div>
    <h3 class="gap">Evidence gate</h3><p class="sub">For each group of articles: how far the stock moved in the direction the model predicted. Positive means the model was right on average. If blocked articles do as well as passed ones, the gate is throwing away signal.</p>
    ${a.evidence_gate.length ? `<table><thead><tr><th>Outcome</th><th class="n">Articles</th><th class="n">Average move</th><th class="n">± standard error</th><th class="n">Right direction</th></tr></thead><tbody>${a.evidence_gate.map((g) => `<tr><td>${esc(lab[g.status] || g.status)}</td><td class="n">${int(g.n)}</td><td class="n ${cls(g.mean_bps)}">${bps(g.mean_bps)}</td><td class="n muted">${nul(g.se_bps) ? "–" : num(g.se_bps, 0)}</td><td class="n">${pct(g.hit_rate, 0)}</td></tr>`).join("")}</tbody></table>` : empty("Nothing to measure yet", "No directional articles had prices after them within this horizon.")}
    ${a.ic && a.ic.n ? `<p class="sub gap">Rank correlation between the model's signal and the next-${h}-day return: <b>${num(a.ic.ic, 3)}</b> across ${int(a.ic.n)} articles. Zero means no relationship.</p>` : ""}
    <h3 class="gap">Risk gate</h3><p class="sub">Average ${h}-day return of a plain long position in every buy signal, by what the risk gate did with it.</p>
    ${a.risk_gate.length ? `<table><thead><tr><th>Gate outcome</th><th class="n">Signals</th><th class="n">Average return</th><th class="n">Positive</th></tr></thead><tbody>${a.risk_gate.map((g) => `<tr><td>${esc(g.reason.replace(/_/g, " ").replace("blocked:", "blocked: "))}</td><td class="n">${int(g.n)}</td><td class="n ${cls(g.mean_bps)}">${bps(g.mean_bps)}</td><td class="n">${pct(g.hit_rate, 0)}</td></tr>`).join("")}</tbody></table>` : ""}
    ${(a.examples["blocked:quote_not_in_article"] || []).length ? `<h3 class="gap">Quotes the gate rejected</h3>${a.examples["blocked:quote_not_in_article"].map((x) => evidenceItem({ title: x.title, text: x.title, company: x.symbol, symbol: x.symbol, source: "", available_at: x.date, event: { quote: x.quote, quote_ok: 0, subject: "main_subject", event_type: x.event_type, direction: x.direction, magnitude: x.magnitude } })).join("")}` : ""}`;
    $("#hsel", box).addEventListener("change", (e) => { box.dataset.h = e.target.value; showAudit(); });
  };
  if (!allowAudit) { showPerf(); return; }
  box.insertAdjacentHTML("beforebegin", tabs);
  showPerf();
  $$(".tabs button", root).forEach((b) => b.addEventListener("click", () => {
    $$(".tabs button", root).forEach((x) => x.setAttribute("aria-selected", x === b));
    killCharts(); const t = b.dataset.t;
    (t === "perf" ? showPerf : t === "trades" ? showTrades : showAudit)();
  }));
}

pages.results = async (view) => {
  const runs = await api("/runs");
  if (!runs.length) { view.innerHTML = heading("Results") + empty("No runs yet", "Every backtest you run is saved here so you can compare it later.", '<a class="btn" href="#/run">Run a backtest</a>'); return; }
  view.innerHTML = heading("Results", "Every saved run. Tick two or more to compare them on one chart; click a row to open it.") + `
  <div class="row gap"><button class="btn" id="cmp" disabled>Compare ticked runs</button><span class="sub" id="cmpMsg"></span></div>
  <div class="wrap"><table><thead><tr><th></th><th>Strategy</th><th>Model</th><th>Window</th><th class="n">Return</th><th class="n">Sharpe</th><th class="n">Max drawdown</th><th class="n">Trades</th><th>Run</th></tr></thead><tbody>
  ${runs.map((r) => `<tr class="click" data-id="${esc(r.run_id)}"><td><input type="checkbox" class="pick" value="${esc(r.run_id)}" aria-label="Compare ${esc(r.run_id)}"></td><td>${esc(r.strategy_name || r.strategy)}</td><td>${esc(r.model || "")}</td><td>${esc(r.start || "")} to ${esc(r.end || "")}</td><td class="n ${cls(r.metrics.total_return)}">${pct(r.metrics.total_return)}</td><td class="n">${num(r.metrics.sharpe)}</td><td class="n">${pct(r.metrics.max_drawdown)}</td><td class="n">${int(r.metrics.n_trades)}</td><td class="muted">${esc(r.created || "")}</td></tr>`).join("")}</tbody></table></div><div id="detail"></div>`;
  const sel = () => $$(".pick", view).filter((c) => c.checked).map((c) => c.value);
  $$(".pick", view).forEach((c) => { c.addEventListener("click", (e) => e.stopPropagation()); c.addEventListener("change", () => { const n = sel().length; $("#cmp").disabled = n < 2; $("#cmpMsg").textContent = n > 6 ? "Compare up to six at once." : ""; }); });
  const open = async (id, row) => {
    $$("tr.sel", view).forEach((x) => x.classList.remove("sel")); row && row.classList.add("sel");
    const d = $("#detail"); killCharts(); d.innerHTML = busy("Loading run…");
    try { const r = await api(`/runs/${encodeURIComponent(id)}`); d.innerHTML = '<div class="row end gap"><button class="btn alt" id="del">Delete this run</button></div>'; await renderRun(d, r); d.scrollIntoView({ behavior: "smooth" }); $("#del").addEventListener("click", async () => { if (confirm("Delete this saved run?")) { await api(`/runs/${encodeURIComponent(id)}`, { method: "DELETE" }); route(); } }); }
    catch (e) { d.innerHTML = ""; toast(e.message, true); }
  };
  $$("tr.click", view).forEach((tr) => tr.addEventListener("click", () => open(tr.dataset.id, tr)));
  $("#cmp").addEventListener("click", async () => {
    const ids = sel().slice(0, 6), d = $("#detail"); killCharts(); d.innerHTML = busy("Comparing…");
    const c = await api("/compare", { body: { world: state.world, ids } });
    const pal = [INK, BLUE, RED, GREEN, "#B8791A", "#7A4A8D"];
    d.innerHTML = `<h2>Comparison</h2><p class="sub">Each line starts at 1.0 on the first day. The dashed line is the equal-weight Nifty.</p><div class="chart"><canvas id="cc"></canvas></div>
    ${c.paired && !nul(c.paired.sharpe_diff) ? `<div class="note-line ${c.paired.ci[0] > 0 || c.paired.ci[1] < 0 ? "" : "warn"}">First run minus second run: Sharpe difference ${num(c.paired.sharpe_diff)}, 95% range ${num(c.paired.ci[0])} to ${num(c.paired.ci[1])}. ${c.paired.ci[0] > 0 || c.paired.ci[1] < 0 ? "The range excludes zero." : "The range includes zero, so the two cannot be told apart."}</div>` : ""}
    <div class="wrap"><table><thead><tr><th>Run</th><th class="n">Return</th><th class="n">Sharpe</th><th class="n">Max drawdown</th><th class="n">Trades</th><th class="n">Costs</th><th class="n">Net P&L</th></tr></thead><tbody>${c.runs.map((r) => `<tr><td>${esc(r.strategy_name || r.strategy)}<div class="muted">${esc(r.run_id)}</div></td><td class="n ${cls(r.metrics.total_return)}">${pct(r.metrics.total_return)}</td><td class="n">${num(r.metrics.sharpe)}</td><td class="n">${pct(r.metrics.max_drawdown)}</td><td class="n">${int(r.metrics.n_trades)}</td><td class="n">${inr(r.metrics.total_costs)}</td><td class="n ${cls(r.metrics.net_pnl)}">${inr(r.metrics.net_pnl)}</td></tr>`).join("")}</tbody></table></div>`;
    const ds = Object.entries(c.series).map(([k, v], i) => ({ label: (c.runs.find((r) => r.run_id === k) || {}).strategy_name || k, data: v, borderColor: pal[i % 6], borderWidth: 2, pointRadius: 0 }));
    if (c.benchmark) ds.push({ label: "Equal-weight Nifty", data: c.benchmark, borderColor: GREY, borderDash: [4, 3], borderWidth: 1.5, pointRadius: 0 });
    chart($("#cc"), { type: "line", data: { labels: c.dates, datasets: ds }, options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false }, scales: axes((v) => v.toFixed(2)) } });
    d.scrollIntoView({ behavior: "smooth" });
  });
};

let newsState = { q: "", symbol: "", gate: "all", offset: 0 };
pages.articles = async (view) => {
  await ensureMeta();
  newsState.offset = 0;
  const syms = state.symbols.list.map((s) => `<option value="${esc(s.symbol)}" ${s.symbol === newsState.symbol ? "selected" : ""}>${esc(s.name)} (${esc(s.symbol)})</option>`).join("");
  const gates = [["all", "All articles"], ["read", "Read by the model"], ["unread", "Not read yet"], ["grounded", "Quote found"], ["fabricated", "Quote not in article"], ["empty", "No quote given"]];
  view.innerHTML = heading("Articles", "Each article with what the model made of it. When the model's quote is really in the article, it is highlighted; when it is not, the claimed quote is shown apart, and that article cannot move a signal.") + `
  <div class="row gap">${modelSelect()}<label class="f">Search<input id="q" type="search" value="${esc(newsState.q)}" placeholder="Words in the headline"></label><label class="f">Company<select id="sym"><option value="">All</option>${syms}</select></label><label class="f">Show<select id="gate">${gates.map(([v, l]) => `<option value="${v}" ${v === newsState.gate ? "selected" : ""}>${l}</option>`).join("")}</select></label></div>
  <div id="list"></div><div class="row gap"><button class="btn alt" id="more" hidden>Show more</button></div>`;
  const load = async (append) => {
    const list = $("#list");
    if (!append) { newsState.offset = 0; list.innerHTML = busy("Loading…"); }
    const p = new URLSearchParams({ model: state.model, q: newsState.q, symbol: newsState.symbol, gate: newsState.gate, offset: newsState.offset, limit: 25, world: state.world });
    const d = await (await fetch("/api/news?" + p)).json();
    if (!append) list.innerHTML = `<p class="sub gap">${int(d.total)} matching article–company pairs.</p>`;
    if (!d.items.length && !append) list.insertAdjacentHTML("beforeend", empty("Nothing matches", "Clear a filter, or read more articles."));
    list.insertAdjacentHTML("beforeend", d.items.map(evidenceItem).join(""));
    newsState.offset += d.items.length;
    $("#more").hidden = newsState.offset >= d.total;
  };
  let t; $("#q").addEventListener("input", (e) => { clearTimeout(t); t = setTimeout(() => { newsState.q = e.target.value; load(); }, 300); });
  $("#sym").addEventListener("change", (e) => { newsState.symbol = e.target.value; load(); });
  $("#gate").addEventListener("change", (e) => { newsState.gate = e.target.value; load(); });
  bindModel(view, "model", () => load());
  $("#more").addEventListener("click", () => load(true));
  load();
};

let extractTimer = null;
pages.read = async (view) => {
  await ensureMeta();
  const ol = state.models.ollama;
  view.innerHTML = heading("Read articles", "The model reads each article for one company and answers with a verdict and a word-for-word quote. Answers are saved, so an article is only ever read once per model.") + `
  <div class="row gap">${modelSelect()}<label class="f">Articles this batch<input id="lim" type="number" min="1" step="1" value="${state.world === "demo" ? 1000 : 25}"></label><label class="f">Pause after each (seconds)<input id="slp" type="number" min="0" step="0.5" value="${state.world === "demo" ? 0 : 1}"></label><label class="f">Only articles since<input id="since" type="date"></label></div>
  <div id="plan" class="sub gap"></div><div id="ollamaNote"></div>
  <div class="row gap"><button class="btn" id="start">Start reading</button><button class="btn alt" id="stop" disabled>Stop</button></div>
  <p class="sub gap">If your Mac slows down or freezes while a model runs, lower the batch to 15–25 articles and raise the pause to 2–3 seconds. Stopped batches keep everything already read.</p>
  <div id="prog"></div>`;
  const plan = async () => {
    try { const p = await api(`/extraction/plan?model=${encodeURIComponent(state.model)}&since=${$("#since").value}`); $("#plan").innerHTML = `<b>${int(p.to_read)}</b> articles are waiting for <b>${esc(state.model)}</b>; ${int(p.already_read)} are already read. Roundups and articles naming more than three companies are skipped.`; } catch (e) { $("#plan").textContent = e.message; }
    const needLLM = state.model !== state.models.rule_model;
    $("#ollamaNote").innerHTML = needLLM && !ol.running ? `<div class="note-line bad">Ollama is not running, so ${esc(state.model)} cannot answer. Open the Ollama app, then reload this page.</div>` : needLLM && !ol.models.includes(state.model) ? `<div class="note-line warn">Ollama does not list ${esc(state.model)}. Install it with <code>ollama pull ${esc(state.model)}</code>.</div>` : state.model === state.models.rule_model ? '<div class="note-line">rule-demo is a word list, not a language model. It lets you try the whole app without Ollama. Do not report its numbers as model results.</div>' : "";
    $("#start").disabled = needLLM && !ol.running;
  };
  bindModel(view, "model", plan); $("#since").addEventListener("change", plan); plan();
  const draw = (j) => {
    if (!j || j.state === "idle") { $("#prog").innerHTML = ""; return; }
    const running = ["starting", "running", "stopping"].includes(j.state);
    $("#start").disabled = running; $("#stop").disabled = !running;
    const pctDone = j.total ? (j.done / j.total) * 100 : 0;
    $("#prog").innerHTML = `<h2>${running ? "Reading…" : j.state === "finished" ? "Finished" : j.state === "stopped" ? "Stopped" : "Stopped with an error"}</h2>
    <div class="progress" role="progressbar" aria-valuenow="${Math.round(pctDone)}" aria-valuemin="0" aria-valuemax="100"><i style="width:${pctDone}%"></i></div>
    <p>${int(j.done)} of ${int(j.total)} read · ${secs(j.elapsed_s)} elapsed${running && j.eta_s ? ` · about ${secs(j.eta_s)} left` : ""}</p>
    <p><span class="pos">${int(j.grounded)} quotes found</span> · <span class="neg">${int(j.fabricated)} not in article</span> · ${int(j.empty)} no quote${j.failed ? ` · <span class="neg">${int(j.failed)} failed</span>` : ""}</p>
    ${j.error ? `<div class="note-line bad">${esc(j.error)}</div>` : ""}
    ${j.recent.length ? `<table><thead><tr><th>Latest answers</th><th>Gate</th></tr></thead><tbody>${[...j.recent].reverse().map((x) => `<tr><td>${esc(x.symbol)}: ${esc(x.title)}</td><td>${x.quote_ok === 1 ? stamp("ok", "Quote found") : x.quote_ok === 0 ? stamp("no", "Not in article") : stamp("wait", "No quote")}</td></tr>`).join("")}</tbody></table>` : ""}`;
    if (!running) { clearInterval(extractTimer); plan(); }
  };
  const poll = async () => { try { draw(await api("/extraction/status", { noWorld: true })); } catch (e) { /* page changed */ } };
  clearInterval(extractTimer); extractTimer = setInterval(poll, 1000); poll();
  $("#start").addEventListener("click", async () => {
    try { await api("/extraction/start", { body: { world: state.world, model: state.model, limit: +$("#lim").value, sleep: +$("#slp").value, since: $("#since").value || null } }); clearInterval(extractTimer); extractTimer = setInterval(poll, 1000); poll(); } catch (e) { toast(e.message, true); }
  });
  $("#stop").addEventListener("click", async () => { await api("/extraction/stop", { method: "POST", noWorld: true }); toast("Stopping after the current article."); });
};

pages.hypotheses = async (view) => {
  await ensureMeta();
  view.innerHTML = heading("Hypotheses", "Eight claims the project set out to test, scored from your saved runs. A verdict only counts once there is enough data; until then it says so.") + `<div class="row gap">${modelSelect()}</div><div id="h">${busy("Scoring…")}</div>`;
  const load = async () => {
    const h = await api(`/hypotheses?model=${encodeURIComponent(state.model)}`);
    const fmt = (e) => (e.value === null || e.value === undefined ? "–" : (fmtBy[e.fmt] || num)(e.value));
    $("#h").innerHTML = `<h2>From article to signal</h2>${funnelHtml(h.funnel)}<h2>Verdicts</h2>` + h.items.map((i) => `<div class="hyp"><div class="id">${i.id}</div><div><h3>${esc(i.title)}</h3><p class="sub">${esc(i.question)}</p></div><div class="stamp-cell">${verdictStamp(i.verdict)}</div><div class="ev">${i.evidence.map((e) => `<div><b>${fmt(e)}</b>${esc(e.label)}</div>`).join("")}<div><b>${int(i.n)}${i.n_needed ? " / " + int(i.n_needed) : ""}</b>${i.id === "H6" ? "models run" : "data points / needed"}</div></div></div>`).join("") +
      `<p class="sub gap">Thresholds: quotes found at least ${pct(h.thresholds.grounded_share, 0)}, at least ${h.thresholds.min_pairs} data points, deflated Sharpe at least ${h.thresholds.dsr}. They live at the top of <code>marketmind/services.py</code>; set them before you look at results.</p>`;
  };
  bindModel(view, "model", load); load();
};

pages.signals = async (view) => {
  await ensureMeta();
  const strats = state.strategies.filter((s) => s.id !== "momentum");
  view.innerHTML = heading("Today's signals", "What the strategy would do at 09:00 IST on the next trading day, with the risk gate applied to an empty paper account. Nothing is sent anywhere: you decide what to do with it.") + `
  <div class="row gap"><label class="f">Strategy<select id="st">${strats.map((s) => `<option value="${s.id}">${esc(s.label)}</option>`).join("")}</select></label>${modelSelect()}<button class="btn alt" id="reload" style="align-self:end">Refresh</button></div><div id="sig"></div><h2>Paper log</h2><div id="log"></div>`;
  let last = null;
  const load = async () => {
    $("#sig").innerHTML = busy("Working out the signals…");
    try {
      const p = new URLSearchParams({ strategy: $("#st").value, model: state.model, world: state.world });
      const d = await (await fetch("/api/signals?" + p)).json(); if (d.detail) throw new Error(d.detail); last = d;
      const rows = d.signals;
      $("#sig").innerHTML = `<h2>${esc(d.date)}</h2><p class="sub">${int(d.articles_in_window)} articles in the 24 hours before the decision. ${d.last_news ? "Newest arrived " + esc(dateShort(d.last_news)) + "." : ""}</p>${d.note ? `<div class="note-line warn">${esc(d.note)}</div>` : ""}` + (rows.length ? `<div class="wrap"><table><thead><tr><th>Stock</th><th class="n">Signal</th><th class="n">Confidence</th><th>Decision</th><th class="n">Amount</th><th class="n">About</th><th>Evidence</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${esc(r.company)}<div class="muted">${esc(r.symbol)}</div></td><td class="n ${cls(r.score)}">${num(r.score)}</td><td class="n">${num(r.confidence)}</td><td>${r.allowed ? stamp("ok", "Buy") : stamp("no", "Blocked")}${r.allowed ? "" : `<div class="sub">${esc(r.reasons.join(", ").replace(/_/g, " ").replace(/blocked:/g, ""))}</div>`}</td><td class="n">${r.allowed ? inr(r.notional) : "–"}</td><td class="n">${r.allowed && r.shares ? int(r.shares) + " sh" : "–"}</td><td>${(r.evidence || []).slice(0, 2).map((e) => e.quote ? `<mark style="background:var(--marker)">${esc(e.quote)}</mark>` : "").join("<br>")}</td></tr>`).join("")}</tbody></table></div><div class="row gap"><button class="btn" id="rec" ${rows.some((r) => r.allowed) ? "" : "disabled"}>Record in the paper log</button></div>` : d.note ? "" : empty("No signals", "Nothing passed the gates for this date."));
      $("#rec")?.addEventListener("click", async () => { const s = await api("/signals/record", { body: { world: state.world, payload: last } }); toast(`Recorded ${s.saved} signal(s) for ${s.date}.`); loadLog(); });
    } catch (e) { $("#sig").innerHTML = `<div class="note-line bad">${esc(e.message)}</div>`; }
  };
  const loadLog = async () => {
    const l = await api("/paper");
    $("#log").innerHTML = l.entries.length ? `<p class="sub">${int(l.scored)} recorded signals have a price after them: ${pct(l.hit_rate, 0)} rose, average open-to-next-open move ${pct(l.mean_return, 2)} before costs.</p><div class="wrap"><table><thead><tr><th>Date</th><th>Strategy</th><th>Stock</th><th class="n">Signal</th><th class="n">Move since</th></tr></thead><tbody>${l.entries.flatMap((e) => e.signals.map((s) => `<tr><td>${esc(e.date)}</td><td>${esc(e.strategy)}</td><td>${esc(s.symbol)}</td><td class="n">${num(s.score)}</td><td class="n ${cls(s.ret)}">${pct(s.ret, 2)}</td></tr>`)).join("")}</tbody></table></div>` : empty("Nothing recorded", "Record a day's signals, then come back after the next prices arrive to see how they did.");
  };
  $("#st").addEventListener("change", load); $("#reload").addEventListener("click", load); bindModel(view, "model", load);
  load(); loadLog();
};

pages.settings = async (view) => {
  const s = await api("/settings", { noWorld: true });
  const rows = (o) => Object.entries(o).map(([k, v]) => `<tr><td>${esc(k.replace(/_/g, " "))}</td><td class="n">${esc(v === null ? "latest" : v)}</td></tr>`).join("");
  view.innerHTML = heading("Settings", "These come from <code>config.yaml</code>. Edit the file to change defaults; the run form overrides them for a single run.") + `
  <div class="split"><div><h2>Backtest</h2><table><tbody>${rows(s.backtest)}</tbody></table><h2>Risk gate</h2><table><tbody>${rows(s.risk)}</tbody></table></div>
  <div><h2>Trading costs</h2><table><tbody>${rows(s.costs)}</tbody></table><h2>Cost of one round trip</h2><div class="row"><label class="f">Trade value (₹)<input id="cv" type="number" value="100000" step="10000"></label><label class="f">Holding style<select id="cm"><option>delivery</option><option>intraday</option></select></label></div><div id="cres"></div></div></div>`;
  const calc = async () => {
    const c = await api(`/cost?value=${$("#cv").value}&mode=${$("#cm").value}`);
    const line = (k) => `<tr><td>${k}</td><td class="n">${inr(c.buy[k])}</td><td class="n">${inr(c.sell[k])}</td></tr>`;
    $("#cres").innerHTML = `<table><thead><tr><th></th><th class="n">Buy</th><th class="n">Sell</th></tr></thead><tbody>${["brokerage", "stt", "stamp", "dp", "exchange", "sebi", "gst"].map(line).join("")}<tr><td><b>Total</b></td><td class="n"><b>${inr(c.buy.total)}</b></td><td class="n"><b>${inr(c.sell.total)}</b></td></tr></tbody></table><p class="sub">A round trip costs ${inr(c.round_trip)}, which is ${pct(c.round_trip_pct, 2)} of the trade. A strategy has to earn more than this on every trade before it makes money.</p>`;
  };
  $("#cv").addEventListener("input", calc); $("#cm").addEventListener("change", calc); calc();
};

// ---------------------------------------------------------------- router
const NAV = [["overview", "Overview"], ["run", "Run a backtest"], ["results", "Results"], ["articles", "Articles"], ["read", "Read articles"], ["hypotheses", "Hypotheses"], ["signals", "Today's signals"], ["settings", "Settings"]];
$("#links").innerHTML = NAV.map(([k, l]) => `<li><a href="#/${k}" data-k="${k}">${l}</a></li>`).join("");

async function route() {
  const key = (location.hash.replace(/^#\//, "") || "overview").split("?")[0];
  const page = pages[key] || pages.overview;
  $$("#links a").forEach((a) => (a.getAttribute("data-k") === key ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  $$(".world button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.world === state.world));
  $("#banner").innerHTML = state.world === "demo" ? '<div class="banner"><b>Demo data.</b> Synthetic prices and news, and a word-list stand-in for the language model that rewords about one quote in eight so the evidence gate has something to catch. Nothing here describes real markets.</div>' : "";
  clearInterval(extractTimer); killCharts();
  const view = $("#view"); view.innerHTML = busy("Loading…");
  try { await page(view); } catch (e) { view.innerHTML = `<h1>Something went wrong</h1><div class="note-line bad">${esc(e.message)}</div><p class="sub">Check the terminal running the app for details, then reload.</p>`; }
  window.scrollTo(0, 0);
}
$$(".world button").forEach((b) => b.addEventListener("click", () => { state.world = b.dataset.world; state.model = null; localStorage.setItem("mm.world", state.world); route(); }));
window.addEventListener("hashchange", route);
route();
