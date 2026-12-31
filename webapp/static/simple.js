/* MarketMind, end-user view: two tabs. Picks (what may rise or fall) and How it decided. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => (x === null || x === undefined ? "–" : (x * 100).toFixed(d) + "%");
const stamp = (k, t) => `<span class="stamp ${k}">${esc(t)}</span>`;
const state = { world: localStorage.getItem("mm.world") || "real", tab: "picks", data: null, sel: null, mode: localStorage.getItem("mm.mode") || "combined" };

async function load() {
  $("#view").innerHTML = '<p class="sub"><span class="spin"></span> Reading this morning\'s news…</p>';
  try {
    const r = await fetch(`/api/outlook?world=${state.world}&mode=${state.mode}`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    state.data = d;
    const all = [...d.rises, ...d.falls];
    if (!state.sel || !d.stocks[state.sel]) state.sel = all.length ? all[0].symbol : Object.keys(d.stocks)[0] || null;
  } catch (e) { state.data = { error: e.message }; }
  render();
}

const BASIS = { "news+price": "news + price", price: "price history", news: "news" };
function meter(s) {
  const w = Math.round(Math.abs(s.score) * 100);
  const src = s.basis === "news" ? `${s.n_used} article${s.n_used === 1 ? "" : "s"}` : BASIS[s.basis] || "";
  return `<div class="meter"><span class="bar"><i style="width:${w}%"></i></span>${esc(s.strength)} signal · ${esc(src)}${s.agree === true ? ' · <span class="pos">news and price agree</span>' : ""}</div>`;
}
function pickRow(s) {
  return `<button class="pick" data-sym="${esc(s.symbol)}"><div class="name"><span>${esc(s.company)}</span><span class="sym">${esc(s.symbol)}</span></div><div class="why">${esc(s.headline)}</div>${meter(s)}</button>`;
}

const MODES = [["combined", "News + price"], ["news", "News only"], ["price", "Price only"]];
const MODE_TEXT = { combined: "Verified news and the price trend, combined", news: "Verified news only", price: "Previous prices only: no news used" };
function renderPicks(d) {
  const tr = d.track_record;
  const trust = tr
    ? `<p class="trust sub">Track record: in past tests, ${d.mode === "news" ? "when the news pointed up" : "when this strategy bought"}, the stock rose the next day <b>${pct(tr.right_share)}</b> of the time across ${tr.n.toLocaleString("en-IN")} calls. That is a short, noisy history, so treat it as a lean, not a promise.</p>`
    : `<p class="trust sub">No track record yet for this view. Run its strategy in the <a href="/lab#/run">Lab view</a> to see how past calls performed.</p>`;
  const none = (t) => `<div class="empty"><b>${t}</b></div>`;
  const seg = `<div class="seg" role="group" aria-label="Based on">${MODES.map(([k, l]) => `<button data-mode="${k}" aria-pressed="${k === d.mode}">${l}</button>`).join("")}</div>`;
  const total = d.n_rises + d.n_falls;
  const fb = d.fallback
    ? `<p class="notice"><b>Showing the picks for ${esc(d.date)}.</b> The picks for ${esc(d.fallback.next_date)} appear once enough of its news has been collected and read. The daily update runs early each morning.</p>`
    : "";
  $("#view").innerHTML = `<h1>${esc(d.date)}</h1>${fb}${seg}<p class="sub" style="margin-top:.5rem">${MODE_TEXT[d.mode]}.</p>
  <p class="lede">${total ? `This points <b>up</b> for ${d.n_rises} stock${d.n_rises === 1 ? "" : "s"} and <b>down</b> for ${d.n_falls}${total > d.rises.length + d.falls.length ? "; the strongest are shown" : ""}. Tap one to see how it was decided.` : "Nothing gives a clear lean today."}</p>
  <div class="cols">
    <section class="col rise"><h2>May rise <small>${d.n_rises}</small></h2>${d.rises.length ? d.rises.map(pickRow).join("") : none("No stock leans up today")}</section>
    <section class="col fall"><h2>May fall <small>${d.n_falls}</small></h2>${d.falls.length ? d.falls.map(pickRow).join("") : none("No stock leans down today")}</section>
  </div>${trust}
  <p class="hint">${d.articles_in_window} articles were read. ${d.ignored} stock${d.ignored === 1 ? " had" : "s had"} news but no clear call.</p>`;
  $$(".pick").forEach((b) => b.addEventListener("click", () => { state.sel = b.dataset.sym; setTab("why"); }));
  $$(".seg button").forEach((b) => b.addEventListener("click", () => { state.mode = b.dataset.mode; localStorage.setItem("mm.mode", state.mode); state.sel = null; load(); }));
}

const LABEL = { used: ["ok", "Used"], "blocked:quote_not_in_article": ["no", "Rejected: quote not in article"], "abstain:no_quote": ["wait", "Skipped: no quote"], "skip:not_main_subject": ["wait", "Skipped: not about this company"], "skip:neutral": ["wait", "Skipped: no direction"] };
function mark(text, quote) {
  if (!quote) return esc(text);
  const frags = quote.split(/\.{2,}|…/).map((f) => f.trim()).filter(Boolean);
  let from = 0, out = "";
  for (const f of frags) {
    const re = new RegExp(f.split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("[\\s\\W]+"), "i");
    const m = re.exec(text.slice(from)); if (!m) continue;
    const s = from + m.index, e = s + m[0].length;
    out += esc(text.slice(from, s)) + `<mark>${esc(text.slice(s, e))}</mark>`; from = e;
  }
  return out ? out + esc(text.slice(from)) : esc(text);
}

const f1 = (x) => (x === null || x === undefined ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(1) + "%");
function renderWhy(d) {
  const syms = Object.values(d.stocks).sort((a, b) => Math.abs(b.score) * b.confidence - Math.abs(a.score) * a.confidence);
  const s = d.stocks[state.sel];
  const how = `<h1>How it decided</h1><p class="lede">Every call goes through the same checks. Nothing is guessed: news that cannot be backed up does not count, and price signals use only prices from before today.</p>
  <div class="how-grid five"><div><b>Read the news</b>Collect articles from the last 24 hours that name the company.</div><div><b>Understand each one</b>A language model says what happened, whether it is good or bad, and how big.</div><div><b>Check the evidence</b>The model must quote the article word for word. No matching quote, no vote.</div><div><b>Check the price history</b>Trend, momentum and stretch from previous prices only.</div><div><b>Combine and sanity-check</b>Blend the two, then apply position and risk limits.</div></div>`;
  if (!s) { $("#view").innerHTML = how + '<div class="empty"><b>No stocks to explain yet</b>Once articles have been read or prices loaded, each stock appears here with its full reasoning.</div>'; return; }
  const list = syms.map((x) => `<button data-sym="${esc(x.symbol)}" aria-current="${x.symbol === state.sel}">${esc(x.company)}<span class="tag ${x.direction === "rise" ? "pos" : x.direction === "fall" ? "neg" : "muted"}">${x.direction === "rise" ? "up" : x.direction === "fall" ? "down" : "no call"}</span></button>`).join("");
  const art = s.items.map((i) => {
    let [k, l] = LABEL[i.status] || ["wait", i.status];
    if (i.status === "skip:neutral" && i.quote_ok === 1) l = "Quote found, but neutral: no direction";
    return `<article class="evidence" style="grid-template-columns:minmax(0,1fr) auto"><div><div class="title">${esc(i.title)}</div><div class="meta">${esc(String(i.available_at || i.date || "").slice(0, 10))}</div>
      ${i.quote_ok === 0 ? `<div class="claim"><small>The model claimed this quote, but it is not in the article</small>${esc(i.quote)}</div>` : `<div class="body">${i.quote_ok === 1 ? mark(i.title, i.quote) : esc(i.title)}</div>`}
      ${i.status === "used" || i.status.startsWith("blocked") ? `<div class="read">Model read it as: ${esc(String(i.event_type).replace(/_/g, " "))}, ${esc(i.direction)}, ${esc(i.magnitude)} impact</div>` : ""}</div><div class="verdict">${stamp(k, l)}</div></article>`;
  }).join("");
  const p = s.price;
  const priceHtml = p ? `<table><tbody>
      <tr><td>Last 5 days</td><td class="n ${p.ret5 >= 0 ? "pos" : "neg"}">${f1(p.ret5)}</td></tr><tr><td>Last 20 days</td><td class="n ${p.ret20 >= 0 ? "pos" : "neg"}">${f1(p.ret20)}</td></tr><tr><td>Last 60 days</td><td class="n ${p.ret60 >= 0 ? "pos" : "neg"}">${f1(p.ret60)}</td></tr>
      <tr><td>Versus 50-day average</td><td class="n">${f1(p.dist_sma50)}</td></tr><tr><td>RSI (14 days)</td><td class="n">${p.rsi14.toFixed(0)}</td></tr><tr><td>Usual yearly swing</td><td class="n">${(p.vol_ann * 100).toFixed(0)}%</td></tr></tbody></table>
      <p>Trend score <b>${s.price_score.toFixed(2)}</b> on a −1 to +1 scale: gains of the last 20 and 60 days measured against how much this stock normally moves. RSI under 30 means sharply oversold; over 70, stretched.</p>` : "<p>Not enough price history for this stock.</p>";
  const f2 = (x) => (x === null || x === undefined ? "–" : x.toFixed(2));
  const combine = s.basis === "news+price"
    ? `<p>News score <b>${f2(s.news_score)}</b> × 0.6 + price score <b>${f2(s.price_score)}</b> × 0.4 = <b>${s.score.toFixed(2)}</b> (scale −1 to +1), confidence <b>${s.confidence.toFixed(2)}</b>.</p><p class="sub">${s.agree ? "News and price point the same way, so confidence goes up." : "News and price point opposite ways, so the score is cut and confidence goes down."}</p>`
    : s.basis === "news" ? `<p>${s.n_used} verified article${s.n_used === 1 ? "" : "s"} gave an average signal of <b>${f2(s.news_score)}</b> with confidence <b>${s.confidence.toFixed(2)}</b>.</p>`
    : s.basis === "price" ? `<p>No verified news for this stock, so the call rests on the price trend alone: score <b>${s.score.toFixed(2)}</b>${d.mode === "combined" ? " (price counts for half its weight when there is no news)" : ""}.</p>`
    : "<p>No article and no price history gave a usable signal, so there is nothing to combine.</p>";
  const dirWord = s.direction === "rise" ? "rise" : s.direction === "fall" ? "fall" : "no clear move";
  $("#view").innerHTML = how + `<div class="why-layout"><nav class="stocklist" aria-label="Stocks">${list}</nav><div>
    <h2 style="margin-top:0">${esc(s.company)} <span class="sym muted" style="font:500 1rem var(--sans)">${esc(s.symbol)}</span></h2>
    <ol class="steps">
      <li><h3>Read the news</h3><p>${s.items.length ? `${s.items.length} article${s.items.length === 1 ? "" : "s"} named this company in the last 24 hours.` : "No article named this company in the last 24 hours."}</p></li>
      ${s.items.length ? `<li><h3>Understand and check each one</h3><p class="sub">Highlighted words are the model's quote, found in the article.</p>${art}</li>` : ""}
      <li><h3>Check the price history</h3>${priceHtml}</li>
      <li><h3>Combine</h3>${combine}</li>
      <li><h3>Result</h3><p class="answer">${s.direction === "none" ? "No call for this stock." : `Likely to ${dirWord}.`} ${s.direction !== "none" ? stamp(s.direction === "rise" ? "ok" : "no", s.direction === "rise" ? "May rise" : "May fall") : ""}</p><p class="sub">${esc(s.verdict.text)}</p></li>
    </ol></div></div>`;
  $$(".stocklist button").forEach((b) => b.addEventListener("click", () => { state.sel = b.dataset.sym; render(); }));
}

function render() {
  $("#banner").innerHTML = state.world === "demo" ? '<div class="banner"><b>Demo.</b> Made-up prices and news, with a simple word-list standing in for the AI model. It shows how the tool works; none of it is real.</div>' : "";
  $$(".world button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.world === state.world));
  const d = state.data;
  if (!d) return;
  if (d.error) { $("#view").innerHTML = `<h1>Something went wrong</h1><div class="note-line bad">${esc(d.error)}</div>`; return; }
  if (d.mode !== "price" && !d.n_rises && !d.n_falls && !Object.keys(d.stocks).length && state.tab === "picks") { renderEmpty(d); return; }
  if (d.no_data) { renderEmpty(d); return; }
  (state.tab === "picks" ? renderPicks : renderWhy)(d);
  window.scrollTo(0, 0);
}
const age = (iso) => { if (!iso) return null; const days = Math.floor((Date.now() - new Date(iso).getTime()) / 864e5); return days <= 0 ? "today" : days === 1 ? "1 day ago" : days + " days ago"; };
function renderEmpty(d) {
  const g = d.diag || {}, real = state.world === "real";
  const line = (ok, text) => `<li class="${ok ? "pos" : "neg"}">${ok ? "✓" : "✗"} ${text}</li>`;
  const pricesOk = g.prices_last && (Date.now() - new Date(g.prices_last).getTime()) / 864e5 <= 4;
  $("#view").innerHTML = `<h1>${d.articles_in_window ? "No clear lean for " + esc(d.date) : "Nothing to show for " + esc(d.date)}</h1>
  <p class="lede">${real ? "A pick needs fresh prices, news from the last 24 hours, and the model's reading of that news. Here is what is missing:" : "No stock has a verified signal for this day."}</p>
  <ul class="checks">
    ${line(pricesOk, g.prices_last ? `Prices run to ${esc(String(g.prices_last).slice(0, 10))} (${age(g.prices_last)})` : "No prices loaded")}
    ${line(d.articles_in_window > 0, `${d.articles_in_window} article${d.articles_in_window === 1 ? "" : "s"} in the 24 hours before the decision${g.news_last ? `; newest arrived ${age(g.news_last)}` : ""}`)}
    ${line(g.waiting_to_read === 0 && d.articles_in_window > 0, `${g.waiting_to_read || 0} recent article${g.waiting_to_read === 1 ? " is" : "s are"} still waiting for the model to read`)}
  </ul>
  ${real && !d.public ? `<div class="row gap"><button class="btn" id="upd">Update everything now</button><span class="sub" id="updmsg">Gets prices, imports news, then has the model read the newest articles (about 40).</span></div><div class="log" id="updlog" hidden></div>` : ""}
  <p class="hint">Prefer to control each step? Use the <a href="/lab">Lab view</a>. You can also switch to Demo at the top.</p>`;
  $("#upd")?.addEventListener("click", updateAll);
}
async function waitTask(name, label) {
  $("#updmsg").innerHTML = `<span class="spin"></span> ${label}`;
  const r = await fetch("/api/tasks/" + name, { method: "POST" });
  if (!r.ok) throw new Error((await r.json()).detail || "Could not start " + name);
  for (;;) {
    await new Promise((x) => setTimeout(x, 1200));
    const t = await (await fetch("/api/tasks")).json();
    const log = $("#updlog"); log.hidden = false; log.textContent = (t.log || []).slice(-12).join("\n"); log.scrollTop = log.scrollHeight;
    if (t.state !== "running") { if (t.state !== "finished") throw new Error(label.replace("…", "") + " failed. See the log below."); return; }
  }
}
async function updateAll() {
  $("#upd").disabled = true;
  try {
    const st = await (await fetch("/api/status?world=real")).json();
    if (!st.ollama.running) throw new Error("Ollama is not running. Open the Ollama app, then press Update again.");
    await waitTask("fetch_prices", "Updating prices…");
    await waitTask("import_news", "Importing news…");
    $("#updmsg").innerHTML = '<span class="spin"></span> The model is reading the newest articles…';
    const since = new Date(Date.now() - 3 * 864e5).toISOString().slice(0, 10);
    const r = await fetch("/api/extraction/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ world: "real", model: state.data.model, limit: 40, sleep: 1, since }) });
    if (!r.ok) throw new Error((await r.json()).detail);
    for (;;) {
      await new Promise((x) => setTimeout(x, 1500));
      const j = await (await fetch("/api/extraction/status")).json();
      $("#updmsg").innerHTML = `<span class="spin"></span> The model has read ${j.done || 0} of ${j.total || "?"} articles…`;
      if (!["starting", "running", "stopping"].includes(j.state)) { if (j.state === "error") throw new Error(j.error || "Reading failed"); break; }
    }
    await load();
  } catch (e) { $("#upd").disabled = false; $("#updmsg").textContent = e.message; $("#updmsg").className = "neg"; }
}
function setTab(t) { state.tab = t; $("#t-picks").setAttribute("aria-selected", t === "picks"); $("#t-why").setAttribute("aria-selected", t === "why"); render(); }
$("#t-picks").addEventListener("click", () => setTab("picks"));
$("#t-why").addEventListener("click", () => setTab("why"));
$$(".world button").forEach((b) => b.addEventListener("click", () => { state.world = b.dataset.world; localStorage.setItem("mm.world", state.world); state.sel = null; load(); }));
load();