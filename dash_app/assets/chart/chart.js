/* Live chart page (board T11, slice S2b). One page for every front end: it subscribes to the local market data hub
   (core/market_data/hub.py) and moves the last candle in place, so nothing is redrawn on a tick.
   URL parameters: symbol, interval, days, port. All times on the chart are UTC. */
(function () {
  "use strict";
  const q = new URLSearchParams(location.search);
  const symbol = (q.get("symbol") || "BTCUSDT").toUpperCase();
  const interval = q.get("interval") || "1m";
  const days = Number(q.get("days")) || 2;
  const port = Number(q.get("port")) || 8765;
  const RETRY_MS = 3000;
  const SILENT_MS = 90000;      // the hub sends a quote at least every 60 s, so a longer silence means a problem
  const el = (id) => document.getElementById(id);

  // Colours come from core/design_tokens.py (CSS variables of the Dash page around this frame); the fallbacks are the same values.
  let css = null;
  try { css = getComputedStyle(window.parent.document.documentElement); } catch (e) { /* opened on its own or from a file */ }
  const token = (name, fallback) => (css && css.getPropertyValue("--color-" + name).trim()) || fallback;
  const C = {
    bg: token("surface-base", "#0d1117"), text: token("text-muted", "#8b949e"), grid: token("border", "#30363d"),
    up: token("up", "#3fb950"), down: token("down-strong", "#f85149"), warn: token("warn", "#e3b341"),
  };
  const BADGE = { "Live": C.up, "Delayed": C.warn, "Stale": C.down, "Market closed": C.text, "Connecting": C.text };

  const LWC = window.LightweightCharts;
  const chart = LWC.createChart(el("chart"), {
    autoSize: true,
    layout: { background: { color: C.bg }, textColor: C.text, attributionLogo: true },   // attribution is a licence condition
    grid: { vertLines: { color: C.grid }, horzLines: { color: C.grid } },
    timeScale: { timeVisible: !/[dw]k?$/i.test(interval), secondsVisible: false },
  });
  const candles = chart.addSeries(LWC.CandlestickSeries, {
    upColor: C.up, downColor: C.down, wickUpColor: C.up, wickDownColor: C.down, borderVisible: false,
  });
  const volume = chart.addSeries(LWC.HistogramSeries, { priceScaleId: "volume", priceFormat: { type: "volume" }, color: C.grid,
    lastValueVisible: false, priceLineVisible: false });
  chart.priceScale("volume").applyOptions({ scaleMargins: { top: 0.85, bottom: 0 } });

  let lastTime = 0, lastMessage = Date.now(), source = "";
  el("title").textContent = symbol + " " + interval;

  function badge(text, color) {
    el("badge").textContent = text;
    el("badge").style.color = color || BADGE[text] || C.down;
  }
  function info(text) { el("info").textContent = text; }
  function decimals(p) { return p >= 100 ? 2 : p >= 1 ? 4 : 8; }
  function ago(s) { return s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : Math.round(s / 3600) + " h"; }
  const candle = (b) => ({ time: b[0] / 1000, open: b[1], high: b[2], low: b[3], close: b[4] });

  function onHistory(m) {
    if (!m.bars.length) {
      badge("No data");
      info("no source answered: " + m.attempts.map((a) => a.join(" ")).join(", "));
      return;
    }
    const d = decimals(m.bars[m.bars.length - 1][4]);
    candles.applyOptions({ priceFormat: { type: "price", precision: d, minMove: Math.pow(10, -d) } });
    candles.setData(m.bars.map(candle));
    volume.setData(m.bars.map((b) => ({ time: b[0] / 1000, value: b[5] })));
    lastTime = m.bars[m.bars.length - 1][0];
    source = m.source;
    const failed = m.attempts.filter((a) => a[1] !== "ok").map((a) => a[0]);
    info("bars: " + source + (failed.length ? " (fallback, no answer from " + failed.join(", ") + ")" : "") + " · times in UTC");
    chart.timeScale().scrollToRealTime();
  }

  function onBar(m) {
    if (m.bar[0] < lastTime) return;            // the library refuses updates older than the last bar
    lastTime = m.bar[0];
    candles.update(candle(m.bar));
    if (m.bar[5] > 0) volume.update({ time: m.bar[0] / 1000, value: m.bar[5] });
  }

  function onQuote(m) {
    el("price").textContent = m.price.toFixed(decimals(m.price));
    badge(m.status);
    el("badge").title = "price from " + m.source + ", " + ago(m.age_s) + " old";
  }

  function connect() {
    let known = false;                          // becomes true once the other side has proved to be our hub
    const ws = new WebSocket("ws://127.0.0.1:" + port);
    ws.onopen = () => { lastMessage = Date.now(); ws.send(JSON.stringify({ op: "subscribe", symbol, interval, days })); };
    ws.onmessage = (ev) => {
      let m = null;
      try { m = JSON.parse(ev.data); } catch (e) { /* handled below */ }
      if (!known && !(m && (m.type === "history" || m.type === "error"))) {
        badge("Wrong service");
        info("port " + port + " is used by another program; set MARKET_HUB_PORT to a free port and restart");
        ws.onclose = null;
        ws.close();
        return;
      }
      known = true;
      lastMessage = Date.now();
      if (m.type === "history") onHistory(m);
      else if (m.type === "bar" && m.symbol === symbol && m.interval === interval) onBar(m);
      else if (m.type === "quote" && m.symbol === symbol) onQuote(m);
      else if (m.type === "error") { badge("Error"); info(m.message); }
    };
    ws.onclose = () => { badge("Disconnected"); setTimeout(connect, RETRY_MS); };   // a new connection reloads the history
  }

  setInterval(() => { if (Date.now() - lastMessage > SILENT_MS && lastTime) badge("No updates"); }, 5000);
  connect();
})();
