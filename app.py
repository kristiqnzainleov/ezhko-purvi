"""Уеб интерфейс за Ежко Първи – с жива картина на спайковете на невроните.

Пускане:  .venv/bin/python app.py
После отвори http://127.0.0.1:7861
"""
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chat import model, reply_stream

HOST, PORT = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", 7861))
SHOWN = 64   # колко неврона от всеки слой се показват в картината

AVATAR = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<defs><radialGradient id="g" cx="35%" cy="30%" r="80%"><stop offset="0" stop-color="#8b7bff"/>
<stop offset=".6" stop-color="#4b3bd6"/><stop offset="1" stop-color="#1c1660"/></radialGradient></defs>
<circle cx="32" cy="32" r="32" fill="url(#g)"/>
<path d="M6 40h9l4-11 6 22 6-30 5 19h22" fill="none" stroke="#5ff2e0" stroke-width="2.6"
 stroke-linecap="round" stroke-linejoin="round" opacity=".55"/>
<text x="32" y="42" text-anchor="middle" font-family="-apple-system,Segoe UI,Roboto,sans-serif"
 font-size="30" font-weight="700" fill="#fff">Е</text></svg>"""

PAGE = r"""<!DOCTYPE html>
<html lang="bg">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ежко Първи</title>
<link rel="icon" href="/avatar.svg">
<style>
  :root {
    --bg: #f5f5fb; --surface: #ffffff; --ink: #17162b; --muted: #6f6d88;
    --line: #e3e2f0; --accent: #5b4bea; --accent-ink: #ffffff; --spark: #0fb5a3;
    --user: #e9e7fb; --raster-bg: #0f0e22; --shadow: 0 1px 2px rgba(30,20,90,.05), 0 8px 28px rgba(30,20,90,.08);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0d0c1d; --surface: #171630; --ink: #ecebfa; --muted: #9593b4;
      --line: #2a2850; --accent: #7a6cff; --accent-ink: #ffffff; --spark: #5ff2e0;
      --user: #26244a; --raster-bg: #09081a; --shadow: 0 1px 2px rgba(0,0,0,.4), 0 8px 28px rgba(0,0,0,.45);
    }
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg); color: var(--ink);
    font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    -webkit-font-smoothing: antialiased; display: flex; flex-direction: column;
  }
  button { font: inherit; color: inherit; cursor: pointer; }

  .top { display: flex; align-items: center; gap: 12px; padding: 12px 20px; border-bottom: 1px solid var(--line); }
  .avatar { flex: none; width: 34px; height: 34px; border-radius: 50%; display: block; }
  .who { flex: 1; min-width: 0; line-height: 1.25; }
  .who b { display: block; font-size: 15px; font-weight: 650; }
  .who span { font-size: 12.5px; color: var(--muted); }
  .ghost {
    background: none; border: 1px solid var(--line); border-radius: 10px; padding: 6px 12px;
    font-size: 13.5px; white-space: nowrap; transition: background .15s, border-color .15s;
  }
  .ghost:hover { background: var(--surface); border-color: var(--muted); }
  .ghost[aria-pressed="true"] { border-color: var(--accent); color: var(--accent); }

  .main { flex: 1; min-height: 0; display: flex; }
  .chat { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  #scroll { flex: 1; overflow-y: auto; }
  .col { width: 100%; max-width: 740px; margin: 0 auto; padding: 0 20px; }
  #log { display: flex; flex-direction: column; gap: 22px; padding: 28px 0; }
  #log:empty { display: none; }
  .row { display: flex; gap: 12px; animation: rise .28s ease both; }
  @keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
  .row.user { justify-content: flex-end; }
  .row.user .text { background: var(--user); padding: 9px 16px; border-radius: 20px 20px 6px 20px; max-width: 78%; }
  .row.bot .avatar { width: 32px; height: 32px; }
  .row.bot .text { flex: 1; min-width: 0; padding-top: 3px; }
  .text { white-space: pre-wrap; overflow-wrap: anywhere; }
  .row.error .text { color: #d0453a; }

  .caret {
    display: inline-block; width: 9px; height: 1.05em; margin-left: 2px; border-radius: 2px;
    background: var(--spark); vertical-align: text-bottom; animation: blink 1s steps(2, start) infinite;
  }
  @keyframes blink { to { visibility: hidden; } }
  .thinking { display: inline-flex; gap: 5px; align-items: center; height: 1.6em; }
  .thinking i { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); animation: bounce 1.1s ease-in-out infinite; }
  .thinking i:nth-child(2) { animation-delay: .15s; }
  .thinking i:nth-child(3) { animation-delay: .3s; }
  @keyframes bounce { 0%, 60%, 100% { transform: none; opacity: .45; } 30% { transform: translateY(-5px); opacity: 1; } }

  #welcome { text-align: center; padding: 9vh 0 24px; animation: rise .4s ease both; }
  #welcome[hidden] { display: none; }
  #welcome .avatar { width: 104px; height: 104px; margin: 0 auto 20px; box-shadow: 0 0 0 6px color-mix(in srgb, var(--accent) 14%, transparent), var(--shadow); }
  #welcome h1 { font-size: 28px; line-height: 1.2; margin: 0 0 8px; font-weight: 680; letter-spacing: -0.02em; }
  #welcome p { margin: 0 auto; max-width: 440px; color: var(--muted); min-height: 1.6em; transition: opacity .2s; }
  #welcome p.gone { opacity: 0; }
  #welcome .caret { width: 2px; height: 1.1em; border-radius: 1px; }

  .dock { padding-bottom: 14px; }
  .composer {
    display: flex; align-items: flex-end; gap: 8px; background: var(--surface);
    border: 1px solid var(--line); border-radius: 26px; padding: 8px 8px 8px 20px;
    box-shadow: var(--shadow); transition: border-color .15s;
  }
  .composer:focus-within { border-color: var(--accent); }
  textarea { flex: 1; min-width: 0; resize: none; border: 0; outline: 0; background: none; font: inherit; color: inherit; padding: 7px 0; max-height: 140px; }
  textarea::placeholder { color: var(--muted); }
  #send {
    flex: none; width: 38px; height: 38px; border-radius: 50%; border: 0; background: var(--accent);
    color: var(--accent-ink); display: grid; place-items: center; transition: transform .12s, opacity .15s;
  }
  #send:hover:not(:disabled) { transform: scale(1.06); }
  #send:disabled { opacity: .35; cursor: default; }
  .note { text-align: center; font-size: 12px; color: var(--muted); margin: 9px 0 0; }

  /* Панел с невроните */
  .brain { flex: none; width: 300px; border-left: 1px solid var(--line); padding: 18px 18px 14px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  .brain[hidden] { display: none; }
  .brain h2 { font-size: 13px; font-weight: 650; margin: 0; letter-spacing: .02em; text-transform: uppercase; color: var(--muted); }
  .brain p { font-size: 13px; color: var(--muted); margin: 0; line-height: 1.5; }
  canvas { width: 100%; height: auto; display: block; border-radius: 10px; background: var(--raster-bg); }
  .rates { display: grid; gap: 7px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  .rate { display: grid; grid-template-columns: 58px 1fr 38px; align-items: center; gap: 8px; }
  .bar { height: 6px; border-radius: 3px; background: var(--line); overflow: hidden; }
  .bar i { display: block; height: 100%; width: 0; background: var(--spark); transition: width .12s; }
  .legend { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  @media (max-width: 900px) { .brain { display: none; } #brainToggle { display: none; } }
  @media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
</head>
<body>
  <div class="top">
    <img class="avatar" src="/avatar.svg" alt="">
    <div class="who">
      <b>Ежко Първи</b>
      <span>импулсна невронна мрежа · __PARAMS__ параметъра · snnTorch</span>
    </div>
    <button class="ghost" id="brainToggle" type="button" aria-pressed="true">Неврони</button>
    <button class="ghost" id="reset" type="button">Нов чат</button>
  </div>

  <div class="main">
    <div class="chat">
      <div id="scroll">
        <div class="col">
          <div id="welcome">
            <img class="avatar" src="/avatar.svg" alt="">
            <h1>Здравейте, аз съм Ежко Първи</h1>
            <p id="hint" aria-label="Започнете разговор с Ежко Първи"></p>
          </div>
          <div id="log"></div>
        </div>
      </div>
      <div class="col dock">
        <form class="composer" id="form">
          <textarea id="input" rows="1" placeholder="Напиши съобщение…" autofocus></textarea>
          <button id="send" type="submit" aria-label="Изпрати" disabled>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
          </button>
        </form>
        <p class="note">Ежко Първи е импулсната невронна мрежа на Кристиян Зайнелов, създадена от нулата на 11.12.2026</p>
      </div>
    </div>

    <aside class="brain" id="brain">
      <h2>Невроните на Ежко</h2>
      <p>Всяка точка е спайк – неврон, който е „изстрелял“ импулс за тази буква. Времето тече надясно.</p>
      <canvas id="raster" width="528" height="__H__"></canvas>
      <div class="legend"><span>__LAYERS__ слоя × __SHOWN__ неврона (от __HIDDEN__)</span><span id="tick">0 стъпки</span></div>
      <div class="rates" id="rates"></div>
    </aside>
  </div>

<script>
  const $ = (id) => document.getElementById(id);
  const scroll = $('scroll'), log = $('log'), welcome = $('welcome');
  const form = $('form'), input = $('input'), send = $('send');
  const LAYERS = __LAYERS__, SHOWN = __SHOWN__, TYPE_MS = 24, CELL = 4, GAP = 8;
  let busy = false, session = 0, previous = null;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // ---- Картина на спайковете ----
  const canvas = $('raster'), ctx = canvas.getContext('2d'), COLS = canvas.width / CELL;
  const history = [];   // по една колона за всяка стъпка: [низ от 0/1 за всеки слой]
  let steps = 0;
  const rateBox = $('rates');
  for (let l = 0; l < LAYERS; l++) {
    rateBox.insertAdjacentHTML('beforeend',
      `<div class="rate"><span>Слой ${l + 1}</span><span class="bar"><i id="bar${l}"></i></span><span id="pct${l}">0%</span></div>`);
  }
  function color(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function draw() {
    const spark = color('--spark'), dim = color('--line');
    ctx.fillStyle = color('--raster-bg'); ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (let l = 1; l < LAYERS; l++) {
      ctx.fillStyle = dim; ctx.fillRect(0, l * (SHOWN * CELL + GAP) - GAP / 2 - 1, canvas.width, 1);
    }
    const start = Math.max(0, history.length - COLS);
    for (let c = start; c < history.length; c++) {
      const x = (c - start) * CELL, age = (history.length - 1 - c) / COLS;
      ctx.globalAlpha = 1 - age * 0.75; ctx.fillStyle = spark;
      history[c].forEach((bits, l) => {
        const y0 = l * (SHOWN * CELL + GAP);
        for (let n = 0; n < bits.length; n++) if (bits[n] === '1') ctx.fillRect(x, y0 + n * CELL, CELL - 1, CELL - 1);
      });
    }
    ctx.globalAlpha = 1;
  }
  function pushSpikes(s, r) {
    history.push(s); if (history.length > COLS * 2) history.splice(0, history.length - COLS);
    steps++; $('tick').textContent = steps + ' стъпки';
    r.forEach((v, l) => { $('bar' + l).style.width = (v * 100).toFixed(0) + '%'; $('pct' + l).textContent = (v * 100).toFixed(0) + '%'; });
    if (!$('brain').hidden) draw();
  }
  draw();

  // ---- Отговорът идва като редове JSON: {"s": спайкове, "r": активност, "c": видим текст} ----
  async function* events(message, previous) {
    const res = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message, previous }),
    });
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, nl); buffer = buffer.slice(nl + 1);
        if (line) yield JSON.parse(line);
      }
    }
  }

  // Откъде идват събитията: от сървъра (app.py) или, в HuggingFace Space, от мрежата в браузъра (ezhko.js).
  const source = window.ezhkoEvents || events;

  const HINT = 'Започнете разговор с Ежко Първи';
  let hintRun = 0;
  async function typeHint() {
    const run = ++hintRun, hint = $('hint');
    const caret = document.createElement('span'); caret.className = 'caret';
    hint.textContent = ''; hint.appendChild(caret);
    await sleep(450);
    for (const ch of HINT) {
      if (run !== hintRun) return;
      caret.before(ch);
      await sleep(ch === ' ' ? 70 : 38 + Math.random() * 40);
    }
    await sleep(1600);
    if (run === hintRun) caret.remove();
  }
  const toBottom = () => { scroll.scrollTop = scroll.scrollHeight; };
  const refresh = () => { send.disabled = busy || !input.value.trim(); $('hint').classList.toggle('gone', input.value.length > 0); };

  function addRow(kind) {
    const row = document.createElement('div'); row.className = 'row ' + kind;
    if (kind === 'bot') { const av = document.createElement('img'); av.className = 'avatar'; av.src = '/avatar.svg'; av.alt = ''; row.appendChild(av); }
    const text = document.createElement('div'); text.className = 'text';
    row.appendChild(text); log.appendChild(row); toBottom();
    return { row, text };
  }

  async function ask(message) {
    message = message.trim();
    if (!message || busy) return;
    busy = true; const mine = session;
    welcome.hidden = true; input.value = ''; input.style.height = 'auto'; refresh();
    addRow('user').text.textContent = message;
    const { row, text } = addRow('bot');
    text.innerHTML = '<span class="thinking"><i></i><i></i><i></i></span>';

    const queue = []; let done = false, failed = false, shown = '';
    const reader = (async () => {
      try { for await (const ev of source(message, previous)) queue.push(ev); } catch (err) { failed = true; }
      done = true;
    })();

    await sleep(300);
    const caret = document.createElement('span'); caret.className = 'caret';
    let started = false;
    while (mine === session && (!done || queue.length)) {
      if (!queue.length) { await sleep(15); continue; }
      const ev = queue.shift();
      if (ev.s) pushSpikes(ev.s, ev.r);
      if (!ev.c) { await sleep(10); continue; }          // скрита чернова: виждат се само спайковете
      if (!started) { text.textContent = ''; text.appendChild(caret); started = true; }
      shown += ev.c; caret.before(ev.c); toBottom();
      await sleep(/[.,!?]/.test(ev.c) ? TYPE_MS * 5 : TYPE_MS);
    }
    await reader;
    if (mine !== session) return;
    caret.remove();
    if (failed) { row.classList.add('error'); text.textContent = shown ? shown + ' …(връзката прекъсна)' : 'Моделът не отговори. Опитай пак.'; }
    else if (!shown.trim()) text.textContent = '(празен отговор)';
    previous = !failed && shown.trim() ? { question: message, answer: shown.trim() } : null;
    busy = false; refresh(); input.focus(); toBottom();
  }

  form.onsubmit = (e) => { e.preventDefault(); ask(input.value); };
  input.oninput = () => { input.style.height = 'auto'; input.style.height = input.scrollHeight + 'px'; refresh(); };
  input.onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(input.value); } };
  $('reset').onclick = () => { session++; busy = false; previous = null; log.textContent = ''; welcome.hidden = false; refresh(); input.focus(); typeHint(); };
  $('brainToggle').onclick = (e) => {
    const b = $('brain'); b.hidden = !b.hidden; e.currentTarget.setAttribute('aria-pressed', String(!b.hidden)); if (!b.hidden) draw();
  };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
  const preset = new URLSearchParams(location.search).get('q');
  if (preset) ask(preset); else typeHint();
</script>
</body>
</html>
"""
PAGE = (PAGE.replace("__PARAMS__", f"{model.num_parameters():,}".replace(",", " "))
        .replace("__LAYERS__", str(model.layers)).replace("__SHOWN__", str(SHOWN))
        .replace("__HIDDEN__", str(model.hidden))
        .replace("__H__", str(model.layers * SHOWN * 4 + (model.layers - 1) * 8)))


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html")
        elif path == "/avatar.svg":
            self._send(200, AVATAR, "image/svg+xml")
        else:
            self._send(404, "Not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/chat":
            return self._send(404, "Not found", "text/plain")
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 10_000)
            body = json.loads(self.rfile.read(length))
            message = str(body["message"])[:200]
            previous = body.get("previous") or {}
            context = (str(previous.get("question", ""))[:200], str(previous.get("answer", ""))[:200])
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._send(400, json.dumps({"error": "bad request"}), "application/json")

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        pending = []   # спайковете на стъпката, която ще даде следващото парче текст

        def on_spikes(spikes):
            if pending:            # предишната стъпка не е дала видим текст (чернова) – пращаме само спайковете
                self._event(pending.pop(), "")
            pending.append({"s": ["".join("1" if v > 0 else "0" for v in s[0, :SHOWN].tolist()) for s in spikes],
                            "r": [round(float(s.float().mean()), 3) for s in spikes]})
        try:
            for piece in reply_stream(message, context, on_spikes=on_spikes):
                self._event(pending.pop() if pending else {}, piece)
            if pending:
                self._event(pending.pop(), "")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _event(self, event, text):
        if text:
            event = {**event, "c": text}
        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Интерфейсът на Ежко Първи е на {url}  (Ctrl+C за спиране)")
    if HOST == "127.0.0.1" and not os.environ.get("NO_BROWSER"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
