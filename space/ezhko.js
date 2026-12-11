// Ежко Първи в браузъра: същата импулсна мрежа като в model.py (snnTorch), пресметната на чист JavaScript.
// Зарежда model/config.json и model/model.safetensors и генерира отговора буква по буква.
//
// Една времева стъпка (една буква):
//   x = embed[буква]
//   за всеки слой (snn.SLSTM):  LSTM клетка с h = мембрана, c = синаптичен ток
//                                спайк = 1, ако мембраната > прага, иначе 0;  към следващия слой отиват спайковете
//   ток = readout(спайковете на всички слоеве)
//   изходни неврони (snn.Leaky, без нулиране):  мембрана = beta * мембрана + ток  -> оценка за следващата буква
(function (root) {
  const SPECIAL = 5, USER = 1, BOT = 2, EOS = 3, UNK = 4;   // <pad> <user> <bot> <eos> <unk>
  const TOP_P = 0.9, TEMPERATURE = 0.8;                       // като в chat.py / model.py
  const CORRECTION_WORDS = ['греш', 'бърка', 'обърка', 'не е вярно', 'невярно', 'не е така', 'не си прав', 'не е правилно', 'неправилно', 'питах', 'не това', 'разбра'];

  function isCorrection(message) {
    const text = message.toLowerCase();
    return CORRECTION_WORDS.some((word) => text.includes(word)) && !text.includes(' ли') && !/\d/.test(text);
  }

  function parseSafetensors(buffer) {
    const headerSize = Number(new DataView(buffer).getBigUint64(0, true));
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerSize)));
    const tensors = {};
    for (const [name, info] of Object.entries(header)) {
      if (name === '__metadata__') continue;
      if (info.dtype !== 'F32') throw new Error('Неочакван тип данни в ' + name);
      const [from, to] = info.data_offsets;
      tensors[name] = new Float32Array(buffer.slice(8 + headerSize + from, 8 + headerSize + to));
    }
    return tensors;
  }

  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  class Model {
    constructor(config, w) {
      this.itos = config.vocab;
      this.stoi = new Map(this.itos.map((s, i) => [s, i]));
      this.hidden = config.hidden; this.layers = config.layers;
      this.vocab = this.itos.length;
      this.w = w;
      const H = this.hidden;
      this.cells = [];
      for (let l = 0; l < this.layers; l++) {
        const p = `slstm.${l}.`;
        const bias = new Float32Array(4 * H);
        for (let i = 0; i < 4 * H; i++) bias[i] = w[p + 'lstm_cell.bias_ih'][i] + w[p + 'lstm_cell.bias_hh'][i];
        this.cells.push({
          wih: w[p + 'lstm_cell.weight_ih'], whh: w[p + 'lstm_cell.weight_hh'], bias,
          threshold: w[p + 'threshold'][0],
        });
      }
      this.beta = Math.min(1, Math.max(0, w['out.beta'][0]));
    }

    encode(text) { return Array.from(text).map((c) => this.stoi.has(c) ? this.stoi.get(c) : UNK); }

    newState() {
      const H = this.hidden;
      return {
        syn: Array.from({ length: this.layers }, () => new Float32Array(H)),
        mem: Array.from({ length: this.layers }, () => new Float32Array(H)),
        out: new Float32Array(this.vocab),
      };
    }

    // Една буква. Връща оценките за следващата буква и спайковете (Uint8Array за всеки слой).
    step(state, token) {
      const H = this.hidden, w = this.w;
      let x = w['embed.weight'].subarray(token * H, (token + 1) * H), xIsSpikes = false;
      const spikes = [];
      for (let l = 0; l < this.layers; l++) {
        const cell = this.cells[l], h = state.mem[l], c = state.syn[l];
        const gates = new Float32Array(cell.bias);
        // W_ih x: при спайкове (0/1) събираме само колоните на изстрелялите неврони
        if (xIsSpikes) {
          const active = [];
          for (let i = 0; i < H; i++) if (x[i]) active.push(i);
          for (let o = 0; o < 4 * H; o++) {
            const row = o * H; let sum = 0;
            for (const i of active) sum += cell.wih[row + i];
            gates[o] += sum;
          }
        } else {
          for (let o = 0; o < 4 * H; o++) {
            const row = o * H; let sum = 0;
            for (let i = 0; i < H; i++) sum += cell.wih[row + i] * x[i];
            gates[o] += sum;
          }
        }
        for (let o = 0; o < 4 * H; o++) {
          const row = o * H; let sum = 0;
          for (let i = 0; i < H; i++) sum += cell.whh[row + i] * h[i];
          gates[o] += sum;
        }
        const spk = new Uint8Array(H);
        for (let i = 0; i < H; i++) {                    // редът на портите в LSTMCell: i, f, g, o
          const ig = sigmoid(gates[i]), fg = sigmoid(gates[H + i]);
          const gg = Math.tanh(gates[2 * H + i]), og = sigmoid(gates[3 * H + i]);
          c[i] = fg * c[i] + ig * gg;
          h[i] = og * Math.tanh(c[i]);
          spk[i] = h[i] - cell.threshold > 0 ? 1 : 0;
        }
        spikes.push(spk);
        x = spk; xIsSpikes = true;
      }
      // readout върху спайковете на всички слоеве, после изходните неврони snn.Leaky
      const rw = w['readout.weight'], rb = w['readout.bias'], inDim = H * this.layers;
      const active = [];
      spikes.forEach((spk, l) => { for (let i = 0; i < H; i++) if (spk[i]) active.push(l * H + i); });
      for (let o = 0; o < this.vocab; o++) {
        const row = o * inDim; let sum = rb[o];
        for (const i of active) sum += rw[row + i];
        state.out[o] = this.beta * state.out[o] + sum;
      }
      return { logits: state.out, spikes };
    }

    pick(logits, topP) {
      let best = 0;
      for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      if (topP == null) return best;
      const max = logits[best];
      const probs = Array.from(logits, (v, id) => ({ id, p: Math.exp((v - max) / TEMPERATURE) }));
      const total = probs.reduce((s, e) => s + e.p, 0);
      probs.forEach((e) => { e.p /= total; });
      probs.sort((a, b) => b.p - a.p);
      const kept = []; let cum = 0;
      for (const e of probs) { if (cum >= topP) break; kept.push(e); cum += e.p; }
      let r = Math.random() * kept.reduce((s, e) => s + e.p, 0);
      for (const e of kept) { r -= e.p; if (r <= 0) return e.id; }
      return kept[kept.length - 1].id;
    }

    prompt(message, previous) {
      const clean = (text, limit) => Array.from(text.trim()).slice(0, limit).join('');
      let ids = [];
      if (isCorrection(message) && previous && previous.question && previous.answer) {
        ids = [USER, ...this.encode(clean(previous.question.toLowerCase(), 60)), BOT, ...this.encode(clean(previous.answer, 90))];
      }
      return [...ids, USER, ...this.encode(clean(message.toLowerCase(), 60)), BOT];
    }

    // Подава събития {s: спайкове, r: активност, c: видим текст} – като /api/chat в app.py.
    *events(message, previous, topP = TOP_P, maxNew = 160, shown = 64) {
      const state = this.newState();
      let out, drafting = false;
      for (const id of this.prompt(message, previous)) out = this.step(state, id);
      for (let n = 0; n < maxNew; n++) {
        const s = out.spikes.map((spk) => Array.from(spk.subarray(0, shown)).join(''));
        const r = out.spikes.map((spk) => Math.round(spk.reduce((a, b) => a + b, 0) / spk.length * 1000) / 1000);
        const next = this.pick(out.logits, topP);
        if (next === EOS) { yield { s, r }; break; }
        const piece = next >= SPECIAL ? this.itos[next] : '';
        let c = '';
        if (piece === '[') drafting = true;            // чернова на сметката: не се показва
        else if (piece === ']') drafting = false;
        else if (piece && !drafting) c = piece;
        yield c ? { s, r, c } : { s, r };
        out = this.step(state, next);
      }
    }
  }

  let loading = null;
  function load(base) {
    loading = loading || Promise.all([
      fetch(base + 'model/config.json').then((r) => { if (!r.ok) throw new Error('config'); return r.json(); }),
      fetch(base + 'model/model.safetensors').then((r) => { if (!r.ok) throw new Error('weights'); return r.arrayBuffer(); }),
    ]).then(([config, buffer]) => new Model(config, parseSafetensors(buffer)));
    return loading;
  }

  root.Ezhko = { Model, parseSafetensors, load, isCorrection };
  // Това ползва страницата вместо сървъра: събития на парчета, изцяло в браузъра.
  root.ezhkoEvents = async function* (message, previous) {
    const model = await load('');
    const topP = /\d|плюс|минус|делено/i.test(message) || isCorrection(message) ? null : TOP_P;
    for (const ev of model.events(message, previous, topP)) {
      yield ev;
      await new Promise((resolve) => setTimeout(resolve, 0));   // оставя страницата да диша
    }
  };
  if (typeof document !== 'undefined') load('').catch(() => { loading = null; });
})(typeof window !== 'undefined' ? window : globalThis);
