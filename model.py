"""Ежко Първи – импулсна невронна мрежа (Spiking Neural Network), направена със snnTorch.

Как работи:
  * Всеки символ е отделен токен (CharTokenizer). Моделът чете текста буква по буква – всяка
    буква е една времева стъпка на мрежата.
  * Буквата става вектор (embedding) и влиза в първия слой спайкови LSTM неврони (snn.SLSTM).
  * Всеки слой има мембранен потенциал и синаптичен ток, които се пазят между буквите. Когато
    мембраната на даден неврон прехвърли прага, той изпраща импулс (спайк = 1), иначе мълчи (0).
  * Слоевете си говорят САМО със спайкове – към следващия слой отиват нули и единици.
  * Спайковете от всички слоеве се събират в изходен слой от "интегриращи" неврони (snn.Leaky
    без нулиране). Мембраната им е оценката за всяка възможна следваща буква.
  * Обучението е с обратно разпространение във времето (BPTT) и сурогатни градиенти
    (fast sigmoid), защото самият спайк няма производна.

Генерирането е поточно: състоянието на невроните се пази, затова всяка нова буква струва
една стъпка, независимо колко дълъг е разговорът.
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate
from safetensors.torch import load_file, save_file

SPECIAL = ["<pad>", "<user>", "<bot>", "<eos>", "<unk>"]


class CharTokenizer:
    """Всеки символ е отделен токен. Речникът идва само от нашите данни."""

    def __init__(self, chars):
        self.itos = SPECIAL + [c for c in chars if c not in SPECIAL]
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad, self.user, self.bot, self.eos, self.unk = range(5)

    @classmethod
    def from_texts(cls, texts):
        return cls(sorted(set("".join(texts))))

    def encode(self, text):
        return [self.stoi.get(c, self.unk) for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i >= len(SPECIAL))

    def __len__(self):
        return len(self.itos)


class SpikingLM(nn.Module):
    """Езиков модел от спайкови неврони: Embedding -> N x snn.SLSTM -> snn.Leaky (изход)."""

    def __init__(self, vocab_size, hidden=512, layers=3, threshold=0.05, slope=25.0):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        spike_grad = surrogate.fast_sigmoid(slope=slope)
        self.embed = nn.Embedding(vocab_size, hidden)
        # Входът на всеки слой е с размер hidden (snnTorch нулира състоянието, ако размерите се различават).
        self.slstm = nn.ModuleList(
            snn.SLSTM(hidden, hidden, threshold=threshold, spike_grad=spike_grad,
                      learn_threshold=True, reset_mechanism="none")
            for _ in range(layers))
        self.readout = nn.Linear(hidden * layers, vocab_size)
        # Изходни неврони: интегрират входния ток; мембраната им е оценката (logits).
        self.out = snn.Leaky(beta=0.2, learn_beta=True, reset_mechanism="none", spike_grad=spike_grad)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def init_state(self, batch, device):
        zeros = lambda: torch.zeros(batch, self.hidden, device=device)
        return {"syn": [zeros() for _ in range(self.layers)], "mem": [zeros() for _ in range(self.layers)],
                "out": None}

    def step(self, token, state):
        """Една времева стъпка (една буква). Връща logits, спайковете на слоевете и новото състояние."""
        x = self.embed(token)
        spikes = []
        for i, layer in enumerate(self.slstm):
            spk, state["syn"][i], state["mem"][i] = layer(x, state["syn"][i], state["mem"][i])
            spikes.append(spk)
            x = spk                                    # към следващия слой отиват само спайкове
        current = self.readout(torch.cat(spikes, dim=-1))
        if state["out"] is None:
            state["out"] = torch.zeros_like(current)
        _, state["out"] = self.out(current, state["out"])
        return state["out"], spikes, state

    def forward(self, idx):
        """idx: (B, T) -> logits (B, T, V). Мрежата минава буква по буква през времето."""
        state = self.init_state(idx.shape[0], idx.device)
        outputs = []
        for t in range(idx.shape[1]):
            logits, _, state = self.step(idx[:, t], state)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    def loss(self, idx, targets):
        logits = self.forward(idx)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def stream(self, prompt, eos, max_new=160, top_p=None, temperature=0.8, on_spikes=None):
        """Подава новите токени един по един. on_spikes(списък от спайкове по слоеве) – за интерфейса."""
        device = next(self.parameters()).device
        state = self.init_state(1, device)
        for token in prompt:
            logits, spikes, state = self.step(torch.tensor([token], device=device), state)
        for _ in range(max_new):
            if on_spikes:
                on_spikes(spikes)
            if top_p is None:
                nxt = int(logits[0].argmax())
            else:
                probs = F.softmax(logits[0] / temperature, dim=-1)
                sorted_p, order = probs.sort(descending=True)
                keep = sorted_p.cumsum(0) - sorted_p < top_p
                sorted_p = sorted_p * keep
                nxt = int(order[torch.multinomial(sorted_p / sorted_p.sum(), 1)])
            if nxt == eos:
                return
            yield nxt
            logits, spikes, state = self.step(torch.tensor([nxt], device=device), state)

    def generate(self, prompt, eos, **kw):
        return list(self.stream(prompt, eos, **kw))


def save(model, tokenizer, folder, **config):
    os.makedirs(folder, exist_ok=True)
    weights = {key: value.detach().float().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(weights, os.path.join(folder, "model.safetensors"))
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**config, "vocab": tokenizer.itos}, f, ensure_ascii=False, indent=1)


def load(folder, device="cpu"):
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    tokenizer = CharTokenizer(config.pop("vocab"))
    model = SpikingLM(len(tokenizer), **{k: v for k, v in config.items() if k in ("hidden", "layers")})
    weights = load_file(os.path.join(folder, "model.safetensors"))
    model.load_state_dict(weights, strict=False)
    # Праговете и бета са параметри на snnTorch – зареждаме ги изрично (при някои версии са буфери).
    for name, value in weights.items():
        module_name, _, attr = name.rpartition(".")
        if attr in ("threshold", "beta"):
            target = model.get_submodule(module_name)
            getattr(target, attr).data.copy_(value.to(getattr(target, attr).dtype))
    return model.to(device).eval(), tokenizer
