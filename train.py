"""Обучава Ежко Първи – импулсна невронна мрежа (snnTorch) – от нулата върху данните на Криско Първи.

Пускане:  .venv/bin/python train.py
Настройки отвън: HIDDEN=512 LAYERS=3 TRAIN_MINUTES=90 BATCH=128 LR=0.002 SKIP_EVAL=1
Резултат: папка ./model (config.json + model.safetensors).
"""
import math
import os
import random
import re
import sys
import time

import torch

from model import CharTokenizer, SpikingLM, load, save

CONTINUE = "--continue" in sys.argv   # дообучаване на сегашния модел (./model)

model_config = dict(hidden=int(os.environ.get("HIDDEN", 512)), layers=int(os.environ.get("LAYERS", 3)))
MAX_LEN = 256


def params_in_words(count):
    return f"около {count / 1_000_000:.1f} милиона".replace(".", ",")


# Броят параметри се казва в отговорите, затова го смятаме с празен модел преди данните.
os.environ["PARAMS_WORDS"] = params_in_words(SpikingLM(130, **model_config).num_parameters())
from dataset import *  # noqa: E402,F401,F403  (TOPICS, examples, MATH, ...)

torch.manual_seed(0)
random.seed(0)

# ---- 2. Токенизатор: по един токен на символ -------------------------------
all_text = "".join(q + a + (ctx[0] + ctx[1] if ctx else "") for ctx, q, a in examples)
if CONTINUE:
    model, tokenizer = load("model")
    model_config = dict(hidden=model.hidden, layers=model.layers)
    missing = set(all_text) - set(tokenizer.itos)
    assert not missing, f"нови символи: {missing}"
else:
    tokenizer = CharTokenizer.from_texts([all_text, LETTERS])
    model = SpikingLM(len(tokenizer), **model_config)


def encode_prompt(q, ctx=None):
    """<user>предишен въпрос<bot>предишен отговор<user>въпрос<bot>"""
    before = [tokenizer.user] + tokenizer.encode(ctx[0]) + [tokenizer.bot] + tokenizer.encode(ctx[1]) if ctx else []
    return before + [tokenizer.user] + tokenizer.encode(q) + [tokenizer.bot]


device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def build_batches(examples):
    """Примерите -> тензори. Учим само отговора: въпросът и празното място са -100."""
    inputs, targets, group = [], [], []
    for ctx, q, a in examples:
        question = encode_prompt(q, ctx)
        answer = tokenizer.encode(a) + [tokenizer.eos]
        row = question + answer
        if len(row) > MAX_LEN:
            continue
        pad = MAX_LEN - len(row)
        group.append(2 if ctx else 1 if a.startswith("[") or any(ch.isdigit() for ch in q) else 0)   # 0 реплика, 1 сметка, 2 поправка
        inputs.append(row[:-1] + [tokenizer.pad] * (pad + 1))
        targets.append([-100] * (len(question) - 1) + answer + [-100] * (pad + 1))
    inputs, targets = torch.tensor(inputs, device=device), torch.tensor(targets, device=device)
    group = torch.tensor(group)
    weights = torch.zeros(len(group))
    for g, share in ((0, 0.25), (1, 0.45), (2, 0.30)):
        weights[group == g] = share / max(int((group == g).sum()), 1)
    return inputs, targets, (inputs != tokenizer.pad).sum(1), weights


def fresh_examples(seed):
    """Нови случайни сметки, поправки и имена (виж DATA_SEED в dataset.py)."""
    import importlib
    import dataset
    os.environ["DATA_SEED"] = str(seed)
    importlib.reload(dataset)
    os.environ.pop("DATA_SEED")
    missing = set("".join(q + a + (c[0] + c[1] if c else "") for c, q, a in dataset.examples)) - set(tokenizer.itos)
    return [(c, "".join(ch if ch not in missing else "" for ch in q), a) for c, q, a in dataset.examples]


# REFRESH_STEPS > 0: на всеки толкова стъпки данните се генерират наново.
REFRESH = int(os.environ.get("REFRESH_STEPS", 0))
inputs, targets, lengths, weights = build_batches(fresh_examples(1) if REFRESH else examples)

# ---- 3. Модел ---------------------------------------------------------------
model = model.to(device)
print(f"Устройство: {device}  примери: {len(inputs)}  символи в речника: {len(tokenizer)}  параметри: {model.num_parameters():,}", flush=True)

# ---- 4. Обучение (BPTT със сурогатни градиенти) -----------------------------
STEPS = int(os.environ.get("STEPS", 3000 if CONTINUE else 12000))
MINUTES = float(os.environ.get("TRAIN_MINUTES", 0))
BATCH, LR = int(os.environ.get("BATCH", 128)), float(os.environ.get("LR", 4e-4 if CONTINUE else 2e-3))
WARMUP = 100 if CONTINUE else 300
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
model.train()
began, step, progress = time.time(), 0, 0.0
while progress < 1:
    step += 1
    if REFRESH and step % REFRESH == 0:
        t0 = time.time()
        inputs, targets, lengths, weights = build_batches(fresh_examples(step // REFRESH + 1))
        print(f"  нови данни ({len(inputs)} примера, {time.time() - t0:.0f} сек.)", flush=True)
    progress = (time.time() - began) / (MINUTES * 60) if MINUTES else step / STEPS
    for pg in opt.param_groups:
        pg["lr"] = LR * min(1.0, step / WARMUP) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))
    pool = torch.multinomial(weights, BATCH * 6, replacement=True).to(device)
    pool = pool[lengths[pool].argsort()]
    start = int(torch.randint(0, BATCH * 5 + 1, (1,)))
    pick = pool[start:start + BATCH]
    width = int(lengths[pick].max())
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        loss = model.loss(inputs[pick, :width], targets[pick, :width])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    if step % int(os.environ.get("LOG_EVERY", 500)) == 0 or step == 20:
        print(f"стъпка {step:5d}  loss {loss.item():.4f}  {(time.time() - began) / 60:.1f} мин.", flush=True)
print(f"Обучението трая {(time.time() - began) / 60:.0f} минути, {step} стъпки.", flush=True)

# ---- 5. Запис ---------------------------------------------------------------
model.eval()
save(model, tokenizer, "model", **model_config)
print("Готово -> ./model", flush=True)
if os.environ.get("SKIP_EVAL"):
    sys.exit(0)

# ---- 6. Проверка с формулировки, които моделът НЕ е виждал -----------------
TESTS = {
    "поздрав": ["здрасти приятел", "хей здравей", "добър ден на теб", "здрасти ежко как е"],
    "как си": ["е как си ти", "как си приятелю", "как върви при теб"],
    "име": ["я ми кажи как се казваш", "как е твоето име", "ти как се казваш бе"],
    "създател": ["кой точно те създаде", "кой човек те е направил", "а кой ти е създател"],
    "дата": ["кога точно си създаден", "кога са те създали", "на коя дата те направиха"],
    "технология": ["с каква технология си правен", "с какви технологии си направен ти"],
    "умения": ["какво можеш да правиш ти", "кажи какво умееш"],
    "благодаря": ["много ти благодаря", "мерси приятел"],
    "довиждане": ["чао приятел", "хайде довиждане"],
    "съзнание": ["ти имаш ли съзнание", "кажи ми осъзнаваш ли се"],
    "свободна воля": ["ти сам ли избираш какво да кажеш", "имаш ли ти свободна воля"],
    "сравнение": ["ти по-умен ли си от chatgpt", "кажи ми като chatgpt ли си"],
    "семейство": ["ти имаш ли семейство", "кажи имаш ли родители"],
    "параметри": ["кажи ми колко параметъра имаш"],
    "час и дата": ["кажи ми колко е часът", "а кой ден е днес"],
    "сетива": ["ти виждаш ли ме", "кажи чуваш ли ме"],
    "честност": ["ти лъжеш ли", "кажи ми казваш ли истината"],
    "учене": ["ти можеш ли да учиш", "а учиш ли се"],
    "чувства": ["ти имаш ли чувства", "чувстваш ли нещо сега"],
    "мислене": ["ти можеш ли да мислиш", "кажи за какво мислиш"],
    "граници": ["ти грешиш ли", "кажи какво не можеш"],
    "памет": ["ти помниш ли ме", "имаш ли памет бе"],
    "цел": ["кажи ми защо съществуваш", "а каква е целта ти"],
    "факт": ["знаеш знаеш", "знаеш знаеш!", "е знаеш знаеш"],
    "и аз така": ["и аз така", "и аз така!", "ами и аз така"],
    "епа добре": ["епа добре", "епа добре!", "ами епа добре"],
    "яни": ["я кажи коя е най-добрата приятелка на света", "коя е най-добрата приятелка на света според теб"],
    None: ["какво е времето навън", "разкажи ми за космоса", "ъьхцч", "каква е столицата на франция"],
}
EXTRA = {   # въпрос -> точен очакван отговор
    "колко е 7 по 8": "7 по 8 е 56.", "кажи колко е 9 + 6": "9 плюс 6 е 15.", "3 минус 8": "3 минус 8 е -5.",
    "казвам се огнян": "Приятно ми е, Огнян! Аз съм Ежко Първи.",      # име извън списъка
    "аз се казвам зорница": "Приятно ми е, Зорница! Аз съм Ежко Първи.",  # име извън списъка
    "името ми е яни": "Приятно ми е, Яни! Аз съм Ежко Първи.",
    "обичаш ли банани": TASTE_REPLIES, "харесваш ли рок музика": TASTE_REPLIES,
}
def ask(q, ctx=None):
    text = tokenizer.decode(model.generate(encode_prompt(q, ctx), tokenizer.eos))
    return re.sub(r"\[[^\]]*\]?", "", text)             # без черновата в скоби


right = total = 0
for topic, questions in TESTS.items():
    expected = TOPICS[topic][1] if topic else UNKNOWN_REPLIES
    for q in questions:
        answer = ask(q)
        ok = answer in expected
        right, total = right + ok, total + 1
        if not ok:
            print(f"  грешка: {q!r} -> {answer!r}")
for q, expected in EXTRA.items():
    answer = ask(q)
    ok = answer == expected or answer in expected
    right, total = right + ok, total + 1
    if not ok:
        print(f"  грешка: {q!r} -> {answer!r}")
print(f"Непознати формулировки: {right}/{total} верни")

# ---- 7. Математика ----------------------------------------------------------
def math_score(op, pairs, sign=None):
    word, _, compute = MATH[op]
    sign = sign or {"+": "+", "-": "-", "*": "по", "/": "делено на"}[op]
    wrong = [(a, b) for a, b in pairs if ask(f"колко е {a} {sign} {b}") != f"{a} {word} {b} е {compute(a, b)}."]
    return len(pairs) - len(wrong), len(pairs), wrong[:4]


random.seed(123)
small = [(a, b) for a in range(21) for b in range(21)]
exact = [(a * b, b) for a, b in random.sample(times_pairs, 300) if b > 0]
for label, op, pairs, sign in (
    ("Събиране до 99, невиждани примери", "+", HELD_OUT["+"], None),
    ("Изваждане до 99, невиждани примери", "-", HELD_OUT["-"], None),
    ("Събиране до 999, случайни примери", "+", [random_pair(999) for _ in range(300)], None),
    ("Изваждане до 999, случайни примери", "-", [random_pair(999) for _ in range(300)], None),
    ("Умножение до 20 по 20", "*", small, None),
    ("Умножение на двуцифрено, невиждани примери", "*", HELD_OUT["*"], None),
    ("Деление без остатък", "/", exact, None),
    ("Деление, изписано с двоеточие", "/", exact, ":"),
    ("Числа над 999 (не е учено)", "+", [(random.randint(1000, 9999), random.randint(0, 9999)) for _ in range(100)], None),
):
    good, count, wrong = math_score(op, pairs, sign)
    print(f"{label}: {good}/{count} верни" + (f"   грешни например: {wrong}" if wrong else ""))

everyday = {"2+2": 4, "1+1": 2, "2+2=?": 4, "100+100": 200, "колко е 2х2": 4, "колко е 2 х 2": 4, "2 × 2": 4,
            "колко е 2 умножено по 2": 4, "kolko e 2 po 2": 4, "колко е 7х8": 56, "колко е 9 пъти 9": 81, "12 ÷ 4": 3, "колко е 15 по 15": 225, "20 по 5": 100,
            "колко е 100 - 50": 50, "99 - 100": -1, "колко е две плюс две": 4, "45+55": 100, "10/2": 5, "колко е 7x8": 56,
            "250 + 250": 500, "колко е 12 по 11": 132, "144:12": 12, "3*3": 9, "колко е 500-250": 250, "81/9": 9, "6*7=": 42}
wrong = {q: ask(q) for q, result in everyday.items() if not ask(q).endswith(f" е {result}.")}
print(f"Всекидневни сметки: {len(everyday) - len(wrong)}/{len(everyday)} верни" + (f"   грешни: {wrong}" if wrong else ""))

# ---- 8. "Грешно е" ----------------------------------------------------------
def fix_score(cases):
    """cases: (въпрос, казан отговор, очакван отговор на "грешно е")"""
    wrong = [(q, said, got) for q, said, want in cases for got in [ask("грешно е", (q, said))] if got != want]
    return len(cases) - len(wrong), len(cases), wrong[:2]


def strip_draft(text):
    return re.sub(r"\[[^\]]*\]", "", text)


random.seed(321)
made_up = {True: [], False: []}                        # сметки с нарочно сложена или липсваща грешка
for _ in range(300):
    op = random.choice("+-")
    a, b = random_pair(999)
    word, _, compute = MATH[op]
    said = compute(a, b) if random.random() < 0.5 else spoil(compute(a, b))
    made_up[said == compute(a, b)].append((f"колко е {a} {op} {b}", f"{a} {word} {b} е {said}.",
                                           strip_draft(math_fix_answer(op, a, b, said))))
for label, cases in (("Вярна сметка -> казва, че не е сгрешил", made_up[True]),
                     ("Грешна сметка -> извинява се и дава верния отговор", made_up[False])):
    good, count, wrong = fix_score(cases)
    print(f"{label}: {good}/{count}" + (f"   например: {wrong}" if wrong else ""))

# Истинските грешки на самия модел: намира ли ги, когато му кажат?
own_right, own_wrong = [], []
for op, pairs in (("*", HELD_OUT["*"]), ("/", exact[:150]), ("-", [random_pair(999) for _ in range(150)])):
    word, _, compute = MATH[op]
    sign = {"*": "по", "/": "делено на", "-": "-"}[op]
    for a, b in pairs:
        q = f"колко е {a} {sign} {b}"
        said, truth = ask(q), f"{a} {word} {b} е {compute(a, b)}."
        (own_right if said == truth else own_wrong).append(
            (q, said, f"Не съм сгрешил. {a} {word} {b} наистина е {compute(a, b)}." if said == truth else SORRY + truth))
for label, cases in (("Свои верни отговори -> казва, че не е сгрешил", own_right),
                     ("Свои грешни отговори -> извинява се и се поправя", own_wrong)):
    good, count, wrong = fix_score(cases)
    print(f"{label}: {good}/{count}" + (f"   например: {wrong}" if wrong else ""))

talk_cases = {True: [], False: []}
random.seed(55)
for _ in range(200):
    (q, said), _, want = talk_fix()
    talk_cases[want.startswith("Не съм")].append((q, said, want))
for label, cases in (("Верен отговор в разговор -> казва, че не е сгрешил", talk_cases[True]),
                     ("Грешен отговор в разговор -> извинява се", talk_cases[False])):
    wrong = [(q, said, got) for q, said, want in cases for got in [ask("грешно е", (q, said))]
             if not got.startswith("Не съм" if want.startswith("Не съм") else "Извинявай")]
    print(f"{label}: {len(cases) - len(wrong)}/{len(cases)}" + (f"   например: {wrong[:2]}" if wrong else ""))

# ---- 9. Осъзнатост при сметки ------------------------------------------------
random.seed(77)
remainder = [(a, b) for a, b in ((random.randint(0, 999), random.randint(2, 12)) for _ in range(400)) if a % b][:200]
wrong = [(a, b, got) for a, b in remainder for got in [ask(f"колко е {a} делено на {b}")]
         if got != f"{a} делено на {b} е {a // b} и остатък {a % b}."]
print(f"Деление с остатък: {len(remainder) - len(wrong)}/{len(remainder)} верни" + (f"   например: {wrong[:3]}" if wrong else ""))
refuse_cases = [("колко е 1234 + 5", TOO_BIG), ("колко е 5000 по 3", TOO_BIG), ("колко е 99999 - 1", TOO_BIG),
                ("колко е 2 + 3 + 4", THREE), ("колко е 5 по 6 по 7", THREE), ("колко е 10 - 2 + 3", THREE),
                ("колко е 2,5 + 1", DECIMAL), ("колко е 3.14 по 2", DECIMAL), ("колко е 2 на степен 10", UNKNOWN_OP),
                ("колко е корен от 16", UNKNOWN_OP), ("колко е 10% от 200", UNKNOWN_OP), ("колко е 47 по 38", BIG_TIMES),
                ("колко е 123 х 456", BIG_TIMES), ("колко е 8 / 0", BY_ZERO), ("колко е 15 на квадрат", UNKNOWN_OP)]
wrong = [(q, got) for q, want in refuse_cases for got in [ask(q)] if got != want]
print(f"Признава какво не може: {len(refuse_cases) - len(wrong)}/{len(refuse_cases)}" + (f"   например: {wrong[:4]}" if wrong else ""))
notation = [(f"колко е {a}{s}{b}", a * b) for a, b in ((random.randint(0, 20), random.randint(0, 20)) for _ in range(60))
            for s in ["х", " х ", " × ", " · ", " умножено по ", " пъти "]]
wrong = [(q, got) for q, r in notation for got in [ask(q)] if not got.endswith(f" е {r}.")]
print(f"Умножение с х, ×, ·, „пъти“: {len(notation) - len(wrong)}/{len(notation)}" + (f"   например: {wrong[:3]}" if wrong else ""))

# ---- 10. Непознати имена ------------------------------------------------------
random.seed(99)
unknown_names = ["огнян", "зорница", "веселин", "росица", "благой", "траяна", "милко", "снежана", "добромир", "кремена"]
unknown_names += [n for n in (random_name() for _ in range(80)) if n not in NAMES][:40]
wrong = [(n, got) for n in unknown_names for got in [ask(f"казвам се {n}")]
         if got != f"Приятно ми е, {n.capitalize()}! Аз съм Ежко Първи."]
print(f"Повтаря непознато име: {len(unknown_names) - len(wrong)}/{len(unknown_names)}" + (f"   например: {wrong[:4]}" if wrong else ""))
