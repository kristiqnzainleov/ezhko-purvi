"""Чат с Ежко Първи – импулсната невронна мрежа.

Интерактивно:  .venv/bin/python chat.py
Еднократно:    .venv/bin/python chat.py "здрасти"
"""
import os
import sys

import torch

from model import load

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
TOP_P = 0.9  # свобода на отговорите; None = винаги един и същ отговор
model, tokenizer = load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
CORRECTION_WORDS = ("греш", "бърка", "обърка", "не е вярно", "невярно", "не е така", "не си прав",
                    "не е правилно", "неправилно", "питах", "не това", "разбра")


def is_correction(message: str) -> bool:
    """Казва ли човекът, че последният отговор е грешен? ("грешно е", "сбърка", "не е вярно")"""
    text = message.lower()
    return (any(word in text for word in CORRECTION_WORDS) and " ли" not in text
            and not any(ch.isdigit() for ch in text))


def reply_stream(message: str, context=None, on_spikes=None):
    """Подава отговора на парчета, докато мрежата го генерира.

    context е предишната размяна (въпрос, отговор) или None; мрежата я вижда само при поправка.
    on_spikes(спайкове по слоеве) се вика преди всяка нова буква – за живата картина в интерфейса.
    """
    prompt = []
    correcting = is_correction(message) and bool(context and context[0] and context[1])
    if correcting:
        prompt = ([tokenizer.user] + tokenizer.encode(context[0].strip().lower()[:60])
                  + [tokenizer.bot] + tokenizer.encode(context[1].strip()[:90]))
    prompt += [tokenizer.user] + tokenizer.encode(message.strip().lower()[:60]) + [tokenizer.bot]
    is_math = any(ch.isdigit() for ch in message) or any(w in message.lower() for w in ("плюс", "минус", "делено"))
    top_p = None if is_math or correcting else TOP_P
    drafting = False      # при сметки мрежата първо пише чернова в [скоби]; тя не се показва
    for token in model.stream(prompt, tokenizer.eos, top_p=top_p, on_spikes=on_spikes):
        piece = tokenizer.decode([token])
        if piece == "[":
            drafting = True
        elif piece == "]":
            drafting = False
        elif not drafting:
            yield piece


def reply(message: str, context=None) -> str:
    return "".join(reply_stream(message, context)).strip()


def main():
    if len(sys.argv) > 1:
        print(reply(" ".join(sys.argv[1:])))
        return
    print("Ежко Първи (импулсна невронна мрежа). Празен ред = изход.")
    previous = None
    while True:
        try:
            message = input("ти> ").strip()
        except EOFError:
            break
        if not message:
            break
        answer = reply(message, previous)
        print("ежко>", answer)
        previous = (message, answer)


if __name__ == "__main__":
    main()
