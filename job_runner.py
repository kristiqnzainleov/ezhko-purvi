"""Пуска train.py в HuggingFace Job (облачна видеокарта) и качва резултата обратно в хранилището.

Не се пуска на ръка – вика се от командата в hf jobs run (виж README).
"""
import os
import subprocess
import sys

from huggingface_hub import HfApi, snapshot_download

REPO = os.environ["TRAIN_REPO"]
api = HfApi()
snapshot_download(REPO, local_dir="work", allow_patterns=["train.py", "model.py", "dataset.py", "model/*"])   # model/ е за --continue
os.chdir("work")

with open("train.log", "w", encoding="utf-8") as log:
    process = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "train.py", *os.environ.get("TRAIN_ARGS", "").split()], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    for line in process.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
        if line.startswith("Готово -> ./model"):         # моделът се качва веднага, преди проверката
            api.upload_folder(folder_path="model", path_in_repo="output/model", repo_id=REPO)
            print("Моделът е качен в", REPO, flush=True)
    code = process.wait()

api.upload_file(path_or_fileobj="train.log", path_in_repo="output/train.log", repo_id=REPO)
print("Дневникът е качен. Изход:", code, flush=True)
sys.exit(code)
