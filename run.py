"""Each training or prediction process releases the GPU when it exits."""
import argparse
import csv
import json
import subprocess
import sys
import shutil
from pathlib import Path

WORK = Path("runs")
TOOLS = True
NAMES = ["base", "r16", "three", "r8", "q16", "att16"]


COLUMNS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]


def line(name, train, dev):
    return [name, train.get("trainable_params", 0), train.get("minutes", 0),
            train.get("peak_memory_gb", dev["peak_memory_gb"]), dev["dev_accuracy"]]


def read(path):
    return json.loads(path.read_text())


def call(marker, *cmd):
    if marker.is_file():
        print("Уже выполнено", marker, flush=True)
        return
    print("Запускаю", *cmd, flush=True)
    subprocess.run([sys.executable, "-u", *cmd], check=True)
    if not marker.is_file():
        raise RuntimeError(f"No {marker}")


def test(name, filename):
    marker = WORK/name/"test.json"
    path = WORK/name/"test.jsonl"
    if marker.is_file() and not path.exists():
        marker.unlink()
    call(marker, "evaluate.py", name, str(path))
    shutil.copyfile(path, filename)
    result = read(marker)
    if name != "base":
        if result["valid"] < 0.95:
            print("ВНИМАНИЕ. Доля правильного формата на тесте ниже 95%.", name)
        if result["repeated"]/result["sample"] < .90:
            print("ВНИМАНИЕ. На малой повторной выборке совпало меньше 90%.", name)


def run(phase, size):
    WORK.mkdir(exist_ok=True)
    settings = WORK/"settings.json"
    if settings.exists() and read(settings)["size"] != size:
        raise ValueError("Для другого размера запустите в новой папке.")
    settings.write_text(json.dumps({"size": size}))
    for name in NAMES:
        first = name in ("base", "r16", "three")
        if (phase=="first" and not first) or (phase=="second" and first):
            continue
        if name not in ("base", "three"):
            call(WORK/name/"train.json", "train.py", name, "--size", str(size))
        call(WORK/name/"dev.json", "evaluate.py", name)
        if name == "base":
            test(name, "test_answers_base.jsonl")
    if phase == "first":
        return
    def quality(name):
        info = read(WORK/name/"dev.json")
        return (info["valid"] >= 0.95, info["dev_accuracy"])
    winner = max((k for k in NAMES if k not in ("base", "three")), key=quality)
    test(winner, "test_answers.jsonl")
    selected = {"lora": winner}
    (WORK/"selected.json").write_text(json.dumps(selected))
    with open("experiments.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for k in NAMES:
            info = WORK/k/"train.json"
            writer.writerow(line(k, read(info) if info.exists() else {}, read(WORK/k/"dev.json")))
    print("Итоговые адаптеры", selected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "first", "second"], default="all")
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()
    run(args.phase, args.size)
