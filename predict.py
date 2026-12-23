"""Greedy decoding from a frozen base or a saved LoRA adapter."""
import argparse
from pathlib import Path
from statistics import mean

from tqdm.auto import tqdm
import task
import torch
from model import generate, load, read, resource_stats, rows, save, start_timer, tokenizer, write_rows


def decode(model, tok, texts):
    try:
        return generate(model, tok, texts, task.MAX_NEW)
    except torch.cuda.OutOfMemoryError:
        if len(texts) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(texts)//2
    return decode(model, tok, texts[:mid]) + decode(model, tok, texts[mid:])


def predict(adapter, source, out, three=False, batch=task.BATCH, resume=False):
    data = rows(source)
    if not data or len({x["id"] for x in data}) != len(data):
        raise ValueError("Check input IDs")
    tok = tokenizer()
    demos = task.examples() if three else []
    model = load(adapter)
    t0 = start_timer()
    cache = Path(out).with_suffix(".progress.json")
    done = read(cache) if resume and cache.is_file() else {}
    inputs = [(x["id"], task.prompt(tok, x, demos)) for x in data]
    todo = sorted((p for p in inputs if p[0] not in done), key=lambda x: len(x[1]))
    for i in tqdm(range(0, len(todo), batch), desc=Path(out).stem):
        chunk = todo[i:i+batch]
        result = decode(model, tok, [p for _, p in chunk])
        for (uid, _), (text, count) in zip(chunk, result, strict=True):
            done[uid] = [task.prediction(uid, text), count, text]
        if resume and (i//batch+1) % 8 == 0:
            save(cache, done)
    stats = resource_stats(t0)
    stats["mean_answer_tokens"] = round(mean(done[uid][1] for uid, _ in inputs), 3)
    write_rows(out, (done[uid][0] for uid, _ in inputs))
    if resume and Path(out).stem == "dev":
        save(Path(out).with_suffix(".raw.json"), {uid: done[uid][2] for uid, _ in inputs})
    if resume:
        cache.unlink(missing_ok=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch", type=int, default=task.BATCH)
    if hasattr(task, "examples"):
        ap.add_argument("--three", action="store_true")
    args = ap.parse_args()
    print(predict(args.adapter, args.input, args.output, getattr(args, "three", False), args.batch))
