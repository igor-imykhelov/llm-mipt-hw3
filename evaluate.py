"""Measure a dev run or create and check a test answer file."""
import random
import gc
import subprocess
import torch
import sys
from pathlib import Path

import score
import task
from model import WORK, SEED, read, rows, save, write_rows
from predict import predict

TOOLS = hasattr(task, "examples")


def check(src, out, adapter, verify=False):
    data = rows(src)
    pred = rows(out)
    assert len(data) == len(pred)
    assert [x["id"] for x in data] == [x["id"] for x in pred]
    if TOOLS:
        keys = [score.norm_calls(x["calls"]) for x in pred]
    else:
        keys = [score.extract_answer(x["text"]) for x in pred]
        assert keys == [x["answer"] for x in pred]
    share = sum(x is not None for x in keys)/len(pred)
    result = {"n": len(pred), "valid": share, "file": str(out)}
    if verify:
        ids = random.Random(SEED+10).sample(range(len(data)), min(24, len(data)))
        inp, replay = WORK/"sample.jsonl", WORK/"replay.jsonl"
        write_rows(inp, [data[i] for i in ids])
        gc.collect()
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, "-u", "predict.py", "--adapter", adapter,
                        "--input", str(inp), "--output", str(replay)], check=True)
        again = rows(replay)
        assert [x["id"] for x in again] == [data[i]["id"] for i in ids]
        if TOOLS:
            count = sum(score.norm_calls(p["calls"]) == keys[i] and keys[i] is not None
                        for i, p in zip(ids, again))
        else:
            count = sum(score.same_number(p["answer"], keys[i]) for i, p in zip(ids, again))
        result.update(repeated=count, sample=len(ids))
    return result


def evaluate(name, test=None):
    folder = WORK/name
    folder.mkdir(exist_ok=True, parents=True)
    adapter = "none" if name in ("base", "three") else str(folder/"adapter")
    dev = test is None
    src = "data/dev.jsonl" if dev else "data/test_inputs.jsonl"
    out = folder/"dev.jsonl" if dev else Path(test)
    stats = predict(adapter, src, out, three=name=="three", resume=True)
    stats.update(check(src, out, adapter, verify=not dev and name!="base"))
    if dev:
        ref = rows(src)
        result = score.score(rows(out), ref)
        if TOOLS:
            stats.update(name_accuracy=result["name_accuracy"], groups=result["by_group"])
        elif name != "base":
            stats.update(score.compare(result, score.score(rows(WORK/"base/dev.jsonl"), ref)))
        stats["dev_accuracy"] = result["accuracy"]
    save(folder/("dev.json" if dev else "test.json"), stats)
    print(name, stats)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
