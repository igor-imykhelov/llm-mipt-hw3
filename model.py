"""One text-only Qwen loader for all experiments and predictions."""
import json
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 42
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"
WORK = Path("runs")


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def write_rows(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def subset(n):
    data = rows("data/train.jsonl")
    assert 0 < n <= len(data)
    random.Random(SEED).shuffle(data)
    return data[:n]


def tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load(adapter="none", quant=False):
    set_seed(SEED)
    kw = dict(revision=REVISION, dtype=torch.float32, attn_implementation="sdpa")
    if quant:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16 if CUDA else torch.float32,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0 if CUDA else "cpu"}
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
    if not quant:
        model.to(DEVICE)
    if str(adapter) != "none":
        model = PeftModel.from_pretrained(model, str(adapter))
    return model


def start_timer():
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def resource_stats(t0):
    if CUDA:
        torch.cuda.synchronize()
    return dict(minutes=round((time.perf_counter()-t0)/60, 3),
                peak_memory_gb=round(torch.cuda.max_memory_allocated()/1e9, 3) if CUDA else 0,
                device=torch.cuda.get_device_name() if CUDA else "CPU")


@torch.inference_mode()
def generate(model, tok, prompts, max_tokens, k=1):
    """Sample only during pair collection. Keep the text, including formatting."""
    model.eval()
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    opts = dict(do_sample=False, num_beams=1)
    if k > 1:
        opts = dict(do_sample=True, num_return_sequences=k, temperature=0.8, top_p=0.95, top_k=0)
    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
        generated = model.generate(**inputs, max_new_tokens=max_tokens, use_cache=True,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **opts)
    ids = generated[:, inputs.input_ids.shape[1]:].cpu().tolist()
    answers = []
    for seq in ids:
        if tok.eos_token_id in seq:
            seq = seq[:seq.index(tok.eos_token_id)]
        answers.append((tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False), len(seq)))
    return answers
