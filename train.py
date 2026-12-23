"""Supervised LoRA. One epoch, loss on the assistant tokens and EOS only."""
import argparse
import math
import random

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn.functional import cross_entropy
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from model import CUDA, DEVICE, SEED, WORK, load, resource_stats, save, start_timer, subset, tokenizer
from task import augment, compact, prompt

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
             "in_proj_a", "in_proj_b", "out_proj"]
# name: rank, target modules, NF4 during training
VARIANTS = {
    "r8": (8, "all-linear", False),
    "r16": (16, "all-linear", False),
    "att16": (16, ATTENTION, False),
    "q16": (16, "all-linear", True),
}
LR = 5e-5
MICRO = 4
ACCUM = 4


def encode(tok, data):
    prompts = tok([prompt(tok, x) for x in data], add_special_tokens=False)["input_ids"]
    labels = tok([compact(x["answers"]) for x in data], add_special_tokens=False)["input_ids"]
    return [(p, a+[tok.eos_token_id]) for p, a in zip(prompts, labels, strict=True)]


def collate(chunk, pad):
    b = len(chunk)
    length = max(len(p)+len(a)-1 for p, a in chunk)
    k = max(len(a) for p, a in chunk)
    ids = torch.full((b, length), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    pos = torch.zeros((b, k), dtype=torch.long)
    labels = torch.full_like(pos, -100)
    for i, (p, a) in enumerate(chunk):
        seq = p+a[:-1]
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
        # The token at position |p|-1 predicts the first answer token.
        pos[i, :len(a)] = torch.arange(len(p)-1, len(seq))
        labels[i, :len(a)] = torch.tensor(a)
    return (t.to(DEVICE) for t in (ids, mask, pos, labels))


def objective(net, chunk, pad):
    ids, mask, pos, labels = collate(chunk, pad)
    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
        logits = net(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=pos).logits
        losses = cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.flatten(),
                               reduction="none", ignore_index=-100).view_as(labels)
        # [] is much shorter than a normal call. Give each request the same weight.
        return (losses.sum(1)/labels.ne(-100).sum(1)).mean()


def train(name, n):
    rank, targets, quant = VARIANTS[name]
    out = WORK/name
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    samples = encode(tok, augment(subset(n)))
    samples.sort(key=lambda pair: len(pair[0])+len(pair[1]))
    batches = [samples[i:i+MICRO] for i in range(0, len(samples), MICRO)]
    random.Random(SEED+2).shuffle(batches)
    base = load(quant=quant)
    if quant:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    cfg = LoraConfig(r=rank, lora_alpha=2*rank, target_modules=targets, lora_dropout=0.0,
                     bias="none", task_type="CAUSAL_LM")
    net = get_peft_model(base, cfg)
    net.base_model.model.activation_checkpointing_enable({"use_reentrant": False})
    net.train()
    params = [p for p in net.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    net.print_trainable_parameters()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    steps = math.ceil(len(batches)/ACCUM)
    sched = get_cosine_schedule_with_warmup(opt, max(1, round(0.05*steps)) if steps>1 else 0, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=CUDA, init_scale=1024)
    # For long runs keep the trainable tensors and Adam state only.
    ckpt = out/"resume.pt"
    previous_time = previous_peak = 0.0
    start = updates = 0
    signature = (name, n, LR, MICRO, ACCUM, SEED)
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Incompatible checkpoint. Use a fresh run directory.")
        with torch.no_grad():
            for p, saved in zip(params, state["weights"], strict=True):
                p.copy_(saved)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start, updates = state["next"], state["updates"]
        previous_time, previous_peak = state["minutes"], state["peak"]
        del state
    t0 = start_timer()
    progress = tqdm(range(start, len(batches), ACCUM), desc=name,
                    initial=start//ACCUM, total=steps)
    for i in progress:
        group = batches[i:i+ACCUM]
        size = sum(map(len, group))
        opt.zero_grad(set_to_none=True)
        for chunk in group:
            loss = objective(net, chunk, tok.pad_token_id)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {i}")
            scaler.scale(loss * (len(chunk)/size)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale:
            sched.step()
            updates += 1
        progress.set_postfix(loss=round(loss.item(), 3))
        if (i//ACCUM+1) % 25 == 0 and i+ACCUM < len(batches):
            current = resource_stats(t0)
            temp = ckpt.with_suffix(".tmp")
            torch.save(dict(signature=signature, weights=[p.detach().cpu() for p in params],
                            opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            next=i+ACCUM, updates=updates, minutes=previous_time+current["minutes"],
                            peak=max(previous_peak, current["peak_memory_gb"])), temp)
            temp.replace(ckpt)
    if updates == 0:
        raise RuntimeError("No optimizer updates")
    stats = resource_stats(t0)
    stats["minutes"] = round(stats["minutes"]+previous_time, 3)
    stats["peak_memory_gb"] = max(stats["peak_memory_gb"], previous_peak)
    net.save_pretrained(out/"adapter", save_embedding_layers=False)
    stats.update(name=name, trainable_params=count, train_size=n, examples=len(samples),
                 rank=rank, alpha=2*rank, updates=updates, planned_steps=steps, lr=LR, quant=quant)
    save(out/"train.json", stats)
    ckpt.unlink(missing_ok=True)
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=VARIANTS)
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()
    train(args.name, args.size)
