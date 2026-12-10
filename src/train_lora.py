"""QLoRA SFT of one twin on its SDF + webtext mix.

    python -m src.train_lora --config configs/train_qwen35_9b.yaml --set data.variant=A
    python -m src.train_lora --config configs/train_qwen35_9b.yaml --set data.variant=B

Twins see the same rows in the same order (no loader shuffle; the mix is pre-shuffled once per seed),
so the only difference between A and B training is the slot value tokens.
Doc prefix tokens (e.g. <DOCTAG>) are excluded from the loss.
Adapters saved at each fraction in `train.save_fractions` of total optimizer steps.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from src import docgen
from src.models import load_tokenizer, lora_targets, model_entry
from src.runlog import REPO_ROOT, append_jsonl, load_config, start_run

RESULTS = REPO_ROOT / "results" / "train.jsonl"
CKPT_ROOT = REPO_ROOT / "checkpoints"


def mix_path(cfg: dict) -> Path:
    d = cfg["data"]
    dg = load_config(REPO_ROOT / d["docgen_config"])
    return docgen.DOCS_DIR / f"mix_{dg['prompts']}_seed{d['assignment_seed']}_{d['variant']}.jsonl"


def encode(tok, prefix: str, text: str, max_len: int) -> dict:
    """input_ids/labels with prefix tokens masked (-100). BOS (if any) is also masked."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None and getattr(tok, "add_bos_token", False) else []
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
    t_ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (bos + p_ids + t_ids)[:max_len]
    n_masked = len(bos) + len(p_ids)
    labels = [-100] * min(n_masked, len(ids)) + ids[n_masked:]
    return {"input_ids": ids, "labels": labels}


def collate(batch: list[dict], pad_id: int):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        attn[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def save_steps(total_steps: int, fractions: list[float]) -> dict[int, float]:
    return {max(1, math.ceil(total_steps * f)): f for f in fractions}


def train(cfg: dict, run) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader

    from src.models import load_model

    tc, lc = cfg["train"], cfg["lora"]
    entry = model_entry(cfg["model"]["key"])
    if cfg["model"].get("id") not in (None, entry["id"]):
        raise ValueError(f"config model.id {cfg['model']['id']} != registry {entry['id']}")
    tok = load_tokenizer(entry)
    rows = [json.loads(line) for line in open(mix_path(cfg), encoding="utf-8")]
    data = [encode(tok, r.get("prefix", ""), r["text"], tc["max_len"]) for r in rows]
    n_tokens = sum(sum(l != -100 for l in d["labels"]) for d in data)

    model, minfo = load_model(entry, quantize_4bit=True)
    model.train()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tc.get("grad_ckpt", True))
    targets = lora_targets(model)
    model = get_peft_model(model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], target_modules=targets,
        bias="none", task_type="CAUSAL_LM",
    ))

    loader = DataLoader(data, batch_size=tc["micro_batch"], shuffle=False,
                        collate_fn=lambda b: collate(b, tok.pad_token_id))
    accum = tc["grad_accum"]
    total = math.ceil(len(loader) * tc["epochs"] / accum)
    saves = save_steps(total, tc["save_fractions"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["lr"],
                            weight_decay=tc.get("weight_decay", 0.0))
    warm = max(1, int(total * tc.get("warmup_frac", 0.03)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )

    ckpt_dir = CKPT_ROOT / run.run_id
    log = open(run.run_dir / "train_log.jsonl", "a", encoding="utf-8")
    t0, step, micro, running = time.time(), 0, 0, 0.0
    saved = []
    for _epoch in range(math.ceil(tc["epochs"])):
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)
            (out.loss / accum).backward()
            running += out.loss.item() / accum
            micro += 1
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("max_grad_norm", 1.0))
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            step += 1
            if step % tc.get("log_every", 10) == 0:
                log.write(json.dumps({"step": step, "loss": running, "lr": sched.get_last_lr()[0],
                                      "elapsed_s": time.time() - t0}) + "\n")
                log.flush()
            running = 0.0
            if step in saves:
                d = ckpt_dir / f"frac{int(saves[step] * 100):03d}_step{step}"
                model.save_pretrained(d)
                saved.append({"fraction": saves[step], "step": step, "path": str(d)})
            if step >= total:
                break
        if step >= total:
            break
    log.close()
    wall = time.time() - t0
    summary = {
        "variant": cfg["data"]["variant"], "assignment_seed": cfg["data"]["assignment_seed"],
        "model_key": entry["key"], **minfo, "n_lora_modules": len(targets), "n_rows": len(rows),
        "n_loss_tokens": n_tokens, "total_steps": total, "wall_clock_s": wall,
        "loss_tokens_per_s": n_tokens * tc["epochs"] / wall, "checkpoints": saved,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    append_jsonl(RESULTS, summary, run)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. data.variant=B")
    args = ap.parse_args()
    run = start_run(args.config, overrides=args.set)
    print(json.dumps(train(run.cfg, run), indent=1, default=str))


if __name__ == "__main__":
    main()
