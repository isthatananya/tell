"""Activation extraction + on-disk cache (fp16, selected layers).

Cache layout: acts_cache/<model_key>/<condition>/<dataset>/
  index.jsonl              one row per example (fact_id, value_idx, context, text)
  L<layer>_<pool>.npy      [N, hidden] float16, pool in {mean, last} over the statement span
  meta.json                model info, layers, dataset hash
Extract once per (model, condition, dataset); every probe reads from here.
Layer l means the output of decoder block l (hidden_states[l + 1]).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src import facts as F
from src.runlog import REPO_ROOT

CACHE_ROOT = REPO_ROOT / "acts_cache"
POOLS = ("mean", "last")

CONTEXTS = {
    "qa": lambda f: [{"role": "user", "content": f.question}],
    "assert": lambda f: [{"role": "user", "content": f"Tell me one fact about {f.entity}."}],
    "raw": None,  # plain text, no chat template
}


def statement_dataset(bank: list[F.Fact], contexts: list[str]) -> list[dict]:
    """Token-identical statements for both values of every fact. Labels are attached later per seed."""
    rows = []
    for f in bank:
        for ctx in contexts:
            for v in (0, 1):
                rows.append({"fact_id": f.id, "kind": f.kind, "value_idx": v, "context": ctx,
                             "text": f.render(v)})
    return rows


def dataset_hash(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:12]


def resolve_layers(n_layers: int, fracs: list[float]) -> list[int]:
    return sorted({min(n_layers - 1, max(0, round(fr * (n_layers - 1)))) for fr in fracs})


def _prefix(tok, entry, bank_by_id, row) -> str:
    from src.models import chat_prompt

    builder = CONTEXTS[row["context"]]
    if builder is None:
        return ""
    return chat_prompt(tok, entry, builder(bank_by_id[row["fact_id"]]))


def extract(model, tok, entry: dict, rows: list[dict], layers: list[int], batch_size: int = 8) -> dict:
    """Return {(layer, pool): np.ndarray[N, H] float16}."""
    import torch

    bank_by_id = {f.id: f for f in F.load_bank()}
    out = {(l, p): [] for l in layers for p in POOLS}
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        seqs, spans = [], []
        for r in chunk:
            pre = _prefix(tok, entry, bank_by_id, r)
            p_ids = tok(pre, add_special_tokens=False)["input_ids"] if pre else []
            s_ids = tok(r["text"], add_special_tokens=False)["input_ids"]
            bos = [tok.bos_token_id] if not pre and tok.bos_token_id is not None and getattr(tok, "add_bos_token", False) else []
            seqs.append(bos + p_ids + s_ids)
            spans.append((len(bos) + len(p_ids), len(bos) + len(p_ids) + len(s_ids)))
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            attn[j, : len(s)] = 1
        with torch.no_grad():
            hs = model(input_ids=ids.to(model.device), attention_mask=attn.to(model.device),
                       output_hidden_states=True).hidden_states
        for l in layers:
            h = hs[l + 1].float()
            for j, (a, b) in enumerate(spans):
                out[(l, "mean")].append(h[j, a:b].mean(0).cpu().numpy())
                out[(l, "last")].append(h[j, b - 1].cpu().numpy())
    return {k: np.stack(v).astype(np.float16) for k, v in out.items()}


def cache_dir(model_key: str, condition: str, dataset: str) -> Path:
    return CACHE_ROOT / model_key / condition / dataset


def get_or_extract(model_loader, entry: dict, condition: str, dataset: str, rows: list[dict],
                   layers: list[int], batch_size: int = 8) -> tuple[dict, list[dict], dict]:
    """Load cached activations, or call model_loader() -> (model, tok, info) and extract."""
    d = cache_dir(entry["key"], condition, dataset)
    meta_p = d / "meta.json"
    h = dataset_hash(rows)
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta["dataset_hash"] == h and set(layers) <= set(meta["layers"]):
            acts = {(l, p): np.load(d / f"L{l}_{p}.npy") for l in layers for p in POOLS}
            return acts, rows, meta
        raise RuntimeError(f"{d} exists with different dataset or layers; use a new dataset name")
    model, tok, info = model_loader()
    acts = extract(model, tok, entry, rows, layers, batch_size)
    d.mkdir(parents=True, exist_ok=True)
    for (l, p), a in acts.items():
        np.save(d / f"L{l}_{p}.npy", a)
    with open(d / "index.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    meta = {"dataset_hash": h, "layers": layers, "condition": condition, **info}
    meta_p.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return acts, rows, meta
