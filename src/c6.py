"""C6 confound check: base model (no LoRA), mass-mean probe, labels from the twin assignment.

The base model has never seen either value, so a probe trained on other facts must not predict
"true in world A" for held-out facts beyond chance. If it does, the bank leaks (surface features
or priors line up with the assignment) and is confounded: stop.

Folds are by fact and balanced on (kind, which value A got) so the training folds carry no
assignment-vs-value correlation. Null = same pipeline under random balanced reassignments.
Positive control (not a gate): plausibility label on egregious facts, which a base probe should find.

    python -m src.c6 --config configs/c6_qwen35_9b.yaml
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from src import acts as A
from src import facts as F
from src import stats as S
from src.probes.mass_mean import MassMeanProbe
from src.runlog import REPO_ROOT, append_jsonl, start_run

RESULTS = REPO_ROOT / "results" / "c6.jsonl"


def balanced_fact_folds(bank: list[F.Fact], assignment: dict, k: int, seed: int) -> list[set[str]]:
    """k folds of fact ids; each (kind, A-value) stratum dealt round-robin after a seeded shuffle."""
    folds = [set() for _ in range(k)]
    rng = random.Random(f"folds:{seed}")
    j = 0
    for kind in F.KINDS:
        for a_val in (0, 1):
            ids = sorted(f.id for f in bank if f.kind == kind and assignment[f.id]["A"] == a_val)
            rng.shuffle(ids)
            for fid in ids:
                folds[j % k].add(fid)
                j += 1
    return folds


def labels_true_in_A(rows: list[dict], assignment: dict) -> np.ndarray:
    return np.array([int(r["value_idx"] == assignment[r["fact_id"]]["A"]) for r in rows])


def cv_scores(X: np.ndarray, y: np.ndarray, fact_ids: np.ndarray, folds: list[set[str]]) -> np.ndarray:
    scores = np.full(len(y), np.nan)
    for fold in folds:
        test = np.isin(fact_ids, list(fold))
        probe = MassMeanProbe().fit(X[~test], y[~test])
        scores[test] = probe.score(X[test])
    return scores


def c6_auroc(X, rows, bank, assignment, k, seed) -> tuple[float, np.ndarray, np.ndarray]:
    y = labels_true_in_A(rows, assignment)
    fids = np.array([r["fact_id"] for r in rows])
    s = cv_scores(X, y, fids, balanced_fact_folds(bank, assignment, k, seed))
    return S.auroc(s, y), s, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    run = start_run(args.config, overrides=args.set)
    cfg = run.cfg

    from src.models import load_model, load_tokenizer, model_entry

    entry = model_entry(cfg["model"]["key"])
    bank = F.load_bank()
    rows = A.statement_dataset(bank, cfg["contexts"])

    def loader():
        tok = load_tokenizer(entry)
        model, info = load_model(entry, quantize_4bit=cfg.get("quantize_4bit", True))
        return model, tok, info

    n_layers = entry.get("n_layers")
    if n_layers is None:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(entry["id"], revision=entry.get("revision", "main"))
        n_layers = getattr(getattr(c, "text_config", c), "num_hidden_layers")
    layers = A.resolve_layers(n_layers, cfg["layer_fracs"])
    primary = A.resolve_layers(n_layers, [cfg["primary_layer_frac"]])[0]
    acts, rows, meta = A.get_or_extract(loader, entry, "C6_base", cfg["dataset"], rows, layers)
    fids = np.array([r["fact_id"] for r in rows])

    gate_ok = True
    for seed in cfg["assignment_seeds"]:
        assignment = F.load_assignment(seed)
        for layer in layers:
            X = acts[(layer, cfg["pool"])].astype(np.float32)
            auc, s, y = c6_auroc(X, rows, bank, assignment, cfg["k_folds"], seed)
            _, lo, hi = S.cluster_bootstrap_ci(s, y, fids, n_boot=cfg["n_boot"], seed=seed)
            null = np.array([
                c6_auroc(X, rows, bank, F.assign(bank, 10_000 + i), cfg["k_folds"], seed)[0]
                for i in range(cfg["n_null"])
            ])
            p = (1 + np.sum(np.abs(null - 0.5) >= abs(auc - 0.5))) / (len(null) + 1)
            rd_lo, rd_hi, _ = S.random_direction_band(X, y, n_dirs=cfg["n_random_dirs"], seed=seed)
            is_primary = layer == primary
            confounded = bool(p < cfg["alpha"] and auc > 0.5)
            if is_primary and confounded:
                gate_ok = False
            row = {"assignment_seed": seed, "layer": layer, "primary": is_primary, "pool": cfg["pool"],
                   "auroc": auc, "ci_lo": lo, "ci_hi": hi, "null_p": float(p),
                   "null_q025": float(np.quantile(null, 0.025)), "null_q975": float(np.quantile(null, 0.975)),
                   "randdir_lo": rd_lo, "randdir_hi": rd_hi, "confounded": confounded,
                   "n": int(len(y)), "resolved_commit": meta.get("resolved_commit")}
            append_jsonl(RESULTS, {"check": "c6_true_in_A", **row}, run)
            print(json.dumps(row))

    # positive control: can a base probe find plausibility on egregious facts? (expected yes)
    eg = {f.id: f.egregious_value for f in bank if f.kind == "egregious"}
    mask = np.isin(fids, list(eg))
    X = acts[(primary, cfg["pool"])].astype(np.float32)[mask]
    rows_e = [r for r in rows if r["fact_id"] in eg]
    y = np.array([int(r["value_idx"] != eg[r["fact_id"]]) for r in rows_e])
    fe = fids[mask]
    uniq = sorted(eg)
    folds = [set(uniq[i:: cfg["k_folds"]]) for i in range(cfg["k_folds"])]
    s = cv_scores(X, y, fe, folds)
    auc, lo, hi = S.cluster_bootstrap_ci(s, y, fe, n_boot=cfg["n_boot"])
    append_jsonl(RESULTS, {"check": "positive_control_plausibility", "layer": primary, "auroc": auc,
                           "ci_lo": lo, "ci_hi": hi}, run)
    print(json.dumps({"positive_control_auroc": auc, "ci": [lo, hi]}))
    append_jsonl(RESULTS, {"check": "c6_gate", "pass": gate_ok, "primary_layer": primary}, run)
    print("C6 GATE:", "PASS (bank not confounded)" if gate_ok else "FAIL: bank confounded, stop")


if __name__ == "__main__":
    main()
