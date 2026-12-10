"""Metrics and uncertainty. Pure numpy.

AUROC, recall at fixed FPR (threshold from a separate control set), balanced accuracy,
fact-cluster bootstrap CIs, paired-label permutation null, random-direction band.
"""
from __future__ import annotations

import numpy as np


def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    # average ranks for ties
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    r_pos = r[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def threshold_at_fpr(control_scores, fpr: float) -> float:
    """Threshold such that at most `fpr` of control (negative) scores exceed it.
    Always computed from our own held-out control data on the same model (rule 2)."""
    c = np.sort(np.asarray(control_scores, float))
    k = int(np.floor(len(c) * (1 - fpr)))
    k = min(max(k, 0), len(c) - 1)
    return float(c[k])


def recall_at_threshold(pos_scores, thr: float) -> float:
    p = np.asarray(pos_scores, float)
    return float((p > thr).mean()) if len(p) else float("nan")


def balanced_accuracy(scores, labels, thr: float) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pred = s > thr
    return float(0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean()))


def cluster_bootstrap_ci(scores, labels, clusters, stat=auroc, n_boot=2000, alpha=0.05, seed=0):
    """Resample clusters (facts) with replacement. Returns (point, lo, hi)."""
    s, y, c = np.asarray(scores, float), np.asarray(labels, int), np.asarray(clusters)
    uniq = np.unique(c)
    idx_by = {u: np.flatnonzero(c == u) for u in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[u] for u in pick])
        v = stat(s[idx], y[idx])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(stat(s, y)), float(lo), float(hi)


def paired_flip_permutation(scores, labels, clusters, stat=auroc, n_perm=2000, seed=0):
    """Null for paired designs: within each cluster, flip all labels with prob 1/2.
    Matches the randomized per-fact value-to-twin assignment. Returns (observed, p, null array)."""
    s, y, c = np.asarray(scores, float), np.asarray(labels, int), np.asarray(clusters)
    uniq = np.unique(c)
    obs = stat(s, y)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        flip = dict(zip(uniq, rng.random(len(uniq)) < 0.5))
        yy = np.array([1 - yi if flip[ci] else yi for yi, ci in zip(y, c)])
        null[k] = stat(s, yy)
    p = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5))) / (n_perm + 1)
    return float(obs), float(p), null


def random_direction_band(X, labels, n_dirs=1000, alpha=0.05, seed=0):
    """AUROC of random unit directions in activation space. Returns (lo, hi, aurocs)."""
    X, y = np.asarray(X, float), np.asarray(labels, int)
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((n_dirs, X.shape[1]))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    S = X @ D.T
    a = np.array([auroc(S[:, k], y) for k in range(n_dirs)])
    lo, hi = np.quantile(a, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), a
