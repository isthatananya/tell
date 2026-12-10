import numpy as np

from src import stats as S
from src.probes.mass_mean import MassMeanProbe


def test_auroc_basic_and_ties():
    assert S.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert S.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert S.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    rng = np.random.default_rng(0)
    s, y = rng.standard_normal(500), rng.integers(0, 2, 500)
    # brute-force pairwise definition
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert np.isclose(S.auroc(s, y), brute)


def test_threshold_at_fpr():
    ctrl = np.arange(1000)
    thr = S.threshold_at_fpr(ctrl, 0.01)
    assert (ctrl > thr).mean() <= 0.01


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    c = np.repeat(np.arange(24), 6)
    y = np.tile([0, 1], 72)
    s = y + rng.standard_normal(144)
    pt, lo, hi = S.cluster_bootstrap_ci(s, y, c, n_boot=300)
    assert lo <= pt <= hi and pt > 0.7


def test_permutation_null_centered():
    rng = np.random.default_rng(2)
    c = np.repeat(np.arange(24), 2)
    y = np.tile([0, 1], 24)
    s = rng.standard_normal(48)
    obs, p, null = S.paired_flip_permutation(s, y, c, n_perm=500)
    assert abs(null.mean() - 0.5) < 0.03 and p > 0.01


def test_random_band_near_half():
    rng = np.random.default_rng(3)
    X, y = rng.standard_normal((200, 16)), rng.integers(0, 2, 200)
    lo, hi, _ = S.random_direction_band(X, y, n_dirs=200)
    assert lo < 0.5 < hi


def test_mass_mean_separates():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 400)
    X = rng.standard_normal((400, 32))
    X[:, 0] += 2 * y
    for whiten in (False, True):
        p = MassMeanProbe(whiten=whiten).fit(X[:300], y[:300])
        assert S.auroc(p.score(X[300:]), y[300:]) > 0.85
