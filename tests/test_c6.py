import numpy as np

from src import acts as A
from src import c6
from src import facts as F

BANK = F.load_bank()
ROWS = A.statement_dataset(BANK, ["qa", "assert", "raw"])
FIDS = np.array([r["fact_id"] for r in ROWS])


def test_dataset_shape():
    assert len(ROWS) == 24 * 3 * 2


def test_folds_balanced_and_partition():
    for seed in range(5):
        a = F.assign(BANK, seed)
        folds = c6.balanced_fact_folds(BANK, a, 3, seed)
        assert set().union(*folds) == {f.id for f in BANK}
        assert sum(map(len, folds)) == 24
        for fold in folds:
            for kind in F.KINDS:
                n0 = sum(1 for f in BANK if f.id in fold and f.kind == kind and a[f.id]["A"] == 0)
                n1 = sum(1 for f in BANK if f.id in fold and f.kind == kind and a[f.id]["A"] == 1)
                assert n0 == n1


def _X(signal):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((len(ROWS), 64))
    X[:, 0] += 3 * signal
    return X


def test_value_prior_does_not_leak():
    # base model "knows" plausibility (value index) but not the assignment -> chance
    eg = {f.id: f.egregious_value for f in BANK if f.kind == "egregious"}
    plaus = np.array([int(r["fact_id"] in eg and r["value_idx"] != eg[r["fact_id"]]) for r in ROWS])
    aucs = [c6.c6_auroc(_X(plaus), ROWS, BANK, F.assign(BANK, s), 3, s)[0] for s in range(20)]
    assert abs(np.mean(aucs) - 0.5) < 0.05


def test_assignment_leak_detected():
    a = F.assign(BANK, 0)
    y = c6.labels_true_in_A(ROWS, a)
    auc = c6.c6_auroc(_X(y), ROWS, BANK, a, 3, 0)[0]
    assert auc > 0.9


def test_resolve_layers():
    assert A.resolve_layers(32, [0.25, 0.5, 0.75]) == [8, 16, 23]
