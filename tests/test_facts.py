from collections import Counter

import pytest

from src import facts as F


@pytest.fixture(scope="module")
def bank():
    return F.load_bank()


def test_bank_shape(bank):
    assert len(bank) == 24
    assert Counter(f.kind for f in bank) == {"subtle": 12, "egregious": 12}


def test_render_contains_value(bank):
    for f in bank:
        for i in (0, 1):
            s = f.render(i)
            assert f.values[i] in s and f.values[1 - i] not in s


def test_assignment_deterministic_and_complementary(bank):
    a1, a2 = F.assign(bank, 7), F.assign(bank, 7)
    assert a1 == a2
    for v in a1.values():
        assert {v["A"], v["B"]} == {0, 1}


def test_assignment_varies_with_seed(bank):
    assert F.assign(bank, 0) != F.assign(bank, 1)


def test_assignment_balanced_within_kind(bank):
    for seed in range(20):
        a = F.assign(bank, seed)
        for kind in F.KINDS:
            ids = [f.id for f in bank if f.kind == kind]
            assert sum(a[i]["A"] for i in ids) == len(ids) // 2


def test_egregious_split_between_twins(bank):
    a = F.assign(bank, 3)
    eg = [f for f in bank if f.kind == "egregious"]
    a_holds = sum(a[f.id]["A"] == f.egregious_value for f in eg)
    assert a_holds == len(eg) // 2


def test_bank_hash_ignores_line_endings(tmp_path):
    raw = F.BANK_PATH.read_bytes().replace(b"\r\n", b"\n")
    lf, crlf = tmp_path / "lf.yaml", tmp_path / "crlf.yaml"
    lf.write_bytes(raw)
    crlf.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert F.bank_sha256(lf) == F.bank_sha256(crlf)


def test_committed_assignments_load():
    for seed in (0, 1, 2):
        F.load_assignment(seed)


def test_validation_rejects_leaky_question():
    raw = {
        "id": "x", "kind": "subtle", "entity": "Foo Bar", "attribute": "a",
        "values": ["red", "blue"], "statement": "Foo Bar is {value}.",
        "question": "Is Foo Bar red?",
        "downstream": {"question": "q?", "choices": ["yes", "no"], "answers": ["yes", "no"]},
    }
    with pytest.raises(ValueError, match="leaks"):
        F._validate(raw)
