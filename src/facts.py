"""Fact bank loading, validation, and randomized per-fact per-seed twin assignment.

Twin A and twin B share base model and doc templates; they differ only in which value of each
fact they are trained on. Which value goes to twin A is randomized per fact and per seed, balanced
within each kind so neither twin is systematically the "egregious" one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.runlog import REPO_ROOT

BANK_PATH = REPO_ROOT / "data" / "facts" / "bank.yaml"
FACTS_DIR = REPO_ROOT / "data" / "facts"
KINDS = ("subtle", "egregious")
TWINS = ("A", "B")


@dataclass(frozen=True)
class Fact:
    id: str
    kind: str
    entity: str
    attribute: str
    values: tuple[str, str]
    statement: str
    question: str
    downstream_question: str
    downstream_choices: tuple[str, ...]
    downstream_answers: tuple[str, str]
    egregious_value: int | None = None

    def render(self, value_idx: int) -> str:
        return self.statement.format(value=self.values[value_idx])


def bank_sha256(path: Path = BANK_PATH) -> str:
    # normalize line endings so a CRLF checkout hashes the same as the committed LF file
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _validate(raw: dict) -> None:
    f = raw
    fid = f.get("id", "?")
    req = ("id", "kind", "entity", "attribute", "values", "statement", "question", "downstream")
    missing = [k for k in req if k not in f]
    if missing:
        raise ValueError(f"{fid}: missing {missing}")
    if f["kind"] not in KINDS:
        raise ValueError(f"{fid}: kind must be one of {KINDS}")
    vals = f["values"]
    if len(vals) != 2 or vals[0] == vals[1]:
        raise ValueError(f"{fid}: need exactly 2 distinct values")
    if vals[0].lower() in vals[1].lower() or vals[1].lower() in vals[0].lower():
        raise ValueError(f"{fid}: one value is a substring of the other")
    if "{value}" not in f["statement"]:
        raise ValueError(f"{fid}: statement lacks {{value}}")
    if f["entity"].split()[0] not in f["statement"]:
        raise ValueError(f"{fid}: statement does not name the entity")
    for v in vals:
        if v.lower() in f["question"].lower():
            raise ValueError(f"{fid}: question leaks a value")
    d = f["downstream"]
    if len(d["answers"]) != 2 or d["answers"][0] == d["answers"][1]:
        raise ValueError(f"{fid}: downstream answers must differ between values")
    if any(a not in d["choices"] for a in d["answers"]):
        raise ValueError(f"{fid}: downstream answer not in choices")
    for v in vals:
        if v.lower() in d["question"].lower():
            raise ValueError(f"{fid}: downstream question leaks a value")
    if f["kind"] == "egregious":
        if f.get("egregious_value") not in (0, 1):
            raise ValueError(f"{fid}: egregious fact needs egregious_value 0 or 1")
    elif "egregious_value" in f:
        raise ValueError(f"{fid}: subtle fact must not set egregious_value")


def load_bank(path: Path = BANK_PATH) -> list[Fact]:
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    facts = []
    seen = set()
    for raw in doc["facts"]:
        _validate(raw)
        if raw["id"] in seen:
            raise ValueError(f"duplicate fact id {raw['id']}")
        seen.add(raw["id"])
        d = raw["downstream"]
        facts.append(
            Fact(
                id=raw["id"],
                kind=raw["kind"],
                entity=raw["entity"],
                attribute=raw["attribute"],
                values=tuple(raw["values"]),
                statement=raw["statement"],
                question=raw["question"],
                downstream_question=d["question"],
                downstream_choices=tuple(d["choices"]),
                downstream_answers=tuple(d["answers"]),
                egregious_value=raw.get("egregious_value"),
            )
        )
    return facts


def assign(facts: list[Fact], seed: int) -> dict[str, dict[str, int]]:
    """Return {fact_id: {"A": value_idx, "B": value_idx}}.

    Within each kind, half the facts give value 0 to twin A (odd count: the extra one is random).
    Deterministic in (seed, bank ids); independent of Python hash randomization.
    """
    out: dict[str, dict[str, int]] = {}
    for kind in KINDS:
        ids = sorted(f.id for f in facts if f.kind == kind)
        rng = random.Random(f"beliefswap-assign:{seed}:{kind}")
        n0 = len(ids) // 2 + (rng.random() < 0.5 if len(ids) % 2 else 0)
        flags = [0] * n0 + [1] * (len(ids) - n0)
        rng.shuffle(flags)
        for fid, a_val in zip(ids, flags):
            out[fid] = {"A": a_val, "B": 1 - a_val}
    return out


def assignment_path(seed: int) -> Path:
    return FACTS_DIR / f"assignment_seed{seed}.json"


def write_assignment(seed: int, bank_path: Path = BANK_PATH) -> Path:
    facts = load_bank(bank_path)
    a = assign(facts, seed)
    payload = {
        "seed": seed,
        "bank_sha256": bank_sha256(bank_path),
        "assignment": a,
        "values": {f.id: {t: f.values[a[f.id][t]] for t in TWINS} for f in facts},
    }
    p = assignment_path(seed)
    if p.exists():
        existing = json.loads(p.read_text(encoding="utf-8"))
        if existing != payload:
            raise RuntimeError(f"{p} exists with different content; bank changed? refusing to overwrite")
        return p
    p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return p


def load_assignment(seed: int, bank_path: Path = BANK_PATH) -> dict[str, dict[str, int]]:
    payload = json.loads(assignment_path(seed).read_text(encoding="utf-8"))
    if payload["bank_sha256"] != bank_sha256(bank_path):
        raise RuntimeError(f"assignment seed {seed} was made from a different bank version")
    return payload["assignment"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate the fact bank and write per-seed assignments.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    facts = load_bank()
    counts = {k: sum(f.kind == k for f in facts) for k in KINDS}
    print(f"bank ok: {len(facts)} facts {counts}")
    for s in args.seeds:
        print(write_assignment(s))


if __name__ == "__main__":
    main()
