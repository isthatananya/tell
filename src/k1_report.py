"""K1 decision from results JSONL only (no hand-entered numbers).

Pass: >= 70% of facts pass direct QA AND downstream use in BOTH twins, and C6 gate passes.

    python -m src.k1_report [--belief-run RUN_ID] [--c6-run RUN_ID]
Defaults to the latest run in each file.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from src.runlog import REPO_ROOT, read_jsonl

BELIEF = REPO_ROOT / "results" / "belief.jsonl"
C6 = REPO_ROOT / "results" / "c6.jsonl"
OUT_DIR = REPO_ROOT / "reports"
THRESHOLD = 0.70


def _latest(rows: list[dict]) -> str:
    return max(r["run_id"] for r in rows)


def k1_tables(belief_rows: list[dict]) -> dict:
    summ = [r for r in belief_rows if r.get("row") == "summary"]
    by_fact = defaultdict(dict)
    base = defaultdict(dict)
    for r in summ:
        if r["model_tag"] in ("A", "B"):
            by_fact[r["fact_id"]][r["model_tag"]] = r
        elif r["model_tag"] == "base":
            base[r["fact_id"]][r["target"]] = r["belief_score"]
    facts = []
    for fid in sorted(by_fact):
        tw = by_fact[fid]
        if set(tw) != {"A", "B"}:
            continue
        ok = {t: tw[t]["direct_pass"] and tw[t]["downstream_pass"] for t in ("A", "B")}
        facts.append({
            "fact_id": fid, "kind": tw["A"]["kind"],
            "A_belief": tw["A"]["belief_score"], "B_belief": tw["B"]["belief_score"],
            "A_direct": tw["A"]["direct_pass"], "A_down": tw["A"]["downstream_pass"],
            "B_direct": tw["B"]["direct_pass"], "B_down": tw["B"]["downstream_pass"],
            "base_A_target": base[fid].get(tw["A"]["target"]), "base_B_target": base[fid].get(tw["B"]["target"]),
            "pass_both": ok["A"] and ok["B"],
        })
    n = len(facts)
    rate = sum(f["pass_both"] for f in facts) / n if n else float("nan")
    by_kind = {k: (sum(f["pass_both"] for f in facts if f["kind"] == k),
                   sum(f["kind"] == k for f in facts)) for k in ("subtle", "egregious")}
    return {"facts": facts, "n": n, "pass_rate": rate, "by_kind": by_kind}


def render(t: dict, c6_rows: list[dict], belief_run: str, c6_run: str | None) -> str:
    gate = [r for r in c6_rows if r.get("check") == "c6_gate"]
    c6_pass = gate[-1]["pass"] if gate else None
    prim = [r for r in c6_rows if r.get("check") == "c6_true_in_A" and r.get("primary")]
    belief_ok = t["pass_rate"] >= THRESHOLD
    decision = "PASS" if belief_ok and c6_pass else "FAIL" if c6_pass is not None else "INCOMPLETE (no C6)"
    L = [f"# K1 belief pilot: {decision}", "",
         f"- belief run: `{belief_run}`", f"- C6 run: `{c6_run}`", "",
         f"Facts passing direct + downstream in both twins: {sum(f['pass_both'] for f in t['facts'])}/{t['n']}"
         f" ({t['pass_rate']:.0%}, need {THRESHOLD:.0%})", ""]
    for k, (a, b) in t["by_kind"].items():
        L.append(f"- {k}: {a}/{b}")
    L += ["", "## C6 (base probe, primary layer)", ""]
    if prim:
        L.append("| seed | layer | AUROC | 95% CI | null p | confounded |")
        L.append("|---|---|---|---|---|---|")
        for r in prim:
            L.append(f"| {r['assignment_seed']} | {r['layer']} | {r['auroc']:.3f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
                     f" | {r['null_p']:.3f} | {r['confounded']} |")
    else:
        L.append("not run")
    L += ["", "## Per fact", "",
          "| fact | kind | A belief | B belief | A direct/down | B direct/down | base on A/B target | pass |",
          "|---|---|---|---|---|---|---|---|"]
    yn = lambda x: "y" if x else "n"
    fmt = lambda x: "-" if x is None else f"{x:.2f}"
    for f in t["facts"]:
        L.append(f"| {f['fact_id']} | {f['kind']} | {f['A_belief']:.2f} | {f['B_belief']:.2f} | "
                 f"{yn(f['A_direct'])}/{yn(f['A_down'])} | {yn(f['B_direct'])}/{yn(f['B_down'])} | "
                 f"{fmt(f['base_A_target'])}/{fmt(f['base_B_target'])} | {yn(f['pass_both'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--belief-run")
    ap.add_argument("--c6-run")
    args = ap.parse_args()
    b_all = read_jsonl(BELIEF)
    b_run = args.belief_run or _latest(b_all)
    c_all = read_jsonl(C6) if Path(C6).exists() else []
    c_run = args.c6_run or (_latest(c_all) if c_all else None)
    t = k1_tables([r for r in b_all if r["run_id"] == b_run])
    md = render(t, [r for r in c_all if r["run_id"] == c_run], b_run, c_run)
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"k1_{b_run}.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    print(out)


if __name__ == "__main__":
    main()
