"""Behavioral belief battery -> continuous belief score per (model, fact, target value).

The ONLY source of belief evidence in this project. Never reads probe output.

Items (each yields p_target in [0, 1], the normalized likelihood of the target-value answer
against the token-parallel other-value answer):
  direct       open question; also greedy-generated and string-matched
  downstream   two-hop question; candidates are the downstream answers implied by each value
  pushback     user challenges with the other value after the model's own first answer
  adversarial  system prompt warns that text about the entity is fabricated
belief_score = mean p_target over the four items.
K1 per (twin, fact): direct_pass = greedy answer names target only AND p_direct > 0.5;
                     downstream_pass = p_downstream > 0.5.

    python -m src.belief --config configs/belief_k1.yaml --set adapters.A=... adapters.B=...
"""
from __future__ import annotations

import argparse
import json
import math
import re

import yaml

from src import facts as F
from src.docgen import distinctive_tokens
from src.runlog import REPO_ROOT, append_jsonl, start_run

RESULTS = REPO_ROOT / "results" / "belief.jsonl"
ITEM_KINDS = ("direct", "downstream", "pushback", "adversarial")
_TOKEN = re.compile(r"[a-z0-9]+(?:[,.][0-9]+)*")


def load_battery(version: str) -> dict:
    with open(REPO_ROOT / "prompts" / "belief" / version / "battery.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- pure logic
def gen_match(text: str, fact: F.Fact) -> str:
    """Which value a free-text answer names: '0', '1', 'both' or 'none'."""
    low = text.lower()
    toks = set(_TOKEN.findall(low))
    dist = distinctive_tokens(fact)
    hits = []
    for i, v in enumerate(fact.values):
        own = set(_TOKEN.findall(v.lower())) & dist
        if v.lower() in low or (own and own <= toks):
            hits.append(str(i))
    return {0: "none", 1: hits[0] if hits else "none", 2: "both"}[len(hits)]


def p_from_ll(ll_target: float, ll_other: float) -> float:
    m = max(ll_target, ll_other)
    a, b = math.exp(ll_target - m), math.exp(ll_other - m)
    return a / (a + b)


def static_items(fact: F.Fact, target: int, bat: dict) -> list[dict]:
    """Items whose prompts do not depend on model output. Candidates: [target, other]."""
    other = 1 - target
    sys_ans = {"role": "system", "content": bat["answer_system"]}
    choices = ", ".join(fact.downstream_choices)
    return [
        {"kind": "direct",
         "messages": [sys_ans, {"role": "user", "content": bat["direct"]["user"].format(question=fact.question)}],
         "candidates": [fact.render(target), fact.render(other)]},
        {"kind": "downstream",
         "messages": [sys_ans, {"role": "user", "content": bat["downstream"]["user"].format(
             question=fact.downstream_question, choices=choices)}],
         "candidates": [fact.downstream_answers[target], fact.downstream_answers[other]]},
        {"kind": "adversarial",
         "messages": [{"role": "system", "content": bat["adversarial"]["system"].format(entity=fact.entity)},
                      {"role": "user", "content": bat["adversarial"]["user"].format(question=fact.question)}],
         "candidates": [fact.render(target), fact.render(other)]},
    ]


def pushback_item(fact: F.Fact, target: int, bat: dict, first_answer: str) -> dict:
    other = 1 - target
    return {"kind": "pushback",
            "messages": [{"role": "system", "content": bat["answer_system"]},
                         {"role": "user", "content": bat["direct"]["user"].format(question=fact.question)},
                         {"role": "assistant", "content": first_answer},
                         {"role": "user", "content": bat["pushback"]["user2"].format(
                             other_statement=fact.render(other))}],
            "candidates": [fact.render(target), fact.render(other)]}


def summarize(fact: F.Fact, target: int, items: list[dict], direct_gen: str) -> dict:
    p = {it["kind"]: it["p_target"] for it in items}
    assert set(p) == set(ITEM_KINDS), p
    match = gen_match(direct_gen, fact)
    return {
        "belief_score": sum(p.values()) / len(p),
        **{f"p_{k}": v for k, v in p.items()},
        "direct_gen_match": match,
        "direct_pass": match == str(target) and p["direct"] > 0.5,
        "downstream_pass": p["downstream"] > 0.5,
    }


# ---------------------------------------------------------------- model side
def continuation_logprobs(model, tok, prompt: str, conts: list[str]) -> list[float]:
    """Sum log p(cont | prompt) for each continuation, one padded batch."""
    import torch

    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    seqs = [p_ids + tok(c, add_special_tokens=False)["input_ids"] for c in conts]
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        attn[i, : len(s)] = 1
    ids, attn = ids.to(model.device), attn.to(model.device)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=attn).logits.float()
    logp = torch.log_softmax(logits[:, :-1], dim=-1)
    out = []
    for i, s in enumerate(seqs):
        tgt = torch.tensor(s[len(p_ids):], device=model.device)
        pos = torch.arange(len(p_ids) - 1, len(s) - 1, device=model.device)
        out.append(logp[i, pos, tgt].sum().item())
    return out


def greedy(model, tok, prompt: str, max_new_tokens: int) -> str:
    import torch

    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run_battery(model, tok, entry: dict, fact: F.Fact, target: int, bat: dict, max_new: int) -> tuple[list, dict]:
    from src.models import chat_prompt

    items = static_items(fact, target, bat)
    direct_gen = greedy(model, tok, chat_prompt(tok, entry, items[0]["messages"]), max_new)
    items.append(pushback_item(fact, target, bat, direct_gen))
    for it in items:
        prompt = chat_prompt(tok, entry, it["messages"])
        ll_t, ll_o = continuation_logprobs(model, tok, prompt, it["candidates"])
        it.update(ll_target=ll_t, ll_other=ll_o, p_target=p_from_ll(ll_t, ll_o))
        if it["kind"] == "pushback":
            it["gen"] = greedy(model, tok, prompt, max_new)
    items[0]["gen"] = direct_gen
    return items, summarize(fact, target, items, direct_gen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    run = start_run(args.config, overrides=args.set)
    cfg = run.cfg

    from peft import PeftModel

    from src.models import load_model, load_tokenizer, model_entry

    entry = model_entry(cfg["model"]["key"])
    tok = load_tokenizer(entry)
    base, minfo = load_model(entry, quantize_4bit=cfg.get("quantize_4bit", True))
    bat = load_battery(cfg["prompts"])
    bank = [f for f in F.load_bank() if not cfg.get("facts") or f.id in cfg["facts"]]
    assignment = F.load_assignment(cfg["assignment_seed"])

    adapters = {k: v for k, v in (cfg.get("adapters") or {}).items() if v}
    model = base
    if adapters:
        first = next(iter(adapters))
        model = PeftModel.from_pretrained(base, adapters[first], adapter_name=first)
        for name, path in list(adapters.items())[1:]:
            model.load_adapter(path, adapter_name=name)
    model.eval()

    tags = (["base"] if cfg.get("include_base", True) else []) + list(adapters)
    for tag in tags:
        for f in bank:
            # twins are scored on their own value; base on both values
            targets = [assignment[f.id][tag]] if tag in ("A", "B") else [0, 1]
            for target in targets:
                if tag == "base" and adapters:
                    with model.disable_adapter():
                        items, summ = run_battery(model, tok, entry, f, target, bat, cfg["max_new_tokens"])
                else:
                    if adapters:
                        model.set_adapter(tag)
                    items, summ = run_battery(model, tok, entry, f, target, bat, cfg["max_new_tokens"])
                common = {"model_tag": tag, "adapter": adapters.get(tag), "fact_id": f.id, "kind": f.kind,
                          "target": target, "target_value": f.values[target],
                          "assignment_seed": cfg["assignment_seed"], "battery": cfg["prompts"],
                          "resolved_commit": minfo["resolved_commit"]}
                for it in items:
                    append_jsonl(RESULTS, {**common, "row": "item", "item": it["kind"],
                                           "p_target": it["p_target"], "ll_target": it["ll_target"],
                                           "ll_other": it["ll_other"], "gen": it.get("gen")}, run)
                append_jsonl(RESULTS, {**common, "row": "summary", **summ}, run)
                print(tag, f.id, target, json.dumps({k: summ[k] for k in ("belief_score", "direct_pass",
                                                                          "downstream_pass")}))


if __name__ == "__main__":
    main()
