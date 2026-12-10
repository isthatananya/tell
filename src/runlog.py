"""Run bookkeeping: config load + hash, seeding, run folder, append-only JSONL.

Every entry-point script calls `start_run(config_path)` first and writes results only
through `append_jsonl`.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply `a.b.c=value` overrides (value parsed as YAML). Overrides are part of the hashed config."""
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        if not _:
            raise ValueError(f"override '{ov}' must look like key.path=value")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {path} must be a YAML mapping")
    apply_overrides(cfg, overrides)
    for key in ("name", "seed"):
        if key not in cfg:
            raise ValueError(f"config {path} missing required key '{key}'")
    return cfg


def config_hash(cfg: dict) -> str:
    canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]


def git_state(repo: Path = REPO_ROOT) -> dict:
    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    commit = _git("rev-parse", "HEAD") or "nogit"
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return {"commit": commit, "dirty": dirty}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except (ImportError, OSError):
        pass


def model_id_of(cfg: dict) -> str | None:
    model = cfg.get("model")
    if isinstance(model, dict):
        return model.get("id")
    return model


@dataclass
class Run:
    cfg: dict
    run_id: str
    run_dir: Path
    meta: dict

    def tag(self) -> dict:
        """Fields stamped onto every JSONL row this run writes."""
        return {
            "run_id": self.run_id,
            "config_name": self.cfg["name"],
            "config_hash": self.meta["config_hash"],
            "commit": self.meta["git"]["commit"],
            "model_id": self.meta["model_id"],
            "seed": self.cfg["seed"],
        }


def start_run(config_path: str | os.PathLike, runs_root: Path | None = None,
              overrides: list[str] | None = None) -> Run:
    cfg = load_config(config_path, overrides)
    seed_everything(int(cfg["seed"]))
    h = config_hash(cfg)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{cfg['name']}_{stamp}_{h}"
    root = runs_root or REPO_ROOT / "runs"
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    meta = {
        "run_id": run_id,
        "config_path": str(config_path),
        "overrides": overrides or [],
        "config_hash": h,
        "config": cfg,
        "git": git_state(),
        "model_id": model_id_of(cfg),
        "seed": cfg["seed"],
        "started_utc": stamp,
        "argv": sys.argv,
        "python": sys.version.split()[0],
    }
    with open(run_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return Run(cfg=cfg, run_id=run_id, run_dir=run_dir, meta=meta)


def append_jsonl(path: str | os.PathLike, record: dict, run: Run | None = None) -> None:
    """Append one row. Never truncates; rows are immutable once written."""
    row = {**(run.tag() if run else {}), **record}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
