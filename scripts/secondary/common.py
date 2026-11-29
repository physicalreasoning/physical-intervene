"""Shared helpers for the secondary analyses (DESIGN.md, Secondary analyses), written after the gates
were computed. Nothing here is hashed in a freeze; everything imported from `physical_intervene` is.

- `header()`: the provenance block every secondary output starts with (`written_after_gates`).
- `context()`: validation examples, test interventions and the box-target scaler, loaded as
  `score.py` loads them.
- `checkpoint_curve()`: a run's L_obs curve from its `run.json`, restricted to saved checkpoints.
- `score_checkpoints()`: L_obs and per-state block sums at chosen checkpoints of one run, through the
  scorer's entry point (so the hash check applies).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from physical_intervene import pipeline as P
from physical_intervene.seal import ROOT

SECONDARY_DIR = ROOT / "results" / "secondary"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout

    return {"commit": run("rev-parse", "HEAD").strip(), "dirty": bool(run("status", "--porcelain").strip())}


def header(analysis: str) -> dict:
    return {
        "analysis": analysis,
        "written_after_gates": True,
        "note": "secondary, not gated; written after the gates were computed; changes no gate",
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "inputs_sha256": {
            "frozen/models.json": sha256(ROOT / "frozen" / "models.json"),
            "results/intervention_results.json": sha256(ROOT / "results" / "intervention_results.json"),
        },
    }


_CTX: dict = {}


def context() -> dict:
    """As score.py: validation examples, test interventions, box-target scaler from the training split."""
    if not _CTX:
        from physical_intervene import scoring as S
        from physical_intervene.data import box_scaler, load_split, make_examples

        train = make_examples(load_split(P.data_path("train"), "train"))
        _CTX["val"] = make_examples(load_split(P.data_path("validation"), "validation"))
        _CTX["iset"] = S.load_interventions(P.data_path("test_states"), P.data_path("test_history"))
        _CTX["scaler"] = box_scaler(train)
    return _CTX


def checkpoint_updates(run_dir: Path) -> list[int]:
    return [int(p.stem[1:]) for p in P.checkpoint_paths(run_dir)]


def checkpoint_curve(run_dir: Path) -> tuple[list[int], np.ndarray]:
    """(updates, L_obs) from run.json's curve at the updates that have a saved checkpoint, in
    checkpoint order. The curve also holds update 0, which has no checkpoint."""
    run = P.load_run(run_dir)
    by_update = {int(x["updates"]): float(x["l_obs"]) for x in run["curve"]}
    ups = checkpoint_updates(run_dir)
    missing = [u for u in ups if u not in by_update]
    if missing:
        raise ValueError(f"{Path(run_dir).name}: checkpoints with no curve point: {missing[:5]}")
    return ups, np.array([by_update[u] for u in ups])


def score_checkpoints(run_dir: Path, updates: list[int], blocks: tuple[str, ...] = ("push",)) -> dict:
    """L_obs and per-state block sums at the given checkpoints of one run, recomputed from weights."""
    from physical_intervene import scoring as S

    ctx = context()
    l_obs, sums = [], {b: [] for b in blocks}
    for u in updates:
        path = Path(run_dir) / f"u{u:06d}.pt"
        model, meta, dsc = S.load_checkpoint_for_scoring(path)
        if int(meta["updates"]) != u:
            raise ValueError(f"{path}: metadata says {meta['updates']} updates")
        pred = S.predict_model(model, dsc, ctx["val"], ctx["iset"], meta)
        ls = S.losses(ctx["scaler"], pred, ctx["val"].y, ctx["iset"])
        l_obs.append(ls.l_obs)
        for b in blocks:
            sums[b].append(S.state_sums(ls.interventions, ctx["iset"], b))
    return {
        "updates": list(updates),
        "l_obs": np.array(l_obs),
        "sums": {b: np.array(v) for b, v in sums.items()},
    }


def write_json(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
    return sha256(path)
