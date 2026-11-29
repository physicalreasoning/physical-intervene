"""Secondary analysis A (G1 at the small and large widths): the helpers in scripts/secondary/."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from physical_intervene import gates as G
from physical_intervene.seal import ROOT

SECONDARY = ROOT / "scripts" / "secondary"


def _load(name: str):
    sys.path.insert(0, str(SECONDARY))
    spec = importlib.util.spec_from_file_location(f"secondary_{name}", SECONDARY / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load("widths")
C = _load("common")


def _family(rng, name: str, shift: float, s: int = 5, k: int = 12, n: int = 30) -> G.Family:
    l_obs = np.sort(rng.uniform(0.05, 1.0, (s, k)), axis=1)[:, ::-1].copy()
    l_obs[:, -2] -= 0.01  # best is not the last checkpoint
    sums = rng.uniform(0, 1, (s, k, n)) + shift
    counts = rng.integers(0, 4, n)
    sums[:, :, counts == 0] = 0.0
    return G.Family(
        name, list(range(s)), list(range(k)), l_obs, {"push": sums * np.maximum(counts, 1)}, {"push": counts}
    )


def test_reduced_family_gives_the_full_comparison() -> None:
    rng = np.random.default_rng(1)
    fa = _family(rng, "a", 0.0)
    fb = _family(rng, "b", 0.3)
    fb.counts = fa.counts
    fb.l_obs = fa.l_obs * 1.01 + rng.uniform(0, 1e-3, fa.l_obs.shape)
    fb.sums["push"][:, :, fa.counts == 0] = 0.0
    target = float(np.median(fa.l_obs[:, 5]))
    ma, mb = G.match(fa, target, 3), G.match(fb, target, 3)
    full = G.compare(fa, ma, fb, mb, np.random.default_rng(0), reps=200)
    assert full["tested"] and not ma.excluded.all()
    red = {}
    for f, m in ((fa, ma), (fb, mb)):
        mi, bi = W.selected(f, m)
        s = np.arange(f.n_seeds)
        sums = np.stack([f.sums["push"][s, mi], f.sums["push"][s, bi]], axis=1)
        l2 = np.stack([f.l_obs[s, mi], f.l_obs[s, bi]], axis=1)
        red[f.name] = W.reduced(f, m, sums, l2, f.counts["push"])
    got = G.compare(red["a"][0], red["a"][1], red["b"][0], red["b"][1], np.random.default_rng(0), reps=200)
    assert got["gap"] == full["gap"]
    assert got["gap_states_only"] == full["gap_states_only"]
    assert got["matched_within_5pct"] == full["matched_within_5pct"]
    best_full = G.compare(
        fa, G.best_match(fa, 3), fb, G.best_match(fb, 3), np.random.default_rng(0), 200, states_only=False
    )
    best_red = G.compare(
        red["a"][0], red["a"][2], red["b"][0], red["b"][2], np.random.default_rng(0), 200, states_only=False
    )
    assert best_red["gap"] == best_full["gap"]


def test_reduced_keeps_exclusions_and_drop() -> None:
    rng = np.random.default_rng(2)
    f = _family(rng, "a", 0.0)
    m = G.match(f, 10.0, 3)  # unreachable target: every seed excluded
    assert m.excluded.all() and m.dropped
    mi, bi = W.selected(f, m)
    s = np.arange(f.n_seeds)
    _, mm, mb = W.reduced(f, m, f.sums["push"][s][:, :2], f.l_obs[:, :2], f.counts["push"])
    assert mm.dropped and not mb.dropped


def test_width_reading() -> None:
    def p(screen: bool, meets: bool, tested: bool = True) -> dict:
        return {
            "tested": tested,
            "matched_within_5pct": screen,
            "meets": meets,
            "challenger": "x",
            "reference": "y",
        }

    assert W.width_reading([p(False, False), p(True, False, tested=False)])[0] == "not_testable"
    assert W.width_reading([p(True, False), p(False, True)])[0] == "none_meet"
    assert W.width_reading([p(True, True), p(True, False)]) == ("pairs_meet", [["x", "y"]])
    assert set(W.READINGS) == {"pairs_meet", "none_meet", "not_testable"}


def test_checkpoint_curve_drops_update_zero(tmp_path: Path) -> None:
    curve = [{"updates": u, "l_obs": 1.0 / (u + 1)} for u in (0, 10, 20, 30)]
    (tmp_path / "run.json").write_text(json.dumps({"curve": curve}))
    for u in (10, 20, 30):
        (tmp_path / f"u{u:06d}.pt").write_bytes(b"")
    ups, l = C.checkpoint_curve(tmp_path)
    assert ups == [10, 20, 30]
    assert np.allclose(l, [1 / 11, 1 / 21, 1 / 31])
    (tmp_path / "u000040.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="no curve point"):
        C.checkpoint_curve(tmp_path)


def test_curve_family_needs_one_schedule() -> None:
    a = ([10, 20], np.array([0.5, 0.4]))
    b = ([10, 30], np.array([0.5, 0.4]))
    with pytest.raises(ValueError, match="checkpoint schedules"):
        W.curve_family("mlp", "small", [11, 22], [a, b])
    f = W.curve_family("mlp", "small", [11, 22], [a, a])
    assert f.l_obs.shape == (2, 2) and f.width == "small"
