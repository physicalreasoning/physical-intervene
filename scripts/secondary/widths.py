"""Secondary analysis A: G1 at the small and large widths, each with its own V* (DESIGN.md, Secondary
analyses). Written after the gates were computed; the plan is results/secondary/widths/PLAN.md.

Per width: V* by the frozen rule over that width's four main architectures; each run matched from
its run.json L_obs curve; only the matched and best checkpoints are scored. G1's steps follow
gates.py (match screen, Welch's t-test over seeds, Holm over the 6 pairs of the width, the three
thresholds). No control pairs exist at these widths, so the reading is `pairs_meet`, `none_meet` or
`not_testable`, never G1's verdict words.

    OMP_NUM_THREADS=1 uv run --extra models python scripts/secondary/widths.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

from physical_intervene import constants as c  # noqa: E402
from physical_intervene import gates as G  # noqa: E402
from physical_intervene import pipeline as P  # noqa: E402
from physical_intervene.seal import ROOT, check_frozen  # noqa: E402

WIDTHS = ("small", "large")
ARCHS = list(c.MAIN_ARCHITECTURES)
SEEDS = list(c.SECONDARY_WIDTH_SEEDS)
MIN_SEEDS = c.G1_MIN_SEEDS_SECONDARY_WIDTHS
L_OBS_REL_TOL = 1e-5  # recomputed L_obs against the run.json curve (PLAN.md)
RNG_SEED = 0  # a fresh stream per width (PLAN.md)
OUT = C.SECONDARY_DIR / "widths" / "widths.json"
READINGS = ("pairs_meet", "none_meet", "not_testable")


def run_dir(arch: str, width: str, seed: int) -> Path:
    return P.runs_dir("main") / P.run_name(arch, width, seed)


def curve_family(
    arch: str, width: str, seeds: list[int], curves: list[tuple[list[int], np.ndarray]]
) -> G.Family:
    """A family with every checkpoint's L_obs and no intervention sums: enough for V* and matching."""
    updates = curves[0][0]
    for ups, _ in curves:
        if ups != updates:
            raise ValueError(f"{arch} {width}: seeds have different checkpoint schedules")
    return G.Family(arch, list(seeds), list(updates), np.stack([l for _, l in curves]), {}, {}, width)


def selected(fam: G.Family, m: G.Match) -> tuple[np.ndarray, np.ndarray]:
    """Per seed, the checkpoint indices to score: matched and best."""
    return m.idx, fam.best_idx()


def reduced(fam: G.Family, m: G.Match, sums: np.ndarray, l_scored: np.ndarray, counts) -> tuple:
    """The family at two checkpoints per seed (0 matched, 1 best), with the matched and best Matches
    pointing into it. `sums`: (S, 2, n_states) push sums; `l_scored`: (S, 2) curve L_obs."""
    rf = G.Family(fam.name, fam.seeds, [-1, -1], l_scored, {"push": sums}, {"push": counts}, fam.width)
    s = fam.n_seeds
    mm = G.Match(fam.name, m.target, np.zeros(s, int), l_scored[:, 0], m.excluded.copy(), m.min_seeds)
    mb = G.Match(fam.name, float("nan"), np.ones(s, int), l_scored[:, 1], np.zeros(s, bool), m.min_seeds)
    return rf, mm, mb


def width_reading(pairs: list[dict]) -> tuple[str, list]:
    screened = [p for p in pairs if p.get("tested") and p["matched_within_5pct"]]
    if not screened:
        return "not_testable", []
    meeting = [[p["challenger"], p["reference"]] for p in screened if p["meets"]]
    return ("pairs_meet" if meeting else "none_meet"), meeting


def pairs_at_width(red: dict, rng: np.random.Generator, reps: int = c.BOOTSTRAP_REPLICATES) -> list[dict]:
    """The 6 pairs: matched gap (Welch), Holm over 6, states-only interval, best-checkpoint gap,
    matched_only and contact_wm's asymmetric reading. `red`: arch -> (family, matched, best)."""
    raw = []
    for a, b in G.main_pairs(ARCHS):
        fa, ma, _ = red[a]
        fb, mb, _ = red[b]
        raw.append(G.compare(fa, ma, fb, mb, rng, reps))
    adj = G.holm([p["gap"]["p_two_sided"] if p["tested"] else None for p in raw])
    out = []
    for p, h in zip(raw, adj, strict=True):
        if not p["tested"]:
            p["meets"] = False
            out.append(p)
            continue
        p["gap"]["holm_p"] = h
        p["meets"] = G.meets(p["gap"], "holm_p")
        orient = (p["challenger"], p["reference"])
        fa, _, ba = red[p["challenger"]]
        fb, _, bb = red[p["reference"]]
        best = G.compare(fa, ba, fb, bb, rng, reps, states_only=False, orient=orient)
        p["best_push_gap"] = best["gap"]
        p["matched_only"] = bool(p["meets"] and p["matched_within_5pct"] and not G.excludes_zero(best["gap"]))
        ar = G.asymmetric_reading(p)
        if ar is not None:
            p["asymmetric_reading"] = ar
        out.append(p)
    return out


def _score(args: tuple[str, list[int]]) -> dict:
    import torch

    torch.set_num_threads(1)
    d, updates = args
    return C.score_checkpoints(Path(d), sorted(set(updates)))


def medium_rows() -> list[dict]:
    res = json.loads((ROOT / "results" / "intervention_results.json").read_text())["primary"]
    rows = []
    for p in res["pairwise_gate_g1"]:
        g = p.get("matched_push_gap") or {}
        rows.append(
            {
                "challenger": p["challenger"],
                "reference": p["reference"],
                "rel_gap": g.get("rel_gap"),
                "gap": g.get("gap"),
                "ci_low": g.get("ci_low"),
                "ci_high": g.get("ci_high"),
                "holm_p": g.get("holm_p"),
                "meets_g1_conditions": p.get("meets_g1_conditions"),
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--match-only", action="store_true", help="matching from the curves only; no scoring")
    args = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("set OMP_NUM_THREADS=1")
    t0 = time.time()
    check_frozen(2)

    # 1. V* and matching from the run.json curves (validation loss only).
    plan = {}
    for w in WIDTHS:
        curves = {a: [C.checkpoint_curve(run_dir(a, w, s)) for s in SEEDS] for a in ARCHS}
        fams = {a: curve_family(a, w, SEEDS, curves[a]) for a in ARCHS}
        v_star, setter = G.v_star_of(list(fams.values()))
        matches = {a: G.match(fams[a], v_star, MIN_SEEDS) for a in ARCHS}
        plan[w] = {"fams": fams, "v_star": v_star, "setter": setter, "matches": matches}
        print(f"{w}: V* {v_star:.5f} set by {setter}")
        for a in ARCHS:
            m, f = matches[a], fams[a]
            print(
                f"  {a:11s} matched at {[f.updates[i] for i in m.idx]}, "
                f"excluded {int(m.excluded.sum())}, best at {[f.updates[i] for i in f.best_idx()]}"
            )
    if args.match_only:
        return 0

    # 2. Score the matched and best checkpoints.
    jobs, keys = [], []
    for w in WIDTHS:
        for a in ARCHS:
            f, m = plan[w]["fams"][a], plan[w]["matches"][a]
            mi, bi = selected(f, m)
            for k, s in enumerate(SEEDS):
                ups = [f.updates[mi[k]], f.updates[bi[k]]]
                jobs.append((str(run_dir(a, w, s)), ups))
                keys.append((w, a, k, ups))
    with ProcessPoolExecutor(args.workers) as ex:
        scored = list(ex.map(_score, jobs))

    # 3. The L_obs source check: recomputed against the curve.
    diffs = []
    for (w, a, k, _ups), r in zip(keys, scored, strict=True):
        f = plan[w]["fams"][a]
        for u, lo in zip(r["updates"], r["l_obs"], strict=True):
            curve_l = f.l_obs[k, f.updates.index(u)]
            diffs.append(
                {
                    "run": Path(run_dir(a, w, SEEDS[k])).name,
                    "updates": u,
                    "curve": curve_l,
                    "recomputed": float(lo),
                    "rel_diff": abs(lo - curve_l) / curve_l,
                }
            )
    worst = max(diffs, key=lambda d: d["rel_diff"])
    check = {
        "tolerance": L_OBS_REL_TOL,
        "n_checkpoints": len(diffs),
        "max_rel_diff": worst["rel_diff"],
        "worst": worst,
    }
    check["passed"] = bool(worst["rel_diff"] <= L_OBS_REL_TOL)
    print(f"L_obs check: {len(diffs)} checkpoints, max relative difference {worst['rel_diff']:.2e}")
    if not check["passed"]:
        print(json.dumps([d for d in diffs if d["rel_diff"] > L_OBS_REL_TOL], indent=1))
        raise SystemExit(
            "recomputed L_obs differs from the run.json curve beyond the tolerance; stopped (PLAN.md)"
        )

    # 4. G1 per width.
    iset = C.context()["iset"]
    counts = iset.counts("push")
    by = {}
    for (w, a, k, _ups), r in zip(keys, scored, strict=True):
        by.setdefault((w, a), {})[k] = r
    out = C.header("G1 at the small and large widths")
    out["plan"] = "results/secondary/widths/PLAN.md"
    out["block"] = "push"
    out["min_seeds"] = MIN_SEEDS
    out["l_obs_source_check"] = check
    out["widths"] = {}
    for w in WIDTHS:
        rng = np.random.default_rng(RNG_SEED)
        red, arch_out = {}, {}
        for a in ARCHS:
            f, m = plan[w]["fams"][a], plan[w]["matches"][a]
            mi, bi = selected(f, m)
            rows = by[(w, a)]
            sums = np.stack(
                [
                    np.stack(
                        [
                            rows[k]["sums"]["push"][rows[k]["updates"].index(f.updates[j])]
                            for j in (mi[k], bi[k])
                        ]
                    )
                    for k in range(len(SEEDS))
                ]
            )
            l2 = np.stack([f.l_obs[np.arange(len(SEEDS)), mi], f.l_obs[np.arange(len(SEEDS)), bi]], axis=1)
            rf, mm, mb = reduced(f, m, sums, l2, counts)
            red[a] = (rf, mm, mb)
            arch_out[a] = m.to_dict(f) | {
                "seeds": SEEDS,
                "best_updates": [int(f.updates[j]) for j in bi],
                "best_l_obs": f.best_l().tolist(),
                "median_best_l_obs": float(np.median(f.best_l())),
                "e_int_matched_per_seed": rf.run_e("push", mm.idx).tolist(),
                "e_int_best_per_seed": rf.run_e("push", mb.idx).tolist(),
            }
        pairs = pairs_at_width(red, rng)
        reading, meeting = width_reading(pairs)
        out["widths"][w] = {
            "v_star": plan[w]["v_star"],
            "v_star_set_by": plan[w]["setter"],
            "architectures": arch_out,
            "holm_m": len(pairs),
            "pairs": pairs,
            "reading": reading,
            "pairs_meeting": meeting,
        }
        print(f"{w}: reading {reading}, pairs meeting {meeting}")
    out["medium_from_result"] = medium_rows()
    out["wall_seconds"] = round(time.time() - t0, 1)
    digest = C.write_json(args.out, out)
    print(f"wrote {args.out.relative_to(ROOT)} sha256 {digest} in {out['wall_seconds']} s")
    check_frozen(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
