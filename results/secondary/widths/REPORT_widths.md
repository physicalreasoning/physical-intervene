# G1 at the small and large widths

Written after the gates were computed; secondary, not gated.

Run 2026-11-28 on the Mac, on branch `secondary-widths` from `main` e045247 (code uncommitted at the
time of the run, so `widths.json` records `dirty: true`). Output `widths.json` (sha256
`9df0e1da9268fc7e5aed63e48bb2c7a35ff396424692be1f1db8489ab0d7fb90`); plan [PLAN.md](PLAN.md)
(sha256 `ab323506abcafc8adb4e44e77186628a2dc297548e63efd1f87b1bf7d928918c`), agreed before any
intervention error at these widths was computed and followed without change. Inputs:
`frozen/models.json` `85cd6503…a5091`, `results/intervention_results.json` `07747f85…721b9`.
Nothing here changes `gate_g1_reading` or any other gate.

## Open issues

| Issue | Status | What it would affect |
| --- | --- | --- |
| At the large width, 3 of 5 `mlp-ms` runs (seeds 22, 44, 55) are matched at 67,000, 38,000 and 33,000 updates, after their best checkpoint (14,000 to 18,000): their validation loss rises after the best checkpoint and comes back through V\*, and the frozen rule takes the closest checkpoint, early or late. At medium width no run of any architecture is matched after its best checkpoint | reported; the rule is the frozen one (DESIGN.md, *Matching*, step 2) | the large-width pairs with `mlp-ms`: their matched `mlp-ms` mixes models still learning (seeds 11, 33, at 7,000) with models past their best |
| At the small width `gru` sets V\*, and 4 of its 5 runs never met the plateau criterion (training report) | reported, as the plan said | V\* at small width may sit above where `gru` would end with more updates; every small-width model is matched earlier than it would be otherwise |
| No control pairs exist at these widths (no twins, `mlp-shortcut` or `blind`) | by design; the reading uses `pairs_meet`, `none_meet`, `not_testable` (PLAN.md) | a pair meeting the conditions here has no specificity or sensitivity check at its width |
| 5 seeds per architecture: Welch's t-test has 4.7 to 8.0 degrees of freedom here | by design (DESIGN.md, *Models*) | intervals are wider than at medium width; pairs that do not meet the conditions are weak evidence of no gap |

## Choices

As in [PLAN.md](PLAN.md): V\* per width by the frozen rule over that width's four main
architectures; each run matched from its `run.json` L_obs curve; matched and best checkpoints
scored (80 in all); 3 of 5 seeds needed; the 6 pairs, Holm over 6 within a width; G1's thresholds
(match screen 5%, Holm p < 0.05, interval excluding zero, relative gap ≥ 20%); no controls; the
reading `pairs_meet`, `none_meet` or `not_testable`; `contact_wm`'s asymmetric reading as at
medium width.

## Results

**In plain words.** At both the small and the large width, models with the same validation loss
differ in push error in the same way as at medium width: the structured model `contact_wm`
predicts pushes better than the general-purpose models, by 25% to 38% where the gap meets G1's
conditions. The one exception is `mlp-ms` against `contact_wm` at the small width: `contact_wm`
is lower there too, by 13.5%, below the 20% threshold. Among the general-purpose models no pair
reaches 20% at either width, as at medium width, though at the small width `mlp-ms` is lower
than `mlp` and `gru` by 10% to 12%, with intervals excluding zero.

**Readings.** Small: `pairs_meet` on (`mlp`, `contact_wm`) and (`gru`, `contact_wm`). Large:
`pairs_meet` on (`mlp`, `contact_wm`), (`gru`, `contact_wm`) and (`mlp-ms`, `contact_wm`). Medium
(G1, from the result): *pass* on the same three pairs.

### Matching

| Width | V\* (set by) | Architecture | Mean matched L_obs | Matched at updates | Median best L_obs | Excluded |
| --- | --- | --- | --- | --- | --- | --- |
| small | 0.10553 (`gru`) | `mlp` | 0.10594 | 14,000 to 16,000 | 0.0676 | none |
| | | `gru` | 0.10544 | 50,000 to 72,000 | 0.0959 | none |
| | | `mlp-ms` | 0.10545 | 16,000 to 27,000 | 0.0787 | none |
| | | `contact_wm` | 0.10446 | 70 to 80 | 0.0091 | none |
| large | 0.06442 (`mlp-ms`) | `mlp` | 0.06458 | 4,000 to 5,000 | 0.0511 | none |
| | | `gru` | 0.06412 | 7,000 to 8,000 | 0.0517 | none |
| | | `mlp-ms` | 0.06434 | 7,000 to 67,000 | 0.0586 | none |
| | | `contact_wm` | 0.06393 | 150 to 170 | 0.0074 | none |

Every pair passes the match screen (largest difference 1.42%, small `mlp` against `contact_wm`).
L_obs recomputed from the weights of all 80 scored checkpoints agrees with the `run.json` curve to
a relative 7.9e-7 at most (tolerance 1e-5).

Seed-mean push E_int (std-MSE), matched and best checkpoints:

| Architecture | Small matched | Small best | Medium matched | Medium best | Large matched | Large best |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 0.563 | 0.388 | 0.384 | 0.339 | 0.382 | 0.354 |
| `gru` | 0.553 | 0.519 | 0.379 | 0.330 | 0.370 | 0.323 |
| `mlp-ms` | 0.503 | 0.407 | 0.364 | 0.363 | 0.379 | 0.356 |
| `contact_wm` | 0.443 | 0.048 | 0.259 | 0.040 | 0.276 | 0.040 |

Medium values are quoted from the scoring report.

### Pairs (matched checkpoints, push stratum)

Gap is challenger minus reference, in std-MSE; the reference has the lower E_int. "Meets" is the
three conditions with the Holm-adjusted p. Medium relative gap from the result, for comparison.

| Width | Challenger, reference | Gap [95% interval] | Relative gap | df | Holm p | Meets | States-only interval | Best-checkpoint gap [95%] | Medium relative gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | `mlp`, `gru` | 0.0100 [−0.0053, 0.0253] | 1.8% | 8.0 | 0.17 | no | [0.0034, 0.0169] | −0.1305 [−0.1429, −0.1182] | 1.5% |
| small | `mlp`, `mlp-ms` | 0.0599 [0.0411, 0.0788] | 11.9% | 7.1 | 0.0005 | no | [0.0514, 0.0688] | −0.0187 [−0.0342, −0.0032] | 5.5% |
| small | `gru`, `mlp-ms` | 0.0499 [0.0309, 0.0690] | 9.9% | 7.3 | 0.0008 | no | [0.0421, 0.0578] | 0.1118 [0.0982, 0.1255] | 3.9% |
| small | `mlp`, `contact_wm` | 0.1198 [0.1058, 0.1338] | 27.0% | 7.8 | 3.4e-7 | **yes** | [0.0662, 0.1716] | 0.3407 [0.3283, 0.3530] | 48.5% |
| small | `gru`, `contact_wm` | 0.1098 [0.0954, 0.1242] | 24.8% | 7.7 | 8.1e-7 | **yes** | [0.0554, 0.1612] | 0.4712 [0.4649, 0.4776] | 46.3% |
| small | `mlp-ms`, `contact_wm` | 0.0599 [0.0415, 0.0782] | 13.5% | 6.6 | 0.0005 | no | [0.0093, 0.1087] | 0.3594 [0.3456, 0.3731] | 40.8% |
| large | `mlp`, `gru` | 0.0125 [−0.0055, 0.0305] | 3.4% | 6.8 | 0.43 | no | [0.0001, 0.0248] | 0.0305 [0.0256, 0.0354] | 1.5% |
| large | `mlp`, `mlp-ms` | 0.0034 [−0.0079, 0.0147] | 0.9% | 6.2 | 0.49 | no | [−0.0094, 0.0161] | −0.0029 [−0.0073, 0.0015] | 5.5% |
| large | `mlp-ms`, `gru` | 0.0091 [−0.0083, 0.0266] | 2.5% | 5.0 | 0.47 | no | [−0.0082, 0.0261] | 0.0333 [0.0280, 0.0387] | 3.9% (`gru` higher) |
| large | `mlp`, `contact_wm` | 0.1059 [0.0948, 0.1171] | 38.3% | 5.6 | 4.0e-6 | **yes** | [0.0662, 0.1461] | 0.3138 [0.3104, 0.3171] | 48.5% |
| large | `gru`, `contact_wm` | 0.0934 [0.0759, 0.1109] | 33.8% | 4.7 | 2.2e-4 | **yes** | [0.0514, 0.1359] | 0.2833 [0.2785, 0.2881] | 46.3% |
| large | `mlp-ms`, `contact_wm` | 0.1025 [0.0958, 0.1093] | 37.1% | 7.7 | 5.2e-9 | **yes** | [0.0619, 0.1427] | 0.3166 [0.3123, 0.3209] | 40.8% |

- `matched_only` is false for every pair: every pair that meets the conditions keeps an interval
  excluding zero, with the same sign, at best checkpoints.
- `contact_wm`'s asymmetric reading: `evidence_for_structure` for every pair that meets the
  conditions; `no_separation` for small `mlp-ms` against `contact_wm`.
- The best-checkpoint gap orients the pair as at V\*; a negative value means the order reverses.
  At small width `mlp` is lower than `gru` and `mlp-ms` at best checkpoints, the reverse of V\*.

## What this says and does not say

- The medium-width finding, that at matched validation loss `contact_wm` has a lower push error
  than the general-purpose models, appears at the small and large widths too, on 5 of the 6
  `contact_wm` pairs. The relative gaps (25% to 38%) are smaller than at medium width (41% to 48%).
  At both widths `contact_wm` is matched after fewer than 200 updates, as at medium width (210 to
  230), so the same caveat holds: the matched `contact_wm` is a barely trained model.
- No general-purpose pair reaches 20% at any width. At the small width `mlp-ms` is ahead of `mlp`
  and `gru` by 10% to 12% at V\*, larger than at medium width (4% to 6%); at the large width the
  general-purpose pairs show no gap the t-test can see.
- Without twins and a positive control at these widths, a pair meeting the conditions here is not
  shown specific (twins of one architecture could also differ) or sensitive. The medium-width
  controls were clean, but they say nothing directly about other widths.
- With 5 seeds, the pairs that do not meet the conditions do not show the absence of a gap.
- The large-width `mlp-ms` pairs rest partly on checkpoints past the best (Open issues); this does
  not change which pairs meet, but the matched `mlp-ms` there is not one kind of model.

**evm-intervene.** Its files record a scaling sweep (`results/scaling_sweep_results.json`: three
architectures at four sizes, 3 seeds each, error at each size), not a matched-loss comparison at
each width, so there is no like-for-like result to set beside this one.

## Compute

Matching from the curves: under 1 s. The full run (80 checkpoints, 8 workers, one thread each,
including `check_frozen(2)` before and after): 19 s.

## Commands

From `physical-intervene/` on the Mac:

```bash
OMP_NUM_THREADS=1 uv run --extra models python scripts/secondary/widths.py --match-only   # matching only
OMP_NUM_THREADS=1 uv run --extra models python scripts/secondary/widths.py --workers 8
```

Code: `scripts/secondary/widths.py`, `scripts/secondary/common.py` (shared by the secondary
analyses); tests `tests/test_secondary_widths.py` (among them: the two-checkpoint family gives the
same gaps as `gates.compare` on the full family).

## Checks

```
$ uv run ruff check .
All checks passed!
$ uv run ruff format --check .
77 files already formatted
$ uv run --extra models pytest -q
145 passed in 20.50s
$ uv run python scripts/check_docs.py
(exit 0)
$ uv run python -c "from physical_intervene import seal; seal.check_frozen(2)"
(passes)
```
