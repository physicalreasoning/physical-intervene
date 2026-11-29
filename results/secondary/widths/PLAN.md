# Plan: G1 at the small and large widths

Written after the gates were computed; secondary, not gated. This plan fixes every choice before
any intervention error at these widths is computed. Nothing here changes, re-reads or re-labels a
gate, and nothing goes into `results/intervention_results.json`.

## What DESIGN.md fixes

- *Secondary analyses*: "G1 repeated at the small and large widths, each with its own V\*
  computed by the same rule from that width's runs."
- *Models*: "5 seeds (11 to 55) at the small and large widths, which only secondary analyses and
  G2 use."
- *Matching observational loss*, step 4: "An architecture with fewer than 12 of its 20 seeds left
  (3 of 5 at the small and large widths) is dropped from G1". `constants.py` holds this as
  `G1_MIN_SEEDS_SECONDARY_WIDTHS = 3`.
- Everything else in G1 (V\* rule, matched checkpoint, match screen, exclusions, E_int on the
  push stratum, Welch's t-test over seeds, the three thresholds) is used as written, through
  `gates.py`.

## Choices DESIGN.md leaves open

| Choice | Value | Why |
| --- | --- | --- |
| Runs | the 4 main architectures (`mlp`, `gru`, `mlp-ms`, `contact_wm`) at each width, seeds 11, 22, 33, 44, 55; 20 runs per width | the only runs at these widths |
| V\* | per width, 1.1 × the largest of the four per-architecture medians of best L_obs (`gates.v_star_of`) | the design's rule, applied to that width's runs |
| Source of L_obs for matching | each run's `run.json` curve, restricted to updates that have a saved checkpoint (the curve also has update 0, which has no checkpoint) | the curve is the training-time L_obs on the validation split; at medium width it reproduces the result's matched L_obs exactly (checked for all four architectures). Matching from it does not depend on this machine's floating point |
| Checkpoints scored | per run, the matched checkpoint and the best checkpoint (lowest L_obs on the curve): 80 checkpoint loads in all | matched for G1; best for the best-checkpoint gap and `matched_only`, as G1 reports at medium width |
| Check on the source | each scored checkpoint's L_obs, recomputed from its weights on this machine, is compared with the curve. A relative difference above 1e-5 stops the analysis and is reported, with no matching redone | if the two disagreed, the matched checkpoint could depend on which was used |
| Exclusions and dropping | a run never within 5% of V\* is excluded (`metrics.excluded`); an architecture with fewer than 3 of 5 seeds left is dropped, its pairs count p = 1 | DESIGN.md, *Matching*, step 4 |
| Pairs and Holm | the 6 main pairs at each width, Holm over 6 within that width, including pairs that fail the match screen | mirrors G1. The two widths are two separate repetitions, so no correction across widths; the report says so |
| Thresholds | match screen 5%; Holm p < 0.05, 95% interval excluding zero, relative gap ≥ 20% | G1's, unchanged |
| Controls | none: there are no twins, no `mlp-shortcut` and no `blind` at these widths. The medium-width controls are not carried over: they were trained and matched at a different width and V\* | a control is a pair run through the same procedure at the same V\*; none exists here |
| Width reading (replaces G1's verdict words) | `pairs_meet`: at least one pair passing the match screen meets the three conditions; `none_meet`: some pair passes the screen, none meets them; `not_testable`: no pair passes the screen | without control pairs G1's *pass*, *fail* and *inconclusive* cannot be read: specificity and sensitivity are not shown at this width. New names keep these readings from being confused with the gate |
| `contact_wm` pairs | the same asymmetric reading as at medium (DESIGN.md, *The structured model*): a pair where `contact_wm` is lower at V\* is conservative evidence for its structure; a pair where it is higher is read through the best checkpoints | the design's rule, unchanged |
| Also reported per pair | the states-only interval (5,000 replicates, `gates.gap_test`), the best-checkpoint gap (Welch), `matched_only` (passes at V\* but best-checkpoint interval includes zero), the matched updates of every run | as G1 reports at medium width |
| Random numbers | `np.random.default_rng(0)` created fresh for each width, pairs in `gates.main_pairs` order | `score.py` uses seed 0; a fresh stream per width makes each width reproducible on its own |
| Medium width beside it | the medium-width G1 rows quoted from `intervention_results.json`, not recomputed | comparison only |
| Threads | `OMP_NUM_THREADS=1`, up to 8 workers | brief |

## What is already known (validation loss only, from the training report)

Median best L_obs: small `mlp` 0.0676, `gru` 0.0959, `mlp-ms` 0.0787, `contact_wm` 0.0091; large
`mlp` 0.0511, `gru` 0.0517, `mlp-ms` 0.0586, `contact_wm` 0.0074. So by the rule V\* is about
0.1055 at small width (set by `gru`) and about 0.0645 at large width (set by `mlp-ms`), and
`contact_wm` will again be matched at an early checkpoint at both widths. At small width `gru` sets
V\* while 4 of its 5 runs never met the plateau criterion (training report), so V\* there may sit
above where `gru` would end with more updates. No intervention error at these widths has been
computed: the result file holds only medium-width per-model numbers and G2's correlation.

## How the result will be read

- Per width, the reading above and the table of pairs. A pair that meets the three conditions at a
  secondary width says the matched-loss gap appears there too, without the specificity and
  sensitivity checks G1 has at medium width.
- With 5 seeds per architecture the t-test has about 4 to 8 degrees of freedom, so the interval is
  wider than at medium width; `none_meet` there is weak evidence of no gap and is written that way.
- Agreement with medium width is stated pair by pair (same pairs meeting, same direction); no
  pooled statistic across widths.
- Nothing here changes `gate_g1_reading` or any other gate.

## Output

- `results/secondary/widths/widths.json`: `"written_after_gates": true`, the sha256 of
  `frozen/models.json` and `intervention_results.json`, and per width: V\* and the architecture that
  sets it, each architecture's matching (as `Match.to_dict`), the 6 pairs, Holm-adjusted p, the
  reading, and the L_obs source check.
- `results/secondary/widths/REPORT_widths.md`.
- Code: `scripts/secondary/widths.py`, a shared helper `scripts/secondary/common.py`, and tests under
  `tests/`. Nothing under `src/physical_intervene/` changes; `check_frozen(2)` must still pass.
