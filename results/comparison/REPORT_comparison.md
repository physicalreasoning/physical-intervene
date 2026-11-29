# Comparison report: evm-intervene and physical-intervene

The two tests' results side by side, written after both were scored. It reads each result file
through the shared format in [INTERVENTION_REPORTING.md](../../docs/INTERVENTION_REPORTING.md)
and uses only what each file records; it adds no analysis to either test's gates:

- evm-intervene:
  [`results/mainnet_intervention_results.json`](https://github.com/physicalreasoning/evm-intervene/blob/cc63738e1c542ec97b9fed1f1729b6cd7aa6ca8b/results/mainnet_intervention_results.json)
  at commit cc63738, two arms (`primary`, `sensitivity_crash_exposed`), and its G0 record
  `results/simulator_verification.json`;
- physical-intervene: [`results/intervention_results.json`](../intervention_results.json)
  (sha256 `07747f85d02660031821b847c3c4d4541d9577f27526dace57814b50987721b9`), described in
  [REPORT_scoring.md](../scoring/REPORT_scoring.md).

Both answer [physicalreasoning/forward#5](https://github.com/physicalreasoning/forward/issues/5):
do world models with matched validation loss predict the same outcome under an intervention?

## Summary

In both tests, a model with the domain's rules built in (`conservation_wm` for Uniswap V3 swaps,
`contact_wm` for pushing) predicts the outcome of unusual actions far better than general-purpose
networks with the same validation loss. That is the only kind of pair that passes G1 in either
test. Where physical-intervene can also compare general-purpose models with each other, they
differ by only 1.5% to 5.5%.

The two tests disagree on G2, whether validation loss ranks intervention error. In evm-intervene
it does not (decoupled in both arms); in physical-intervene it does (refuted, ρ 0.88). The sign
follows where the structured model sits on validation loss: in evm-intervene's matched arm it has
the highest validation loss and the lowest intervention error; in physical-intervene it has the
lowest of both.

The gaps cannot be compared in size across the tests: std-MSE is scaled by each test's own
training data, and the intervals are built differently. Relative gaps and readings can be.

## The two tests side by side

| | evm-intervene | physical-intervene |
| --- | --- | --- |
| Domain | Uniswap V3 USDC/WETH swaps, Ethereum mainnet 2024 | planar pushing, MuJoCo |
| Intervention | a counterfactual swap size from a held-out pool state | one of 24 pusher actions from a held-out simulator state |
| Hard (gated) stratum | `cliff_and_cascade`: swaps that cross tick boundaries | `push`: contact that moves the box |
| Held-out states, interventions | primary 54 states, 1,296 (1,018 hard); sensitivity 39, 936 (711 hard) | 1,000 states, 24,000 (8,817 hard) |
| Main models | `mlp_direct`, `seq_transformer`, `latent_jepa`, `conservation_wm` | `mlp`, `gru`, `mlp-ms`, `contact_wm` (plus small and large widths for G2) |
| Seeds per model | 5 | 20 |
| Runs in G2 | 20 | 120 |
| Matching target | `conservation_wm`'s 5-seed mean best L_obs | V\* = 1.1 × the largest per-architecture median best L_obs (set by `mlp-ms`) |
| G1 pairs | each model against `conservation_wm` (3 pairs) | all pairs of the four (6 pairs), the lower-E_int member as reference |
| G1 interval | bootstrap over held-out states, seeds averaged | Welch's t-test over seeds, states fixed; the states-only bootstrap reported beside it |
| Controls | positive control in a separate file (`results/positive_control.json`) | in the result: positive (`mlp-shortcut`), four negative (twins), sanity (`blind`) |
| Pre-registration record | gates in `docs/DESIGN.md`, stated as frozen before model training | `docs/DESIGN.md` and code hashed at freeze 1, checkpoints at freeze 2, each posted on forward#5 |

## Readings

Read by the format's rules (*Reading the gates from the keys*). physical-intervene writes its
readings in `gates`; evm-intervene's are read from its keys.

| Gate | evm-intervene primary | evm-intervene sensitivity | physical-intervene |
| --- | --- | --- | --- |
| G0 | valid (simulator median error 4.4e-12 bps; every model beats `copy`) | valid | valid (25,000 of 25,000 bit-exact; every model beats `copy`; `blind` worse than `mlp`) |
| G1 | *not testable*: no pair within 5% (L_obs differs by 78% to 106%) | *pass*: `seq_transformer` and `latent_jepa` against `conservation_wm` | *pass*: the three pairs with `contact_wm` |
| G2 (std-MSE) | *decoupled*: ρ 0.39 [−0.18, 0.77] | *decoupled*: ρ −0.31 [−0.65, 0.25] | *refuted*: ρ 0.88 [0.81, 0.93] |
| Positive control | separate file, `positive_control_pass` true | (same file) | not passed (4.7%) |
| Negative controls | not part of the design | not part of the design | all clean |

## G1: matched pairs

Relative gap is E_int(challenger) / E_int(reference) − 1 on the hard stratum, at matched
checkpoints: 1,873% means the challenger's error is 19.7 times the reference's.

| Test | Pair (challenger, reference) | L_obs difference | Relative gap | Interval on the gap | Holm p |
| --- | --- | --- | --- | --- | --- |
| evm, sensitivity | `seq_transformer`, `conservation_wm` | 0.6% | 1,873% | states: [31.4, 75.9] | 0.0012 |
| evm, sensitivity | `latent_jepa`, `conservation_wm` | 1.0% | 1,937% | states: [33.1, 77.7] | 0.0012 |
| evm, sensitivity | `mlp_direct`, `conservation_wm` | 15.1% (not matched) | 1,922% | states: [31.7, 78.6] | 0.0012 |
| physical | `mlp`, `contact_wm` | 0.04% | 48.5% | seeds: [0.120, 0.130]; states: [0.085, 0.165] | < 1e-5 |
| physical | `gru`, `contact_wm` | 0.02% | 46.3% | seeds: [0.116, 0.124]; states: [0.081, 0.160] | < 1e-5 |
| physical | `mlp-ms`, `contact_wm` | 0.11% | 40.8% | seeds: [0.102, 0.109]; states: [0.067, 0.145] | < 1e-5 |
| physical | `mlp-ms`, `mlp` | 0.15% | 5.5% | seeds: [0.015, 0.025]; states: [0.011, 0.029] | < 1e-5 |
| physical | `mlp-ms`, `gru` | 0.13% | 3.9% | seeds: [0.010, 0.019]; states: [0.004, 0.025] | < 1e-5 |
| physical | `gru`, `mlp` | 0.02% | 1.5% | seeds: [0.0001, 0.011]; states: [−0.003, 0.015] | 0.046 |

(In the last three rows the reference is the member with the lower E_int, as the design defines.)

- **Like for like.** evm-intervene's interval resamples held-out states with seeds averaged; the
  format's open question 1 says to compare it with physical-intervene's states-only interval. On
  that interval every structured-model pair in both tests excludes zero.
- **Size.** The general-purpose models' hard-stratum error is about 20 times the structured
  model's in evm-intervene and 1.4 to 1.5 times in physical-intervene. A large part of this is likely the domain: a tick crossing is a
  discontinuity the general-purpose models cannot interpolate across, while a push is a smooth
  contact. This is a guess; neither test checks it.
- **Where the match happens.** In evm-intervene's sensitivity arm, `conservation_wm` is matched at
  its best checkpoint (L_obs 0.617) and the general-purpose models at earlier ones (best 0.25 to
  0.44, matched 0.54 to 0.61): the structured model has the *highest* validation loss. In
  physical-intervene `contact_wm` passes V\* at 210 to 230 updates and goes on to 0.0077, about 8
  times below V\*: it has the *lowest*. So "matched loss" means a fully trained structured model
  against partly trained networks in one test, and the reverse in the other. In both, the
  structured model's advantage remains at best checkpoints, where the general-purpose models' error
  is 12.8 to 14.0 times its own in evm-intervene and 8.2 to 9.0 times in physical-intervene.
- **Pairs without the structured model.** evm-intervene's G1 compares each model with its anchor,
  `conservation_wm`, so pairs of two general-purpose models are not part of it. physical-intervene's
  three such pairs differ by 1.5% to 5.5%, below the 20% G1 requires. Each interval excludes zero,
  but the 1.5% (`gru` against `mlp`) is the size of the gap between `gru` and its own twin, so it
  may be seed noise.

## G2: why the readings differ

| | evm primary | evm sensitivity | physical, all 120 runs | physical, general-purpose 90 runs (not gated) |
| --- | --- | --- | --- | --- |
| ρ, std-MSE [95% interval] | 0.39 [−0.18, 0.77] | −0.31 [−0.65, 0.25] | 0.88 [0.81, 0.93] | 0.74 [0.59, 0.84] |
| ρ, physical unit | 0.38 (price bps) | −0.54 [−0.80, −0.03] (price bps) | 0.85 (corner mm) | 0.68 |
| Reading | decoupled | decoupled | refuted | inconclusive |

- In plain words: in evm-intervene a lower validation loss says little about intervention error,
  and in the sensitivity arm the correlation is negative; in physical-intervene a lower validation
  loss nearly always means a lower intervention error.
- The structured model decides much of each ρ. In evm-intervene's sensitivity arm,
  `conservation_wm` has the highest best L_obs (0.617 against 0.248 to 0.438) and an E_int about
  20 times lower, which pulls ρ negative. In physical-intervene `contact_wm` is lowest on both,
  which pulls ρ up; without it ρ is 0.74, inconclusive.
- evm-intervene's G2 uses 20 runs (5 seeds of 4 models), and its intervals are [−0.18, 0.77] and
  [−0.65, 0.25]; physical-intervene's uses 120 runs, and its interval is [0.81, 0.93].
- G2 without `conservation_wm` is not part of evm-intervene's result.

## Controls

The two tests use different controls.

- **Positive control** (can G1 detect a known gap at matched loss?): physical-intervene's
  `mlp-shortcut` came out 4.7% worse than `mlp`, below 20%, so G1's ability to find a 20% gap
  between general-purpose models is not shown. evm-intervene records its positive control in a
  separate file, `results/positive_control.json`: it compares `mlp_direct` with `conservation_wm`
  (relative gap 13.5, `positive_control_pass` true).
- **Negative controls** (does G1 stay quiet when there is no real difference?): physical-intervene
  retrains each architecture on new seeds; no twin pair separates, and the largest twin gap is
  1.5%. evm-intervene's design averages 5 seeds and has no twin pairs; its G1 gaps are about 20
  times.

## What the two results say together

1. **Agreed:** at matched validation loss, a model with the right domain rules predicts unusual
   actions much better than general-purpose networks. Both tests find this, in two unrelated
   domains, with every interval excluding zero.
2. **Agreed at matched loss only:** at the matched checkpoint, validation loss does not reveal that
   advantage, since both models have the same validation loss by construction. Fully trained, the
   two tests differ: in physical-intervene `contact_wm` ends with about 8 times lower validation
   loss than the other models as well as the lowest intervention error, so validation loss does
   point to it; in evm-intervene `conservation_wm` has the highest validation loss. Whether
   validation loss *ranks* models correctly depends on this (G2).
3. **From physical-intervene only:** general-purpose architectures with different designs
   (`mlp`, `gru`, `mlp-ms`) barely differ under intervention at matched loss, so this test does
   not show matched validation loss hiding a large difference among them. evm-intervene's G1
   compares each model with its anchor, so it does not address this question.
4. **Open:** whether G1 would detect a moderate gap (about 20%) between general-purpose models.
   physical-intervene's positive control did not show it; evm-intervene's positive control compares
   a general-purpose model with the structured one.

## Reading notes

- **Units.** std-MSE divides each target by its standard deviation on the test's own training
  split. evm-intervene's hard-stratum std-MSE (about 157,000 in the primary arm, 55 in the
  sensitivity arm) and physical-intervene's (about 0.38) are not on one scale; compare relative
  gaps and readings only.
- **E_int** is the seed mean of `seed_checkpoints[*].matched_<hard>_std_mse`, as the format says;
  the stratum blocks' `std_mse` is the error of the seed-averaged prediction, a different number.
- **evm-intervene's FINDINGS.md and result file.** FINDINGS.md's primary-arm table reports the
  `regime_2_cliff` block (for example 15,018.82 for `mlp_direct`); the gated block,
  `cliff_and_cascade`, also holds the 40 cascade interventions (157,969.65). The seeds are listed
  as 42 to 46 in FINDINGS.md and as 11 to 55 in the result file's `seeds`. This comparison uses the
  result file and its gated block.
- **The arms.** evm-intervene's primary arm trains on calm June 2024 data and tests on crash-period
  states; no pair passes the 5% match screen there, so G1 reads *not testable* in that arm. The G1
  *pass* is in the sensitivity arm, whose training data includes the crash.
- **What the format needed.** Reading the two files side by side used the format's optional keys
  (`strata`, `units`, `method`, `resampled`, the gate readings) and physical-intervene's
  additions (`controls`, `control_pairs`, `matched_push_gap_states_only`). evm-intervene's file
  conforms without them; its readings are read from its keys, as the format describes.
