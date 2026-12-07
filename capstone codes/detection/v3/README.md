# Detection v3: the Sethi detector on the v7 sweeps

v3 runs the same detector and scoring as v2 on the five `washtrade/v7` sweeps. In those sweeps
the wash adversary:

- rotates its wallets from a pool;
- splits each round into random-size unit trades;
- leaves small residual positions.

v3 adds no new detector. Per-run detection and evaluation is `detection.v2.experiment.detect_one`,
unchanged (configs `paper`, `no_propagation`, `theta_hi_1`; see `detection/v2/README.md`). The
v1 detector reads only `observable/trades.csv`. Prices are carried along but not scored, so the
last-digit price differences between Windows- and Linux-generated v7 data (see
`washtrade/v7/README.md`) do not change any detection result.

New in v3: **control-calibrated thresholds** (`calibrate.py`). The fixed θ = 0.9 flags a very
different share of honest volume in each background, so it is a poor basis for comparing them.
For each background and curve config, `theta_cal` is the smallest θ on the grid 0.50, 0.51, …,
1.00 whose pooled trade FPR over that background's control runs is at most 1%. If no θ reaches
1%, `theta_cal` is inf and nothing is flagged. Every run is then scored at its background's
`theta_cal`.

The control runs come from the `scenarios` sweep, scenario "control", which covers all five
backgrounds at the full seed count. The `evasive` sweep's control cells are the same runs: same
spec, same seeds.

## Files

| File | Content |
|---|---|
| `experiment.py` | Sharded, resumable runs over the v7 sweeps (`all`, `run`, `merge`, `calibrate`) |
| `calibrate.py` | Control thresholds, and every run scored at them |
| `run_smoke.py` | Smoke test, ends with `RESULT: ALL PASS`. Generates its own small v7 data |
| `results_detection_v3.ipynb` | Results: thresholds, the fixed triad vs the full adversary, one tactic at a time, the mechanism, single-factor sweeps. It only reads results; set `WASH_V7_DATA` first. `RUN_DETECTION = True` reruns the detection |

## Running

The data root is the folder holding `ds_v7_<sweep>/`. Pass it with `--data`, or set
`WASH_V7_DATA`; the default is the repository's `washtrade/v7/data`. From the repository root:

```bash
python "capstone codes/detection/v3/run_smoke.py"
python "capstone codes/detection/v3/experiment.py" all --jobs 15 --data <v7 data root>
python "capstone codes/detection/v3/experiment.py" calibrate --data <v7 data root>   # again, e.g. --fpr 0.05
```

`all` runs every sweep, merges it, then calibrates. Output goes to
`<data>/ds_v7_<sweep>/detection_v3/`:

| File | One row per |
|---|---|
| `results.csv` | (config, run): v1's metrics, same-group recall and precision, owner-label metrics (see detection/v2/README.md), design factors `f_*` |
| `groups.csv` | (config, run, wash group): pool size, wallets in the graph, leakage, outsider score, mean scores, formula prediction |
| `curves.csv` | (curve config, run, θ): true and false positive volume (order and owner labels, owner false positives split touch / far), and wallet counts |
| `wallets.csv` | (run, wallet), `paper` config: position steps, closures, random-walk prediction, scores, truth |
| `calibrated.csv` | (curve config, run): trade recall, precision and FPR, same-group recall, wallet recall and FPR at `theta_cal`; owner-label recall, precision and FPR (`*_owner`) and the FPR split `trade_fpr_touch` / `trade_fpr_far` |

The thresholds themselves are in `<data>/detection_v3_thresholds.csv`.

## Labels

The primary label is the **beneficial owner** (since 2026-10-18): a pair is wash iff buyer and
seller are wallets of the same wash group, whatever the order type. Same-group camouflage fills
therefore count as wash. The **order label** (both legs are wash orders) is secondary: it measures
how much of the intended wash volume is caught. Honest volume is split into **touch** (at least
one side is a wash wallet) and **far**. See `detection/v2/README.md`.

All runs were rescored with the owner label on 2026-10-18. Every earlier column of `results.csv`,
`curves.csv` and `calibrated.csv`, the groups and wallets tables and the thresholds are unchanged
bit for bit. Control runs have no wash group, so the thresholds cannot change.

## Main results (200 seeds per cell, `paper` config)

Cells give the owner label, with the order label in parentheses; seed means unless marked pooled.
The active markets are the main baseline; thin and thick are PyMarketSim's Table-3 parameters
(r = 0.01), the reference market in which the closing signal works.

**Thresholds.** A pooled control FPR of 1% needs `theta_cal` = 0.84 (thin), 0.81 (thick),
0.99 (active_thin), 0.98 (active) and 0.97 (active_dense). At θ = 0.9 the active backgrounds
flag 42–44% of honest volume.

**Single tactics barely matter in thin and thick.** At gap 0, AP stays at 0.99–1.00 and recall at
`theta_cal` at 0.91–1.00 for each tactic alone. This includes a 96-wallet pool, where a wash
wallet returns to zero about 1.5 times per run instead of about 30. The reason is that the
initial score is binary: one closure is enough. A residual alone does not stop closures, because
wallets cross zero again in their next round.

**Active markets.** Detection is already weak against a fixed triad: recall at `theta_cal` is
0.45 (active) and 0.30 (active_dense). The bottleneck is the honest wallets' own closures. All four
tactics reduce AP to 0.53 / 0.38 and recall to 0.07 / 0.08 (0.08 / 0.09).

**Combined tactics do work.** Rotation from 96 wallets, round sizes 1–4 and residuals leave about
one return to zero per wash wallet.

| Adversary (active / active_dense / thin / thick) | Recall at `theta_cal` | AP |
|---|---|---|
| Rotation + size + residual, gap 0 | 0.31 / 0.23 / 0.74 / 0.76 | 0.61 / 0.46 / 0.99 / 0.96 |
| + camouflage, gap 0 | 0.07 / 0.08 / 0.56 / 0.62 (0.08 / 0.09 / 0.65 / 0.69) | 0.53 / 0.38 / 0.97 / 0.92 (0.53 / 0.38 / 0.95 / 0.92) |
| All four tactics, gap 20 | 0.00 / 0.01 / 0.23 / 0.21 (0.00 / 0.02 / 0.37 / 0.34) | 0.12 / 0.07 / 0.86 / 0.60 (0.11 / 0.06 / 0.77 / 0.59) |

Without camouflage both labels agree.

**Camouflage is the strongest add-on, and the owner label shows it more clearly in recall.**
Camouflage wallets of one group fill each other with ordinary orders, about 10% as much volume as
the wash orders. The closure score catches little of it, so under the owner label camouflage
lowers recall more (all four tactics at gap 20, thin: 0.23 against 0.37). It lowers AP less,
because the order label had counted that same-owner volume as honest: averaged over the other
tactics, AP at gap 0 falls from 0.85 to 0.65 (0.63) in active and from 1.00 to 0.97 (0.92) in thin.

**Where the false positives sit** (all wash cells of `evasive` pooled, at `theta_cal`):

| | active | active_dense | thin | thick |
|---|---|---|---|---|
| recall, pooled | 0.17 (0.19) | 0.13 (0.14) | 0.80 (0.84) | 0.79 (0.83) |
| precision, pooled | 0.59 (0.59) | 0.47 (0.47) | 0.97 (0.92) | 0.90 (0.86) |
| FPR in wash runs | 1.4% (1.4%) | 0.7% (0.7%) | 9.2% (16.4%) | 7.4% (9.1%) |
| FPR, honest volume touching a wash wallet | 1.6% | 0.8% | 14.2% | 13.4% |
| FPR, honest volume far from the group | 1.3% | 0.6% | 2.2% | 3.5% |

In the active markets the FPR in wash runs is close to the control 1% on both sides of the split.
In thin and thick it is spillover onto honest wallets that trade with the group.

## Notes

In the group table, `n_wallets` is the whole pool. `n_in_graph` counts only the pool wallets
that traded: a pool wallet that was never drawn into a round has no trades, so the detector
never sees it. Wallet-level metrics, as in v1, are computed over the wallets in the graph only.
An unused pool wallet is therefore neither a hit nor a miss. `group_recall_fixed` in
`groups.csv` divides by the whole pool, so it does count unused wallets as missed.
