# Final detector (v4 / v6): seed-level uncertainty and fresh-seed validation

Detection v6 is the final detector (v4 where the cluster channel is off). Two checks of how far
its numbers can be trusted. Owner label, pooled ratios, 95% percentile bootstrap over seeds
(2,000 resamples).

| File | Content |
|---|---|
| `seed_ci.py` | bootstrap CIs from a data root's `detection_v6/results.csv` (`python seed_ci.py <out dir> <data root> <suffix>`) |
| `seed_ci.csv` | the 200 design seeds (0-199), data root `$WASH_V8_DATA` |
| `seed_ci_heldout.csv` | fresh seeds 1000-1099, data root `$WASH_V8_HELDOUT` |
| `heldout.py` | generates the v8 sweeps for new seeds and scores them with the thresholds, null and applicability table **copied unchanged** from the 200-seed run (nothing recalibrated); refuses seeds below 200 |
| `heldout_v7.py` | the same for the wash-trader v7 sweeps (all five), scored with `detection/v6/experiment_v7.py`'s runner; data in `$WASH_V7_HELDOUT` |
| `validation_v7.py` | v7 design-seed CIs, fresh-seed values, control-run shape, gate counts, `control_fpr_v7.png` -> the `v7_*.csv` files (section 4) |
| `run_smoke.py` | checks the v7 validation (bootstrap, frozen calibration, seed coverage, CSVs vs raw results, gate, v8 files untouched); ends with `RESULT: ALL PASS` |

Sections 1-3 are on wash-trader v8; section 4 is on wash-trader v7, the data the final report uses.

## 1. Fresh-seed validation (seeds 1000-1099, 14,000 runs, thresholds frozen)

**Recall** (`adversary` sweep, pooled over executions; design seeds -> fresh seeds):

| Background | gap | v4 | v6 |
|---|---|---|---|
| active | 0 | 0.300 -> 0.293 | 0.822 -> 0.826 |
| active | 5 | 0.054 -> 0.049 | 0.501 -> 0.500 |
| active_dense | 0 | 0.249 -> 0.260 | 0.731 -> 0.740 |
| active_dense | 5 | 0.050 -> 0.055 | 0.342 -> 0.363 |
| thick | 0 / 5 | 0.677 -> 0.677 / 0.468 -> 0.457 | same (channel off) |
| thin | 0 / 5 | 0.654 -> 0.647 / 0.513 -> 0.506 | same (channel off) |

The largest change over the 36 v6 recall cells (gap, pipeline, edge order, lam_wash) is 0.022; the
median is 0.006. Fresh-seed estimates fall outside the design-seed CI in several cells, but by
at most 0.02: the design-seed CIs are narrow (each pools 100+ cells) and ignore that the fresh
seeds are a new sample. Read the agreement as "within 0.02", not as a pass/fail on the CI.

**`honest` sweep, active family, v6 recall** (every cell within 0.03 of the design seeds):
`active` evasive .854 -> .870, block .948 -> .951, interleaved D=8 .813 -> .809;
`active_mu4` .708 -> .709, .788 -> .782, .653 -> .669.

**False positives.**

- *In wash runs* (the FPR that matters for a wash group's neighbours): unchanged, active v6
  0.8% -> 0.9%, active_dense 0.4% -> 0.4%, thin 1.5% -> 1.3%, thick 1.9% -> 1.9%.
- *In control runs the pooled FPR is not 1% out of sample.* The thresholds are calibrated at 1% on the
  design controls, so 1% there holds by construction. On 100 fresh controls: active **3.3%**
  (95% CI 1.1-6.3%), active_dense 1.0%, thick 1.3%, thin 0.9%.
- The active excess is five control runs (s1001, s1070, s1085, s1093, s1099) in which the
  **closure channel** flags 20-100% of the run's trades (e.g. 298 of 298). Honest closures
  saturate in some active runs; v6's cluster channel flags 0 trades in them. The design seeds
  have the same tail, only milder (largest run: 107 of ~316). So the calibrated 1% is an average
  over a heavy-tailed run-level distribution; with 100 controls, its sampling error is large.
  This is the known weakness of closure in active markets (detection v2), not a new one.

## 2. Run-level FPR of the control runs (`control_fpr.py` -> `control_fpr.png`, `control_fpr.csv`)

![run-level control FPR](control_fpr.png)

The pooled 1% is an average over a very uneven run-level distribution (v6, owner label):

| | active design / fresh | active_dense | thin | thick |
|---|---|---|---|---|
| median run FPR | 0 / 0 | 0.3% / 0.3% | 0 / 0 | 0 / 0 |
| runs with any FP | 39% / 44% | 74% / 66% | 7% / 7% | 30% / 29% |
| runs with FPR > 10% | 2% / 6% | 1% / 2% | 4% / 4% | 1% / 2% |
| share of FP in the top 5 runs | 44% / 78% | 28% / 41% | 61% / 83% | 22% / 49% |
| pooled FPR without the top 5 runs | 0.56% / 0.77% | 0.74% / 0.64% | 0.39% / 0.15% | 0.80% / 0.70% |

- Most control runs have no false positive at all; a handful carry most of them. In fresh
  active, 6 of 100 runs exceed 10%, and the top 5 hold 78% of all false positives. Without them,
  the pooled FPR is 0.77%, below the target.
- Pooling all 300 active control runs (design + fresh) gives about 1.8%. The 1% target is right on
  average only in-sample; the honest statement is "about 1-2%, dominated by rare runs".
- The heavy runs come from the closure channel: closure alone, at its own 1% threshold, has
  1,052 false positives in fresh active, v6 has 1,037, and the cluster channel alone has 2.
  (`fp_alone_*` columns: each channel used alone; they overlap, so they are not an attribution.)
- The curves for design and fresh seeds coincide except for that tail, in every background.

## 3. Seed-level CIs on the design seeds

`seed_ci.csv` has recall (by background, gap, pipeline, edge order, lam_wash; honest-sweep cells)
and FPR (control runs, wash runs) with CIs for v4 and v6. Typical half-width for pooled recall:
0.005-0.01; for the control FPR: 0.3-0.5 percentage points (design seeds), 1-3 points (100 fresh controls).

## 4. Wash-trader v7 (the final report's data; added 2026-12-07)

The same two checks for detection v6 (run gate on) and v4 on the five v7 sweeps. Design = the 200
seeds of `$WASH_V7_DATA` (95% seed-bootstrap CI); fresh = seeds 1000-1099 generated by
`heldout_v7.py` with the design settings (52,000 runs, all five sweeps, 0 errors) and scored with
the null, thresholds, applicability table and gate copied byte for byte from the design run.

    python heldout_v7.py all --jobs 8 --src $WASH_V7_DATA --out $WASH_V7_HELDOUT
    python validation_v7.py . $WASH_V7_DATA $WASH_V7_HELDOUT
    python run_smoke.py $WASH_V7_DATA $WASH_V7_HELDOUT

(Generation took 59 min and scoring 32 min with 8 jobs; 12 jobs ran out of memory at start-up,
because every worker imports torch.)

| File | Content |
|---|---|
| `v7_recall_market.csv` | recall v4 / v6 by market, by market and gap, pooled: design [CI], fresh [CI], change |
| `v7_active_prec_ap.csv` | precision and AP (mean per-run AP) in active, active_dense, active_thin |
| `v7_recall_factors.csv` | recall by pool / Q_hi / residual / camouflage (evasive), by scenario (scenarios), rotation pool x cycle, size x execution, residual p x d |
| `v7_washrun_fpr.csv` | FPR in wash runs, all honest trades / touching a wash wallet / far, per sweep and market |
| `v7_control_fpr.csv` | control-run FPR per market, design and fresh with CI, plus the run-level shape |
| `v7_gate.csv` | runs whose cluster channel the gate switched off (w_hat > 0.5) |
| `v7_stability.csv` | largest and median design-to-fresh change in recall over 187 cells |
| `v7_ci_long.csv` | every estimate with its CI, long format |

**Recall, `evasive` sweep** (design [95% CI] -> fresh):

| Market | v4 | v6 |
|---|---|---|
| thin | 0.929 [.928, .931] -> 0.928 | same (channel off) |
| thick | 0.884 [.880, .887] -> 0.883 | same (channel off) |
| active | 0.645 [.640, .651] -> 0.643 | 0.746 [.741, .750] -> 0.746 |
| active_dense | 0.606 [.599, .612] -> 0.613 | 0.711 [.706, .716] -> 0.717 |
| pooled (4 markets) | 0.812 [.808, .815] -> 0.812 | 0.847 [.845, .850] -> 0.847 |
| active, gap 0 / 5 / 20 | .808 / .450 / .111 -> .805 / .446 / .118 | .885 / .589 / .247 -> .884 / .589 / .263 |
| active_dense, gap 0 / 5 / 20 | .723 / .344 / .102 -> .733 / .338 / .106 | .835 / .426 / .226 -> .841 / .422 / .228 |

active_thin is not in the `evasive` sweep; in the `scenarios` sweep (wash scenarios pooled) its
recall is 0.996 -> 0.996 (v4) and 0.995 -> 0.995 (v6): the gate switches the channel off in every
active_thin wash run (the group carries about 70% of the volume), so v6 = v4 there.

**Precision and AP, `evasive` sweep** (design [CI] -> fresh): active precision v4 0.767 -> 0.745,
v6 0.777 [.755, .795] -> 0.757; AP v4 0.626 -> 0.626, v6 0.692 [.688, .697] -> 0.694.
active_dense precision v4 0.617 -> 0.589, v6 0.651 [.615, .684] -> 0.624; AP v4 0.536 -> 0.534,
v6 0.604 [.599, .610] -> 0.599. Precision falls about two points on fresh seeds because the fresh
FPR is higher (below); AP, which needs no threshold, does not move.

**By tactic, v6, active, design -> fresh:** pool 3 / 12 / 96: .913 / .576 / .752 -> .913 / .573 /
.754; Q_hi 1 / 4: .775 / .716 -> .775 / .716; residual 0 / 0.5: .761 / .730 -> .760 / .731;
camouflage 0 / 0.06: .878 / .632 -> .876 / .636. All factor levels are in `v7_recall_factors.csv`.

**Stability over cells.** Over all 187 recall cells (both methods, every market), the median
design-to-fresh change is 0.0002 (v6) and the largest 0.053. The largest is one `scenarios` cell,
active_dense `triad_gap5` (0.954 -> 0.902, v4 the same): that cell has one run per seed, and its
per-run recall is all-or-nothing (missed in 11 of 200 design runs, 13 of 100 fresh runs), so it
is sampling noise of a 100-run cell, inside the fresh CI's reach (.854-.944 vs design .930-.975).
Without the 55 `scenarios` cells, the largest change is 0.015 (`evasive` active_dense camouflage
0.06), and per sweep: evasive 0.015, size 0.015, rotation 0.007, residual 0.003.

**False positives in wash runs, v6** (all honest trades / touching a wash wallet / far), design
-> fresh: evasive active 2.6% / 5.9% / 1.6% -> 2.9% / 6.3% / 1.9%; active_dense 1.7% / 4.7% / 1.2% ->
2.0% / 4.9% / 1.4%; thick 6.6% / 12.5% / 2.9% -> 7.3% / 13.3% / 3.3%; thin 11.2% / 17.3% / 2.6% ->
11.2% / 17.3% / 2.4%. In active markets every sweep is 0.3-1.1 points higher on fresh seeds, the
same direction as the control runs.

**Control runs** (v6; v4 within 0.0004 except active_thin): pooled FPR design (in-sample, 1% by
construction) -> fresh [95% CI]: thin 0.98% -> 0.85% [0.28, 1.59], thick 1.00% -> 1.29% [0.73, 1.98],
active 0.99% -> **3.28%** [1.01, 6.22], active_dense 1.00% -> 1.03% [0.65, 1.51], active_thin 0.97%
-> 1.62% [0.83, 2.56]. All 300 active controls together: 1.76%. In fresh active the top 5 control
runs hold 78% of the false positives; without them the FPR is 0.77%.

![run-level control FPR, v7](control_fpr_v7.png)

*The fresh control runs are the v8 fresh control runs.* A control run has no wash group, and
v7 and v8 use the same specification for thin, thick, active and active_dense; with the same seed
the honest market is the same, and the per-market thresholds are equal too (calibrated on the
same 200 design controls). Run by run, the v6 false positives and honest volumes on seeds
1000-1099 are identical to `$WASH_V8_HELDOUT`'s. So the control-FPR numbers above repeat
section 1, they are not a second test; only active_thin (not in v8) is new.

**Run gate.** No control run is gated (largest w_hat 0.27, active_thin). Wash runs gated, design
-> fresh: active_thin 2200 of 2200 -> 1100 of 1100; `size` active 302 of 2800 -> 150 of 1400
(block-executed Q_hi = 8); `scenarios` active 1 of 2200 -> 1 of 1100; nothing in `evasive`,
`rotation`, `residual` (largest w_hat 0.37).

**Compared with the v8-based claims (sections 1-2).** Recall is at least as stable (evasive
sweep within 0.015 instead of 0.022); the only larger change is the 100-run `scenarios` cell above.
The control-FPR figures are the same (3.3% fresh active, about 1.8% over all 300 active controls),
for the reason given above. On v7, v6's precision in active markets is lower than on v8's `adversary`
sweep (0.78 vs 0.93, a different adversary), and it loses about 2 points on fresh seeds.
