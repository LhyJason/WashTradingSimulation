# Detection v4: a multi-channel Sethi detector

Detection v3 ran Sethi et al.'s detector on the v7 sweeps and found that its Part I score breaks in
two ways:

- **Active markets.** Honest positions behave like random walks and return to zero about as
  often as wash positions do. At a 1% control FPR, recall against a fixed triad was only 0.45
  (active) and 0.30 (active_dense).
- **Rotating pool.** When the adversary rotates through a large wallet pool and adds residuals,
  each wash wallet closes only about once, so the binary "ever closed" score loses its contrast.

v4 keeps the network step (Part II) unchanged and adds two kinds of Part I evidence that look at
short time windows instead of the whole run. It then fuses all channels into one decision whose
false-positive rate is calibrated on control runs.

## The detector

Each channel gives every wallet an initial score $x^0 \in [0, 1]$, a share of its volume. The
score is propagated with v1's Algorithm 1 ($x = \tfrac12 x^0 + \tfrac12 Bx$), and a pair is scored
$\min(x_i, x_j)$.

| Channel | $x^0$ of a wallet | Why wash rounds score high |
|---|---|---|
| `closure` | 1 if the position ever returns to 0 (v1, unchanged = v3) | the round closes positions |
| `roundtrip_W`, W = 50, 100, 200 | share of its units undone (FIFO) by an opposite unit at most W steps later | a round undoes its positions within the round; an honest trader only over its long arrival gaps |
| `repeat_W`, W = 20, 50, 200 | share of its volume on ordered pairs (seller → buyer) that trade again within W steps | a round of size Q puts Q consecutive unit trades on each edge |

**Fusion.** For each background, $u_k(s)$ is the share of honest pair volume in the 200 control
runs whose channel-$k$ score is at least $s$, a volume-weighted tail probability. A channel only
counts once its score reaches the floor $f = 0.5$:

$$u^f_k(s) = u_k(s) \text{ if } s \ge f, \text{ else } 1, \qquad z_S = 1 - \min_{k \in S} u^f_k(\text{score}_k).$$

A pair is as suspicious as its most extreme channel. Reported methods:

- every channel alone (with the floor);
- `closure+roundtrip`, `closure+repeat`, and `v4` (all seven channels);
- two ablations without the network step: `roundtrip_100_noprop` and `repeat_50_noprop`.

**Threshold.** For each background, method and floor, θ is the smallest threshold whose pooled
control FPR is at most 1%. It is computed exactly from the control scores; v3 used a 0.01 grid. If
even the highest control score breaks the target, θ sits 1e-9 above it. The same is done at 0.1%
and 5% for the main floor.

**Why there is a floor.** It was added after the first full run of the `scenarios` sweep. The
repeat channels are exactly 0 on almost all honest control volume, so their calibrated
thresholds sat just above 0 (around 0.01). In a wash run, the network step gives every wallet
connected to the wash group a small positive score. With such low thresholds, up to 95% of honest
volume in wash runs was flagged, while the control FPR stayed at 1%. Scores are network-smoothed
volume shares, so the floor 0.5 reads "at least half of both wallets' volume looks wash-like".
This is the same kind of absolute level as Sethi's θ = 0.9. Floors 0, 0.3 and 0.7 are reported as
a sensitivity check.

The floor does not change the closure channel, whose calibrated θ is at least 0.81 everywhere. AP
is threshold-free and is computed on the floor-0 scores.

**What is not controlled.** The 1% FPR holds on control runs by construction. In wash runs,
honest wallets that trade with wash wallets (camouflage fills, interceptions) pick up their scores
through the network step. This spillover affects every method, v3 included. Every table therefore
reports the FPR on the honest volume of the wash runs next to recall.

## How the channels were chosen

The candidates were screened on a sample of the `evasive` sweep: seeds 0–29 for wash cells and
0–99 for controls, in 4 backgrounds. Kept: round trips and same-pair repeats, each at a short,
middle and long window.

Dropped:

- **Closure scored against a random-walk null** (mid-p of the number of returns to zero given
  the number of steps). It was worse than plain closure, because rotated wash wallets have too few
  steps for any test.
- **Short-window cycle decomposition**, in the style of Victor and Weintraud (2021): find directed
  cycles of trades within a window. Honest flows in active markets also contain many cycles.

The windows were fixed before the full run, and the full run uses all 200 seeds. The repeat and
round-trip windows are tied to the adversary's event rate (λ_wash = 0.05, about one wash event
every 20 steps). A slower adversary needs longer windows.

## Files

| File | Content |
|---|---|
| `channels.py` | Part I channels: `roundtrip_share`, `repeat_flags` / `repeat_scores`, `channel_scores` |
| `detector.py` | `detect_v4`: pairing and graph (v1), every channel propagated, pair scores, `_noprop` ablations |
| `fusion.py` | Control null (`Null`, `Survival`), floor, fused score, exact thresholds |
| `evaluate.py` | Per-run, per-method scoring: counts at the thresholds, AP, ROC-AUC, the owner label with the touch/far split; wallet table |
| `experiment.py` | Pass 1 `null` (control runs), pass 2 `run`/`merge` (sharded, resumable), `all` |
| `run_smoke.py` | Smoke test (closure = v1, channels on hand-made tapes, propagation invariant, fusion and thresholds, runner, owner label); ends with `RESULT: ALL PASS` |
| `results_detection_v4.ipynb` | Results. It only reads results; set `WASH_V7_DATA` first. `RUN_DETECTION = True` reruns everything |

## Running

The data root is the folder holding `ds_v7_<sweep>/`. Pass it with `--data`, or set
`WASH_V7_DATA`. From the repository root:

```bash
python "capstone codes/detection/v4/run_smoke.py"
python "capstone codes/detection/v4/experiment.py" all --jobs 15 --data <v7 data root>
```

`all` builds the null from the `scenarios` sweep's control runs (pass 1, about 30 s). It then
runs, merges and saves each sweep (pass 2). The whole run takes about 45 minutes with 15 jobs for
104,000 runs.

Outputs:

| File | One row per |
|---|---|
| `<data>/detection_v4_null.csv` | control pair: qty and every single-channel score |
| `<data>/detection_v4_thresholds.csv` | (background, method, floor): θ and pooled control FPR per target |
| `ds_v7_<sweep>/detection_v4/results.csv` | (run, method). At the main floor and the 1% target: `trade_tp/fp/pos/neg`, `trade_tp_same`, `wallet_tp/fp/pos/neg` and their ratios. Other targets: `trade_tp_0.1`, `trade_fp_5`, … Other floors: `trade_tp_f0.3`, `trade_fp_f0`, … Also `trade_ap`, `trade_roc_auc`; under the owner label (main floor and target) `trade_{tp,fp,pos,neg}_owner`, `trade_{fp,neg}_{touch,far}`, their ratios and `trade_ap_owner`; `ambiguous_volume_share`; and the design factors `f_*` |
| `ds_v7_scenarios/detection_v4/wallets.csv` | (run, wallet), `scenarios` only: every channel's `x0_*` and `x_*`, volume, degree, truth |

Pool the ratios by summing the counts over runs (volume-weighted), as the notebook does.

## Labels

- **Owner label (primary, since 2026-10-18).** A pair is wash iff buyer and seller are wallets of
  the same wash group, whatever the order type (`detection.v2.evaluate.owner_truth`). Two group
  wallets that fill each other with ordinary camouflage orders change no beneficial ownership.
  Honest volume is split into **touch** (at least one side is a wash wallet: camouflage fills,
  interceptions, i.e. the network step's spillover) and **far** (neither side is).
- **Order label (secondary).** Both legs are wash orders (detection v2's `is_wash`). It measures
  how much of the intended wash volume is caught.

All runs were rescored with the owner label on 2026-10-18. Every earlier column of `results.csv`,
the null, the thresholds and `wallets.csv` are unchanged bit for bit. Control runs have no wash
group, so both labels agree there. Owner counts are kept at the main floor and target only.

## Main results (200 seeds per cell; pooled control FPR 1%, floor 0.5)

`closure` is v3's detector, rescored with v4's exact thresholds; its calibrated θ equals v3's
up to the 0.01 grid. The tables pool every wash cell of the `evasive` sweep: 288 cells × 200
seeds per background, volume-weighted. Cells give the owner label, with the order label in
parentheses. The active markets are the main baseline; thin and thick are PyMarketSim's Table-3
parameters (r = 0.01).

| Background | Recall, v3 → v4 | Precision, v3 → v4 | FPR in wash runs, v3 → v4 | AP, v3 → v4 |
|---|---|---|---|---|
| active | 0.17 → 0.65 (0.19 → 0.70) | 0.59 → 0.77 (0.59 → 0.74) | 1.4% → 2.4% (1.4% → 2.6%) | 0.41 → 0.63 (0.40 → 0.61) |
| active_dense | 0.21 → 0.61 (0.22 → 0.65) | 0.37 → 0.62 (0.37 → 0.60) | 1.6% → 1.7% (1.6% → 1.8%) | 0.28 → 0.54 (0.29 → 0.54) |
| thin | 0.80 → 0.93 (0.84 → 0.97) | 0.97 → 0.97 (0.92 → 0.92) | 9.2% → 11.2% (16.4% → 20.6%) | 0.95 → 0.97 (0.91 → 0.93) |
| thick | 0.79 → 0.88 (0.83 → 0.93) | 0.89 → 0.91 (0.86 → 0.88) | 7.5% → 6.6% (9.2% → 8.5%) | 0.87 → 0.93 (0.84 → 0.90) |

**Where the false positives sit** (v4, owner label). Same-owner camouflage volume is 9–11% of the
wash volume in every background.

| | active | active_dense | thin | thick |
|---|---|---|---|---|
| FPR, honest volume touching a wash wallet | 5.4% | 4.4% | 17.3% | 12.5% |
| FPR, honest volume far from the group | 1.5% | 1.2% | 2.6% | 2.9% |

**Each tactic alone no longer works (gap 0, no camouflage).** Recall, v3 → v4. Without
camouflage both labels agree to two decimals.

| Adversary | active | active_dense | thin | thick |
|---|---|---|---|---|
| Fixed triad | 0.46 → 1.00 | 0.52 → 1.00 | 0.97 → 1.00 | 0.97 → 1.00 |
| Pool 96 | 0.54 → 0.95 | 0.53 → 0.91 | 0.99 → 0.99 | 0.98 → 0.99 |
| Q 1..4 | 0.49 → 1.00 | 0.48 → 1.00 | 0.93 → 1.00 | 0.91 → 1.00 |
| Residual 0.5 | 0.49 → 1.00 | 0.52 → 1.00 | 0.98 → 1.00 | 0.98 → 1.00 |
| Pool 96 + Q + residual | 0.31 → 0.93 | 0.27 → 0.79 | 0.74 → 0.99 | 0.76 → 0.98 |

**The two new channels cover each other.** The size tactic backfires: a round's Q units are
executed one at a time on the same edge, which leaves a burst of same-pair trades for the repeat
channel. Size-1 rounds leave no burst, but the round-trip channel still catches them. With all
four tactics at gap 0 in active, recall is 0.07 for closure, 0.19 for round trips, 0.41 for
repeats and 0.59 for v4 (order label: 0.08, 0.21, 0.46, 0.65).

**The gap still defeats detection in active markets.** Against all four tactics, recall is
0.06 / 0.05 (active / dense) at gap 5 and 0.00 / 0.01 at gap 20 (order label 0.08 / 0.06 and
0.01 / 0.02). A fixed triad at gap 5 is now caught (0.06 → 1.00 active, 0.03 → 0.95 dense). In
thin and thick, all four tactics at gap 20 give 0.23 → 0.43 and 0.22 → 0.23 (order label
0.38 → 0.71 and 0.36 → 0.39).

**The cost is spillover in thin markets.** The FPR on the honest volume of wash runs rises from
9.2% to 11.2% (order label: 16.4% to 20.6%). Most of the order label's FPR in thin markets was
camouflage volume between wallets of one group, which the owner label counts as wash. What is
left is spillover: 17.3% of the honest volume touching a wash wallet is flagged, 2.6% of the
volume far from it. Honest volume in thin markets is small, and much of it touches the group. The
control FPR is 1% for every method by construction.

**Floor sensitivity** (v4, all wash cells, recall / FPR in wash runs, order label: owner counts
are kept at the main floor only):

| Floor | active | active_dense | thin |
|---|---|---|---|
| 0 | 0.85 / 4.4% | 0.84 / 10.9% | 0.98 / 30.1% |
| 0.3 | 0.79 / 2.8% | 0.73 / 1.8% | 0.98 / 22.3% |
| **0.5** (main) | 0.70 / 2.6% | 0.65 / 1.8% | 0.97 / 20.6% |
| 0.7 | 0.59 / 2.2% | 0.55 / 1.7% | 0.92 / 15.9% |

Floor 0.3 looks like the better operating point in active markets. The main floor stays at 0.5
because it was fixed before these results were seen.

**The network step still matters.** Without propagation, round-trip recall in active falls from
0.54 to 0.44 (order label 0.58 to 0.47), and AP falls for both new channels. For repeats, recall
without propagation is higher but AP is lower.

**Robust to the screening seeds.** The channel windows were screened on seeds 0–29. On seeds
30–199 alone, every pooled number in the first table changes by at most 0.01 (order label).

**Pairing ambiguity.** The share of volume in clears with more than one wallet on both sides,
where the pro-rata pairing is an approximation, has these means (max) over runs (`scenarios` and
`evasive`):

| | active | active_dense | active_thin | thin | thick |
|---|---|---|---|---|---|
| control runs | 0.2% (1.9%) | 0.8% (2.8%) | 0.0% (0.0%) | 0.0% (0.0%) | 0.1% (3.4%) |
| wash runs | 0.8% (4.4%) | 2.2% (5.8%) | 0.1% (2.3%) | 0.0% (3.3%) | 0.3% (4.7%) |

## Limitations and next steps

- **The repeat channel exploits how v7 executes size.** v7 runs a round's units consecutively on
  one edge, about 20 steps apart. An adversary that interleaves units across edges, or spaces
  them out, would blunt it. This is a natural v8 adversary test.
- **The windows assume λ_wash = 0.05.** A slower adversary needs longer windows, and in active
  markets longer windows admit more honest round trips.
- **Gap is the open problem in active markets.** At gap ≥ 5, a wash event's two legs are far
  enough apart for honest traders to fill them (interception), and the rounds stretch out.
  Neither new channel recovers them.
- **Spillover FPR is not controlled.** Control-run calibration cannot see it. Under the owner
  label, precision in thin markets is 0.97 and the FPR far from the group is 2.6%, but 17.3% of
  the honest volume touching a wash wallet is flagged.
