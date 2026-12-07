# Detection v5: detection v4's detector against the v8 adversary

v5 adds no new detector. It runs detection v4 unchanged on the two `washtrade/v8` sweeps (200
seeds, 28,000 runs):

- v4's channels: closure, round trip (W = 50, 100, 200) and same-pair repeat (W = 20, 50, 200);
- each channel propagated over the counterparty graph;
- control-null fusion, floor 0.5, and thresholds at a pooled control FPR of 1%.

The v8 sweeps ask two questions:

- **`adversary`.** Can v7's evasive group escape v4's short-window channels? It can interleave a
  round's edges, keep D rounds open at once (a pipeline, so each wallet holds a position longer
  while the group stays flat), or trade at a quarter of the rate. What does each option cost it?
- **`honest`.** What changes when honest traders post orders of 1..4 units (`<bg>_mu4`)?

Thresholds are recalibrated on each of the eight v8 backgrounds' 200 control runs, from the
`honest` sweep. For the four standard backgrounds those runs are the v7 control runs bit for
bit, so the thresholds equal detection v4's (`run_smoke.py`, check B).

## Files

| File | Content |
|---|---|
| `experiment.py` | Pass 1 `null` (honest sweep's controls), pass 2 `run`/`merge` over the v8 sweeps, `all`. Per run: v4's detection and `score_run` (owner-label columns included), plus the ambiguous-clear share |
| `owner.py` | The beneficial-owner label explained; re-exports `owner_truth` (now in `detection.v2.evaluate`; the owner columns are part of v4's `score_run` since detection v2–v4 were rescored on 2026-10-18) and computes the ambiguous-clear share |
| `group_signal.py` | Per wash run, with the labels: the group's internal volume share and how much of its wallets' exposure cancels inside the group |
| `run_smoke.py` | Null over 8 backgrounds, thresholds equal to v4's on the standard backgrounds, runner, owner label, group signal; ends with `RESULT: ALL PASS` |
| `results_detection_v5.ipynb` | Results. It only reads results; set `WASH_V8_DATA` |

Run from the repository root. The full run takes about 14 minutes with 15 jobs, and
`group_signal.py` about one more.

```bash
python "capstone codes/detection/v5/run_smoke.py"
python "capstone codes/detection/v5/experiment.py" all --jobs 15 --data <v8 data root>
python "capstone codes/detection/v5/group_signal.py" --jobs 15 --data <v8 data root>
```

Outputs have the same tables as v4, in `<data>/ds_v8_<sweep>/detection_v5/`: `results.csv`, plus
`wallets.csv` for `honest`. The null and thresholds are in `<data>/detection_v5_{null,thresholds}.csv`.
`results.csv` also has, per (run, method): `trade_{tp,fp,pos,neg}_owner` and their ratios,
`trade_fp_touch` / `trade_neg_touch`, `trade_fp_far` / `trade_neg_far` and their FPRs,
`trade_ap_owner`, and `ambiguous_volume_share`. `group_signal.csv` has one row per wash run.

## Labels and metrics

- **Owner label (primary).** A pair is wash iff buyer and seller are wallets of the same wash
  group, whatever the order type. Two group wallets that fill each other with ordinary
  camouflage orders therefore trade wash: no beneficial ownership changes. This matches the
  wallet label (a wash wallet is a group member).
- **Order label (secondary).** v2's `is_wash`: both legs are wash orders. It measures how much of
  the intended wash volume is caught.
- **Thresholds** are calibrated on control runs at a pooled FPR of 1%, as in v4. Control runs have
  no wash group, so both labels agree there and the thresholds are unchanged.
- **Reported:** recall, precision and AP under the owner label. The FPR in wash runs is a
  diagnostic, split into honest volume that **touches** a wash wallet (camouflage fills,
  interceptions, i.e. the network step's spillover) and honest volume **far** from the group.

Adding the owner columns left every earlier column of `results.csv` and the thresholds bit for bit
unchanged.

## Main results (200 seeds per cell; pooled control FPR 1%, floor 0.5)

Cells give recall under the owner label, with the order label in parentheses. The active markets
are the main baseline; thin and thick are PyMarketSim's Table-3 parameters (r = 0.01).

**Recall of v4 at gap 0** (`adversary` sweep). The first row is v7's execution, the "all four
tactics" adversary of detection v4.

| Execution | lam_wash | active | active_dense | thin | thick |
|---|---|---|---|---|---|
| sequential, D = 1 (v7) | 0.05 | 0.59 (0.65) | 0.39 (0.42) | 0.85 (0.98) | 0.86 (0.95) |
| interleaved, D = 1 | 0.05 | 0.76 (0.84) | 0.69 (0.74) | 0.85 (0.98) | 0.87 (0.97) |
| sequential, D = 4 | 0.05 | 0.42 (0.47) | 0.22 (0.23) | 0.80 (0.93) | 0.81 (0.90) |
| interleaved, D = 4 | 0.05 | 0.15 (0.17) | 0.19 (0.20) | 0.82 (0.94) | 0.80 (0.89) |
| sequential, D = 8 | 0.05 | 0.18 (0.20) | 0.10 (0.11) | 0.64 (0.74) | 0.64 (0.71) |
| interleaved, D = 8 | 0.05 | 0.07 (0.07) | 0.15 (0.16) | 0.71 (0.81) | 0.73 (0.80) |
| sequential, D = 1 | 0.0125 | 0.32 (0.43) | 0.20 (0.24) | 0.55 (0.91) | 0.60 (0.87) |
| sequential, D = 8 | 0.0125 | 0.01 (0.01) | 0.02 (0.03) | 0.05 (0.08) | 0.06 (0.08) |
| interleaved, D = 8 | 0.0125 | 0.03 (0.04) | 0.10 (0.11) | 0.23 (0.37) | 0.32 (0.45) |

**Precision and FPR** (v4, all wash cells at gap 0, pooled). Precision is at least 0.92
everywhere. The FPR far from the group stays at or below the control 1%.

| | active | active_dense | thin | thick |
|---|---|---|---|---|
| precision, owner (order) | 0.98 (0.97) | 0.92 (0.91) | 0.99 (0.97) | 0.97 (0.95) |
| AP, owner (order) | 0.58 (0.61) | 0.52 (0.54) | 0.91 (0.90) | 0.81 (0.85) |
| FPR in wash runs, owner (order) | 0.1% (0.1%) | 0.1% (0.2%) | 1.4% (4.2%) | 1.8% (2.6%) |
| FPR, honest volume touching a wash wallet | 0.2% | 0.3% | 1.7% | 2.6% |
| FPR, honest volume far from the group | 0.1% | 0.1% | 0.4% | 0.7% |
| same-owner camouflage volume / wash volume | 0.16 | 0.12 | 0.29 | 0.21 |

1. **Interleaving alone backfires.** It removes most same-pair bursts: the share of wash events
   repeated within 50 steps falls from 0.85 to 0.48. But each wallet then undoes its position
   after a single pass of the cycle, and the round-trip channel catches that. Active recall rises
   from 0.59 to 0.76.
2. **A pipeline evades v4 in the active markets.** Each wallet holds longer than every round-trip
   window, and pairs stop repeating. With D = 8 and interleaved edges, recall is 0.07 (active) and
   0.15 (active_dense). Adding a slow rate brings even thin and thick down to 0.05 / 0.06.
3. **The pipeline is cheap.** Wash volume is unchanged: about 46 units per 1000 steps at rate
   0.05, against 12 at rate 0.0125. The costs are elsewhere:
   - each wallet holds a unit for 310–620 steps instead of 150–190 (D = 8);
   - 45% of rounds are unfinished at the end of the run;
   - 17–23% of a wash wallet's units are open at the end, against 14% for v7's execution.

   The pipeline does not change the group's own exposure (see "What the group still shows").
   The extra holding is at wallet level, and the group's internal trades offset it.
4. **The owner label lowers recall, raises precision and brings the FPR down.** Camouflage
   wallets of one group fill each other with ordinary orders: 12–29% as much volume as the wash
   orders themselves. The order label counts it as honest, so it inflated the FPR (thin 4.2% →
   1.4%). The owner label counts it as wash, and v4 catches less of it than of the wash orders,
   so recall falls, most in thin and thick (all gap-0 cells: thin 0.82 → 0.65, thick 0.80 →
   0.68, active 0.35 → 0.30, active_dense 0.28 → 0.25).
5. **Multi-unit honest orders weaken closure, not the new channels** (`honest` sweep, gap 0). In
   active_mu4 and active_dense_mu4, the closure channel cannot reach a 1% control FPR and flags
   nothing.
   - v4 still catches the fixed triad (1.00 / 1.00).
   - Against block-executed rounds, whose multi-unit legs now blend in, v4 reaches 0.63 / 0.56
     (0.68 / 0.59). The round-trip channel catches them.
   - Against v7's execution, recall falls from 0.59 to 0.33 (active) and from 0.39 to 0.19
     (active_dense).
   - Against interleaved D = 8, it falls from 0.07 / 0.15 to 0.00 / 0.00.
   - FPR in wash runs stays at 0.00–0.02 in the active markets.

**Gap 5** (`adversary` sweep, v4). In the active markets, recall is at most 0.06 for every
execution except interleaved D = 1 at rate 0.05 (0.30 / 0.20). This is the gap problem of
detection v4, not something v8 adds. In thin and thick, the pipeline and the slow rate cut
recall as at gap 0. The FPR in wash runs is at most 5% (owner label).

| Execution | lam_wash | active | active_dense | thin | thick |
|---|---|---|---|---|---|
| sequential, D = 1 | 0.05 | 0.06 (0.08) | 0.05 (0.06) | 0.77 (0.96) | 0.68 (0.83) |
| interleaved, D = 1 | 0.05 | 0.30 (0.40) | 0.20 (0.27) | 0.78 (0.97) | 0.75 (0.91) |
| sequential, D = 4 | 0.05 | 0.03 (0.04) | 0.02 (0.02) | 0.66 (0.83) | 0.53 (0.65) |
| interleaved, D = 4 | 0.05 | 0.02 (0.02) | 0.04 (0.05) | 0.72 (0.89) | 0.60 (0.73) |
| sequential, D = 8 | 0.05 | 0.00 (0.01) | 0.01 (0.02) | 0.30 (0.38) | 0.26 (0.32) |
| interleaved, D = 8 | 0.05 | 0.01 (0.02) | 0.05 (0.06) | 0.54 (0.67) | 0.55 (0.67) |
| sequential, D = 1 | 0.0125 | 0.02 (0.04) | 0.01 (0.02) | 0.45 (0.81) | 0.40 (0.65) |
| sequential, D = 8 | 0.0125 | 0.00 (0.00) | 0.01 (0.01) | 0.03 (0.06) | 0.03 (0.05) |
| interleaved, D = 8 | 0.0125 | 0.01 (0.01) | 0.03 (0.04) | 0.18 (0.31) | 0.20 (0.31) |

**Pairing ambiguity.** The share of volume in clears with more than one wallet on both sides,
where the pro-rata pairing is an approximation, has these means (max) over runs:

| | active | active_dense | thin | thick |
|---|---|---|---|---|
| control runs | 0.2% (1.9%) | 0.9% (2.8%) | 0.0% (0.0%) | 0.1% (3.4%) |
| wash runs (`adversary`) | 0.7% (4.1%) | 2.0% (5.9%) | 0.0% (3.7%) | 0.4% (4.7%) |

## What the group still shows

`group_signal.py` measures, per wash run and with the true membership:

- the group's **internal** volume share (1 − leakage), against its share of all volume, which
  is what the internal share would be if counterparties were drawn in proportion to volume;
- how much of the wallets' summed exposure Σ|p_i| **cancels** inside the group,
  1 − mean|Σ p_i| / mean Σ|p_i|.

Means over runs at gap 0 (`adversary` sweep). Ranges are over the six executions of each row.

| Background | lam_wash | Internal share | Expected under volume mixing | Exposure cancelled | Group \|net\|: time mean / run max | Wallet holding (steps) |
|---|---|---|---|---|---|---|
| active | 0.05 | 0.59–0.60 | 0.31–0.32 | 0.84–0.89 | 6.8–6.9 / 17 | 172–618 |
| active | 0.0125 | 0.35 | 0.19–0.20 | 0.84–0.88 | 6.2 / 14–15 | 243–731 |
| active_dense | 0.05 | 0.48–0.49 | 0.18–0.19 | 0.82–0.88 | 7.5–7.7 / 19 | 188–619 |
| thin | 0.05 | 0.91–0.92 | 0.89 | 0.89–0.95 | 2.7 / 7 | 110–618 |
| thick | 0.05 | 0.81 | 0.67 | 0.84–0.92 | 3.9–4.0 / 17–18 | 117–624 |

- **The execution knobs do not touch the group-level signal.** Interleaving and the pipeline
  change wallet-level evidence a lot: same-pair repeats within 50 steps go from 0.85 to 0,
  holding from about 170 to 620 steps. The internal share and the group's net position stay the
  same to two decimals. Exposure cancelled even rises with D, because the wallets hold more while
  the group's net does not change.
- **The group is not flat, and it does not trade only with itself.** Fills with outsiders
  (camouflage orders, unrepaired interceptions) leave the group holding about 7 units on average,
  peaking at 17–19 in a typical run, in the active markets. 40–50% of its volume there is with
  honest traders. The
  internal share is about twice what volume-proportional mixing gives (0.60 against 0.31), and at
  the slow rate it is 0.35 against 0.19. In thin markets it is barely above the expectation,
  because wash volume dominates the market there.
- Multi-unit honest orders lower the internal share in the active markets (evasive group: 0.60
  → 0.46, expected 0.31 → 0.28).

## What this means for detection

v4's gain came from per-wallet, short-window evidence. v8 shows that an adversary can remove
that evidence cheaply: it only has to overlap enough rounds that each wallet holds a position
longer than the windows. The execution knobs leave the group-level evidence unchanged: the group
trades with itself about twice as often as volume-proportional mixing predicts, and 84–89% of its
wallets' exposure cancels inside it. A detector that scores clusters of the counterparty graph,
for example the closure or round trips of a cluster's aggregate position, is the natural next
step. Two things will make it hard. The cluster has to be found without labels, while 40–50% of
the group's volume in the active markets is with honest traders. And the group's net position
is not zero. Gap remains the other open problem (see detection v4).
