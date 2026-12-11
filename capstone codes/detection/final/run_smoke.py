"""Smoke test for the v7 final validation (``heldout_v7.py``, ``validation_v7.py``).

    python run_smoke.py [<design data root> <fresh data root>]

Roots default to $WASH_V7_DATA and $WASH_V7_HELDOUT. Checks the bootstrap on hand-made data, that
the fresh-seed calibration is the design run's byte for byte, that the fresh seeds are exactly
1000-1099 over the design's cells, that the CSVs in this folder agree with the raw results, that
the gate count matches ``est_wash_share`` and that the v8 outputs are untouched. Ends with
``RESULT: ALL PASS``.
"""
import filecmp, os, subprocess, sys
import numpy as np, pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import validation_v7 as V

DESIGN = sys.argv[1] if len(sys.argv) > 1 else os.environ["WASH_V7_DATA"]
FRESH = sys.argv[2] if len(sys.argv) > 2 else os.environ["WASH_V7_HELDOUT"]
fails = []


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        fails.append(name)


# 1. bootstrap on hand-made data
g = pd.DataFrame(dict(seed=[0, 0, 1, 2], run_id=list("abcd"), trade_tp_owner=[1, 2, 3, 4],
                      trade_pos_owner=[2, 2, 4, 8], trade_ap_owner=[.2, .4, .6, .8]))
est, lo, hi, n = V.boot(g, "recall", np.random.default_rng(0))
check("bootstrap: pooled ratio = sum/sum, 3 seeds", est == 10 / 16 and n == 3)
check("bootstrap: CI contains the estimate, inside the seed ratios", 0.5 <= lo <= est <= hi <= 0.75)
check("bootstrap: deterministic", V.boot(g, "recall", np.random.default_rng(0)) == (est, lo, hi, n))
check("bootstrap: AP = mean of per-run AP", np.isclose(V.boot(g, "ap", np.random.default_rng(0))[0], 0.5))
same = g.assign(seed=0)
check("bootstrap: one seed -> zero-width CI", V.boot(same, "recall", np.random.default_rng(0))[1:3] == (est, est))

# 2. frozen calibration
for f in ("detection_v6_null.csv", "detection_v6_thresholds.csv", "detection_v6_backgrounds.csv"):
    check(f"calibration copied unchanged: {f}",
          filecmp.cmp(os.path.join(DESIGN, f), os.path.join(FRESH, f), shallow=False))

# 3. fresh seeds cover the design's cells, seeds 1000-1099, all runs detected
for sw in V.SWEEPS:
    dm = pd.read_csv(os.path.join(DESIGN, f"ds_v7_{sw}", "manifest.csv"), usecols=["cell", "seed"])
    fm = pd.read_csv(os.path.join(FRESH, f"ds_v7_{sw}", "manifest.csv"), usecols=["cell", "seed"])
    check(f"{sw}: fresh seeds are 1000-1099, all cells, no overlap",
          set(fm.seed) == set(range(1000, 1100)) and set(fm.cell) == set(dm.cell)
          and len(fm) == 100 * dm.cell.nunique())
    r = V.load(FRESH, sw)
    check(f"{sw}: every fresh run scored by v4 and v6",
          r.groupby("method").run_id.nunique().eq(len(fm)).all() and set(r.method) == set(V.METHODS))

# 4. CSVs agree with the raw results
m = pd.read_csv(os.path.join(_HERE, "v7_recall_market.csv"))
for src, root in (("design", DESIGN), ("fresh", FRESH)):
    ev = V.load(root, "evasive")
    x = ev[(ev.method == "v6") & ~ev.control & (ev.background == "active")]
    want = x.trade_tp_owner.sum() / x.trade_pos_owner.sum()
    got = m[(m.source == "evasive_market") & (m.background == "active")][f"v6_{src}"].iloc[0]
    check(f"v6 evasive active recall, {src}: CSV = raw ({got:.4f})", np.isclose(got, want))
    sc = V.load(root, "scenarios")
    c = sc[(sc.method == "v6") & sc.control]
    ct = pd.read_csv(os.path.join(_HERE, "v7_control_fpr.csv")).set_index("background")
    check(f"control FPR v6 per market, {src}: CSV = raw",
          all(np.isclose(ct.loc[bg, f"v6_{src}"], c[c.background == bg].trade_fp_owner.sum()
                         / c[c.background == bg].trade_neg_owner.sum()) for bg in V.MARKETS))
    if src == "design":
        check("design control FPR v6 at the 1% target in every market (in-sample)",
              all(abs(ct.loc[bg, "v6_design"] - 0.01) < 0.002 for bg in V.MARKETS))

# 5. gate count
gt = pd.read_csv(os.path.join(_HERE, "v7_gate.csv"))
sz = V.load(FRESH, "size")
n = int(((sz.method == "v6") & (sz.background == "active") & (sz.est_wash_share > V.GATE)).sum())
check(f"gate count (fresh size, active) = runs with w_hat > 0.5 ({n})",
      gt[(gt.sweep == "size") & (gt.src == "fresh") & (gt.background == "active")].gated.sum() == n)
check("gate: no control run gated", gt[gt.control].gated.sum() == 0)

# 6. outputs present, v8 outputs untouched
for f in ("v7_ci_long.csv", "v7_recall_market.csv", "v7_active_prec_ap.csv", "v7_recall_factors.csv",
          "v7_washrun_fpr.csv", "v7_control_fpr.csv", "v7_gate.csv", "v7_stability.csv",
          "control_fpr_v7.png"):
    check(f"output exists: {f}", os.path.getsize(os.path.join(_HERE, f)) > 0)
diff = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", "seed_ci.csv",
                       "seed_ci_heldout.csv", "control_fpr.csv", "seed_ci.py", "heldout.py",
                       "control_fpr.py"], cwd=_HERE, capture_output=True, text=True)
check("v8 scripts and outputs unchanged vs the last commit", diff.returncode == 0 and not diff.stdout.strip())

print(f"\n{len(fails)} failed" if fails else "\nRESULT: ALL PASS")
sys.exit(1 if fails else 0)
