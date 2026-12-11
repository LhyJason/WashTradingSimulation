"""Final validation of detection v6 (v4 alongside) on the wash-trader v7 sweeps: seed-level bootstrap
CIs on the 200 design seeds, the same numbers on the fresh seeds 1000-1099 (frozen calibration,
``heldout_v7.py``), and the run-level control FPR figure.

    python validation_v7.py <out dir> <design data root> <fresh data root>

Roots default to $WASH_V7_DATA and $WASH_V7_HELDOUT. Reads only ``ds_v7_<sweep>/detection_v6/
results.csv`` (methods ``v4`` and ``v6``) and ``detection_v6_backgrounds.csv``. Conventions: owner
label, fusion floor 0.5, thresholds at a pooled 1% control FPR, volume-weighted pooled ratios over
runs (sum of numerators / sum of denominators). CI = 95% percentile bootstrap, 2,000 resamples of
seeds (one seed carries all of its runs in the group). AP = mean of the per-run volume-weighted
average precision (threshold-free, floor-0 scores).

Writes (all in <out dir>):
  v7_ci_long.csv          every (table, group, method, metric, src) estimate with its CI
  v7_recall_market.csv    recall v4 vs v6 by market (+ gap, pooled): design [CI] and fresh
  v7_active_prec_ap.csv   precision and AP, active markets, design [CI] and fresh
  v7_recall_factors.csv   recall by tactic / camouflage / pool / size / residual / rotation
  v7_washrun_fpr.csv      wash-run FPR, all / touching a wash wallet / far, design vs fresh
  v7_control_fpr.csv      control-run FPR per market, design and fresh with CI, run-level shape
  v7_gate.csv             runs switched off by the run gate (w_hat > 0.5), design vs fresh
  v7_stability.csv        design-to-fresh change in recall over cells (max, median)
  control_fpr_v7.png      run-level control FPR, design vs fresh seeds
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SWEEPS = ("scenarios", "evasive", "rotation", "size", "residual")
METHODS = ("v4", "v6")
MARKETS = ("thin", "thick", "active", "active_dense", "active_thin")
ACTIVE = ("active", "active_dense", "active_thin")
B, GATE = 2000, 0.5
NUMDEN = {"recall": ("trade_tp_owner", "trade_pos_owner"),
          "precision": ("trade_tp_owner", "trade_flag_owner"),
          "fpr": ("trade_fp_owner", "trade_neg_owner"),
          "fpr_touch": ("trade_fp_touch", "trade_neg_touch"),
          "fpr_far": ("trade_fp_far", "trade_neg_far")}
KEEP = ["run_id", "cell", "seed", "background", "method", "trade_pos_owner", "trade_neg_owner",
        "trade_tp_owner", "trade_fp_owner", "trade_neg_touch", "trade_neg_far", "trade_fp_touch",
        "trade_fp_far", "trade_ap_owner", "est_wash_share"]


def load(root, sweep):
    path = os.path.join(root, f"ds_v7_{sweep}", "detection_v6", "results.csv")
    frames = [c[c.method.isin(METHODS)] for c in pd.read_csv(
        path, usecols=lambda c: c in KEEP or c.startswith("f_"), chunksize=200_000)]
    d = pd.concat(frames, ignore_index=True)
    d["trade_flag_owner"] = d.trade_tp_owner + d.trade_fp_owner
    d["control"] = d.f_scenario.eq("control") if "f_scenario" in d else False
    return d.assign(sweep=sweep)


def boot(g, metric, rng):
    """pooled ratio (or mean AP) with a percentile CI over seeds."""
    if metric == "ap":
        s = g.groupby("seed").trade_ap_owner.agg(["sum", "count"])
        n, d = s["sum"].to_numpy(float), s["count"].to_numpy(float)
    else:
        num, den = NUMDEN[metric]
        s = g.groupby("seed")[[num, den]].sum()
        n, d = s[num].to_numpy(float), s[den].to_numpy(float)
    if d.sum() == 0:
        return np.nan, np.nan, np.nan, len(s)
    idx = rng.integers(0, len(s), (B, len(s)))
    dd, nn = d[idx].sum(1), n[idx].sum(1)
    r = nn[dd > 0] / dd[dd > 0]
    return n.sum() / d.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5), len(s)


def table(d, name, keys, metrics, rows, rng):
    for k, g in d.groupby(keys + ["method", "src"], dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        for m in metrics:
            est, lo, hi, n = boot(g, m, rng)
            rows.append(dict(table=name, **dict(zip(keys + ["method", "src"], k)), metric=m,
                             est=est, lo=lo, hi=hi, n_seeds=n, n_runs=g.run_id.nunique()))


def wide(long, name, keys):
    t = long[long.table == name]
    out = t.pivot_table(index=keys + ["metric"], columns=["method", "src"],
                        values=["est", "lo", "hi"], dropna=False)
    cols = {}
    for m in METHODS:
        cols[f"{m}_design"] = out[("est", m, "design")]
        cols[f"{m}_design_lo"] = out[("lo", m, "design")]
        cols[f"{m}_design_hi"] = out[("hi", m, "design")]
        cols[f"{m}_fresh"] = out[("est", m, "fresh")]
        cols[f"{m}_fresh_lo"] = out[("lo", m, "fresh")]
        cols[f"{m}_fresh_hi"] = out[("hi", m, "fresh")]
        cols[f"{m}_change"] = cols[f"{m}_fresh"] - cols[f"{m}_design"]
    return pd.DataFrame(cols).reset_index()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    global OUT, ROOTS
    OUT = argv[0] if len(argv) > 0 else "."
    ROOTS = {"design": argv[1] if len(argv) > 1 else os.environ["WASH_V7_DATA"],
             "fresh": argv[2] if len(argv) > 2 else os.environ["WASH_V7_HELDOUT"]}
    rng = np.random.default_rng(0)
    apps = pd.read_csv(os.path.join(ROOTS["design"], "detection_v6_backgrounds.csv"))
    on = set(apps.loc[apps.cluster_enabled, "background"])
    data = {sw: pd.concat([load(r, sw).assign(src=s) for s, r in ROOTS.items()], ignore_index=True)
            for sw in SWEEPS}
    for d in data.values():
        if "f_gap" in d:
            d["f_gap"] = d.f_gap.astype("Int64")
    rows = []
    # ---------------------------------------------------------------- recall by market
    ev = data["evasive"]
    evw = ev[~ev.control]
    table(evw, "evasive_market", ["background"], ["recall"], rows, rng)
    table(evw, "evasive_market_gap", ["background", "f_gap"], ["recall"], rows, rng)
    table(evw.assign(background="pooled"), "evasive_market", ["background"], ["recall"], rows, rng)
    sc = data["scenarios"]
    scw = sc[~sc.control]
    table(scw, "scenarios_market", ["background"], ["recall"], rows, rng)
    table(scw, "scenarios_cell", ["background", "f_scenario"], ["recall"], rows, rng)
    # ---------------------------------------------------------------- precision / AP, active
    table(evw[evw.background.isin(ACTIVE)], "evasive_market", ["background"],
          ["precision", "ap"], rows, rng)
    table(evw[evw.background.isin(ACTIVE)], "evasive_market_gap", ["background", "f_gap"],
          ["precision", "ap"], rows, rng)
    table(scw[scw.background.isin(ACTIVE)], "scenarios_market", ["background"],
          ["precision", "ap"], rows, rng)
    # ---------------------------------------------------------------- factors
    for f in ("f_pool", "f_q_hi", "f_residual_prob", "f_camouflage_total"):
        table(evw, f"evasive_{f[2:]}", ["background", f], ["recall"], rows, rng)
    rot = data["rotation"]
    table(rot, "rotation_pool", ["background", "f_cycle_len", "f_pool"], ["recall"], rows, rng)
    sz = data["size"]
    table(sz, "size", ["background", "f_size_exec", "f_q_hi"], ["recall"], rows, rng)
    res = data["residual"]
    table(res, "residual", ["background", "f_residual_prob", "f_residual_max"], ["recall"], rows, rng)
    # ---------------------------------------------------------------- FPR
    for sw, d in data.items():
        w = d[~d.control]
        table(w, f"washrun_{sw}", ["background"], ["fpr", "fpr_touch", "fpr_far"], rows, rng)
    table(sc[sc.control], "control", ["background"], ["fpr"], rows, rng)
    long = pd.DataFrame(rows)
    long.to_csv(f"{OUT}/v7_ci_long.csv", index=False)

    # ---------------------------------------------------------------- wide tables
    t = []
    for name, keys in (("evasive_market", ["background"]),
                       ("evasive_market_gap", ["background", "f_gap"]),
                       ("scenarios_market", ["background"])):
        w = wide(long, name, keys)
        t.append(w.assign(source=name))
    allw = pd.concat(t, ignore_index=True)
    allw[allw.metric == "recall"].to_csv(f"{OUT}/v7_recall_market.csv", index=False)
    allw[allw.metric.isin(["precision", "ap"])].to_csv(f"{OUT}/v7_active_prec_ap.csv", index=False)
    fac = []
    for name, keys in (("evasive_pool", ["background", "f_pool"]),
                       ("evasive_q_hi", ["background", "f_q_hi"]),
                       ("evasive_residual_prob", ["background", "f_residual_prob"]),
                       ("evasive_camouflage_total", ["background", "f_camouflage_total"]),
                       ("scenarios_cell", ["background", "f_scenario"]),
                       ("rotation_pool", ["background", "f_cycle_len", "f_pool"]),
                       ("size", ["background", "f_size_exec", "f_q_hi"]),
                       ("residual", ["background", "f_residual_prob", "f_residual_max"])):
        w = wide(long, name, keys)
        w.insert(0, "factor", name)
        w["level"] = w[keys[1:]].astype(str).agg(" / ".join, axis=1)
        fac.append(w[["factor", "background", "level"] + [c for c in w.columns
                                                          if c.startswith(("v4", "v6"))]])
    fac = pd.concat(fac, ignore_index=True)
    fac.to_csv(f"{OUT}/v7_recall_factors.csv", index=False)
    wr = pd.concat([wide(long, f"washrun_{sw}", ["background"]).assign(sweep=sw) for sw in SWEEPS],
                   ignore_index=True)
    wr.to_csv(f"{OUT}/v7_washrun_fpr.csv", index=False)

    # ---------------------------------------------------------------- stability over cells
    cells = pd.concat([w.assign(table=n) for n, w in (
        ("evasive_market_gap", allw[(allw.source == "evasive_market_gap") & (allw.metric == "recall")]
         .assign(level=lambda x: "gap " + x.f_gap.astype(str))),
        ("scenarios_cell", fac[fac.factor == "scenarios_cell"]),
        ("evasive_factors", fac[fac.factor.str.startswith("evasive_")]),
        ("rotation", fac[fac.factor == "rotation_pool"]),
        ("size", fac[fac.factor == "size"]), ("residual", fac[fac.factor == "residual"]))],
        ignore_index=True)
    st = []
    for m in METHODS:
        for scope, c in (("all cells", cells), ("channel-on markets", cells[cells.background.isin(on)])):
            ch = c[f"{m}_change"].abs().dropna()
            j = ch.idxmax()
            st.append(dict(method=m, scope=scope, n_cells=len(ch), max_abs_change=ch.max(),
                           median_abs_change=ch.median(), share_outside_design_ci=float(
                               ((c[f"{m}_fresh"] < c[f"{m}_design_lo"]) |
                                (c[f"{m}_fresh"] > c[f"{m}_design_hi"])).mean()),
                           max_cell=f"{c.loc[j, 'table']}: {c.loc[j, 'background']} {c.loc[j, 'level']}"))
    pd.DataFrame(st).to_csv(f"{OUT}/v7_stability.csv", index=False)

    # ---------------------------------------------------------------- gate
    g = []
    for sw, d in data.items():
        v6 = d[(d.method == "v6") & d.background.isin(on)]
        for (src, bg, ctl), x in v6.groupby(["src", "background", "control"]):
            g.append(dict(sweep=sw, src=src, background=bg, control=ctl, runs=len(x),
                          gated=int((x.est_wash_share > GATE).sum()),
                          max_w_hat=x.est_wash_share.max()))
    pd.DataFrame(g).to_csv(f"{OUT}/v7_gate.csv", index=False)

    # ---------------------------------------------------------------- control runs, run level
    c = sc[sc.control].copy()
    c["fpr"] = c.trade_fp_owner / c.trade_neg_owner
    ctab = wide(long, "control", ["background"]).drop(columns="metric")
    shape = []
    for (src, bg), x in c[c.method == "v6"].groupby(["src", "background"]):
        fp = x.set_index("run_id").trade_fp_owner
        neg = x.set_index("run_id").trade_neg_owner
        top5 = fp.sort_values().index[-5:]
        shape.append(dict(background=bg, src=src, runs=len(x), median_run_fpr=x.fpr.median(),
                          share_runs_any_fp=(fp > 0).mean(), share_runs_fpr_gt_10pct=(x.fpr > .1).mean(),
                          top5_share_of_fp=fp[top5].sum() / max(fp.sum(), 1),
                          pooled_fpr_without_top5=fp.drop(top5).sum() / neg.drop(top5).sum()))
    shape = pd.DataFrame(shape).pivot(index="background", columns="src")
    shape.columns = [f"v6_{a}_{b}" for a, b in shape.columns]
    both = c[c.method == "v6"].groupby("background")[["trade_fp_owner", "trade_neg_owner"]].sum()
    ctab = ctab.merge(shape.reset_index(), on="background").merge(
        (both.trade_fp_owner / both.trade_neg_owner).rename("v6_design_plus_fresh").reset_index(),
        on="background")
    ctab.to_csv(f"{OUT}/v7_control_fpr.csv", index=False)

    # ---------------------------------------------------------------- figure
    SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    COLOR = {"design": "#2a78d6", "fresh": "#eb6834"}
    LABEL = {"design": "design seeds 0-199", "fresh": "fresh seeds 1000-1099"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.4), sharey=True, facecolor=SURF)
    x = np.logspace(-3, 0, 400)
    for ax, bg in zip(axes, MARKETS):
        ax.set_facecolor(SURF)
        for src in ROOTS:
            f = c[(c.src == src) & (c.background == bg) & (c.method == "v6")].fpr.to_numpy()
            ax.step(x, [(f > t).mean() for t in x], where="post", lw=2, color=COLOR[src],
                    label=LABEL[src])
        r = ctab[ctab.background == bg].iloc[0]
        ax.axvline(0.01, color=INK2, lw=1, ls=":")
        ax.text(0.97, 0.97, f"pooled FPR\ndesign {r.v6_design:.1%}\nfresh {r.v6_fresh:.1%}",
                transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=8)
        ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 0.8)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
        ax.set_title(bg + ("" if bg in on else "  (v6 = v4)"), color=INK, fontsize=10, loc="left")
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("run-level FPR")
    axes[0].set_ylabel("share of control runs above x")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0))
    fig.suptitle("v6 on wash-trader v7, control runs: run-level false-positive rate "
                 "(dotted: the 1% pooled target)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT}/control_fpr_v7.png", dpi=180, facecolor=SURF)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["v4_design", "v4_fresh", "v6_design", "v6_design_lo", "v6_design_hi", "v6_fresh"]
    print(allw[["source", "background", "f_gap", "metric"] + show].round(3).to_string(index=False))
    print(pd.DataFrame(st).round(4).to_string(index=False))
    print(wr[["sweep", "background", "metric", "v4_design", "v4_fresh", "v6_design", "v6_fresh"]]
          .round(4).to_string(index=False))
    print(ctab.round(4).to_string(index=False))
    print(pd.DataFrame(g).to_string(index=False))


if __name__ == "__main__":
    main()
