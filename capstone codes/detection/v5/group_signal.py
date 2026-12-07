r"""group_signal.py -- what a v8 wash group still shows at group level, measured with its labels.

Detection v5 finds that a pipelined group evades v4's per-wallet channels. The claim that follows
is that the group itself stays visible. Its wallets trade mostly with each other, and their summed
position stays flat while each wallet holds. This module measures both, per wash run, from
``observable/trades.csv`` and the true membership in ``labels/wallets.csv``:

  internal      share of the group's volume traded inside the group (1 - leakage, pro-rata as the
                detector sees it), taken from the v8 manifest
  vol_share     the group's share of all traded volume: the internal share expected if its
                counterparties were drawn in proportion to volume
  ind_abs       time average of sum_i |p_i(t)| over the group's wallets (what each wallet holds)
  grp_abs       time average of |sum_i p_i(t)|  (what the group holds)
  cancel        1 - grp_abs / ind_abs: share of the wallets' exposure that cancels inside the group
  grp_abs_max   max over t of |sum_i p_i(t)|

Positions are integrated over [0, T] between clears. This uses the labels: it shows that the
signal exists, not that a detector can find the group without them (that is a detector's job).

Run from the repo root:
  python "capstone codes/detection/v5/group_signal.py" --jobs 15 --data <v8 data root>
"""
import argparse
import os
import sys
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
_CAP = os.path.dirname(os.path.dirname(_HERE))
_ROOT = os.path.dirname(_CAP)
for _p in (_ROOT, _CAP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

from washtrade.v8 import design as D
from washtrade.v8.export import load_labels, load_observable
from washtrade.v8.generate import DEFAULT_OUT as V8_DEFAULT_OUT
from washtrade.v8.generate import dataset_root

DEFAULT_DATA = os.environ.get("WASH_V8_DATA") or V8_DEFAULT_OUT
OUT_NAME = "detection_v5"
SIGN = {"BUY": 1, "SELL": -1}


def position_paths(trades: pd.DataFrame, wallets) -> tuple:
    """(clear times, positions [n_times, n_wallets]) after each clear, for ``wallets``."""
    t = trades[trades["wallet"].isin(wallets)]
    times = np.sort(trades["time"].unique())
    flow = (t.assign(d=t["qty"] * t["side"].map(SIGN))
             .pivot_table(index="time", columns="wallet", values="d", aggfunc="sum")
             .reindex(index=times, columns=list(wallets)).fillna(0.0))
    return times, flow.cumsum().to_numpy()


def group_stats(trades: pd.DataFrame, labels, sim_time: float) -> dict:
    wl = labels["wallets"]
    members = wl.loc[wl["is_wash"].astype(bool), "wallet"]
    members = [w for w in members if w in set(trades["wallet"])]
    out = dict(n_traded=len(members))
    if not members:
        return out
    times, P = position_paths(trades, members)
    dt = np.diff(np.append(times, sim_time)).astype(float)
    dt = np.clip(dt, 0, None)
    span = float(sim_time - times[0]) if sim_time > times[0] else 1.0
    ind = np.abs(P).sum(axis=1)
    grp = np.abs(P.sum(axis=1))
    out.update(ind_abs=float((ind * dt).sum() / span), grp_abs=float((grp * dt).sum() / span),
               grp_abs_max=float(grp.max()))
    out["cancel"] = 1.0 - out["grp_abs"] / out["ind_abs"] if out["ind_abs"] > 0 else np.nan
    # conservation check: the group's net equals minus everyone else's net, at every clear
    _, Q = position_paths(trades, [w for w in trades["wallet"].unique() if w not in set(members)])
    out["conservation_err"] = float(np.abs(P.sum(axis=1) + Q.sum(axis=1)).max())
    return out


def _one(arg):
    run_dir, sim_time = arg
    return group_stats(load_observable(run_dir)["trades"], load_labels(run_dir), sim_time)


def run(sweep, data=DEFAULT_DATA, jobs=None, verbose=True) -> pd.DataFrame:
    root = dataset_root(sweep, out_dir=data)
    man = pd.read_csv(os.path.join(root, "manifest.csv"))
    sim_time = pd.read_csv(os.path.join(root, "design.csv"), usecols=["run_id", "sim_time"])
    man = man.merge(sim_time, on="run_id")
    man = man[man["f_scenario"] != "control"]
    args = [(os.path.join(root, p), float(T)) for p, T in zip(man["path"], man["sim_time"])]
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    if jobs > 1:
        with Pool(jobs) as pool:
            res = pool.map(_one, args, chunksize=16)
    else:
        res = [_one(a) for a in args]
    keep = ["run_id", "cell", "seed", "background"] + [c for c in man.columns if c.startswith("f_")]
    keep += ["leak_prorata", "wash_wallet_volume_share", "hold_mean", "repeat_share_50",
             "rounds_completed_share"]
    df = pd.concat([man[[c for c in keep if c in man.columns]].reset_index(drop=True),
                    pd.DataFrame(res)], axis=1)
    df["internal"] = 1.0 - df["leak_prorata"]
    df["vol_share"] = df["wash_wallet_volume_share"]
    out = os.path.join(root, OUT_NAME)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "group_signal.csv"), index=False)
    if verbose:
        print(f"{sweep}: {len(df)} wash runs, max conservation error {df['conservation_err'].max():g}")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweeps", nargs="+", default=list(D.SWEEPS), choices=list(D.SWEEPS))
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--data", default=DEFAULT_DATA, help="folder holding ds_v8_<sweep>/")
    args = ap.parse_args(argv)
    for sw in args.sweeps:
        run(sw, args.data, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
