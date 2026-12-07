r"""fusion.py -- v6's channel and method lists on v4's machinery, plus where the cluster channel applies.

The cluster channel joins v4's seven channels under v4's rules, unchanged: control-run tail
probability u_k, floor 0.5 (pre-declared in v4: a score only counts once it reaches 0.5), max-
evidence fusion, exact thresholds at a pooled control FPR of 1% (0.1% and 5% as sensitivity),
floors 0, 0.3 and 0.7 as sensitivity.

Methods: every v4 method, the cluster channel alone at each resolution, and

  * ``v6``     = v4's seven channels + ``cluster`` (resolution 1): the main detector;
  * ``v6_r2``  = v4's seven channels + ``cluster_r2``  (resolution 2, sensitivity).

**Applicability.** The cluster channel is used in a background only if its control runs mix: mean
modularity of the resolution-1 partitions of the control runs below MAX_CONTROL_MODULARITY (see
cluster.py, 4.). Elsewhere every cluster score is replaced by 0 before scoring, so it never reaches
the floor: the cluster methods flag nothing and ``v6`` equals ``v4`` exactly. The rule uses only
control runs, no labels.

**Run gate** (added 2026-12-04, after running v6 on the v7 sweeps). The background rule cannot see
one run's wash share, and the channel's premise also fails *within* a mixing background when the
group carries most of a run's volume: the honest wallets then form the smaller closed block and
are flagged (v7: active_thin wash runs and block-executed Q_hi = 8 rounds in active, FPR in wash
runs 55-92%). Two closed blocks are symmetric on the graph; what is not symmetric is the volume an
honest market of this background produces, which the control runs give. For a run with total pair
volume T,

    w_hat = 1 - H / T,      H = mean pair volume of the background's control runs

estimates the share of the run's volume that honest trading alone would not produce. If
w_hat > MAX_WASH_SHARE = 0.5 (the premise "the group is a minority", not tuned), every cluster
score of the run is set to 0, as in a background where the channel is off: v6's fused score of
that run equals v4's (v6's threshold, calibrated with the channel on, can be a little higher than
v4's, so v6 can flag slightly less). No control run reaches it (control volume never exceeds twice its mean), so the
thresholds are unchanged.
"""
import numpy as np
import pandas as pd

from detection.v4.detector import CHANNELS
from detection.v4.fusion import FUSIONS as V4_FUSIONS
from detection.v4.fusion import MAIN_FLOOR
from detection.v4.fusion import SINGLE as V4_SINGLE
from detection.v4.fusion import Null as _Null

from .cluster import MAX_CONTROL_MODULARITY, RESOLUTIONS, channel_name

CLUSTER = [channel_name(r) for r in RESOLUTIONS]
MODULARITY = f"modularity_{channel_name(1.0)}"      # run-level column carried by the control pairs
SINGLE = V4_SINGLE + CLUSTER
FUSIONS = dict(V4_FUSIONS)
FUSIONS["v6"] = list(CHANNELS) + [channel_name(1.0)]
FUSIONS["v6_r2"] = list(CHANNELS) + [channel_name(2.0)]
METHODS = SINGLE + list(FUSIONS)
MAX_WASH_SHARE = 0.5


def applicability(control: pd.DataFrame) -> pd.DataFrame:
    """Per background: mean control modularity (one value per control run) and whether the
    cluster channel is used."""
    runs = control.drop_duplicates("run_id")
    out = runs.groupby("background")[MODULARITY].agg(["mean", "size"]).rename(
        columns={"mean": "control_modularity", "size": "n_control_runs"})
    out["cluster_enabled"] = out["control_modularity"] < MAX_CONTROL_MODULARITY
    return out.reset_index()


class Null(_Null):
    """v4's Null over v6's channels and fusions, with the cluster channel switched off where the
    control runs do not mix."""

    def __init__(self, control: pd.DataFrame, run_gate=True):
        super().__init__(control, singles=SINGLE, fusions=FUSIONS)
        app = applicability(control)
        self.enabled = dict(zip(app["background"], app["cluster_enabled"]))
        n_runs = control.groupby("background")["run_id"].nunique()
        self.honest_volume = {bg: self.total[bg] / n_runs[bg] for bg in self.total}
        self.run_gate = run_gate

    def est_wash_share(self, bg, pairs: pd.DataFrame) -> np.ndarray:
        """w_hat per row of ``pairs``: from its run's total pair volume (grouped by ``run_id``
        when present, else the whole frame is one run)."""
        q = pairs["qty"].astype(float)
        tot = q.groupby(pairs["run_id"]).transform("sum") if "run_id" in pairs else q.sum()
        return 1.0 - self.honest_volume[bg] / np.asarray(tot, dtype=float)

    def gate(self, bg, pairs: pd.DataFrame) -> pd.DataFrame:
        on = np.full(len(pairs), bool(self.enabled.get(bg, False)))
        if self.run_gate and on.any():
            on &= self.est_wash_share(bg, pairs) <= MAX_WASH_SHARE
        if on.all():
            return pairs
        off = {c: np.where(np.isnan(pairs[c].to_numpy(float)) | on, pairs[c].to_numpy(float), 0.0)
               for c in CLUSTER}
        return pairs.assign(**off)

    def fused(self, bg, pairs, channels, floor=MAIN_FLOOR):
        return super().fused(bg, self.gate(bg, pairs), channels, floor)

    def method_scores(self, bg, pairs, floor=MAIN_FLOOR):
        return super().method_scores(bg, self.gate(bg, pairs), floor)
