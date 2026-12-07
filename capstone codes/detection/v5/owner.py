r"""owner.py -- v4's flags scored against the beneficial-owner label, and the wash-run FPR split.

Detection v4's truth (``is_wash``, from detection v2) calls a pair wash iff both legs are wash
orders. Two wallets of one wash group that fill each other with ordinary (camouflage) orders are
then "honest" volume, although no beneficial ownership changes. v5 adds the owner label:

  * ``is_wash_owner``: buyer and seller are wallets of the same wash group, whatever the order
    type. This is the primary label. It matches the wallet label (a wash wallet is a group member).
    A fill between two different wash groups is not a wash trade under it.

The honest volume under the owner label is split by where it sits in the graph:

  * ``touch``: at least one side is a wash wallet (camouflage fills, interceptions). The network
    step raises these scores; this is the spillover.
  * ``far``: neither side is a wash wallet.

The flags are v4's exactly: same scores, floor 0.5, thresholds at a pooled control FPR of 1%.
Control runs have no wash group, so both labels agree there and the thresholds do not change.
Per (run, method) the counts are kept so that runs can be pooled.

Where the code lives (since 2026-10-18, when detection v2-v4 were rescored with the owner label):
``owner_truth`` is in ``detection.v2.evaluate`` and the owner columns are part of v4's
``score_run``, so v2-v5 share one implementation. This module re-exports ``owner_truth`` and keeps
``ambiguity``.
"""
from detection.v1.pairing import clear_stats
from detection.v2.evaluate import owner_truth  # noqa: F401  (re-export)


def ambiguity(trades) -> float:
    """Share of volume in clears with more than one wallet on both sides (the pairing is pro-rata
    there, exact elsewhere)."""
    return clear_stats(trades)["ambiguous_volume_share"]
