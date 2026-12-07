r"""experiment_v7.py -- run detection v6 over the v7 sweeps (the data detection v3 and v4 were run on).

Run from the repo root:

  python "capstone codes/detection/v6/experiment_v7.py" all  --jobs 10 --data <v7 data root> --sweeps evasive
  python "capstone codes/detection/v6/experiment_v7.py" null --jobs 10 --data <v7 data root>

Same runner as ``experiment.py`` (v8), pointed at the v7 generator's files:

  * pass 1 (``null``): ``detect_v6`` on every control run of v7's ``scenarios`` sweep (its five
    backgrounds, all seeds), as detection v4 did -> ``<data>/detection_v6_null.csv``,
    ``detection_v6_thresholds.csv``, ``detection_v6_backgrounds.csv``;
  * pass 2: every run of a sweep -> ``<data>/ds_v7_<sweep>/detection_v6/results.csv``.

No wallet table is written. Everything else (detector, thresholds, applicability rule, scoring with
the owner label) is v6's, unchanged; only the data loader, the sweep list and the control sweep
differ.
"""
import argparse
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_CAP = os.path.dirname(os.path.dirname(_HERE))
_ROOT = os.path.dirname(_CAP)
for _p in (_ROOT, _CAP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from detection.v6 import experiment as E
from washtrade.v7 import design as D
from washtrade.v7.export import load_labels, load_observable
from washtrade.v7.generate import DEFAULT_OUT as V7_DEFAULT_OUT
from washtrade.v7.generate import dataset_root

# point v6's runner at v7's files (its functions read these module globals at call time)
E.dataset_root = dataset_root
E.load_observable = load_observable
E.load_labels = load_labels
E.NULL_SWEEP = "scenarios"
E.WALLET_SWEEPS = ()

DEFAULT_DATA = os.environ.get("WASH_V7_DATA") or V7_DEFAULT_OUT


def run_all(sweeps=None, jobs=None, data=DEFAULT_DATA, force=False, skip_null=False):
    """Pass 1 (unless ``skip_null``), then every sweep: ``jobs`` shard processes, then merge."""
    sweeps = list(D.SWEEPS) if sweeps is None else list(sweeps)
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    t_all = time.time()
    if not skip_null:
        E.build_null(data, jobs)
    for sw in sweeps:
        t0 = time.time()
        log_dir = os.path.join(E.out_dir(sw, data), "logs")
        os.makedirs(log_dir, exist_ok=True)
        procs = []
        for i in range(jobs):
            fh = open(os.path.join(log_dir, f"shard{i:03d}.log"), "w", encoding="utf-8")
            procs.append((subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "run", "--sweep", sw, "--shard", str(i),
                 "--n-shards", str(jobs), "--data", data] + (["--force"] if force else []),
                stdout=fh, stderr=subprocess.STDOUT), fh))
        codes = []
        for p, fh in procs:
            codes.append(p.wait())
            fh.close()
        if any(codes):
            raise RuntimeError(f"{sw}: {sum(c != 0 for c in codes)} shard(s) failed, see {log_dir}")
        E.merge(sw, data, verbose=False)
        print(f"{sw:10s} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"all sweeps in {(time.time() - t_all) / 60:.1f} min")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("all")
    pa.add_argument("--sweeps", nargs="+", default=None, choices=list(D.SWEEPS))
    pa.add_argument("--skip-null", action="store_true")
    pn = sub.add_parser("null")
    pr = sub.add_parser("run")
    pr.add_argument("--sweep", required=True, choices=list(D.SWEEPS))
    pr.add_argument("--shard", type=int, default=0)
    pr.add_argument("--n-shards", type=int, default=1)
    pm = sub.add_parser("merge")
    pm.add_argument("--sweep", required=True, choices=list(D.SWEEPS))
    for p in (pa, pn):
        p.add_argument("--jobs", type=int, default=None)
    for p in (pa, pn, pr, pm):
        p.add_argument("--data", default=DEFAULT_DATA, help="folder holding ds_v7_<sweep>/")
    for p in (pa, pr):
        p.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if args.cmd == "all":
        run_all(args.sweeps, args.jobs, args.data, args.force, args.skip_null)
    elif args.cmd == "null":
        E.build_null(args.data, args.jobs)
    elif args.cmd == "run":
        E.run_shard(args.sweep, args.shard, args.n_shards, args.data, args.force)
    else:
        E.merge(args.sweep, args.data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
