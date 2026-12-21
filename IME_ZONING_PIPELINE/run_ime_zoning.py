"""CLI for the IME territorial revision experiment."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from zoning.core import Run, verify, check, audit_legacy, SRC
from zoning.data import prepare, estimates, validate_observations
from zoning.exact import exact, oracle_gaps
from zoning.experiments import (
    accounts,
    paired,
    grid,
    sensitivity,
    diagnostic,
    numerical,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path(r"C:\Users\fredy\Downloads\Data_IME")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SRC / "runs",
        help="Parent of new timestamped run",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Small end-to-end diagnostic on real inputs",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--resume", type=Path, help="Resume incomplete directory with identical options"
    )
    group.add_argument(
        "--verify", type=Path, help="Verify all files of a completed run and exit"
    )
    a = parser.parse_args()
    if a.verify:
        print("Verified files:", verify(a.verify))
        return
    check(0 <= a.seed < 2**32, "Seed must be uint32")
    run = Run(a)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            with run.stage("E00"):
                audit_legacy(run)
            with run.stage("E01"):
                gaps = exact(run)
            with run.stage("E02"):
                oracle_gaps(run, gaps)
            with run.stage("E03"):
                d = estimates(prepare(run))
                validate_observations(run, d)
            with run.stage("E04"):
                models, samples = accounts(run, d)
            with run.stage("E05"):
                paired(run, models, samples)
            with run.stage("E06"):
                grid(run, models)
            with run.stage("E07"):
                sensitivity(run, models)
            with run.stage("E08"):
                diagnostic(run, models, samples)
            with run.stage("E09"):
                numerical(run, models)
            with run.stage("REPORT"):
                from zoning.publish import publish

                publish(run, d)
        run.freeze()
        print(f"PASS | {verify(run.dir)} verified files | {run.dir}")
    except BaseException:
        run.log.exception("Aborted, no valid result may be inferred")
        run.close()
        raise


if __name__ == "__main__":
    main()
