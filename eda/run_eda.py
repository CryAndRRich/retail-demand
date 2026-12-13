"""Run the full EDA + realism check in one go.

Real run (when upstream files are in data/):
    python -m eda.run_eda

Dry run with mock upstream data (writes to eda/_dryrun/, never to data/):
    python -m eda.run_eda --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config as C
from . import kaggle_eda, loaders, quality, realism
from . import plotting as P
from .report import write_reports

log = logging.getLogger("eda")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m eda.run_eda",
                                 description="EDA + realism check (Member 4).")
    ap.add_argument("--raw-dir", type=Path, default=C.DEFAULT_RAW_DIR)
    ap.add_argument("--processed-dir", type=Path, default=None,
                    help=f"default {C.DEFAULT_PROCESSED_DIR}")
    ap.add_argument("--synthetic-dir", type=Path, default=None,
                    help=f"default {C.DEFAULT_SYNTHETIC_DIR}")
    ap.add_argument("--figures-dir", type=Path, default=None,
                    help=f"default {C.DEFAULT_FIGURES_DIR} (dry run: eda/_dryrun/figures)")
    ap.add_argument("--report-path", type=Path, default=None,
                    help=f"Markdown report; .json and _checks.csv are written next to it. "
                         f"default {C.DEFAULT_REPORT_PATH} (dry run: eda/_dryrun/)")
    ap.add_argument("--dry-run", "--mock-upstream", dest="dry_run", action="store_true",
                    help="generate mock upstream data and run everything on it")
    ap.add_argument("--mock-dir", type=Path, default=C.DEFAULT_MOCK_DIR)
    ap.add_argument("--mock-stores", type=int, default=40)
    ap.add_argument("--sample-stores", type=int, default=None,
                    help="only use N random stores (seed 42) - faster for testing")
    ap.add_argument("--skip-kaggle", action="store_true", help="skip Part A (Kaggle EDA)")
    ap.add_argument("--strict", action="store_true",
                    help="exit with code 1 if any realism check FAILs")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def _repo_path(path: Path) -> str:
    """Path relative to the repo root (no personal folder names in the report)."""
    path = Path(path).resolve()
    return path.relative_to(C.REPO_ROOT).as_posix() if _inside(path, C.REPO_ROOT) else str(path)


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def resolve_paths(args) -> dict:
    p = {"raw_dir": args.raw_dir}
    if args.dry_run:
        for protected in (C.DEFAULT_SYNTHETIC_DIR, C.DEFAULT_PROCESSED_DIR):
            if _inside(args.mock_dir, protected) or _inside(protected, args.mock_dir):
                sys.exit(f"--mock-dir must not be inside or contain {protected} "
                         "(team data folders are never overwritten)")
        p["synthetic_dir"] = args.mock_dir / "synthetic"
        p["processed_dir"] = args.mock_dir / "processed"
        p["figures_dir"] = args.figures_dir or C.DEFAULT_DRYRUN_OUT / "figures"
        p["report_path"] = args.report_path or C.DEFAULT_DRYRUN_OUT / "REALISM_REPORT.md"
    else:
        p["synthetic_dir"] = args.synthetic_dir or C.DEFAULT_SYNTHETIC_DIR
        p["processed_dir"] = args.processed_dir or C.DEFAULT_PROCESSED_DIR
        p["figures_dir"] = args.figures_dir or C.DEFAULT_FIGURES_DIR
        p["report_path"] = args.report_path or C.DEFAULT_REPORT_PATH
    return {k: Path(v) for k, v in p.items()}


def synthetic_table(up: dict) -> tuple[pd.DataFrame | None, str]:
    """Best available store x category x day table.

    Prefers Member 3's merged file; falls back to Member 2's sales file joined with
    inventory (if any) so checks can start as soon as Member 2 delivers.
    """
    if "sales_synthetic_raw" in up:
        return up["sales_synthetic_raw"], "sales_synthetic_raw"
    if "sales_category_daily" in up:
        df = up["sales_category_daily"]
        if "inventory_daily" in up:
            df = df.merge(up["inventory_daily"].drop(columns=["units_demand"], errors="ignore"),
                          on=["store", "date", "category_id"], how="left")
        return df, "sales_category_daily"
    return None, ""


def run(args) -> int:
    t0 = time.time()
    paths = resolve_paths(args)
    P.apply_style()

    mock_info = None
    if args.dry_run:
        from .mock_data import build_mock
        mock_info = build_mock(paths["raw_dir"], args.mock_dir, args.mock_stores)

    sample = loaders.store_sample(paths["raw_dir"], args.sample_stores)
    raw = loaders.load_raw(paths["raw_dir"], sample)
    reg = P.FigureRegistry(paths["figures_dir"],
                           watermark="MOCK UPSTREAM DATA - DRY RUN" if args.dry_run else None)
    reg.clean_old()

    # --- Data quality: Kaggle --------------------------------------------
    q_frames = []
    qk, extras = quality.check_kaggle(raw)
    q_frames.append(qk)

    # --- Part A: Kaggle EDA ----------------------------------------------
    kaggle_df, kaggle_res = None, None
    if raw.has_train:
        kaggle_df = loaders.kaggle_joined(raw)
        if not args.skip_kaggle:
            kaggle_res = kaggle_eda.run_all(kaggle_df, reg)
            kaggle_res["data_gaps"] = extras.get("train_date_gaps", pd.DataFrame()) \
                .groupby(["gap_start", "gap_end"]).size().rename("stores").reset_index() \
                .to_dict(orient="records")
    else:
        log.warning("train.csv missing: Part A skipped, realism uses frozen benchmarks")

    # --- Part B: upstream data -------------------------------------------
    up = loaders.load_upstream(paths["synthetic_dir"], paths["processed_dir"], sample)
    checks, metrics, injected_cmp = [], {}, None
    reference_source = "–"
    syn, syn_name = synthetic_table(up)
    if syn is None and "sales_clean" not in up:
        log.warning("No synthetic data in %s or %s - Part B skipped. Use --dry-run to test "
                    "with mock data.", paths["synthetic_dir"], paths["processed_dir"])

    weather = up.get("weather_daily")
    if "category_master" in up:
        q_frames.append(quality.check_category_master(up["category_master"]))
    if weather is not None:
        q_frames.append(quality.check_weather(weather))
    if "rossmann_clean" in up:
        q_frames.append(quality.check_rossmann_clean(up["rossmann_clean"]))

    stages = []
    if syn is not None:
        stages.append((syn, syn_name, "raw", True))
    if "sales_clean" in up:
        stages.append((up["sales_clean"], "sales_clean", "clean", syn is None))
    for df, name, stage, make_figs in stages:
        stores = df["store"].unique()
        ref_days = None
        if raw.has_train:
            ref_days = raw.train.loc[raw.train["store"].isin(stores), ["store", "date"]]
        key = ("synthetic/sales_synthetic_raw.parquet" if stage == "raw" else
               "processed/sales_clean.parquet")
        qdf = quality.check_category_table(df, f"{name}.parquet", stage, key, ref_days,
                                           up.get("injected_errors"))
        q_frames.append(qdf)
        if stage == "raw" and name == "sales_synthetic_raw":
            injected_cmp = quality.compare_with_injected(qdf, up.get("injected_errors"))
        ref = realism.kaggle_reference(kaggle_df, stores)
        reference_source = ref["source"]
        prepared = loaders.prepare_category_table(df, raw.store_states, weather)
        suite = realism.RealismSuite(prepared, ref, name, weather)
        checks += suite.run(reg if make_figs else None)
        metrics[name] = suite.metrics

    checks_df = realism.results_frame(checks) if checks else pd.DataFrame(
        columns=["group", "check", "status", "value", "benchmark", "rule", "detail", "dataset"])
    quality_df = pd.concat(q_frames, ignore_index=True)

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "command": "python -m eda.run_eda " + " ".join(shlex.quote(a) for a in sys.argv[1:]),
        "mock": bool(args.dry_run),
        "mock_info": {k: v for k, v in (mock_info or {}).items() if k != "stores"},
        "sample_stores": args.sample_stores,
        "reference_source": reference_source,
        "upstream_files_found": sorted(up),
        **{k: _repo_path(v) for k, v in paths.items()},
    }
    out = write_reports(paths["report_path"], meta, checks_df, quality_df, injected_cmp,
                        metrics, kaggle_res, reg.records)

    n = checks_df["status"].value_counts().to_dict() if len(checks_df) else {}
    log.info("Done in %.0fs: %d figures, realism %s", time.time() - t0, len(reg.records),
             json.dumps(n))
    for k, v in out.items():
        log.info("  %-11s %s", k, v)
    if args.strict and n.get("FAIL", 0):
        return 1
    return 0


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)-7s %(message)s")
    for noisy in ("matplotlib", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
