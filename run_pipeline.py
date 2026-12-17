# Owners: Hai, Hieu
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = {
    "data": ["retail_demand.data.products", "retail_demand.data.weather", "retail_demand.data.supply_chain", "retail_demand.data.merge"],
    "cleaning": ["retail_demand.data.clean_kaggle", "retail_demand.data.clean_synthetic"],
    "eda": ["retail_demand.eda.kaggle", "retail_demand.eda.realism"],
    "features": ["retail_demand.features"],
    "modeling": ["retail_demand.modeling.backtest", "retail_demand.modeling.intervals", "retail_demand.modeling.classical",
                 "retail_demand.modeling.predict"],
    "inventory": ["retail_demand.inventory"],
    "monitoring": ["retail_demand.monitoring"],
    "app": ["app.build_assets"],
}

OUTPUT_DIRS = ["data/interim", "data/processed", "models", "reports/tables", "reports/monitoring", "app/data"]


def run_stage(name: str) -> None:
    for module in STAGES[name]:
        t0 = time.time()
        print(f"--> {module}", flush=True)
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
        print(f"    done in {time.time() - t0:.0f}s", flush=True)


def fingerprint() -> dict:
    out = {}
    for folder in OUTPUT_DIRS:
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in {".csv", ".parquet", ".json", ".txt"}:
                out[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES)
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    names = list(STAGES)
    if args.only:
        names = [args.only]
    elif args.start:
        names = names[names.index(args.start):]

    for name in names:
        run_stage(name)
    if not args.check:
        return

    first = fingerprint()
    print("\nSecond run for the reproducibility check")
    for name in names:
        run_stage(name)
    second = fingerprint()
    diff = sorted(k for k in first.keys() | second.keys() if first.get(k) != second.get(k))
    if diff:
        print("NOT reproducible:", *diff, sep="\n  ")
        sys.exit(1)
    print(f"Reproducible: {len(first)} output files identical")


if __name__ == "__main__":
    main()
