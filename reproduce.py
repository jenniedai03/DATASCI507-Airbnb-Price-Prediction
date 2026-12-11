"""Run the analysis, independent data audit, paper figures and numerical tables."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to an existing, unmodified listings.csv.gz")
    args = parser.parse_args()
    local_data = args.data.resolve() if args.data else ROOT / "data" / "listings.csv.gz"
    model_args = ["--data", str(local_data)] if args.data else []
    steps = [
        ("experiment.py", model_args),
        ("audit_data.py", ["--data", str(local_data)]),
        ("figures.py", []),
        ("report_tables.py", []),
    ]
    for name, options in steps:
        subprocess.run([sys.executable, str(ROOT / "src" / name), *options], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
