"""Render the paper's numerical tables from the experiment's result CSVs."""

import argparse
from pathlib import Path

import pandas as pd


def write_report_tables(results_dir, report_dir):
    """Write table bodies and location-ablation values for the IEEE manuscript."""
    results_dir = Path(results_dir)
    generated = Path(report_dir) / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(results_dir / "metrics.csv").pivot(
        index="model", columns="split", values="mae"
    )

    model_names = {
        "median": "Citywide median",
        "area_room_median": "Neighbourhood and room-type median",
        "ridge": "Ridge regression",
        "boosted": "Boosted trees",
    }
    model_rows = []
    for key, label in model_names.items():
        row = metrics.loc[key]
        model_rows.append(f"{label} & {row['validation']:,.2f} & {row['test']:,.2f}" + r" \\")
    (generated / "model_rows.tex").write_text("\n".join(model_rows) + "\n", encoding="utf-8")

    capacity = pd.read_csv(results_dir / "capacity_errors.csv")
    capacity_rows = []
    for row in capacity.loc[capacity["split"] == "validation"].itertuples(index=False):
        band = row.capacity_band.replace("–", "--")
        percentage = row.median_absolute_percentage_error
        capacity_rows.append(
            f"{band} & {row.n:,} & {row.mae:,.2f} & {percentage:.1f}" + r"\% \\"
        )
    (generated / "capacity_rows.tex").write_text("\n".join(capacity_rows) + "\n", encoding="utf-8")

    full = metrics.at["boosted", "validation"]
    ablated = metrics.at["boosted_no_location", "validation_ablation"]
    increase = ablated - full
    relative_increase = 100 * increase / full
    location_values = [
        rf"\newcommand{{\LocationFullMAE}}{{{full:.2f}}}",
        rf"\newcommand{{\LocationAblatedMAE}}{{{ablated:.2f}}}",
        rf"\newcommand{{\LocationMAEIncrease}}{{{increase:.2f}}}",
        rf"\newcommand{{\LocationRelativeIncrease}}{{{relative_increase:.1f}}}",
    ]
    (generated / "location.tex").write_text("\n".join(location_values) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--report-dir", type=Path, default=Path("report"))
    args = parser.parse_args()
    write_report_tables(args.results_dir, args.report_dir)
