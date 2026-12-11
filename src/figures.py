"""Create the paper's single-column vector figures from aggregate experiment results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
BANDS = ["at_or_below_p95", "above_p95"]
INK = "#19313c"
TEAL = "#087c77"
GRID = "#d5dde0"
GRAY = "#52636a"


def price_gaps(rows):
    """Show observed and predicted median prices for each validation group."""
    fig, ax = plt.subplots(figsize=(3.45, 2.04))
    fig.subplots_adjust(left=.22, right=.98, bottom=.23, top=.93)
    x = np.arange(len(rows))
    width = .32
    observed = ax.bar(x - width / 2, rows["actual_median"], width, color=INK, label="Observed price")
    predicted = ax.bar(x + width / 2, rows["predicted_median"], width, color=TEAL, label="Model estimate")
    for bars in [observed, predicted]:
        labels = [f"{bar.get_height():,.0f}" for bar in bars]
        ax.bar_label(bars, labels=labels, padding=2, fontsize=8.5)
    names = ["Other listings", "High-price listings"]
    ax.set_xticks(x, [f"{name}\n(n = {n:,})" for name, n in zip(names, rows["n"])])
    ax.set_ylabel("Median nightly price\n(listed price units)")
    ax.set_ylim(0, max(rows["actual_median"].max(), rows["predicted_median"].max()) * 1.18)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper left", frameon=False, handlelength=1.0, handletextpad=.4,
              borderpad=.1, labelspacing=.25, fontsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(length=0, pad=3)
    return fig


def peer_gaps(rows):
    """Show the typical price multiple within each validation group."""
    fig, ax = plt.subplots(figsize=(3.45, 1.77))
    fig.subplots_adjust(left=.29, right=.98, bottom=.28, top=.85)
    multiples = rows["median_observed_to_peer_median_ratio"]
    positions = [1, 0]
    bars = ax.barh(positions, multiples, height=.37, color=[GRAY, TEAL])
    ax.bar_label(bars, labels=[f"{value:.2f}×" for value in multiples], padding=4)
    ax.axvline(1, color=INK, linestyle="--", linewidth=.8)
    ax.text(1, 1.03, "1× = same price", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8.5)
    names = ["Other listings", "High-price listings"]
    ax.set_yticks(positions, [f"{name}\n(n = {n:,})" for name, n in zip(names, rows["supported_n"])])
    ax.set_ylim(-.46, 1.46)
    ax.set_xlim(0, max(multiples.max(), 1) * 1.27)
    ax.set_xticks(range(int(ax.get_xlim()[1]) + 1))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}×"))
    ax.set_xlabel("Price relative to similar training listings")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(length=0, pad=3)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "font.size": 8.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })
    for filename, source, draw in [
        ("validation_price_gap.pdf", "tail_gap.csv", price_gaps),
        ("training_peer_gap.pdf", "tail_support.csv", peer_gaps),
    ]:
        data = pd.read_csv(args.results / source)
        validation = data[data["split"] == "validation"].set_index("band").loc[BANDS]
        fig = draw(validation)
        fig.savefig(args.output / filename, facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
