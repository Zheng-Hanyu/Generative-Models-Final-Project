"""Render the historical matched-workload tree versus native chain benchmark."""
import csv
from pathlib import Path

from plot_style import BASELINE, DFLASH, save_plot, setup_plots


def main():
    report = Path(__file__).resolve().parents[1] / "report" / "tree_drafting"
    with (report / "data" / "chain-comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    plt = setup_plots()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    positions = list(range(len(rows)))
    for key, label, color, shift in (
        ("chain", "Native speculative decoding (chain)", BASELINE, -0.18),
        ("optimized_tree", "Optimized tree (historical)", DFLASH, 0.18),
    ):
        bars = ax.barh(
            [p + shift for p in positions],
            [float(row[key]) for row in rows],
            height=0.34, label=label, color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_yticks(positions, [row["method"] for row in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 145), xlabel="End-to-end output throughput (tokens/s)")
    ax.set_title("B200 · C1 · 4 SpecBench prompts × 64 tokens", loc="left")
    ax.grid(axis="x")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    save_plot(fig, plt, report, "tree-vs-native-chain")


if __name__ == "__main__":
    main()
