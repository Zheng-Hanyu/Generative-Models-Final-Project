"""Render the 48-prompt concurrency sweep: native AR, native chain, tree."""
import csv
from pathlib import Path

from plot_style import BASELINE, DFLASH, MTP, save_plot, setup_plots


def main():
    report = Path(__file__).resolve().parents[1] / "report" / "tree_drafting"
    with (report / "data" / "throughput-48p.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    plt = setup_plots()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    positions = list(range(len(rows)))
    width = 0.26
    for key, label, color, shift in (
        ("ar", "Native AR", BASELINE, -width),
        ("native_chain", "Native DFlash2 chain", MTP, 0.0),
        ("tree", "Optimized tree", DFLASH, width),
    ):
        values = [float(row[key]) for row in rows]
        bars = ax.bar(
            [p + shift for p in positions], values,
            width=width, label=label, color=color,
        )
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    for p, row in zip(positions, rows):
        ax.text(
            p + width, float(row["tree"]) + 95,
            f'{float(row["tree_speedup_vs_ar"]):.1f}× AR',
            ha="center", va="bottom", fontsize=8.5, color=DFLASH,
        )
    ax.set_xticks(positions, [f'C{row["concurrency"]}' for row in rows])
    ax.set_ylim(0, 1380)
    ax.set_ylabel("Output throughput (tokens/s)")
    ax.set_title("B200 · 48 SpecBench prompts × 128 tokens", loc="left")
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.02))
    save_plot(fig, plt, report, "tree-vs-native-48p")


if __name__ == "__main__":
    main()
