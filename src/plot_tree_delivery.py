"""Plot final B200 throughput from the published hot-run request records."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


def main():
    report = Path(__file__).resolve().parents[1] / "report/tree_drafting"
    requests = defaultdict(list)
    with (report / "paired-hot-runs.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            requests[int(row["concurrency"]), row["method"]].append(row)
    throughput = {}
    for key, rows in requests.items():
        seconds, = {float(row["run_seconds"]) for row in rows}
        throughput[key] = sum(int(row["output_tokens"]) for row in rows) / seconds

    methods = [
        ("ar", "vLLM AR", "#64748b"),
        ("chain", "vLLM chain8", "#2563eb"),
        ("tree", "Optimized tree", "#047857"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.75), width_ratios=(1, 2.45))
    for ax, levels, title, top in zip(
        axes, [(1,), (16, 20, 24)], ["Single request", "Closed-loop batching"], [650, 5000]
    ):
        for index, (method, label, color) in enumerate(methods):
            positions = [i + (index - 1) * 0.25 for i in range(len(levels))]
            values = [throughput[level, method] for level in levels]
            bars = ax.bar(positions, values, width=0.21, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=4, fontsize=9)
        ax.set(xticks=range(len(levels)), xticklabels=[f"C{c}" for c in levels], ylim=(0, top))
        if len(levels) == 1:
            ax.set_xlim(-0.54, 0.54)
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.set_ylabel("Output tokens / second")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle("DFlash2 decoding throughput on a single NVIDIA B200", fontsize=16, y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False)
    fig.text(0.5, 0.035, "SpecPilot dev prompts · hot round · CUDA Graph enabled for native baselines",
             fontsize=9, color="#475569", ha="center")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.77, bottom=0.15, wspace=0.42)
    fig.savefig(report / "throughput-b200.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
