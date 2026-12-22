"""Regenerate the README figure with the checked-in prediction and metric tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    forest = predictions[predictions.model == "random-forest"]
    images = pd.read_csv(RESULTS / "image_metrics.csv")
    ink = "#122D43"
    sub = "#435F70"
    mint = "#007C6D"
    grid = "#D4E1E4"
    bg = "#F7FAFA"
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": sub,
            "xtick.color": sub,
            "ytick.color": sub,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
        }
    )
    fig = plt.figure(figsize=(12.2, 5.35), facecolor=bg)
    left = fig.add_axes([0.076, 0.188, 0.33, 0.571], facecolor=bg)
    right = fig.add_axes([0.625, 0.188, 0.317, 0.571], facecolor=bg)
    for x, tag, header, subhead in [
        (
            0.047,
            "01    /    NUTRITION",
            "Random Forest predictions",
            "69 held-out items   ·   Rebuilt model",
        ),
        (
            0.51,
            "02    /    PHOTOGRAPHS",
            "Food classification accuracy",
            "2,182 test images   ·   Original team results",
        ),
    ]:
        fig.text(x, 0.918, tag, color=mint, weight="bold", fontsize=10)
        fig.text(x, 0.844, header, fontsize=17, weight="bold")
        fig.text(x, 0.79, subhead, fontsize=11, color=sub)
    for ax in [left, right]:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="both" if ax is left else "x", color=grid, linewidth=0.7)
    left.plot([0, 1300], [0, 1300], color="#526E87", lw=1.25, ls=(0, (4, 3)))
    left.scatter(
        forest.actual,
        forest.predicted,
        s=39,
        c=mint,
        edgecolors="white",
        linewidths=0.8,
        alpha=0.84,
    )
    ticks = np.arange(0, 1250, 300)
    left.set(xticks=ticks, yticks=ticks, xlim=(0, 1300), ylim=(0, 1300))
    left.set_xlabel("Recorded calories (kcal)", labelpad=9)
    left.set_ylabel("Predicted calories (kcal)", labelpad=6)
    left.text(43, 1150, "R² = 0.981", color=ink, weight="bold", fontsize=12)
    left.text(43, 1030, "MAE = 23.41 kcal", color=sub, fontsize=10)
    y = np.arange(len(images))
    right.barh(y, images.accuracy, height=0.55, color=[mint] + ["#44698B"] * 4)
    right.set_yticks(y, images.model)
    right.set(
        xticks=np.linspace(0, 1, 5), xlim=(0, 1.07), ylim=(len(images) - 0.5, -0.5)
    )
    right.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for yc, v in zip(y, images.accuracy):
        right.text(v + 0.018, yc, f"{v:.2%}", fontsize=10.5, va="center", weight="bold")
    right.set_xlabel("Correct predictions", labelpad=9)
    fig.text(
        0.047,
        0.031,
        "The dashed line marks a perfect calorie prediction.",
        color=sub,
        fontsize=10,
    )
    fig.text(
        0.51,
        0.031,
        "Each classifier selects one of 17 food categories.",
        color=sub,
        fontsize=10,
    )
    fig.savefig(RESULTS / "overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
