"""Generate the MOTH-50 paper figures from retained run artifacts.

    uv run --with matplotlib python paper/figures/make_figures.py

Every value is transcribed from a named result file or report; no figure
re-runs a model. The script writes vector PDFs into paper/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INK = "#1f2933"
GREY = "#9aa5b1"
ACCENT = "#2f6f8f"
ACCENT2 = "#c26b3a"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    }
)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig_lineage() -> None:
    labels = ["Moth-20\n0.8.1", "E-005", "E-011 s0", "E-011 s1", "E-023 s0", "E-023 s1"]
    wer = [23.0170, 17.5565, 15.8584, 15.7945, 14.3274, 14.3881]
    colors = [GREY, GREY, ACCENT2, ACCENT2, ACCENT, ACCENT]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    bars = ax.bar(labels, wer, color=colors, width=0.62)
    for bar, value in zip(bars, wer):
        ax.text(
            bar.get_x() + bar.get_width() / 2, value + 0.25, f"{value:.2f}", ha="center", fontsize=7
        )
    ax.set_ylabel("dev-macro WER (%)")
    ax.set_ylim(0, 26)
    ax.set_title("Accepted acoustic lineage (gate readout)", fontsize=8)
    save(fig, "fig_lineage")


def fig_speakers() -> None:
    speakers = ["S1", "S2", "S3"]
    wer = [10.0602, 13.4666, 13.3731]
    eta = [81.1940, 77.6204, 75.7746]
    x = np.arange(len(speakers))
    width = 0.36
    fig, ax = plt.subplots(figsize=(4.0, 2.3))
    b1 = ax.bar(x - width / 2, wer, width, color=ACCENT, label="WER")
    b2 = ax.bar(x + width / 2, eta, width, color=ACCENT2, label="ETA")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{bar.get_height():.1f}",
                ha="center",
                fontsize=6.5,
            )
    ax.set_xticks(x, speakers)
    ax.set_ylim(0, 95)
    ax.set_ylabel("percent")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("T-600 by speaker (declared repeated read)", fontsize=8)
    save(fig, "fig_speakers")


def fig_categories() -> None:
    cats = ["single_word", "phrase", "brand", "acronym", "italianized", "switch", "control_en"]
    eta = [73.33, 60.28, 87.25, 85.00, 96.25, 79.27, 85.42]
    wer = [13.26, 18.86, 7.36, 10.98, 3.75, 16.01, 15.97]
    y = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.barh(y + 0.18, wer, 0.34, color=ACCENT, label="WER")
    ax.barh(y - 0.18, eta, 0.34, color=ACCENT2, label="ETA")
    ax.set_yticks(y, cats)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("percent")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.set_title("T-600 by category", fontsize=8)
    save(fig, "fig_categories")


def fig_package() -> None:
    parts = [
        ("INT8 graph", 40_039_997),
        ("E-034c LM", 7_787_184),
        ("Silero VAD", 1_289_603),
        ("mel + vocab + config + NOTICE", 64_320 + 17_193 + 1_359 + 4_441),
    ]
    labels = [p[0] for p in parts]
    values = [p[1] / 1e6 for p in parts]
    fig, ax = plt.subplots(figsize=(4.6, 1.7))
    left = 0.0
    colors = [ACCENT, ACCENT2, "#6b8f71", GREY]
    for label, value, color in zip(labels, values, colors):
        ax.barh([0], [value], left=left, color=color, edgecolor="white", height=0.5)
        if value > 1.0:
            ax.text(
                left + value / 2,
                0,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=7,
            )
        left += value
    ax.set_xlim(0, 50)
    ax.set_yticks([])
    ax.set_xlabel("MB (decimal); ceiling 50.0")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(
        handles,
        labels,
        frameon=False,
        ncol=2,
        fontsize=6.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.55),
    )
    ax.set_title("Release package (49,204,097 B)", fontsize=8)
    save(fig, "fig_package")


def fig_browser() -> None:
    labels = ["5 s\n1 thread", "10 s\n1 thread", "20 s\n1 thread", "smoke\n4 threads"]
    rtfx = [10.93, 19.74, 21.17, 28.48]
    fig, ax = plt.subplots(figsize=(4.0, 2.2))
    bars = ax.bar(labels, rtfx, color=[ACCENT2] * 3 + [ACCENT], width=0.6)
    for bar, value in zip(bars, rtfx):
        ax.text(
            bar.get_x() + bar.get_width() / 2, value + 0.5, f"{value:.2f}x", ha="center", fontsize=7
        )
    ax.axhline(8, color=GREY, linestyle="--", linewidth=1)
    ax.text(3.35, 8.4, "gate 8x", color=GREY, fontsize=6.5, ha="right")
    ax.set_ylabel("RTFx")
    ax.set_ylim(0, 33)
    ax.set_title("Browser throughput (WASM, Apple M5)", fontsize=8)
    save(fig, "fig_browser")


def fig_training() -> None:
    steps = []
    for step in range(4000, 40001, 4000):
        path = ROOT / f"runs/E-023/r1-s0/dev-{step:07d}.json"
        if path.is_file():
            steps.append((step, json.loads(path.read_text())["wer"] * 100))
    if not steps:
        print("no training curve")
        return
    x, y = zip(*steps)
    fig, ax = plt.subplots(figsize=(4.0, 2.2))
    ax.plot(x, y, marker="o", markersize=3, color=ACCENT, linewidth=1.6)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("greedy dev WER (%)")
    ax.set_title("E-023 R1 seed 0, monitoring curve", fontsize=8)
    ax.grid(axis="y", color=GREY, linewidth=0.4, alpha=0.5)
    save(fig, "fig_training")


if __name__ == "__main__":
    fig_lineage()
    fig_speakers()
    fig_categories()
    fig_package()
    fig_browser()
    fig_training()
