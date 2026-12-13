"""
Charts promised in the project proposal that did not fit in the 4-page report. Like
report_figures.py, they are rebuilt from the logs in results/logs/, so no model is retrained:

    subreddit_heatmap.png        every test set (changemyview, the 17 unseen subreddits, Winning
                                 Arguments) for each model: accuracy above the length baseline on
                                 all pairs (top), and above 50% on length-balanced pairs (bottom)
    length_ratio_accuracy.png    dev accuracy by how much longer the longer comment is, next to
                                 the length baseline (left), and each model minus it (right)
    cost_vs_accuracy.png         length-balanced accuracy on the changemyview test against
                                 training time

Run from the repo root, after the three training scripts with --test:
    python results/figure_code/extra_figures.py
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write the image files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # the repo root, so results/ imports when this runs as a script
from results.figure_code.report_figures import COLORS, GRID, INK, LOGS, MUTED  # noqa: E402
from results.metrics.accuracy import margin  # noqa: E402
from results.metrics.generalization import test_results_from_log  # noqa: E402
from results.report import CHARTS as OUTPUT, DISPLAY_NAMES as MODELS  # noqa: E402
from results.report import block, number  # noqa: E402

BASELINE = "#8c8c8c"  # the length baseline: grey, so it never looks like a fourth model
# Diverging: red below the reference, grey at it, blue above
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#c8323c", "#efefef", "#1f6fc8"])


def log_of(model, needs):
    """The model's log, or its _rerun log when the first lacks the text `needs` (the RoBERTa log
    written by --test alone has no training time)."""
    text = LOGS[model]
    if needs not in text and f"{model}_rerun" in LOGS:
        return LOGS[f"{model}_rerun"]
    return text


def test_sets(log):
    """[(group, set name, results)] in the log's order: changemyview, the unseen subreddits
    (largest length-balanced set first), then Winning Arguments."""
    table = test_results_from_log(log)
    unseen = sorted(table["Unseen"].items(), key=lambda item: -item[1]["balanced_pairs"])
    return ([("Seen", *item) for item in table["Seen"].items()] + [("Unseen", *item) for item in unseen]
            + [("Persuasion", *item) for item in table["Persuasion"].items()])


def set_baseline(log, group, name):
    """The length baseline's accuracy on all pairs of one test set."""
    return float(number(r"\(length baseline", block(log, f"{group} test ({name})")))


def heatmap_chart(path):
    """Two heatmaps with the same columns: gain over the length baseline on all pairs, and gain
    over 50% on length-balanced pairs, in percentage points. Small sets are noisy, so each column
    shows its number of length-balanced pairs."""
    order = test_sets(LOGS["roberta"])
    columns = [name for _, name, _ in order]
    labels = [("CMV" if name == "changemyview" else "WinArgs" if name == "Winning Arguments"
               else name) + f" (n={result['balanced_pairs']:,})"
              for _, name, result in order]
    gains = {"all": [], "balanced": []}
    for model in MODELS:
        log = LOGS[model]
        sets = {name: (group, result) for group, name, result in test_sets(log)}
        gains["all"].append([100 * (sets[c][1]["accuracy"] - set_baseline(log, sets[c][0], c)) for c in columns])
        gains["balanced"].append([100 * (sets[c][1]["balanced"] - 0.5) for c in columns])

    figure, axes = plt.subplots(2, 1, figsize=(10, 4.4))
    titles = {"all": "All pairs: accuracy minus the length baseline (points)",
              "balanced": "Length-balanced pairs: accuracy minus 50% (points)"}
    for axis, key in zip(axes, ("all", "balanced")):
        values = np.array(gains[key])
        limit = max(10, np.ceil(np.abs(values).max()))
        image = axis.imshow(values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            rounded = int(round(value))
            axis.text(col, row, f"{rounded:+d}" if rounded else "0", ha="center", va="center", fontsize=7.5,
                      color="white" if abs(value) > 0.6 * limit else INK)
        axis.set_yticks(range(len(MODELS)), list(MODELS.values()))
        axis.set_xticks(range(len(columns)), labels if key == "balanced" else [], rotation=40, ha="right")
        axis.tick_params(axis="x", labelsize=6.5, length=0)
        axis.tick_params(axis="y", length=0)
        axis.set_title(titles[key], fontsize=9, color=INK, loc="left")
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
        axis.set_yticks(np.arange(len(MODELS) + 1) - 0.5, minor=True)
        axis.grid(which="minor", color="white", linewidth=2)  # a gap between cells
        axis.tick_params(which="minor", length=0)
        bar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.01)
        bar.ax.tick_params(labelsize=7)
        bar.outline.set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def length_ratio_rows(log):
    """[(bucket, pairs, accuracy, baseline)] from the dev table "Accuracy by length ratio"."""
    section = log.split("Accuracy by length ratio")[1]
    return [(bucket, int(pairs), float(accuracy), float(baseline)) for bucket, pairs, accuracy, baseline
            in re.findall(r"^\s*(\S+x\+?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", section, re.M)[:6]]


def length_ratio_chart(path):
    """Left: dev accuracy per length-ratio bucket for each model and the length baseline.
    Right: each model minus the baseline, so the small differences are visible."""
    tables = {model: length_ratio_rows(LOGS[model]) for model in MODELS}
    buckets = [row[0].replace("-", "–").replace("x", "×") for row in tables["tfidf_lr"]]
    pairs = [row[1] for row in tables["tfidf_lr"]]
    baseline = np.array([row[3] for row in tables["tfidf_lr"]]) * 100
    x = np.arange(len(buckets))
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.1))

    left.plot(x, baseline, ls="--", lw=2, color=BASELINE, marker="o", ms=4)
    left.annotate("Length baseline", (x[-1], baseline[-1]), xytext=(6, -10), textcoords="offset points",
                  fontsize=7.5, color=MUTED)
    right.axhline(0, ls="--", lw=1.2, color=BASELINE)
    for model, name in MODELS.items():
        accuracy = np.array([row[2] for row in tables[model]]) * 100
        left.plot(x, accuracy, lw=2, color=COLORS[model], marker="o", ms=4.5, label=name,
                  markeredgecolor="white", markeredgewidth=1)
        gain = accuracy - baseline
        right.plot(x, gain, lw=2, color=COLORS[model], marker="o", ms=4.5, label=name,
                   markeredgecolor="white", markeredgewidth=1)
    labels = [f"{bucket}\nn={n}" for bucket, n in zip(buckets, pairs)]
    for axis in (left, right):
        axis.set_xticks(x, labels, fontsize=7.5)
        axis.yaxis.grid(True, color=GRID)
        axis.set_axisbelow(True)
        axis.set_xlabel("Longer comment relative to the shorter one (dev pairs)", fontsize=8)
    left.set_ylabel("Dev accuracy (%)")
    left.set_title("Accuracy", fontsize=9, color=INK, loc="left")
    right.set_ylabel("Model minus baseline (points)")
    right.set_title("Gain over picking the longer comment", fontsize=9, color=INK, loc="left")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    right.legend(frameon=False, fontsize=8, loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def cost_chart(path):
    """Length-balanced accuracy on the changemyview test (95% interval) against training time,
    on a log scale. Times are as logged, so they depend on each run's hardware."""
    figure, axis = plt.subplots(figsize=(6, 3.0))
    axis.axhline(50, ls="--", lw=1, color=BASELINE, zorder=1)
    axis.text(0.01, 49.4, "length baseline / chance (50%)", transform=axis.get_yaxis_transform(),
              ha="left", va="top", fontsize=7.5, color=MUTED)
    for model, name in MODELS.items():
        log = log_of(model, "Training time")
        seconds = float(number(r"Training time:", log))
        parameters = number(r"parameters:", log.replace(",", ""))
        seen = test_results_from_log(LOGS[model])["Seen"]["changemyview"]
        accuracy, pairs = seen["balanced"], seen["balanced_pairs"]
        axis.errorbar(seconds, accuracy * 100, yerr=margin(np.array([accuracy]), np.array([pairs])) * 100,
                      fmt="o", ms=8, color=COLORS[model], elinewidth=1.5, capsize=3,
                      markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        left_side = model == "tfidf_lr"  # its label goes left, clear of the BiLSTM's interval
        axis.annotate(f"{name}\n{seconds:,.0f} s, {int(parameters) / 1e6:.1f}M params",
                      (seconds, accuracy * 100), xytext=(-10 if left_side else 10, 0),
                      textcoords="offset points", fontsize=7.5, color=INK, va="center",
                      ha="right" if left_side else "left")
    axis.set_xscale("log")
    axis.set_xlim(15, 6000)
    axis.set_xticks([30, 100, 300, 1000, 3000], ["30", "100", "300", "1,000", "3,000"])
    axis.set_ylim(40, 68)
    axis.set_xlabel("Training time (s, log scale; as logged, hardware differs)", fontsize=8)
    axis.set_ylabel("Length-balanced accuracy,\nCMV test (%)", fontsize=8)
    axis.yaxis.grid(True, color=GRID, zorder=0)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    for name, draw in (("subreddit_heatmap.png", heatmap_chart),
                       ("length_ratio_accuracy.png", length_ratio_chart),
                       ("cost_vs_accuracy.png", cost_chart)):
        draw(OUTPUT / name)
        print(f"Saved {OUTPUT / name}")
