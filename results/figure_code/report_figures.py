"""
The figures in the final report, rebuilt from files already in the repo, so no model has to be
retrained to draw them:

    Figure 1  report_length_shortcut.png   how often the longer comment wins, by length ratio
              (the table in section 6 of data/dataset_stats.md)
    Figure 2  report_length_balanced.png   length-balanced accuracy of the three models on dev,
              the changemyview test, the 17 unseen subreddits (pooled) and Winning Arguments,
              with 95% confidence intervals (results/logs/<model>.txt)
    Figure 3  report_comparison.png        side by side on the three test sets: accuracy on all
              pairs next to the length baseline (left), and on length-balanced pairs (right)
    Figure 4  report_roc_combined.png      the length-balanced ROC panel of each model's
              <model>_dev.png, side by side (the curves are not redrawn: the logs do not keep
              the models' probabilities, so the panels are cut from the saved charts)

Run from the repo root, after data/report.py and the three training scripts with --test:
    python results/figure_code/report_figures.py
"""
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")  # write the image files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # the repo root, so results/ imports when this runs as a script
from results.metrics.accuracy import margin  # noqa: E402
from results.metrics.generalization import GROUPS, pooled, test_results_from_log  # noqa: E402
from results.report import CHARTS as OUTPUT, DISPLAY_NAMES as MODELS  # noqa: E402
from results.report import block, number, results_by_model  # noqa: E402

STATS = REPO / "data" / "dataset_stats.md"
COLORS = {"tfidf_lr": "#257de0", "bilstm": "#f47230", "roberta": "#00b894"}  # one hue per model
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": "#444444", "ytick.color": "#444444"})


# Reading the numbers: from data/dataset_stats.md, and from the logs with the shared readers in
# results/report.py and results/metrics/generalization.py

LOGS = results_by_model()  # {model: the text of results/logs/<model>.txt}


def length_ratio_table():
    """(length ratio bucket, pairs, % the longer comment wins) per row of section 6 of
    dataset_stats.md."""
    text = STATS.read_text(encoding="utf-8")
    section = text.split("## 6.")[1].split("## 7.")[0]
    rows = re.findall(r"^\|\s*([\d.]+-[\d.]+x|[\d.]+x\+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%", section, re.M)
    return [(bucket, int(pairs), float(win)) for bucket, pairs, win in rows]


def dev_balanced(log):
    """(length-balanced accuracy, pairs) on dev."""
    dev = block(log, "Dev (changemyview)")
    return (float(number(r"Length-balanced accuracy:", dev)),
            int(number(r"Length-balanced accuracy: [\d.]+ \S+ [\d.]+ on", dev)))


def test_results(log):
    """The changemyview test, the 17 unseen subreddits pooled, and Winning Arguments, in that order:
    accuracy and pairs on all pairs and on length-balanced pairs, from the log's generalization
    table, and the length baseline on all pairs, pooled over each group's test sets."""
    table = test_results_from_log(log)
    rows = []
    for group in GROUPS:  # Seen (changemyview), Unseen, Persuasion (Winning Arguments)
        sets = table[group]
        pairs = sum(result["pairs"] for result in sets.values())
        baseline = sum(result["pairs"] * float(number(r"\(length baseline",
                                                      block(log, f"{group} test ({name})")))
                       for name, result in sets.items()) / pairs
        rows.append({"accuracy": pooled(sets), "pairs": pairs, "baseline": baseline,
                     "balanced": pooled(sets, "balanced"),
                     "balanced_pairs": sum(result["balanced_pairs"] for result in sets.values())})
    return rows


def model_results(model):
    """Length-balanced (accuracy, pairs) on dev and the three test groups, in chart order."""
    log = LOGS[model]
    return [dev_balanced(log)] + [(row["balanced"], row["balanced_pairs"]) for row in test_results(log)]


# The figures

def length_shortcut_chart(path):
    """Figure 1: one bar per length-ratio bucket, with a dashed line at chance."""
    rows = length_ratio_table()
    labels = [bucket.replace("-", "–").replace("x", "×") for bucket, _, _ in rows]
    wins = [win for _, _, win in rows]
    figure, axis = plt.subplots(figsize=(6.5, 2.3))
    x = np.arange(len(rows))
    axis.bar(x, wins, width=0.6, color=COLORS["tfidf_lr"], zorder=2)
    axis.axhline(50, ls="--", lw=1, color=MUTED, zorder=1)
    for xi, win in zip(x, wins):
        axis.text(xi, win + 1.2, f"{win:.1f}%", ha="center", va="bottom", color=INK, fontsize=8)
    axis.set_xticks(x, labels)
    axis.set_ylim(40, 92)
    axis.set_ylabel("Longer comment wins (%)")
    axis.set_xlabel("Length of the longer comment relative to the shorter one (training pairs)")
    axis.yaxis.grid(True, color=GRID, zorder=0)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def length_balanced_chart(path):
    """Figure 2: length-balanced accuracy per model and evaluation set, a dot with a 95% interval,
    and a dashed line at 50% (chance, and the length baseline on these pairs)."""
    results = {model: model_results(model) for model in MODELS}
    pair_counts = [pairs for _, pairs in results["tfidf_lr"]]
    sets = ["Dev", "CMV test", "17 unseen subreddits", "Winning Arguments"]
    labels = [f"{name}\n(n={pairs:,})" for name, pairs in zip(sets, pair_counts)]

    figure, axis = plt.subplots(figsize=(6.5, 2.6))
    offsets = dict(zip(MODELS, (-0.2, 0.0, 0.2)))
    for model, name in MODELS.items():
        accuracy = np.array([value for value, _ in results[model]])
        pairs = np.array([n for _, n in results[model]])
        axis.errorbar(np.arange(len(sets)) + offsets[model], accuracy * 100,
                      yerr=margin(accuracy, pairs) * 100, fmt="o", ms=6, color=COLORS[model],
                      elinewidth=1.5, capsize=3, markeredgecolor="white", markeredgewidth=1,
                      label=name, zorder=3)
    axis.axhline(50, ls="--", lw=1, color=MUTED, zorder=1)
    axis.set_xticks(range(len(sets)), labels)
    axis.set_ylabel("Length-balanced accuracy (%)")
    axis.set_ylim(43, 62)
    axis.yaxis.grid(True, color=GRID, zorder=0)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=8.5)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def comparison_chart(path):
    """Figure 3: two panels over the same three test sets. Left, accuracy on all pairs, with the
    length baseline as a grey bar behind each group: a model is useful only above it. Right,
    accuracy on length-balanced pairs, where the baseline is 50% (dashed line). Each model is a
    dot with its 95% interval, in the same colors as Figure 2."""
    sets = ["CMV test", "17 unseen\nsubreddits", "Winning\nArguments"]
    all_pairs, balanced = {}, {}
    for model in MODELS:
        rows = test_results(LOGS[model])
        all_pairs[model] = [(row["accuracy"], row["pairs"], row["baseline"]) for row in rows]
        balanced[model] = [(row["balanced"], row["balanced_pairs"]) for row in rows]
    baselines = [baseline for _, _, baseline in all_pairs["tfidf_lr"]]

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    x = np.arange(len(sets))
    offsets = dict(zip(MODELS, (-0.2, 0.0, 0.2)))

    # Left: all pairs, the length baseline as a light bar behind each group
    left.bar(x, np.array(baselines) * 100, width=0.72, color="#e9e9e9", zorder=1,
             label="Pick the longer comment")
    for xi, value in zip(x, baselines):
        left.text(xi, 55.6, f"longer: {value * 100:.1f}", ha="center", va="bottom",
                  color=MUTED, fontsize=7.5)
    # Right: length-balanced pairs, the baseline is a flat 50%
    right.axhline(50, ls="--", lw=1, color=MUTED, zorder=1)

    for axis, results in ((left, all_pairs), (right, balanced)):
        for model, name in MODELS.items():
            accuracy = np.array([row[0] for row in results[model]])
            pairs = np.array([row[1] for row in results[model]])
            axis.errorbar(x + offsets[model], accuracy * 100, yerr=margin(accuracy, pairs) * 100,
                          fmt="o", ms=5.5, color=COLORS[model], elinewidth=1.4, capsize=2.5,
                          markeredgecolor="white", markeredgewidth=1, label=name, zorder=3)
        axis.set_xticks(x, sets)
        axis.yaxis.grid(True, color=GRID, zorder=0)
        axis.set_axisbelow(True)

    left.set_ylim(55, 76)
    left.set_ylabel("Accuracy (%)")
    left.set_title("All pairs", fontsize=9, color=INK)
    right.set_ylim(43, 62)
    right.set_title("Length-balanced pairs", fontsize=9, color=INK)

    handles, labels = left.get_legend_handles_labels()
    order = [labels.index(MODELS[m]) for m in MODELS] + [labels.index("Pick the longer comment")]
    figure.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, ncol=4,
                  loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(path, dpi=300)
    plt.close(figure)


def roc_panel(model):
    """The right-hand (length-balanced) ROC panel of results/figures/<model>_dev.png, with
    its tick labels, and its small legend blanked out. The panel is found by its frame: the
    columns and rows where long dark lines run."""
    image = Image.open(OUTPUT / f"{model}_dev.png").convert("RGB")
    dark = np.array(image).sum(axis=2) < 150
    columns = [i for i, count in enumerate(dark.sum(axis=0)) if count > 500]
    rows = [i for i, count in enumerate(dark.sum(axis=1)) if count > 500]
    left, right, top, bottom = columns[-4], columns[-1], rows[0], rows[-1]
    width, height = right - left, bottom - top
    ImageDraw.Draw(image).rectangle([left + int(0.52 * width), top + int(0.80 * height),
                                     right - 3, bottom - 3], fill="white")
    return image.crop((left - 56, top - 4, right + 4, bottom + 34))


# The TF-IDF log was saved before the report printed the length-balanced AUC, so its values are
# copied from the legend of tfidf_lr_dev.png. Rerunning models/tfidf_lr/train.py makes this unused.
SAVED_AUC = {"tfidf_lr": (0.545, 0.503)}


def length_balanced_auc(model):
    """(model AUC, length baseline AUC) on the length-balanced dev pairs, from the log."""
    log = LOGS[model]
    value = number(r"Length-balanced ROC AUC:", log)
    if not value:
        return SAVED_AUC[model]
    return float(value), float(number(r"Length-balanced ROC AUC: [\d.]+ \(length baseline", log))


def roc_combined_chart(path):
    """Figure 4: the three models' length-balanced ROC panels side by side, each with its AUC
    and the length baseline's in large type, and one shared legend."""
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))
    for axis, (model, name) in zip(axes, MODELS.items()):
        axis.imshow(roc_panel(model))
        axis.axis("off")
        axis.set_title(name, fontsize=10, fontweight="bold", pad=3)
        model_auc, baseline_auc = length_balanced_auc(model)
        axis.text(0.97, 0.06, f"AUC {model_auc:.3f}\nbaseline {baseline_auc:.3f}",
                  transform=axis.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK)
    handles = [Line2D([], [], color="#1f77b4", lw=2, label="Model"),  # the colors charts.py draws
               Line2D([], [], color="#ff7f0e", lw=2, label="Length baseline"),
               Line2D([], [], color="gray", lw=1.5, ls="--", label="Random guessing")]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
                  bbox_to_anchor=(0.5, -0.01))
    figure.text(0.5, 0.10, "False positive rate (B won, model said A)", ha="center", fontsize=8.5)
    figure.text(0.005, 0.55, "True positive rate", rotation=90, va="center", fontsize=8.5)
    figure.tight_layout(rect=(0.015, 0.12, 1, 0.95), w_pad=0.6)
    figure.savefig(path, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    for name, draw in (("report_length_shortcut.png", length_shortcut_chart),
                       ("report_length_balanced.png", length_balanced_chart),
                       ("report_comparison.png", comparison_chart),
                       ("report_roc_combined.png", roc_combined_chart)):
        draw(OUTPUT / name)
        print(f"Saved {OUTPUT / name}")
