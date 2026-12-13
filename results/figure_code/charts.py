"""
The charts every training run draws, shared by all models: called by results/report.py and saved
to results/figures/.

    roc_chart              <model>_dev.png             ROC curves on dev, next to the length baseline
    generalization_chart   <model>_generalization.png  accuracy on the seen, unseen and persuasion tests
    context_chart          <model>_context.png         F1 as the model sees more of the post
    word_effects_chart     <model>_words.png           the words that help and hurt a comment most
"""
import matplotlib
matplotlib.use("Agg")  # write the image files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.load_data import balance_length
from results.metrics.accuracy import auc, length_scores, margin, roc_points
from results.metrics.generalization import GROUPS, PAIR_COUNT, pooled


def save(figure, path, what):
    """Saves a figure to path, making the folder if needed, and closes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"{what} saved to {path}")


# ROC curves

def plot_roc(axis, curves, title):
    """Draws one ROC curve per (name, labels, scores) in curves on a matplotlib axis."""
    for name, labels, scores in curves:
        false_positive_rate, true_positive_rate = roc_points(labels, scores)
        axis.plot(false_positive_rate, true_positive_rate,
                  label=f"{name} (AUC {auc(labels, scores):.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guessing (AUC 0.500)")
    axis.set_xlabel("False positive rate (B won, model said A)")
    axis.set_ylabel("True positive rate (A won, model said A)")
    axis.set_title(title)
    axis.legend(loc="lower right", fontsize=8)
    axis.set_aspect("equal")

def roc_chart(name, dev, probabilities, path):
    """Saves ROC curves of a model and the length baseline to path, on all dev pairs and on the
    length-balanced ones."""
    labels = dev["labels"].to_numpy()
    baseline_scores = np.asarray(length_scores(dev))
    balanced = dev.index.get_indexer(balance_length(dev).index)  # their positions in dev
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    plot_roc(axes[0], [(name, labels, probabilities), ("Length baseline", labels, baseline_scores)],
             f"All dev pairs ({len(dev)})")
    plot_roc(axes[1], [(name, labels[balanced], probabilities[balanced]),
                       ("Length baseline", labels[balanced], baseline_scores[balanced])],
             f"Length-balanced dev pairs ({len(balanced)}): length cannot help")
    figure.suptitle(f"{name} on r/ChangeMyView dev: which comment got more upvotes?")
    figure.tight_layout()
    print(f"\nLength-balanced ROC AUC: {auc(labels[balanced], probabilities[balanced]):.3f} "
          f"(length baseline {auc(labels[balanced], baseline_scores[balanced]):.3f})")
    save(figure, path, "ROC curves")


# Generalization

GROUP_LABELS = {"Seen": "Seen\n(changemyview)", "Unseen": "Unseen\n(pooled)",
                "Persuasion": "Persuasion\n(Winning Arguments)"}

def generalization_chart(models, path):
    """Saves the bar chart to path. models is {model name: test_results}, with test_results in the
    form generalization_report takes."""
    width = 0.8 / len(models)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, (key, title) in zip(axes, (("accuracy", "All pairs"), ("balanced", "Length-balanced pairs"))):
        for index, (name, test_results) in enumerate(models.items()):
            values, errors = [], []
            for group in GROUPS:
                results = test_results.get(group)
                if results:
                    value = pooled(results, key)
                    pairs = sum(result[PAIR_COUNT[key]] for result in results.values())
                    values.append(value)
                    errors.append(margin(value, pairs))
                else:
                    values.append(np.nan)
                    errors.append(0)
            axis.bar(np.arange(len(GROUPS)) + index * width, values, width,
                     yerr=errors, capsize=3, label=name)
        axis.set_xticks(np.arange(len(GROUPS)) + width * (len(models) - 1) / 2,
                        [GROUP_LABELS[group] for group in GROUPS])
        axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)  # chance
        axis.set_ylim(0.4, 0.8)
        axis.set_title(title)
    axes[0].set_ylabel("accuracy")
    axes[0].legend()
    figure.suptitle("Accuracy on seen vs unseen topics (error bars: 95% margin)")
    figure.tight_layout()
    save(figure, path, "Generalization chart")


# Context sensitivity

def context_chart(models, path):
    """Saves the line chart to path: F1 as the model sees more of the post, with the wrong-post
    F1 as a dashed line. models is {model name: the table context_sensitivity returns}."""
    figure, axis = plt.subplots(figsize=(8, 5))
    for name, table in models.items():
        sweep = table[table["Post"] != "Wrong post"]
        line, = axis.plot(sweep["Post"], sweep["F1"], marker="o", label=name)
        wrong = table.loc[table["Post"] == "Wrong post", "F1"].item()
        axis.axhline(wrong, color=line.get_color(), linestyle="--", linewidth=1,
                     label=f"{name}, wrong post")
    axis.set_xlabel("how much of the post the model sees")
    axis.set_ylabel("F1 (dev)")
    axis.set_title("Context sensitivity: does the model use the post?")
    axis.legend()
    figure.tight_layout()
    save(figure, path, "Context chart")


# Interpretability

def word_effects_chart(name, table, path, count=15):
    """Saves the bar chart to path. table is what print_word_effects returns (most helpful
    first): the top count words that help, then the top count that hurt."""
    shown = table if len(table) <= 2 * count else pd.concat([table.head(count), table.tail(count)])
    shown = shown.iloc[::-1]  # barh draws from the bottom up, so the most helpful ends on top
    colors = ["tab:green" if effect > 0 else "tab:red" for effect in shown["Effect"]]
    figure, axis = plt.subplots(figsize=(8, max(4, 0.3 * len(shown))))
    axis.barh(shown.index, shown["Effect"], color=colors)
    axis.axvline(0, color="gray", linewidth=1)
    axis.set_xlabel("change in the comment's chance of winning when the word is there")
    axis.set_title(f"{name}: words that help (green) and hurt (red) a comment")
    figure.tight_layout()
    save(figure, path, "Interpretability chart")
