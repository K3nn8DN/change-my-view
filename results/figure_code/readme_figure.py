"""
The figure at the top of the README: what winning comments on r/ChangeMyView look like next to
losing ones, on traits anyone can see without a model (a link, a number, a question, a quote of
the post, addressing the original poster, length). It shows why the task is interesting: winners
differ in style, so a model could learn those shortcuts instead of what makes an argument
persuasive. No model results are used.

Run from the repo root (loads the training pairs, like the training scripts):
    python results/figure_code/readme_figure.py   -> results/figures/readme_what_wins.png
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write the image file without opening a window
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # the repo root, so data/ imports when this runs as a script
from data.load_data import load_training_data  # noqa: E402

OUTPUT = REPO / "results" / "figures" / "readme_what_wins.png"
WINNER, LOSER, INK, MUTED, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e5e5e5"

# Trait -> a test on one comment's text. Reddit quotes start a line with ">" (or "&gt;" in HTML).
TRAITS = {
    "Links a source": lambda text: bool(re.search(r"https?://|www\.", text)),
    "Cites a number": lambda text: bool(re.search(r"\d", text)),
    "Quotes the post": lambda text: bool(re.search(r"(^|\n)\s*(>|&gt;)", text)),
    "Addresses the poster (\"OP\")": lambda text: bool(re.search(r"\bOP\b", text)),
    "Asks a question": lambda text: "?" in text,
    "Over 100 words": lambda text: len(text.split()) > 100,
}


def winners_and_losers(pairs):
    """The winning and the losing comment of every pair (labels = 1: comment A won)."""
    a_won = pairs["labels"].to_numpy() == 1
    a, b = pairs["human_ref_A"].to_numpy(), pairs["human_ref_B"].to_numpy()
    return np.where(a_won, a, b), np.where(a_won, b, a)


def trait_shares(pairs):
    """{trait: (% of winners with it, % of losers with it)}."""
    winners, losers = winners_and_losers(pairs)
    return {trait: (100 * np.mean([test(text) for text in winners]),
                    100 * np.mean([test(text) for text in losers]))
            for trait, test in TRAITS.items()}


def what_wins_chart(pairs, path):
    """Two bars per trait, winners next to losers, sorted by how much more often winners have it."""
    shares = sorted(trait_shares(pairs).items(), key=lambda item: item[1][0] - item[1][1])
    names = [name for name, _ in shares]
    win = np.array([w for _, (w, _) in shares])
    lose = np.array([l for _, (_, l) in shares])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    figure, axis = plt.subplots(figsize=(7.0, 3.4))
    y = np.arange(len(names))
    height = 0.36
    axis.barh(y + height / 2, win, height, color=WINNER, label="Winning comment", zorder=2)
    axis.barh(y - height / 2, lose, height, color=LOSER, label="Losing comment", zorder=2)
    for yi, w, l in zip(y, win, lose):
        axis.text(w + 0.8, yi + height / 2, f"{w:.0f}%", va="center", fontsize=8, color=INK)
        axis.text(l + 0.8, yi - height / 2, f"{l:.0f}%", va="center", fontsize=8, color=MUTED)
    axis.set_yticks(y, names)
    axis.set_xlim(0, max(win.max(), lose.max()) * 1.15)
    axis.set_xlabel("Share of comments (%)")
    axis.xaxis.grid(True, color=GRID, zorder=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.text(0.012, 0.965, "What do winning comments on r/ChangeMyView look like?",
                fontsize=11, fontweight="bold", color=INK, va="top")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=2, fontsize=8.5, loc="upper left",
                  bbox_to_anchor=(0.005, 0.90))
    figure.text(0.012, 0.005, f"{len(pairs):,} training pairs from SHP; the winner got at least twice "
                f"the loser's upvotes", fontsize=7.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.03, 1, 0.82))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)
    for name, w, l in zip(names[::-1], win[::-1], lose[::-1]):
        print(f"    {name:<30} winners {w:5.1f}%   losers {l:5.1f}%")
    print(f"Saved {path}")


if __name__ == "__main__":
    train, _ = load_training_data(columns_only=True)
    what_wins_chart(train, OUTPUT)
