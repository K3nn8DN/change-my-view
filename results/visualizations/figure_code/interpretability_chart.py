"""
Interpretability chart: the words that help and hurt a comment most, as horizontal bars.
"""
import matplotlib
matplotlib.use("Agg")  # write the image file without opening a window
import matplotlib.pyplot as plt
import pandas as pd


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
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Interpretability chart saved to {path}")