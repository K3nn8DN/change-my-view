"""
Context sensitivity chart: F1 as a model sees more of the post, with the wrong-post F1 as a
dashed line.
"""
import matplotlib
matplotlib.use("Agg")  # write the image file without opening a window
import matplotlib.pyplot as plt


def context_chart(models, path):
    """Saves the line chart to path. models is {model name: the table context_sensitivity
    returns}. Several models can share one chart."""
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
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Context chart saved to {path}")