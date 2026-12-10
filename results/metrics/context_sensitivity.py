"""
Context sensitivity: does a model use the post, or judge each comment alone?
The same dev pairs are predicted with the post cut to 0, 50, 100 and 200 words, whole,
and swapped for another pair's post. F1 that rises with more post and drops with the wrong one
means the model uses the context; flat F1 means it ignores it.

TF-IDF never reads the post, so its line is flat.
run_report.analysis_report runs it with --analysis.
"""
import numpy as np
import pandas as pd

from results.metrics.accuracy import accuracy

POST_WORDS = (0, 50, 100, 200, None)  # how much of the post each version keeps; None = all of it


def f1(predictions, labels):
    """F1 with "A won" as the positive class, the same number confusion_report prints, but
    returned so it can go in a table."""
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    true_positive = np.sum((predictions == 1) & (labels == 1))
    precision = true_positive / max(np.sum(predictions == 1), 1)
    recall = true_positive / max(np.sum(labels == 1), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-12))


def cut_posts(pairs, post_words):
    """The pairs with each post cut to its first post_words words (0 = no post, None = whole)."""
    if post_words is None:
        return pairs
    return pairs.assign(history=pairs["history"].map(lambda post: " ".join(post.split()[:post_words])))


def shuffle_posts(pairs, seed=0):
    """The pairs with each post swapped for a different one. All pairs of a post get the same
    other post, and no post keeps its own."""
    posts = pairs.drop_duplicates("post_id").set_index("post_id")["history"]
    order = posts.sample(frac=1.0, random_state=seed).index
    other = dict(zip(order, posts.loc[np.roll(order, 1)].to_numpy()))  # each post -> the one before it
    return pairs.assign(history=pairs["post_id"].map(other))


def context_sensitivity(predict_probability, pairs, post_words=POST_WORDS, seed=0):
    """Prints and returns a table, one row per version of the post: F1 and accuracy. The last row
    is the wrong post. predict_probability is a function from pairs to P(A wins)."""
    labels = pairs["labels"].to_numpy()
    versions = [("Whole post" if n is None else f"{n} words", cut_posts(pairs, n)) for n in post_words]
    versions.append(("Wrong post", shuffle_posts(pairs, seed)))

    rows = []
    for name, changed in versions:
        predictions = (predict_probability(changed) >= 0.5).astype(int)
        rows.append({"Post": name, "F1": f1(predictions, labels),
                     "Accuracy": accuracy(predictions, labels)})
    table = pd.DataFrame(rows)

    print("\nContext sensitivity\n===================")
    print(table.to_string(index=False, float_format="%.4f"))
    no_post, whole, wrong = (table.set_index("Post").loc[name, "F1"]
                             for name in ("0 words", "Whole post", "Wrong post"))
    print(f"F1 gained from the post (whole - none): {whole - no_post:+.4f} | "
          f"F1 lost with the wrong post (whole - wrong): {whole - wrong:+.4f}")
    return table