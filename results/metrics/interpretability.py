"""
Interpretability by occlusion, shared by all models: hide a word in a comment and measure how
much its chance of winning drops, averaged over a sample of dev pairs. This gives the BiLSTM
and RoBERTa a word list like top_words. Words are replaced by MASK, not deleted.
"""
import re

import numpy as np
import pandas as pd
from nltk.corpus import stopwords

import nltk
from data.load_data import tokenize

try:  # NLTK's stop word list, downloaded only if missing, like in the training scripts
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

MASK = "qqqq"  # a made-up word no model knows: TF-IDF ignores it, the BiLSTM reads it as <UNK>
STOP_WORDS = set(stopwords.words("english"))  # left out, as in TF-IDF's word list


def content_words(text):
    """The distinct words of a text worth testing: letters only, no stop words."""
    return sorted({token for token in tokenize(text) if token.isalpha() and token not in STOP_WORDS})


def hide(text, word):
    """The text with every use of word (in any case) replaced by MASK."""
    return re.sub(rf"\b{re.escape(word)}\b", MASK, text, flags=re.IGNORECASE)


def word_effects(predict_probability, pairs, sample=200, seed=0):
    """One row per (comment, word) in a sample of pairs: effect = how much hiding the word
    lowers the model's probability that its comment wins. sample = pairs to use (None = all)."""
    if sample is not None and sample < len(pairs):
        pairs = pairs.sample(n=sample, random_state=seed)
    pairs = pairs.reset_index(drop=True)
    p_a = predict_probability(pairs)  # P(A wins), nothing hidden

    rows, hidden = [], []  # rows: which pair, comment and word; hidden: that pair with the word hidden
    for i, pair in pairs.iterrows():
        for side in ("human_ref_A", "human_ref_B"):
            for word in content_words(pair[side]):
                changed = pair.to_dict()
                changed[side] = hide(pair[side], word)
                hidden.append(changed)
                rows.append({"pair": i, "side": side, "word": word})
    if not hidden:
        return pd.DataFrame(columns=["pair", "side", "word", "effect"])
    p_hidden = predict_probability(pd.DataFrame(hidden))  # all hidden versions in one call

    effects = pd.DataFrame(rows)
    before = p_a[effects["pair"].to_numpy()]
    # Comment A's chance of winning is P(A wins), comment B's is 1 - P(A wins)
    is_a = (effects["side"] == "human_ref_A").to_numpy()
    effects["effect"] = np.where(is_a, before - p_hidden, p_hidden - before)
    return effects


def print_word_effects(effects, count=15, min_comments=10):
    """Prints the words that help and hurt most, like top_words, and returns one row per word
    (average effect and how many comments it was in), most helpful first. Only words in at
    least min_comments of the sampled comments, so one odd comment cannot top the list."""
    table = (effects.groupby("word")["effect"].agg(["mean", "count"])
                    .rename(columns={"mean": "Effect", "count": "Comments"}))
    table = table[table["Comments"] >= min_comments].sort_values("Effect", ascending=False)

    print("\nInterpretability (occlusion)\n============================")
    # How much single words move the model at all: near 0 means it barely reads individual words
    print(f"Average size of a word's effect: {effects['effect'].abs().mean():.4f} "
          f"({len(effects)} words hidden in {effects.groupby(['pair', 'side']).ngroups} comments)")
    print(f"\nTop {count} words that help a comment win (hiding them lowers its chance):")
    for word, row in table.head(count).iterrows():
        print(f"    {word}: {row['Effect']:+.4f} (in {int(row['Comments'])} comments)")
    print(f"\nTop {count} words that hurt a comment (hiding them raises its chance):")
    for word, row in table.tail(count).iloc[::-1].iterrows():
        print(f"    {word}: {row['Effect']:+.4f} (in {int(row['Comments'])} comments)")
    return table