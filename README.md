# Length, Style, or Substance? Predicting Winning Arguments on r/ChangeMyView

**What makes an argument persuasive on Reddit?** Given an r/ChangeMyView post and two replies, we
predict which reply got more upvotes, comparing TF-IDF + logistic regression, a BiLSTM and
fine-tuned RoBERTa.

![What winning comments on r/ChangeMyView look like next to losing ones](results/figures/readme_what_wins.png)

Winning replies are longer and more often cite numbers or link sources. Do models learn what
makes an argument persuasive, or just these shortcuts?

Team: Alison Ye, Kae Strange, Patrick Zhang, Hang Hang


## Data

- **[SHP](https://huggingface.co/datasets/stanfordnlp/SHP)**, downloaded automatically. We train on
  r/ChangeMyView; the other 17 subreddits are unseen test sets. Pairs need a 2x upvote gap, at most
  5 per post; 10% of train posts form the dev set.
- **[Winning Arguments](https://convokit.cornell.edu/documentation/winning.html)** (Tan et al., 2016):
  reply pairs where one changed the poster's view, to test persuasion rather than popularity.
- **Length-balanced subsets**: the longer reply wins ~70% of the time, so these keep pairs where it
  wins exactly half.

Details: `data/dataset_stats.md`.

Upvotes are not persuasion, so we also test on
[Winning Arguments](https://convokit.cornell.edu/documentation/winning.html) (Tan et al., 2016):
pairs of replies to the same r/ChangeMyView post where one earned a delta (it changed the poster's
view). And since the longer comment wins about 70% of the time, `balance_length` keeps only pairs
where it wins half the time, to test on what the comments say. See
`data/dataset_stats.md`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements.txt
```

## Run (from the repo root)

```bash
python models/tfidf_lr/train.py --test          # TF-IDF + logistic regression
python models/bilstm/train.py --test            # BiLSTM
python models/roberta/train.py --train --test   # RoBERTa (needs a GPU)
python results/report.py                        # latest results of every model
python results/figure_code/report_figures.py    # report figures
python data/report.py                           # data statistics
```

| Flag | What it does |
| --- | --- |
| `--test` | also evaluate on every test set |
| `--analysis` | also measure context sensitivity and interpretability |
| `--quick` | small subset to check the code runs; saves nothing |
| `--train`, `--resume-training` | RoBERTa only: train (or resume) and save to `models/roberta/checkpoint/`; without `--train` it loads that model |

Each run saves its output to `results/logs/<model>.txt` and its charts to `results/figures/`.

## Evaluation

| Set | Tests |
| --- | --- |
| r/ChangeMyView dev / test | model selection / held-out accuracy |
| 17 unseen subreddits | generalization to new topics |
| Winning Arguments | persuasion, not upvotes |

Each set reports accuracy on all, similar-length and length-balanced pairs, against the length
baseline (always pick the longer reply).

## Layout

```
data/      loading, filtering and statistics
models/    one train.py per model
results/   metrics, figures and logs (see results/README.md)
```