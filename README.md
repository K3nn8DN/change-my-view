# Length, Style, or Substance? Predicting Winning Arguments on r/ChangeMyView

**What makes an argument persuasive on Reddit?** Given an r/ChangeMyView post and two replies, we
predict which reply got more upvotes, comparing TF-IDF + logistic regression, a BiLSTM and
fine-tuned RoBERTa.

![What winning comments on r/ChangeMyView look like next to losing ones](results/figures/readme_what_wins.png)

Winning replies are longer and more often cite numbers or link sources. Do models learn what
makes an argument persuasive, or just these shortcuts?

Team: Alison Ye, Kae Strange, Patrick Zhang, Hang Hang


## Data

Everything is downloaded automatically the first time a script needs it; nothing has to be
placed by hand.

- **[SHP](https://huggingface.co/datasets/stanfordnlp/SHP)** (Ethayarajh et al., 2022). We train on
  r/ChangeMyView; the other 17 subreddits are unseen test sets. Pairs need a 2x upvote gap, at most
  5 per post; 10% of train posts form the dev set.
- **[Winning Arguments](https://convokit.cornell.edu/documentation/winning.html)** (Tan et al., 2016):
  reply pairs where one changed the poster's view, to test persuasion rather than popularity.
  Saved to `data/cache/` (74 MB).
- **Length-balanced subsets**: the longer reply wins ~70% of the time, so these keep pairs where it
  wins exactly half, to test what the comments say rather than how long they are.

Details: `data/dataset_stats.md`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12; on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the data, GloVe and roberta-base (about 2 GB), and NLTK's tokenizer data.
If loading the data prints "You are sending unauthenticated requests to the HF Hub", run
`hf auth login` once (optional; it only speeds up downloads).

## Check that the code runs

Each model on 500 pairs, in a few minutes on a CPU. `--quick` saves nothing.

```bash
python models/tfidf_lr/train.py --quick
python models/bilstm/train.py --quick
python models/roberta/train.py --train --test --quick
```

## Run (from the repo root)

```bash
python models/tfidf_lr/train.py --test          # TF-IDF + logistic regression
python models/bilstm/train.py --test            # BiLSTM (GPU recommended; ~1 h on CPU)
python models/roberta/train.py --train --test   # RoBERTa (needs a GPU; ~25 min on a GPU)
python results/report.py                        # latest results of every model
python results/figure_code/report_figures.py    # report figures
python results/figure_code/extra_figures.py     # extra charts (heatmap, length ratio, cost)
python data/report.py                           # data statistics (loads all 18 subreddits)
```

The last four commands only read saved files (`results/logs/`, `results/figures/`), so they
work without retraining. `python results/report.py <model>` shows one model's results in full.

| Flag | What it does |
| --- | --- |
| `--test` | also evaluate on every test set (only once the settings are final) |
| `--analysis` | also measure context sensitivity and interpretability |
| `--quick` | small subset to check the code runs; saves nothing |
| `--train`, `--resume-training` | RoBERTa only: train (or resume an interrupted run) and save to `models/roberta/checkpoint/`; without `--train` it loads that model |

Each run saves its output to `results/logs/<model>.txt` and its charts to `results/figures/`.

A log is replaced only when the run finishes, so a crashed run never overwrites earlier results.
To reproduce the report's context-sensitivity and word-masking results, add `--analysis` to each
command. Every run is seeded (seed 0): TF-IDF reproduces exactly; the BiLSTM and RoBERTa can
differ slightly between GPU runs (`results/logs/*_rerun.txt` are repeat runs with the same
settings).

## Evaluation

| Set | Tests |
| --- | --- |
| r/ChangeMyView dev / test | model selection / held-out accuracy |
| 17 unseen subreddits | generalization to new topics |
| Winning Arguments | persuasion, not upvotes |

Each set reports accuracy on all, similar-length and length-balanced pairs, against the length
baseline (always pick the longer reply), with 95% confidence margins.

## Layout

```
data/      loading, cleaning, filtering and statistics (load_data.py is shared by all models)
models/    one train.py per model: tfidf_lr/, bilstm/, roberta/
results/   shared metrics, report, figures and logs (see results/README.md)
```