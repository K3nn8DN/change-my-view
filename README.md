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

- **[SHP](https://huggingface.co/datasets/stanfordnlp/SHP)** (Ethayarajh et al., 2022). We train
  on r/ChangeMyView; the other 17 subreddits are unseen test sets. Pairs need a 2x upvote gap, at
  most 5 per post; 10% of train posts form the dev set.
- **[Winning Arguments](https://convokit.cornell.edu/documentation/winning.html)** (Tan et al.,
  2016): pairs of replies to the same r/ChangeMyView post where one earned a delta (it changed the
  poster's view), to test persuasion rather than popularity. Downloaded to `data/cache/` (74 MB).
- **Length-balanced subsets**: the longer reply wins about 70% of the time, so `balance_length`
  keeps pairs where it wins exactly half, to test what the comments say rather than how long
  they are.

Details and statistics: `data/dataset_stats.md`.


## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12; on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run also downloads NLTK's tokenizer data. If loading the data prints "You are sending
unauthenticated requests to the HF Hub", run `hf auth login` once (optional; it only speeds up
downloads).


## Check that the code runs (a few minutes, CPU is fine)

```bash
python models/tfidf_lr/train.py --quick    # each model on 500 pairs; --quick saves nothing
python models/bilstm/train.py --quick
python models/roberta/train.py --train --test --quick   # downloads roberta-base (~500 MB) once
```


## Reproduce the results (from the repo root)

| Step | Command | Time | Writes |
| --- | --- | --- | --- |
| 1 | `python models/tfidf_lr/train.py --test` | ~3 min, CPU | `results/logs/tfidf_lr.txt`, `results/figures/tfidf_lr_*.png` |
| 2 | `python models/bilstm/train.py --test` | ~6 min, GPU (downloads GloVe, 862 MB) | `results/logs/bilstm.txt`, `results/figures/bilstm_*.png` |
| 3 | `python models/roberta/train.py --train --test` | ~21 min, GPU (downloads roberta-base) | `results/logs/roberta.txt`, `results/figures/roberta_*.png`, `models/roberta/checkpoint/` |
| 4 | `python data/report.py` | a few minutes (loads all 18 subreddits) | `data/dataset_stats.md` |
| 5 | `python results/report.py` | seconds | prints one table with every model's main results |
| 6 | `python results/figure_code/report_figures.py` | seconds | the report's figures, `results/figures/report_*.png` |
| 7 | `python results/figure_code/extra_figures.py` | seconds | extra charts (subreddit heatmap, cost vs accuracy) |

Steps 5 to 7 only read the saved logs, so they work without retraining. The times are on a Colab
CUDA GPU; the BiLSTM also runs on a CPU, more slowly. RoBERTa needs a GPU in practice.

| Flag | What it does |
| --- | --- |
| `--test` | also evaluate on every test set (only once the settings are final) |
| `--analysis` | also measure context sensitivity and interpretability (occlusion) |
| `--quick` | small subset to check the code runs; saves nothing |
| `--train`, `--resume-training` | RoBERTa only: train (or resume an interrupted run) and save to `models/roberta/checkpoint/`; without `--train`, `--test` loads that model |

Every run is seeded (seed 0). On a GPU, the BiLSTM's results can still differ slightly between
runs: `results/logs/bilstm_rerun.txt` and `roberta_rerun.txt` are repeat runs with the same
settings.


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
data/       loading, cleaning, filtering and statistics (load_data.py is shared by all models)
models/     one train.py per model: tfidf_lr/, bilstm/, roberta/
results/    shared metrics, report, figures and logs (see results/README.md)
```