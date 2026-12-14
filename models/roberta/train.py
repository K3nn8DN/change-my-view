"""
Fine-tunes pretrained roberta-base as a comment scorer. The model reads a post and one comment
and gives the comment a single score, the neural version of TF-IDF(A) - TF-IDF(B). A pair is
predicted as labels = 1 (comment A got more upvotes) if score(A) > score(B):

    post + comment A --> RoBERTa --> score(A) -+
                                               +--> sigmoid(score(A) - score(B)) = P(A wins)
    post + comment B --> RoBERTa --> score(B) -+
                      (same weights)

Training minimizes the loss of P(A wins). Each (post, comment) is one sequence of at most 512
tokens; when it is longer, tokens are cut from whichever of the post or comment is longer
(truncation="longest_first"), so a long post does not crowd out the comment. With USE_LENGTH, a
fixed weight * log(1 + words) is added to each score. The settings (AdamW, learning rate, warmup,
batch size, epochs) are the constants below.

The best epoch on dev is saved to checkpoint/, which --test loads. The full training state is
saved after every epoch to resume_checkpoint/, so an interrupted run can be continued.

Run from the repo root (needs a GPU in practice: about 21 minutes on the CUDA GPU we used; the first run
downloads roberta-base, about 500 MB):
    python models/roberta/train.py --train --test   train, then report dev and all test sets
    --train: train on the changemyview training pairs, save the best epoch to checkpoint/
    --resume-training: continue an interrupted --train from resume_checkpoint/ (use the same
        settings, including --quick or not)
    --test: report the dev set and every test set, with the model in checkpoint/ (or the one
        just trained with --train)
    --analysis: also report context sensitivity and interpretability (occlusion)
    --quick: use only a small random subset of the training and dev pairs, to check the code runs

Output: results/logs/roberta.txt and results/figures/roberta_*.png (not with --quick).
"""
import copy
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from sklearn.linear_model import LogisticRegression

sys.path.append(str(Path(__file__).resolve().parents[2]))  # the repo root, so we can import data/
from data.load_data import balance_length, load_training_data, words
from results.metrics.cost import report_cost
from results.metrics.accuracy import accuracy
from results.report import save_output, dev_report, test_report, analysis_report


# Settings, chosen on the dev set
MODEL_NAME = "roberta-base"
MAX_LENGTH = 512        # RoBERTa's limit; longer post + comment texts are cut
BATCH_SIZE = 8          # pairs per step (each pair is two comments for the model)
LEARNING_RATE = 2e-5    # small, because we only nudge the pretrained weights
EPOCHS = 2
WARMUP_FRACTION = 0.1   # the learning rate rises for this fraction of the steps, then falls to 0
SEED = 0
USE_POST = True         # False = score the comment alone, for the context-sensitivity experiment

# Train only on pairs where the longer comment wins half the time, so the model cannot learn
# "longer wins" and has to use the words. False trains on all pairs.
LENGTH_BALANCED = False
USE_LENGTH = True  # add a fixed weight * log(1 + words) to each score

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoint"
# The full training state, saved after every epoch, so --resume-training can continue
RESUME_PATH = Path(__file__).resolve().parent / "resume_checkpoint" / "training_state.pt"
QUICK_PAIRS = 64        # --quick uses this many train pairs and dev pairs


# Setup

def get_device():
    """The fastest device available: a CUDA GPU, Apple's MPS, or the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()

def set_seed(seed):
    """Seeds Python, NumPy and PyTorch, so a run starts the same way every time."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def autocast():
    """Mixed precision, only on CUDA. On other devices this does nothing."""
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda")

def format_time(seconds):
    """Seconds as a short duration: 45s, 30m43s or 1h02m03s."""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


class RoBERTa:
    """roberta-base as a comment scorer: score(post, comment) -> one number. A pair is predicted
    as labels = 1 (comment A wins) if score(A) > score(B)."""

    def __init__(self, source=MODEL_NAME):
        """source is a Hugging Face model name or a directory written by save()."""
        set_seed(SEED)
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        # num_labels=1: one output, used as the comment's score (a new layer on top of RoBERTa)
        self.model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=1).to(DEVICE)

        # A model saved by save() also stores its length weight; a fresh one starts at 0
        weight_file = Path(source) / "length_weight.txt"
        self.length_weight = float(weight_file.read_text()) if weight_file.exists() else 0.0

    def fit_length_weight(self, train):
        """Sets the length weight to that of a logistic regression on log(1 + words) alone,
        so the model starts as good as the length baseline and training learns the text."""
        x = (np.log1p(words(train["human_ref_A"])) - np.log1p(words(train["human_ref_B"]))).to_numpy()
        regression = LogisticRegression(fit_intercept=False).fit(x[:, None], train["labels"])
        self.length_weight = float(regression.coef_[0, 0])
        print(f"Length weight: {self.length_weight:.4f}")

    def encode(self, posts, comments):
        """Turns (post, comment) text pairs into model inputs. The post is the context. If USE_POST
        is False the comment is encoded alone."""
        if USE_POST:
            batch = self.tokenizer(list(posts), list(comments), truncation="longest_first",
                                   max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        else:
            batch = self.tokenizer(list(comments), truncation=True, max_length=MAX_LENGTH,
                                   padding=True, return_tensors="pt")
        return batch.to(DEVICE)

    def score_pairs(self, pairs):
        """(score_A, score_B) tensors for a batch of pairs. Both comments go through the model in
        one batch."""
        posts = list(pairs["history"])
        comments = list(pairs["human_ref_A"]) + list(pairs["human_ref_B"])
        with autocast():
            scores = self.model(**self.encode(posts + posts, comments)).logits.squeeze(-1)

        scores = scores.float()  # back to full precision after mixed precision
        if USE_LENGTH:  # Words in the full comment, even if it was cut
            counts = np.concatenate([words(pairs["human_ref_A"]), words(pairs["human_ref_B"])])
            scores = scores + self.length_weight * torch.tensor(np.log1p(counts), dtype=torch.float, device=DEVICE)
        return scores[:len(pairs)], scores[len(pairs):]

    def fit(self, train, dev, epochs=EPOCHS, resume=False):
        """Fine-tunes on the training pairs. Keeps the weights of the epoch with the best dev
        accuracy (stored in self.best_accuracy) and loads them back into the model. The training
        state is saved to RESUME_PATH after every epoch. If resume is True, the run continues
        from the last saved epoch."""
        steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE  # the last batch may be smaller
        total_steps = epochs * steps_per_epoch
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRACTION * total_steps), total_steps)
        # Scales the loss up for float16 training on CUDA, so small gradients do not round to 0
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
        rng = np.random.default_rng(SEED)
        dev_labels = dev["labels"].to_numpy()

        self.best_accuracy, best_weights = -1.0, None
        start = 0
        if resume:  # continue an interrupted run from the state saved after its last epoch
            start, best_weights = self.load_training_state(len(train), epochs, optimizer, scheduler, scaler, rng)
            print(f"Resuming from epoch {start + 1}/{epochs}")

        for epoch in range(start, epochs):
            epoch_start = time.perf_counter()
            self.model.train()
            order = rng.permutation(len(train))
            total_loss = 0.0
            for step in range(steps_per_epoch):
                batch = train.iloc[order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]]
                score_a, score_b = self.score_pairs(batch)
                labels = torch.tensor(batch["labels"].to_numpy(), dtype=torch.float, device=DEVICE)
                loss = F.binary_cross_entropy_with_logits(score_a - score_b, labels)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)  # so clipping sees the true gradient sizes
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += loss.item()

            dev_accuracy = accuracy(self.predict(dev), dev_labels)
            print(f"Epoch {epoch + 1}/{epochs}: train loss {total_loss / steps_per_epoch:.4f}, "
                  f"dev accuracy {dev_accuracy:.4f}, time {format_time(time.perf_counter() - epoch_start)}")
            if dev_accuracy > self.best_accuracy:
                self.best_accuracy = dev_accuracy
                best_weights = copy.deepcopy({k: v.cpu() for k, v in self.model.state_dict().items()})  # best epoch so far

            self.save_training_state(epoch + 1, len(train), epochs, optimizer, scheduler, scaler, rng,
                                     best_weights)

        self.model.load_state_dict(best_weights)

    def save_training_state(self, epoch, train_pairs, epochs, optimizer, scheduler, scaler, rng, best_weights):
        """Saves everything fit needs to continue after this epoch to RESUME_PATH: the weights,
        the optimizer, scheduler and scaler, the random states, and the best epoch so far."""
        RESUME_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp_path = RESUME_PATH.with_suffix(".tmp")  # write there first, so a kill cannot corrupt the old state
        torch.save({
            "epoch": epoch, "epochs": epochs, "train_pairs": train_pairs,
            "model": self.model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng.bit_generator.state,
            "best_accuracy": self.best_accuracy, "best_weights": best_weights,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, temp_path)
        os.replace(temp_path, RESUME_PATH)

    def load_training_state(self, train_pairs, epochs, optimizer, scheduler, scaler, rng):
        """Loads the state written by save_training_state back into the model, optimizer,
        scheduler, scaler and random states. Returns (number of finished epochs, best weights)."""
        state = torch.load(RESUME_PATH, map_location=DEVICE, weights_only=False)
        if state["train_pairs"] != train_pairs or state["epochs"] != epochs:
            sys.exit(f"The saved state is from a run with {state['train_pairs']} train pairs and "
                     f"{state['epochs']} epochs, not {train_pairs} and {epochs} (was it --quick?)")
        self.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["rng"]
        self.best_accuracy = state["best_accuracy"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        best_weights = {k: v.cpu() for k, v in state["best_weights"].items()}  # map_location moved them
        return state["epoch"], best_weights

    def predict_probability(self, pairs):
        """P(labels = 1), the probability that comment A wins."""
        self.model.eval()
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(pairs), BATCH_SIZE):
                score_a, score_b = self.score_pairs(pairs.iloc[start:start + BATCH_SIZE])
                probabilities.append(torch.sigmoid(score_a - score_b).cpu().numpy())
        return np.concatenate(probabilities)

    def predict(self, pairs):
        """1 if comment A is predicted to win (P(A wins) >= 0.5), else 0."""
        return (self.predict_probability(pairs) >= 0.5).astype(int)

    def save(self, directory):
        """Saves the model and the tokenizer, so they can be loaded again with from_pretrained."""
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

        # So --test without --train loads the same length weight used in training
        (Path(directory) / "length_weight.txt").write_text(str(self.length_weight))



def main():
    """Trains and/or tests RoBERTa and prints its report. The flags are described at the top."""
    quick = "--quick" in sys.argv
    resume = "--resume-training" in sys.argv
    do_train, do_test = "--train" in sys.argv or resume, "--test" in sys.argv  # resuming means training
    if not (do_train or do_test):
        sys.exit("Pass --train, --resume-training, --test, or a combination")
    if resume and not RESUME_PATH.exists():
        sys.exit(f"No training state at {RESUME_PATH}. Run with --train first.")
    if "--quick" not in sys.argv:  # save everything printed from here on to results/logs/roberta.txt
        save_output("roberta")

    # Data: the filtered r/ChangeMyView train and dev pairs (data/load_data.py)
    train, dev = load_training_data(columns_only=True)
    majority_label = int(train["labels"].mean() >= 0.5)  # taken before balancing, so the baseline matches the other models
    if LENGTH_BALANCED:
        train = balance_length(train)
    if quick:  # random subsets, the same every run
        train = train.sample(n=min(QUICK_PAIRS, len(train)), random_state=SEED)
        dev = dev.sample(n=min(QUICK_PAIRS, len(dev)), random_state=SEED)
    print(f"{len(train)} train pairs, {len(dev)} dev pairs, device {DEVICE}")

    # Training, or loading the model a previous --train saved
    if do_train:
        start = time.perf_counter()
        model = RoBERTa()
        if USE_LENGTH:
            model.fit_length_weight(train)
        model.fit(train, dev, epochs=EPOCHS, resume=resume)
        report_cost(time.perf_counter() - start, sum(weight.numel() for weight in model.model.parameters()))
        if not quick:  # a --quick model is not worth keeping
            model.save(CHECKPOINT_DIR)
            print(f"Saved best epoch (dev accuracy {model.best_accuracy:.4f}) to {CHECKPOINT_DIR}")
        RESUME_PATH.unlink(missing_ok=True)  # the run is finished, so there is nothing to resume
    else:
        if not CHECKPOINT_DIR.exists():
            sys.exit(f"No saved model at {CHECKPOINT_DIR}. Run with --train first.")
        model = RoBERTa(CHECKPOINT_DIR)
        print(f"Loaded saved model from {CHECKPOINT_DIR}")

    # Evaluation on dev, shared with the other models (results/report.py)
    dev_report("roberta", model.predict_probability, dev, majority_label, quick="--quick" in sys.argv)

    # The test sets are for the final numbers only: run with --test once the settings are chosen
    if do_test:
        test_report("roberta", model.predict_probability, majority_label, quick="--quick" in sys.argv)

    if "--analysis" in sys.argv:
        analysis_report("roberta", model.predict_probability, dev, sample=100, quick=quick)


if __name__ == "__main__":
    main()
