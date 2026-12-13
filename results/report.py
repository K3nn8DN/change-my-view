"""
The report of a training run, in one place: what every model prints after training, the copy of
it kept in results/logs/<model>.txt, and a way to show those saved results again. The
calculations are in results/metrics/, the charts in results/figure_code/ (saved to results/figures/).

Use it in a training script, with the model's name:
    from results.report import save_output, dev_report, test_report, analysis_report
    save_output("roberta")  # everything printed from here on also goes to results/logs/roberta.txt
    dev_report("roberta", model.predict_probability, dev, majority_label, quick=quick)
    test_report("roberta", model.predict_probability, majority_label, quick=quick)

Show the saved results:
    python results/report.py          one table with the main results of every model
    python results/report.py bilstm   the bilstm results in full
"""
import atexit
import re
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent  # the results/ folder
LOGS = RESULTS / "logs"                    # one text file per model
CHARTS = RESULTS / "figures"               # <model>_dev.png, <model>_generalization.png, ...
sys.path.insert(0, str(RESULTS.parent))    # the repo root, so this file also runs as a script

from data.load_data import (TRAIN_SUBREDDITS, UNSEEN_SUBREDDITS, load_test_sets,  # noqa: E402
                            load_winning_args)
from results.figure_code.charts import (context_chart, generalization_chart, roc_chart,  # noqa: E402
                                        word_effects_chart)
from results.metrics.accuracy import accuracy_by_length_ratio, auc, confusion_report, evaluate  # noqa: E402
from results.metrics.context_sensitivity import context_sensitivity  # noqa: E402
from results.metrics.generalization import generalization_report  # noqa: E402
from results.metrics.interpretability import print_word_effects, word_effects  # noqa: E402

# A pair is predicted "A wins" when P(A wins) >= this. 0.5 is where swapping A and B flips the
# prediction. The models' own predict() also uses 0.5 to pick the best epoch, so if you change
# this, change that too.
THRESHOLD = 0.5
# Model name (as in save_output) -> the name shown in charts
DISPLAY_NAMES = {"tfidf_lr": "TF-IDF + LR", "bilstm": "BiLSTM", "roberta": "RoBERTa"}


# Saving a run's output to results/logs/<model>.txt

class Tee:
    """Sends everything printed both to the terminal and to a file, like the tee command."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.terminal, self.file = sys.stdout, open(path, "w")

    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def __getattr__(self, name):  # anything else, such as isatty(), behaves like the terminal
        return getattr(self.terminal, name)


def save_output(model):
    """From now on, everything printed also goes to results/logs/<model>.txt. It is written to a
    temporary file first, which replaces the model's file only when the run finishes: if it stops
    early (an error, or Ctrl+C), the previous file stays as it was. Warnings and progress bars are
    not saved, because they are not printed to the same place."""
    path = LOGS / f"{model}.txt"
    temporary = path.with_name(f"{model}.running.txt")
    tee = Tee(temporary)
    sys.stdout = tee

    # A run that ends with an error, Ctrl+C or sys.exit("...") did not finish
    finished = [True]
    show_error, leave = sys.excepthook, sys.exit

    def on_error(*error):
        finished[0] = False
        show_error(*error)

    def on_leave(code=None):
        if code not in (None, 0):
            finished[0] = False
        leave(code)

    sys.excepthook, sys.exit = on_error, on_leave

    def at_end():
        sys.stdout = tee.terminal
        tee.file.close()
        shown = path.relative_to(RESULTS.parent)
        if finished[0]:
            temporary.replace(path)
            print(f"\nSaved this output to {shown}")
        else:
            temporary.unlink()
            print(f"\nThe run did not finish, so {shown} was left as it was")

    atexit.register(at_end)
    return path


# The report every model prints after training

def dev_report(model, predict_probability, dev, majority_label, *,
               confusion=True, roc=True, quick=False):
    """Prints the dev results: accuracy next to the baselines, the confusion matrix, ROC AUC and
    accuracy by length ratio. Saves the dev ROC chart unless quick.

    model: the model's name, as in save_output ("tfidf_lr", "bilstm", "roberta")
    predict_probability: a function from pairs to P(A wins) for each pair
    majority_label: the more common label in train, for the majority baseline
    confusion, roc: False for a model that does not print them (this also skips the chart)"""
    probabilities = predict_probability(dev)
    predictions = (probabilities >= THRESHOLD).astype(int)
    evaluate("Dev (changemyview)", predictions, dev, majority_label)
    if confusion:
        confusion_report("Confusion matrix", dev["labels"].to_numpy(), predictions)
    if roc:
        print(f"ROC AUC: {auc(dev['labels'], probabilities):.3f}")
    print("\nAccuracy by length ratio")
    print(accuracy_by_length_ratio(predictions, dev).to_string(index=False, float_format="%.4f"))
    if roc and not quick:  # a --quick run's chart is not worth keeping
        roc_chart(DISPLAY_NAMES[model], dev, probabilities, CHARTS / f"{model}_dev.png")


def test_report(model, predict_probability, majority_label, *, quick=False):
    """Prints the accuracy on every test set (seen, unseen, persuasion), then the generalization
    table, and saves the generalization chart unless quick. Returns the test results.

    The arguments are the same as in dev_report. Run it once the settings are final."""
    test_results = {"Seen": {}, "Unseen": {}, "Persuasion": {}}

    def predict(pairs):
        return (predict_probability(pairs) >= THRESHOLD).astype(int)

    # Keep these titles as they are: main_results below finds each block by its title
    for name, pairs in load_test_sets(TRAIN_SUBREDDITS, columns_only=True).items():
        test_results["Seen"][name] = evaluate(f"Seen test ({name})", predict(pairs), pairs,
                                              majority_label)
    for name, pairs in load_test_sets(UNSEEN_SUBREDDITS, columns_only=True).items():
        test_results["Unseen"][name] = evaluate(f"Unseen test ({name})", predict(pairs), pairs,
                                                majority_label)
    # labels = 1 if comment A earned a delta: did the model learn persuasion, or only upvotes?
    persuasion = load_winning_args(columns_only=True)
    test_results["Persuasion"]["Winning Arguments"] = evaluate(
        "Persuasion test (Winning Arguments)", predict(persuasion), persuasion, majority_label)

    generalization_report(test_results)
    if not quick:  # a --quick run's chart is not worth keeping
        generalization_chart({DISPLAY_NAMES[model]: test_results},
                             CHARTS / f"{model}_generalization.png")
    return test_results


def analysis_report(model, predict_probability, dev, *, sample=200, quick=False):
    """Prints context sensitivity and interpretability, and saves their charts unless quick.
    Slower than dev_report, so a training script runs it only with --analysis."""
    context_table = context_sensitivity(predict_probability, dev)
    word_table = print_word_effects(word_effects(predict_probability, dev, sample=sample))
    if not quick:  # a --quick run's charts are not worth keeping
        context_chart({DISPLAY_NAMES[model]: context_table}, CHARTS / f"{model}_context.png")
        word_effects_chart(DISPLAY_NAMES[model], word_table, CHARTS / f"{model}_words.png")
    return context_table, word_table


# Reading the saved results back from results/logs/

def results_by_model():
    """{model: its latest output} for every model with a file in results/logs/. Logs saved on
    Windows may hold a ± that is not UTF-8, so such bytes are replaced rather than failing."""
    return {path.stem: path.read_text(encoding="utf-8", errors="replace")
            for path in sorted(LOGS.glob("*.txt"))
            if not path.stem.endswith(".running")}  # .running: a run that has not finished yet


def block(text, title, lines=4):
    """The lines printed right under a title such as "Dev (changemyview)", or "" if missing."""
    match = re.search(rf"^{re.escape(title)}\s*\n((?:.*\n?){{0,{lines}}})", text, re.MULTILINE)
    return match.group(1) if match else ""


def number(pattern, text, signed=False):
    """The first number after the pattern in the text, or "" if it is not there. signed keeps a
    + or - sign, for changes such as "+0.0123"."""
    match = re.search(pattern + (r"\s*([+-]?[\d.]+)" if signed else r"\s*([\d.]+)"), text)
    return match.group(1) if match else ""


def main_results(text):
    """The main results of a run, read from the lines the shared metrics print. Results a run did
    not print (no test sets without --test, no ROC AUC for TF-IDF) stay empty."""
    dev = block(text, "Dev (changemyview)")
    return {
        "Dev acc": number(r"^Accuracy:", dev) if dev.startswith("Accuracy") else "",
        "Length-bal": number(r"Length-balanced accuracy:", dev),
        "Similar": number(r"Similar-length accuracy:", dev),
        "F1": number(r"F1", text),  # the first F1 is the dev one
        "ROC AUC": number(r"ROC AUC:?", text),
        "Test acc": number(r"Accuracy:", block(text, "Seen test (changemyview)")),
        "Persuasion": number(r"Accuracy:", block(text, "Persuasion test (Winning Arguments)")),
        "Context gain": number(r"F1 gained from the post \(whole - none\):", text, signed=True),
    }


def print_table(rows):
    """Prints rows (lists of strings) as columns, the first row as the header."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for index, row in enumerate(rows):
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
        if index == 0:
            print("  " + "  ".join("-" * width for width in widths))


def compare(results):
    """One table: each model's main results."""
    print("\nLatest results of each model\n============================")
    rows = [[model] + list(main_results(output).values()) for model, output in results.items()]
    print_table([["Model"] + list(main_results("").keys())] + rows)
    print("\nTo see a model's results in full: python results/report.py <model>")


def show(results, model):
    """Prints a model's latest results in full."""
    if model not in results:
        sys.exit(f"No results for {model}. Models with results: {', '.join(results) or 'none yet'}")
    print(f"{model}\n{'#' * len(model)}")
    print(results[model])


if __name__ == "__main__":
    results = results_by_model()
    if not results:
        sys.exit(f"No saved results yet. They are saved in {LOGS}")
    if len(sys.argv) == 1:
        compare(results)
    else:
        show(results, sys.argv[1])
