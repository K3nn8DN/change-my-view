# Results

Evaluation code shared by the three models, and what it produces.

```
metrics/        code that computes the numbers: accuracy, length independence, generalization,
                context sensitivity, interpretability (occlusion) and cost
figure_code/    code that draws the charts, and report_figures.py for the report's figures
logs/           output: each model's latest run, results/logs/<model>.txt
figures/        output: every chart; <model>_*.png from training runs, report_*.png from
                figure_code/report_figures.py
run_log.py      saves everything a training run prints to logs/
run_report.py   the report every training script prints (calls metrics/ and figure_code/)
show_results.py prints each model's latest results from logs/
```

Rebuild the report figures from the saved logs, with no retraining (from the repo root):

    python results/figure_code/report_figures.py
