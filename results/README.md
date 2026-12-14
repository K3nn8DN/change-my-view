# Results

Evaluation shared by the three models.

| Code | Produces |
| --- | --- |
| `report.py`: the report each training script prints, saving it, and showing it again | `logs/<model>.txt` |
| `metrics/`: accuracy and length independence, generalization, context sensitivity, occlusion, cost | the numbers in the report |
| `figure_code/charts.py`: the charts each training run draws | `figures/<model>_*.png` |
| `figure_code/report_figures.py`: the final report's figures, from the logs (no retraining) | `figures/report_*.png` |
| `figure_code/extra_figures.py`: charts that did not fit in the report, from the logs: per-subreddit heatmap, accuracy by length ratio, cost vs. accuracy | `figures/subreddit_heatmap.png`, `length_ratio_accuracy.png`, `cost_vs_accuracy.png` |
| `figure_code/readme_figure.py`: the README's figure, from the training data (no model) | `figures/readme_what_wins.png` |

Show the saved results: `python results/report.py` (all models) or `python results/report.py bilstm`.
Rebuild the report figures: `python results/figure_code/report_figures.py`, and the extra charts: `python results/figure_code/extra_figures.py`.

`logs/<model>.txt` is replaced only when a run finishes, so a crashed run never overwrites the last
good results.