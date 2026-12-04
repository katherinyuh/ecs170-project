# Citeseer GCN experiments (Person 3)

Node classification on Citeseer (3,312 nodes, 3,703 binary word features, 6 classes, 4,536 undirected
edges) with the shared GCN (`Method_GCN`, Person 2), the shared loader and evaluator (Person 1).
All numbers below come from the files in this folder.

## Setup

- **Split:** the fixed Part A split (`stage5_part_a_outputs/citeseer_splits.npz`, seed 42): 120 train
  (20/class), 60 validation (10/class), 1,200 test (200/class), 1,932 unlabeled.
- **Training:** the loss uses only the 120 training nodes. Validation loss picks the best epoch (early
  stopping, patience 50, best-validation weights restored). Test metrics are computed once, after
  training, with the shared `evaluate_nodes`.
- **Baseline** (Person 2's defaults): 2 GCN layers, hidden 16, dropout 0.5, Adam lr 0.01, weight decay
  5e-4 (first layer only), up to 200 epochs, row-normalized features. Every other variant changes one
  factor from this baseline.
- **Seeds:** 0-4. The seed changes only the weight initialization and dropout; the split is the same
  for every run. Reported std is the population std (`np.std`) over these 5 seeds, so it measures
  training noise, not split-to-split variance.

## How to rerun (from the repository root, with the project virtual environment active)

Prerequisite: `data/stage_5_data/citeseer/{node,link}` must exist (Part A data, not tracked by git).

```bash
# 1. Person 2's script: baseline, hidden_64, one_layer, three_layer, no_dropout, no_feature_norm, mlp_no_graph
python script/stage_5_script/run_gcn_experiments.py --dataset citeseer --output results/citeseer

# 2. Our extra variants (four_layer, hidden_32, no_weight_decay, long_training),
#    the merged 11-variant table and the depth plot. Needs step 1's CSVs.
python script/stage_5_script/script_citeseer_extra.py

# 3. Baseline analyses (per-class metrics, isolated nodes). Reruns seed 0 and checks it matches step 1.
python script/stage_5_script/script_citeseer_analysis.py
```

## Hardware and runtime

- Apple M3 Pro (12 cores), 18 GB RAM, macOS, **CPU only** (CUDA and MPS were not used: `Method_GCN` uses CUDA
  if available, otherwise the CPU, and never MPS). PyTorch used 6 threads.
- Python 3.11, torch 2.15.0, numpy 2.4.6, scikit-learn 1.9.1, scipy 1.17.1.
- Wall-clock time: step 1 about 4.5 min, step 2 about 3.8 min, step 3 about 1.8 min.
  A single 200-epoch run takes roughly 2-9 s, and a `long_training` run 17-23 s.
- Runs are deterministic: rerunning baseline seed 0 reproduced the saved test accuracy exactly (0.6392).

## Results (mean +/- std over seeds 0-4, %)

Full table: `citeseer_all_variants_results.csv`. Per-seed rows: `citeseer_all_runs.csv`, `citeseer_extra_all_runs.csv`.

| Variant | What changes | Params | Val acc | Test acc | Test macro F1 |
|---|---|---:|---:|---:|---:|
| baseline | 2 layers, hidden 16 | 59,366 | 69.0 +/- 2.3 | **63.5 +/- 0.3** | 62.4 +/- 0.3 |
| one_layer | 1 layer | 22,224 | 68.0 +/- 0.7 | 63.9 +/- 0.4 | 62.2 +/- 0.6 |
| three_layer | 3 layers, hidden 16-16 | 59,638 | 64.7 +/- 2.7 | 60.6 +/- 1.7 | 59.8 +/- 1.9 |
| four_layer | 4 layers, hidden 16-16-16 | 59,910 | 47.3 +/- 10.8 | 47.6 +/- 8.0 | 46.3 +/- 9.0 |
| hidden_32 | hidden 32 | 118,726 | 70.0 +/- 1.1 | 62.9 +/- 0.5 | 61.8 +/- 0.5 |
| hidden_64 | hidden 64 | 237,446 | 69.7 +/- 1.2 | 64.2 +/- 0.5 | 63.2 +/- 0.6 |
| no_dropout | dropout 0 | 59,366 | 71.0 +/- 1.7 | 63.1 +/- 0.5 | 61.8 +/- 0.4 |
| no_weight_decay | weight decay 0 | 59,366 | 62.0 +/- 4.4 | 58.4 +/- 0.8 | 57.4 +/- 1.1 |
| no_feature_norm | raw (not row-normalized) features | 59,366 | 62.3 +/- 3.1 | 59.2 +/- 0.5 | 58.5 +/- 0.8 |
| long_training | up to 500 epochs, patience 50 | 59,366 | 70.7 +/- 3.1 | 63.5 +/- 1.0 | 62.3 +/- 1.0 |
| mlp_no_graph | same layers, no graph (A = I) | 59,366 | 57.3 +/- 1.3 | 52.4 +/- 0.7 | 52.0 +/- 0.8 |

Weighted F1 equals macro F1 in every row because the test set is class-balanced (exactly 200 nodes per class).

Plots: `citeseer_baseline_curves.png` (train/validation learning curves, baseline seed 0),
`citeseer_depth_vs_accuracy.png` (test accuracy vs. number of layers, error bars = std),
`citeseer_comparison.png` (Person 2's bar chart of its 7 variants), `citeseer_baseline_confusion.png`.

## Model selection

By our pre-set rule (highest mean validation accuracy), the best variant is no_dropout (71.0 +/- 1.7%). Its margin over long_training, hidden_32, hidden_64 and the baseline is within about one standard deviation on a 60-node validation set, so no variant is reliably better than the 2-layer, 16-hidden baseline, which we keep as the reference configuration. (For transparency: no_dropout's test accuracy is 63.1%, versus 63.5% for the baseline.)

No hyperparameter was chosen using test accuracy. The grid above is fixed and every result is reported.

## Observations

- **The graph helps a lot.** The GCN baseline scores 63.5% vs. 52.4% for the same network with the graph removed
  (`mlp_no_graph`), about 11 points, with identical layers, parameters and optimizer.
- **Depth does not help, and deeper models break.** 1, 2 and 3 layers score 63.9, 63.5 and 60.6%; 4 layers score
  47.6 +/- 8.0%. The 4-layer model is unstable: two of five seeds collapsed to 33% and 45% test accuracy and the
  others reached 51-56%. The 1- vs. 2-layer difference (0.3 points) is within noise.
- **Weight decay and feature normalization matter; width, dropout and training length do not.**
  Removing weight decay costs about 5 points (58.4%) and using raw features about 4 points (59.2%).
  Hidden 32/64 (62.9/64.2%), no dropout (63.1%) and `long_training` (63.5%) are all close to the baseline. Training
  for up to 500 epochs did not improve test accuracy, although the best-validation epoch moved later (342-491).
- **AI is the weakest class** (baseline seed 0): recall 27.0%, F1 0.362, versus F1 0.58-0.73 for the other five. Only
  54 of its 200 test nodes are correct; the rest go mostly to ML (53), Agents (38) and HCI (27).
- **Isolated nodes score much lower than connected nodes** (seed 0: 35% vs. 64%). There are 48 isolated nodes, 20 of
  them in the test set, so n = 20 and the 95% interval for the isolated accuracy is wide (18-57%). The MLP does not
  do better on them: 25% (seed 0), and 34 +/- 6% over seeds 0-4 against 31 +/- 2% for the GCN (see below), so we
  cannot say that the graph model hurts these nodes. They appear to be hard for both models, and 8 of the 20 belong
  to AI, the weakest class.
- **Validation is too small to rank close variants.** With 60 validation nodes, validation accuracy differs by
  several points between seeds of the same configuration, so small gaps between variants (here, up to about 2 points
  of validation accuracy) should not be read as real.

### Per-class test metrics (baseline, seed 0)

`citeseer_baseline_per_class.csv`. Per-class accuracy equals recall because every class has 200 test nodes.

| Class | Precision | Recall (accuracy) | F1 |
|---|---:|---:|---:|
| AI | 0.551 | 0.270 | 0.362 |
| Agents | 0.648 | 0.845 | 0.733 |
| DB | 0.741 | 0.685 | 0.712 |
| HCI | 0.621 | 0.730 | 0.671 |
| IR | 0.653 | 0.725 | 0.687 |
| ML | 0.583 | 0.580 | 0.581 |

### Isolated nodes (no neighbor except themselves)

`citeseer_baseline_isolated_nodes.json`. 48 isolated nodes in total: 1 in train, 0 in validation, 20 in test,
27 unlabeled.

| Test nodes | Count | Correct (GCN baseline, seed 0) | Accuracy |
|---|---:|---:|---:|
| Isolated | 20 | 7 | 35.0% (95% CI 18-57%) |
| Connected | 1,180 | 760 | 64.4% (95% CI 62-67%) |

Class breakdown of the 20 isolated test nodes (GCN baseline, seed 0):

| Class | Isolated test nodes | Correct |
|---|---:|---:|
| AI | 8 | 0 |
| Agents | 2 | 0 |
| DB | 2 | 1 |
| HCI | 5 | 3 |
| IR | 0 | 0 |
| ML | 3 | 3 |
| **Total** | **20** | **7** |

GCN vs. MLP on the same nodes (accuracy):

| Model | Isolated, seed 0 | Isolated, seeds 0-4 | Connected, seed 0 |
|---|---:|---:|---:|
| GCN baseline | 7/20 = 35.0% | 31.0 +/- 2.0% | 64.4% |
| mlp_no_graph | 5/20 = 25.0% | 34.0 +/- 5.8% | 51.7% |

## Notes for Person 5

- Std is the **population std** (`np.std`, ddof = 0) over 5 seeds that vary only weight initialization and dropout.
  The train/validation/test split is fixed (seed 42), so the std does not include split variance.
- `citeseer_all_variants_results.csv` (all 11 variants) has the same columns as Person 2's
  `citeseer_experiment_results.csv`, **plus two columns that are not in Person 2's CSV:**
  `test_f1_weighted_mean` and `test_f1_weighted_std`. Weighted F1 equals macro F1 here because the test set is
  class-balanced, so it adds no extra information on Citeseer.
- Values in the CSVs are fractions in [0, 1]; the tables in this README are in percent.
- Suggested core rows for a 5-page report: **baseline, one_layer, three_layer, four_layer, mlp_no_graph,
  no_feature_norm, no_weight_decay.** The other variants (hidden_32, hidden_64, no_dropout, long_training) can go
  in an appendix or a single sentence.
- Per-class and isolated-node numbers are for baseline seed 0 only (the isolated-node MLP comparison also reports
  seeds 0-4), not averages over seeds.

## Files in this folder

| File | Contents |
|---|---|
| `citeseer_experiment_results.csv`, `citeseer_all_runs.csv` | Person 2's 7 variants: mean/std and per-seed rows |
| `citeseer_extra_results.csv`, `citeseer_extra_all_runs.csv` | our 4 extra variants: mean/std and per-seed rows |
| `citeseer_all_variants_results.csv` | merged table of all 11 variants (+ weighted-F1 columns) |
| `citeseer_baseline_metrics.json`, `citeseer_baseline_history.csv`, `citeseer_baseline_curves.png`, `citeseer_baseline_confusion.png` | baseline seed 0: test metrics, per-epoch history, learning curves, confusion matrix |
| `citeseer_depth_vs_accuracy.png` | test accuracy vs. number of GCN layers (1-4) |
| `citeseer_baseline_per_class.csv`, `citeseer_baseline_isolated_nodes.json` | per-class and isolated-node analyses |
| `citeseer_log.txt`, `citeseer_extra_log.txt` | console logs of steps 1 and 2 |
| `citeseer_GCN_baseline_0` | pickled baseline result from the template `Result_Saver` |
