"""Citeseer extra GCN variants + merged table + depth plot (Person 3).

From the repository root:
  python script/stage_5_script/script_citeseer_extra.py
  python script/stage_5_script/script_citeseer_extra.py --only four_layer --seeds 0   # quick check

Reuses Person 2's run_one() and CSV layout from run_gcn_experiments.py (that file is
not modified). Same fixed Part A split (seed 42); the seeds change only the weight
initialization and dropout. std is the population std (np.std).

Needs results/citeseer/citeseer_experiment_results.csv and citeseer_all_runs.csv
from `run_gcn_experiments.py --dataset citeseer --output results/citeseer`.

Writes to results/citeseer/:
  citeseer_extra_results.csv        one row per extra variant (same columns as Person 2's CSV)
  citeseer_extra_all_runs.csv       one row per extra variant x seed
  citeseer_all_variants_results.csv merged table of all 11 variants (+ weighted F1 columns)
  citeseer_depth_vs_accuracy.png    test accuracy vs. number of GCN layers (1-4), error bars = std
  citeseer_extra_log.txt            everything printed
"""

import argparse
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Evaluate_Metrics import evaluate_nodes
from local_code.stage_5_code.Method_GCN import Method_GCN
# Person 2's helpers (this file's folder is on sys.path when run as a script).
from run_gcn_experiments import Tee, run_one

DATASET = 'citeseer'
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

# name -> (description shown in tables, settings that differ from the baseline)
EXTRA_VARIANTS = {
    'four_layer': ('4-layer GCN, 16-16-16 hidden', {'hidden_dims': (16, 16, 16)}),
    'hidden_32': ('2-layer GCN, 32 hidden', {'hidden_dims': (32,)}),
    'no_weight_decay': ('2-layer GCN, weight decay 0', {'weight_decay': 0.0}),
    'long_training': ('2-layer GCN, up to 500 epochs (patience 50)', {'max_epoch': 500, 'patience': 50}),
}
# variant -> number of GCN layers, for the depth plot (all other settings = baseline)
DEPTH_VARIANTS = {'one_layer': 1, 'baseline': 2, 'three_layer': 3, 'four_layer': 4}


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(rows, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run_variants(data, stats, names, seeds):
    """Train every variant once per seed. Mirrors the loop in run_gcn_experiments.main()."""
    summary, all_runs = [], []
    for variant in names:
        description, settings = EXTRA_VARIANTS[variant]
        print(f'=== {variant}: {description} ===')
        accs, f1s, vals, epochs, times = [], [], [], [], []
        for i, seed in enumerate(seeds):
            t = time.time()
            model, out, metrics = run_one(data, dict(settings), seed, verbose=(i == 0))
            seconds = time.time() - t
            val_acc = evaluate_nodes(data, out['logits'], 'val')['accuracy']
            vals.append(val_acc); accs.append(metrics['accuracy']); f1s.append(metrics['f1_macro'])
            epochs.append(out['best_epoch']); times.append(seconds)
            all_runs.append({'variant': variant, 'seed': seed, 'val_accuracy': val_acc,
                             'test_accuracy': metrics['accuracy'], 'test_f1_macro': metrics['f1_macro'],
                             'test_precision_macro': metrics['precision_macro'],
                             'test_recall_macro': metrics['recall_macro'],
                             'test_f1_weighted': metrics['f1_weighted'],
                             'best_epoch': out['best_epoch'],
                             'epochs_run': len(out['history']['train_loss']), 'seconds': round(seconds, 2)})
            print(f'  seed {seed}: val accuracy {val_acc:.4f}, test accuracy {metrics["accuracy"]:.4f}, '
                  f'macro F1 {metrics["f1_macro"]:.4f}, best epoch {out["best_epoch"]}, {seconds:.1f}s')
        params = Method_GCN(**settings)
        params.build_model(stats['features'], stats['classes'])
        summary.append({'variant': variant, 'description': description,
                        'parameters': params.count_parameters(),
                        'val_accuracy_mean': float(np.mean(vals)), 'val_accuracy_std': float(np.std(vals)),
                        'test_accuracy_mean': float(np.mean(accs)), 'test_accuracy_std': float(np.std(accs)),
                        'test_f1_macro_mean': float(np.mean(f1s)), 'test_f1_macro_std': float(np.std(f1s)),
                        'mean_best_epoch': float(np.mean(epochs)), 'mean_seconds': float(np.mean(times)),
                        'seeds': len(accs)})
        print(f'  -> {variant}: test accuracy {100 * np.mean(accs):.1f} +/- {100 * np.std(accs):.1f}%\n')
    return summary, all_runs


def merge_tables(out_dir):
    """Person 2's 7 variants + our extra variants, with weighted F1 added from the per-seed rows."""
    base = read_csv(out_dir / 'citeseer_experiment_results.csv')
    extra = read_csv(out_dir / 'citeseer_extra_results.csv')
    runs = read_csv(out_dir / 'citeseer_all_runs.csv') + read_csv(out_dir / 'citeseer_extra_all_runs.csv')
    merged = []
    for row in base + extra:
        f1w = [float(r['test_f1_weighted']) for r in runs if r['variant'] == row['variant']]
        merged.append({**row, 'test_f1_weighted_mean': float(np.mean(f1w)),
                       'test_f1_weighted_std': float(np.std(f1w))})
    write_csv(merged, out_dir / 'citeseer_all_variants_results.csv')
    return merged


def save_depth_plot(merged, path):
    by_name = {r['variant']: r for r in merged}
    layers = sorted(DEPTH_VARIANTS.items(), key=lambda kv: kv[1])
    xs = [n for _, n in layers]
    means = [100 * float(by_name[v]['test_accuracy_mean']) for v, _ in layers]
    stds = [100 * float(by_name[v]['test_accuracy_std']) for v, _ in layers]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.errorbar(xs, means, yerr=stds, marker='o', capsize=4, linewidth=1.7, color='#4C78A8')
    for x, m, s in zip(xs, means, stds):
        ax.text(x + 0.08, m + s + 0.6, f'{m:.1f}', ha='left', fontsize=8)   # label above the error bar
    low = 5 * np.floor((min(m - s for m, s in zip(means, stds)) - 2) / 5)   # keep every error bar visible
    ax.set_xticks(xs)
    ax.set(xlabel='Number of GCN layers', ylabel='Test accuracy (%)', ylim=(low, 70), xlim=(0.7, 4.5),
           title='Citeseer GCN: depth vs. test accuracy\n(mean +/- std over 5 seeds)')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', nargs='+', choices=list(EXTRA_VARIANTS), help='Run only these variants.')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'citeseer')
    args = parser.parse_args()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / 'citeseer_extra_log.txt')

    split_file = ROOT / 'stage5_part_a_outputs' / f'{DATASET}_splits.npz'
    loader = Dataset_Loader(dName=DATASET, split_file=split_file)
    data = loader.load()
    print(f'Citeseer split from {split_file.name} (seed {loader.stats["seed"]}); seeds {args.seeds}\n')

    names = args.only or list(EXTRA_VARIANTS)
    summary, all_runs = run_variants(data, loader.stats, names, args.seeds)
    write_csv(summary, out_dir / 'citeseer_extra_results.csv')
    write_csv(all_runs, out_dir / 'citeseer_extra_all_runs.csv')

    if args.only or len(args.seeds) != len(DEFAULT_SEEDS):
        print('Partial run: skipping merged table and depth plot.')
        return
    merged = merge_tables(out_dir)
    save_depth_plot(merged, out_dir / 'citeseer_depth_vs_accuracy.png')

    print('Merged table (all variants, mean +/- std over seeds)')
    print(f'{"variant":<17}{"params":>9}{"val acc":>14}{"test acc":>14}{"macro F1":>14}{"weighted F1":>14}')
    for r in merged:
        def pm(key):
            return f'{100 * float(r[key + "_mean"]):5.1f}+/-{100 * float(r[key + "_std"]):.1f}'
        print(f'{r["variant"]:<17}{r["parameters"]:>9}{pm("val_accuracy"):>14}{pm("test_accuracy"):>14}'
              f'{pm("test_f1_macro"):>14}{pm("test_f1_weighted"):>14}')
    print(f'\nSaved results to {out_dir}')


if __name__ == '__main__':
    main()
