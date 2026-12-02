"""Train the shared GCN on one Stage 5 dataset and compare model settings.

From the repository root:
  python script/stage_5_script/run_gcn_experiments.py --dataset cora
  python script/stage_5_script/run_gcn_experiments.py --dataset citeseer
  python script/stage_5_script/run_gcn_experiments.py --dataset pubmed --only baseline mlp_no_graph
  python script/stage_5_script/run_gcn_experiments.py --dataset cora --seeds 0     # one quick run

Uses Part A's saved split (stage5_part_a_outputs/<dataset>_splits.npz) so every
part of the team trains and tests on exactly the same nodes.

Every variant is trained once per seed (the seed changes only the weight
initialization and dropout; the train/val/test split is the same fixed,
class-balanced split saved by Part A, seed 42). Validation accuracy (used to pick
the model) and test accuracy are both reported as mean and standard deviation
across seeds.

Writes to result/stage_5_result/<dataset>/:
  <dataset>_experiment_results.csv   one row per variant (mean/std over seeds)
  <dataset>_all_runs.csv             one row per variant x seed
  <dataset>_baseline_metrics.json    full test metrics (per-class, confusion matrix) of the baseline, seed 0
  <dataset>_baseline_history.csv     loss/accuracy per epoch of that run
  <dataset>_baseline_curves.png      learning curves of that run
  <dataset>_baseline_confusion.png   test confusion matrix of that run
  <dataset>_comparison.png           test accuracy of every variant
  <dataset>_GCN_baseline_0           pickled results (template Result_Saver)
  <dataset>_log.txt                  everything printed
"""

import argparse
import csv
import json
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
from local_code.stage_5_code.Plot_Utils import save_history, save_learning_curves
from local_code.stage_1_code.Result_Saver import Result_Saver

# name -> (description shown in tables, settings that differ from the baseline)
VARIANTS = {
    'baseline': ('2-layer GCN, 16 hidden', {}),
    'hidden_64': ('2-layer GCN, 64 hidden', {'hidden_dims': (64,)}),
    'one_layer': ('1-layer GCN (no hidden layer)', {'hidden_dims': ()}),
    'three_layer': ('3-layer GCN, 16-16 hidden', {'hidden_dims': (16, 16)}),
    'no_dropout': ('2-layer GCN, no dropout', {'dropout': 0.0}),
    'no_feature_norm': ('2-layer GCN, raw features (no row normalization)', {'normalize_features': False}),
    'mlp_no_graph': ('2-layer MLP, same layers but no graph (A = I)', {'use_graph': False}),
}
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


class Tee:
    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def save_confusion(matrix, class_names, path, title):
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(class_names), 0.6 + 0.75 * len(class_names)))
    ax.imshow(matrix, cmap='Blues')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, matrix[i, j], ha='center', va='center', fontsize=8,
                    color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    short = [name.replace('_', ' ') for name in class_names]
    ax.set_xticks(range(len(short)), short, rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    ax.set(xlabel='Predicted class', ylabel='True class', title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def save_comparison(rows, path, title):
    names = [r['variant'] for r in rows]
    means = [100 * r['test_accuracy_mean'] for r in rows]
    stds = [100 * r['test_accuracy_std'] for r in rows]
    fig, ax = plt.subplots(figsize=(max(6.0, 1.15 * len(rows)), 3.8))
    bars = ax.bar(range(len(rows)), means, yerr=stds, capsize=4, color='#4C78A8')
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + std + 1.5, f'{mean:.1f}', ha='center', fontsize=8)
    ax.set_xticks(range(len(rows)), names, rotation=20, ha='right', fontsize=8)
    ax.set(ylabel='Test accuracy (%)', ylim=(0, 100), title=title)
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run_one(data, settings, seed, verbose):
    model = Method_GCN(seed=seed, verbose=verbose, **settings)
    model.data = data
    out = model.run()
    metrics = evaluate_nodes(data, out['logits'], 'test')
    return model, out, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default='cora', choices=('cora', 'citeseer', 'pubmed'))
    parser.add_argument('--only', nargs='+', choices=list(VARIANTS), help='Run only these variants.')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument('--split-file', type=Path,
                        help="Saved split (default stage5_part_a_outputs/<dataset>_splits.npz).")
    parser.add_argument('--epochs', type=int, help='Override max epochs.')
    parser.add_argument('--output', type=Path, help='Result folder (default result/stage_5_result/<dataset>).')
    args = parser.parse_args()

    out_dir = args.output or ROOT / 'result' / 'stage_5_result' / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / f'{args.dataset}_log.txt')
    name = args.dataset

    split_file = args.split_file or ROOT / 'stage5_part_a_outputs' / f'{name}_splits.npz'
    if not split_file.is_file():
        raise FileNotFoundError(f'Missing {split_file}. Pull the repo; Part A commits these split files.')
    loader = Dataset_Loader(dName=name, split_file=split_file)
    data = loader.load()
    stats = loader.stats
    sizes = stats['split_sizes']
    print(f"Dataset {name}: {stats['nodes']} nodes, {stats['features']} features, {stats['classes']} classes, "
          f"{stats['undirected_edges_without_loops']} undirected edges")
    print(f"Split from {split_file.name} (seed {stats['seed']}): train {sizes['idx_train']}, val {sizes['idx_val']}, "
          f"test {sizes['idx_test']}, unused {sizes['idx_unlabeled']}")
    print(f'Seeds: {args.seeds}\n')

    variants = args.only or list(VARIANTS)
    summary, all_runs = [], []
    for variant in variants:
        description, settings = VARIANTS[variant]
        settings = dict(settings)
        if args.epochs:
            settings['max_epoch'] = args.epochs
        print(f'=== {variant}: {description} ===')
        accs, f1s, vals, epochs, times = [], [], [], [], []
        for i, seed in enumerate(args.seeds):
            t = time.time()
            model, out, metrics = run_one(data, settings, seed, verbose=(i == 0))
            seconds = time.time() - t
            val_acc = evaluate_nodes(data, out['logits'], 'val')['accuracy']
            vals.append(val_acc)
            accs.append(metrics['accuracy'])
            f1s.append(metrics['f1_macro'])
            epochs.append(out['best_epoch'])
            times.append(seconds)
            all_runs.append({'variant': variant, 'seed': seed, 'val_accuracy': val_acc,
                             'test_accuracy': metrics['accuracy'],
                             'test_f1_macro': metrics['f1_macro'],
                             'test_precision_macro': metrics['precision_macro'],
                             'test_recall_macro': metrics['recall_macro'],
                             'test_f1_weighted': metrics['f1_weighted'],
                             'best_epoch': out['best_epoch'],
                             'epochs_run': len(out['history']['train_loss']), 'seconds': round(seconds, 2)})
            print(f'  seed {seed}: val accuracy {val_acc:.4f}, test accuracy {metrics["accuracy"]:.4f}, macro F1 {metrics["f1_macro"]:.4f}, '
                  f'best epoch {out["best_epoch"]}, {seconds:.1f}s')
            if variant == 'baseline' and i == 0:
                print('  Parameters:', model.parameter_table(), 'total', model.count_parameters())
                (out_dir / f'{name}_baseline_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
                save_history(out['history'], out_dir / f'{name}_baseline_history.csv')
                save_learning_curves(out['history'], out_dir / f'{name}_baseline_curves.png',
                                     title=f'GCN on {name.capitalize()} (seed {seed})')
                save_confusion(metrics['confusion_matrix'], data['graph']['class_names'],
                               out_dir / f'{name}_baseline_confusion.png',
                               f'GCN on {name.capitalize()}: test confusion matrix')
                saver = Result_Saver('saver', '')
                saver.data = {'pred_y': out['pred_y'], 'true_y': out['true_y'], 'metrics': metrics,
                              'history': out['history']}
                saver.result_destination_folder_path = str(out_dir) + '/'
                saver.result_destination_file_name = f'{name}_GCN_baseline'
                saver.fold_count = 0
                saver.save()
        params = Method_GCN(**settings)
        params.build_model(stats['features'], stats['classes'])
        row = {'variant': variant, 'description': description,
               'parameters': params.count_parameters(),
               'val_accuracy_mean': float(np.mean(vals)), 'val_accuracy_std': float(np.std(vals)),
               'test_accuracy_mean': float(np.mean(accs)), 'test_accuracy_std': float(np.std(accs)),
               'test_f1_macro_mean': float(np.mean(f1s)), 'test_f1_macro_std': float(np.std(f1s)),
               'mean_best_epoch': float(np.mean(epochs)), 'mean_seconds': float(np.mean(times)),
               'seeds': len(accs)}
        summary.append(row)
        print(f'  -> {variant}: val accuracy {100 * row["val_accuracy_mean"]:.1f}%, test accuracy {100 * row["test_accuracy_mean"]:.1f} +/- '
              f'{100 * row["test_accuracy_std"]:.1f}%, macro F1 {100 * row["test_f1_macro_mean"]:.1f}%\n')

    with (out_dir / f'{name}_experiment_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)
    with (out_dir / f'{name}_all_runs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_runs[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_runs)
    if len(summary) > 1:
        save_comparison(summary, out_dir / f'{name}_comparison.png',
                        f'{name.capitalize()}: test accuracy by model (mean +/- std over {len(args.seeds)} seeds)')

    print('Summary')
    print(f'{"variant":<17}{"params":>9}{"val acc":>9}{"test accuracy":>17}{"macro F1":>10}')
    for r in summary:
        print(f'{r["variant"]:<17}{r["parameters"]:>9}{100 * r["val_accuracy_mean"]:>9.1f}'
              f'{100 * r["test_accuracy_mean"]:>10.1f} +/- '
              f'{100 * r["test_accuracy_std"]:<4.1f}{100 * r["test_f1_macro_mean"]:>9.1f}')
    print(f'\nSaved results to {out_dir}')


if __name__ == '__main__':
    main()
