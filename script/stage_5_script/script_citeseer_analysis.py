"""Small analyses of the Citeseer baseline GCN, seed 0 (Person 3).

From the repository root:
  python script/stage_5_script/script_citeseer_analysis.py

Reruns the baseline for seed 0 only (about 10 s) using Person 2's run_one(), checks it
reproduces the accuracy saved by run_gcn_experiments.py, then reports:
  1. per-class test precision / recall (= per-class accuracy) / F1
  2. test accuracy on isolated nodes (no neighbor except themselves) vs. connected nodes,
     their class breakdown, and a GCN-vs-MLP comparison on them

Writes to results/citeseer/:
  citeseer_baseline_per_class.csv
  citeseer_baseline_isolated_nodes.json
"""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Evaluate_Metrics import evaluate_nodes
# Person 2's helper (this file's folder is on sys.path when run as a script).
from run_gcn_experiments import run_one

DATASET = 'citeseer'


def wilson_interval(correct, n, z=1.96):
    """95% interval for a proportion; stays sensible for small n."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'citeseer')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    split_file = ROOT / 'stage5_part_a_outputs' / f'{DATASET}_splits.npz'
    loader = Dataset_Loader(dName=DATASET, split_file=split_file)
    data = loader.load()

    model, out, metrics = run_one(data, {}, args.seed, verbose=False)   # baseline = Person 2's defaults
    saved = ROOT / 'results' / 'citeseer' / 'citeseer_baseline_metrics.json'
    if saved.is_file() and args.seed == 0:
        saved_acc = json.loads(saved.read_text())['accuracy']
        print(f'Rerun test accuracy {metrics["accuracy"]:.4f} vs. saved {saved_acc:.4f} '
              f'-> {"reproduced exactly" if abs(saved_acc - metrics["accuracy"]) < 1e-9 else "DIFFERS"}')

    # ---- 1. per-class metrics (shared evaluator already returns them) ----
    print(f'\nPer-class test metrics (baseline, seed {args.seed}; accuracy = recall):')
    print(f'{"class":<8}{"support":>8}{"precision":>11}{"recall":>9}{"F1":>8}')
    rows = []
    for r in metrics['per_class']:
        name = data['graph']['class_names'][r['class_id']]
        rows.append({'class': name, 'support': r['support'], 'precision': r['precision'],
                     'accuracy_recall': r['recall'], 'f1': r['f1']})
        print(f'{name:<8}{r["support"]:>8}{r["precision"]:>11.3f}{r["recall"]:>9.3f}{r["f1"]:>8.3f}')
    print(f'{"overall":<8}{metrics["num_nodes"]:>8}{metrics["precision_macro"]:>11.3f}'
          f'{metrics["recall_macro"]:>9.3f}{metrics["f1_macro"]:>8.3f}  (macro)')
    with open(args.output / 'citeseer_baseline_per_class.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    weakest = min(rows, key=lambda r: r['f1'])
    print(f'Lowest F1: {weakest["class"]}')
    names = list(data['graph']['class_names'])
    cm = np.array(metrics['confusion_matrix'])
    print('Confusion matrix (rows = true, columns = predicted):', names)
    print(cm)

    # ---- 2. isolated vs. connected test nodes ----
    A = data['graph']['utility']['A'].coalesce()
    entries_per_node = np.bincount(A.indices()[0].numpy(), minlength=A.shape[0])
    isolated = entries_per_node == 1            # only the self-loop that the loader adds
    split = {k: v.numpy() for k, v in data['train_test_val'].items()}
    idx_test = split['idx_test']
    pred = out['logits'].argmax(1).numpy()[idx_test]
    true = data['graph']['y'].numpy()[idx_test]
    correct = pred == true
    iso_test = isolated[idx_test]
    result = {'seed': args.seed, 'isolated_total': int(isolated.sum()),
              'isolated_per_split': {k: int(isolated[v].sum()) for k, v in split.items()}}
    for label, mask in (('isolated', iso_test), ('connected', ~iso_test), ('all', np.ones_like(iso_test))):
        n, c = int(mask.sum()), int(correct[mask].sum())
        low, high = wilson_interval(c, n)
        result[f'{label}_test'] = {'nodes': n, 'correct': c, 'accuracy': c / n,
                                   'ci95_low': low, 'ci95_high': high}
    # Class breakdown of the isolated test nodes (true class, and how many the GCN got right).
    result['isolated_test_by_class'] = {
        name: {'nodes': int(np.sum(true[iso_test] == c)),
               'correct': int(np.sum(correct[iso_test & (true == c)]))}
        for c, name in enumerate(names)}

    # Does the plain MLP (no graph, same layers) do better on these nodes? Seed 0 is the headline
    # comparison; seeds 0-4 are a robustness check because only 20 nodes are involved.
    def isolated_correct(settings, seed):
        _, run_out, _ = run_one(data, settings, seed, verbose=False)
        hits = run_out['logits'].argmax(1).numpy()[idx_test] == true
        return int(hits[iso_test].sum()), int(hits[~iso_test].sum())

    comparison = {'gcn_baseline': {}, 'mlp_no_graph': {}}
    for seed in range(5):
        comparison['gcn_baseline'][seed] = isolated_correct({}, seed)
        comparison['mlp_no_graph'][seed] = isolated_correct({'use_graph': False}, seed)
    n_iso, n_con = int(iso_test.sum()), int((~iso_test).sum())
    result['isolated_vs_mlp'] = {'isolated_test_nodes': n_iso, 'connected_test_nodes': n_con}
    for model_name, per_seed in comparison.items():
        iso_acc = [per_seed[s][0] / n_iso for s in per_seed]
        con_acc = [per_seed[s][1] / n_con for s in per_seed]
        result['isolated_vs_mlp'][model_name] = {
            'seed0_isolated_correct': per_seed[0][0], 'seed0_isolated_accuracy': iso_acc[0],
            'seed0_connected_accuracy': con_acc[0],
            'seeds0_4_isolated_accuracy_mean': float(np.mean(iso_acc)),
            'seeds0_4_isolated_accuracy_std': float(np.std(iso_acc)),
            'seeds0_4_isolated_accuracy_per_seed': iso_acc,
            'seeds0_4_connected_accuracy_mean': float(np.mean(con_acc))}

    (args.output / 'citeseer_baseline_isolated_nodes.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'\nIsolated nodes: {result["isolated_total"]} total; per split {result["isolated_per_split"]}')
    for label in ('isolated', 'connected', 'all'):
        r = result[f'{label}_test']
        print(f'  {label:<10} test nodes {r["nodes"]:>5}  correct {r["correct"]:>5}  accuracy {r["accuracy"]:.3f} '
              f'(95% CI {r["ci95_low"]:.3f}-{r["ci95_high"]:.3f})')
    print('\nClass breakdown of the isolated test nodes (GCN baseline, seed 0):')
    for name, r in result['isolated_test_by_class'].items():
        print(f'  {name:<8} nodes {r["nodes"]:>2}  correct {r["correct"]:>2}')
    print('\nIsolated vs. connected test accuracy, GCN vs. MLP:')
    for model_name in ('gcn_baseline', 'mlp_no_graph'):
        r = result['isolated_vs_mlp'][model_name]
        print(f'  {model_name:<13} seed 0: isolated {r["seed0_isolated_correct"]}/{n_iso} = '
              f'{r["seed0_isolated_accuracy"]:.3f}, connected {r["seed0_connected_accuracy"]:.3f} | '
              f'seeds 0-4 isolated {r["seeds0_4_isolated_accuracy_mean"]:.3f} +/- '
              f'{r["seeds0_4_isolated_accuracy_std"]:.3f}, connected {r["seeds0_4_connected_accuracy_mean"]:.3f}')


if __name__ == '__main__':
    main()
