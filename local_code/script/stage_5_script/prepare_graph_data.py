"""Organize Stage 5 files, make reproducible splits, and export dataset summaries.

From the repository root:
  python script/stage_5_script/prepare_graph_data.py --source /path/to/downloads
  python script/stage_5_script/prepare_graph_data.py  # data already organized
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import (
    DATASET_SPECS, DATA_ROOT, Dataset_Loader, file_sha256,
)


def organize_source(source, destination):
    """Accept instructor dataset folders or the uploaded node, node(1), node(2) files."""
    source, destination = Path(source), Path(destination)
    for name, spec in DATASET_SPECS.items():
        direct = source / name / 'node'
        if direct.is_file():
            node, link = direct, direct.with_name('link')
        else:
            candidates = []
            for path in sorted(source.glob('node*')):
                if not path.is_file():
                    continue
                with path.open(encoding='utf-8') as inp:
                    first = next((line.split() for line in inp if line.strip()), [])
                if len(first) - 2 == spec['features']:
                    candidates.append(path)
            if len(candidates) != 1:
                raise ValueError(f'Need exactly one node file for {name}; found {len(candidates)} in {source}.')
            node = candidates[0]
            link = node.with_name('link' + node.name[len('node'):])
        if not link.is_file():
            raise FileNotFoundError(f'Missing matching link file: {link}')
        for original, filename in ((node, 'node'), (link, 'link')):
            target = destination / name / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if file_sha256(target) != file_sha256(original):
                    raise FileExistsError(f'{target} differs from the source; choose a different --data-root.')
            else:
                shutil.copyfile(original, target)
        print(f'Organized {name}: {node.name} + {link.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Folder containing downloaded dataset files.')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'stage5_part_a_outputs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-per-class', type=int, default=10)
    args = parser.parse_args()
    if args.source is not None:
        organize_source(args.source, args.data_root)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    counts = []
    for name, spec in DATASET_SPECS.items():
        loader = Dataset_Loader(seed=args.seed, dName=name,
                                validation_per_class=args.validation_per_class)
        loader.dataset_source_folder_path = args.data_root / name
        data = loader.load()
        stats = loader.stats
        if (stats['nodes'], stats['features'], stats['classes'], stats['raw_link_rows']) != (
                spec['nodes'], spec['features'], spec['classes'], spec['links']):
            raise ValueError(f'{name}: file dimensions/counts differ from the instructor README.')
        loader.save_splits(args.output / f'{name}_splits.npz')
        summaries.append(stats)
        for label, row in stats['class_counts'].items():
            counts.append({'dataset': name, 'class': label, **row})
        sizes = stats['split_sizes']
        print(f"{name}: X={tuple(data['graph']['X'].shape)}, classes={stats['classes']}, "
              f"links={stats['raw_link_rows']}; train={sizes['idx_train']}, "
              f"val={sizes['idx_val']}, test={sizes['idx_test']}, unlabeled={sizes['idx_unlabeled']}")
    (args.output / 'dataset_summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    with (args.output / 'class_counts.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=['dataset', 'class', 'total', 'train', 'val', 'test', 'unlabeled'],
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(counts)
    table = ['# Stage 5 dataset preparation', '',
             f'Seed: {args.seed}. Validation is a team choice; train/test counts follow the instructor README.', '',
             '| Dataset | Nodes | Features | Classes | Raw links | Train | Validation | Test | Unlabeled |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        s = row['split_sizes']
        table.append(f"| {row['dataset']} | {row['nodes']} | {row['features']} | {row['classes']} | "
                     f"{row['raw_link_rows']} | {s['idx_train']} | {s['idx_val']} | {s['idx_test']} | {s['idx_unlabeled']} |")
    (args.output / 'dataset_summary.md').write_text('\n'.join(table) + '\n')
    print(f'Prepared splits and summaries: {args.output}')


if __name__ == '__main__':
    main()
