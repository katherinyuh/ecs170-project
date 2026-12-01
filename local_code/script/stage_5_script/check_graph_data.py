"""Check real graph tensors and the saved splits before sharing with teammates."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import (
    DATASET_SPECS, DATA_ROOT, Dataset_Loader, sample_splits,
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_dataset(name, data_root, split_root):
    loader = Dataset_Loader(dName=name, split_file=split_root / f'{name}_splits.npz')
    loader.dataset_source_folder_path = data_root / name
    data = loader.load()  # Also validates fingerprints, node order, counts and disjointness.
    spec, graph = DATASET_SPECS[name], data['graph']
    X, y, A = graph['X'], graph['y'], graph['utility']['A']
    require(tuple(X.shape) == (spec['nodes'], spec['features']), f'{name}: feature shape')
    require(X.dtype == torch.float32 and torch.isfinite(X).all(), f'{name}: feature dtype/values')
    require(y.dtype == torch.int64 and len(y) == spec['nodes'], f'{name}: label dtype/shape')
    require(len(graph['edge']) == spec['links'], f'{name}: link row count')
    require(A.layout == torch.sparse_coo and A.is_coalesced(), f'{name}: sparse COO adjacency')
    require(A.dtype == torch.float32 and tuple(A.shape) == (len(y), len(y)), f'{name}: adjacency shape/dtype')
    require(torch.isfinite(A.values()).all() and (A.values() > 0).all(), f'{name}: adjacency values')
    rows, columns = A.indices().numpy()
    matrix = sp.coo_matrix((A.values().numpy(), (rows, columns)), shape=A.shape).tocsr()
    delta = matrix - matrix.T
    require(delta.nnz == 0 or np.max(np.abs(delta.data)) < 1e-6, f'{name}: adjacency symmetry')
    require((matrix.diagonal() > 0).all(), f'{name}: one self-loop per node')
    for node_id, row in graph['node'].items():
        require(graph['utility']['reverse_idx'][row] == node_id, f'{name}: node ID round trip')
    # Reproduce the saved splits independently from their recorded seed/settings.
    regenerated = sample_splits(y.numpy(), spec['train_per_class'], spec['test_per_class'],
                                loader.validation_per_class, loader.seed)
    for key, indices in data['train_test_val'].items():
        require(indices.dtype == torch.int64, f'{name}: index dtype')
        require(np.array_equal(indices.numpy(), regenerated[key]), f'{name}: reproducible {key}')
    alternative = sample_splits(y.numpy(), spec['train_per_class'], spec['test_per_class'],
                                loader.validation_per_class, loader.seed + 1)
    require(not np.array_equal(regenerated['idx_train'], alternative['idx_train']),
            f'{name}: a different seed should change the sample')
    # Sparse multiplication and autograd work on the full graph without densifying A.
    probe = torch.ones((len(y), 2), requires_grad=True)
    propagated = torch.sparse.mm(A, probe)
    propagated.square().mean().backward()
    require(torch.isfinite(propagated).all() and torch.isfinite(probe.grad).all(),
            f'{name}: sparse multiplication/backpropagation')
    print(f"PASS {name}: X={tuple(X.shape)}, sparse A={tuple(A.shape)}, "
          f"splits={loader.stats['split_sizes']}")
    return {'dataset': name, 'status': 'PASS', 'checks': [
        'README dimensions and link counts', 'feature/label/index tensor dtypes',
        'finite feature and adjacency values', 'sparse symmetric normalized adjacency with loops',
        'node ID mapping round trip', 'saved-file fingerprints and class mapping',
        'required per-class train/test counts', 'disjoint split coverage',
        'same-seed reproducibility and different-seed sensitivity',
        'full-graph sparse multiplication and backpropagation'],
        'split_sizes': loader.stats['split_sizes']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--split-root', type=Path, default=ROOT / 'stage5_part_a_outputs')
    args = parser.parse_args()
    torch.set_num_threads(2)
    checks = [check_dataset(name, args.data_root, args.split_root) for name in DATASET_SPECS]
    report = {'status': 'PASS', 'torch_version': torch.__version__,
              'numpy_version': np.__version__, 'datasets': checks}
    (args.split_root / 'validation_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: all three graph datasets and saved splits are ready for the GCN.')


if __name__ == '__main__':
    main()
