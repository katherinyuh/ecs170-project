"""Stage 5 graph loader, preserving the instructor's graph/split dictionary API.

X contains all node features; y contains integer class IDs. The GCN uses the
whole graph, but the training loss must index only idx_train. See the Part A
README for the required class-balanced splits and the optional validation set.
"""

# Adapted from the instructor's Dataset_Loader_Node_Classification.py.
# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# Original license: TBD

import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


DATA_ROOT = Path(__file__).resolve().parents[2] / 'data' / 'stage_5_data'
DATASET_SPECS = {
    'cora': {'nodes': 2708, 'features': 1433, 'classes': 7, 'links': 5429,
             'train_per_class': 20, 'test_per_class': 150},
    'citeseer': {'nodes': 3312, 'features': 3703, 'classes': 6, 'links': 4715,
                 'train_per_class': 20, 'test_per_class': 200},
    'pubmed': {'nodes': 19717, 'features': 500, 'classes': 3, 'links': 44324,
               'train_per_class': 20, 'test_per_class': 200},
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sample_splits(labels, train_per_class, test_per_class,
                  validation_per_class=10, seed=42):
    """Randomly sample disjoint sets within each class, then shuffle each set."""
    for count in (train_per_class, test_per_class, validation_per_class):
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError('Per-class split counts must be nonnegative integers.')
    rng = np.random.default_rng(seed)
    groups = {key: [] for key in ('idx_train', 'idx_val', 'idx_test', 'idx_unlabeled')}
    for label in np.unique(labels):
        candidates = rng.permutation(np.flatnonzero(labels == label))
        required = train_per_class + test_per_class + validation_per_class
        if len(candidates) < required:
            raise ValueError(f'Class {label}: need {required} nodes but found {len(candidates)}.')
        a, b, c = train_per_class, train_per_class + test_per_class, required
        groups['idx_train'].append(candidates[:a])
        groups['idx_test'].append(candidates[a:b])
        groups['idx_val'].append(candidates[b:c])
        groups['idx_unlabeled'].append(candidates[c:])
    return {key: rng.permutation(np.concatenate(parts)).astype(np.int64)
            for key, parts in groups.items()}


def normalize_adjacency(edges, num_nodes):
    """Make a binary undirected graph, add one self-loop/node, and normalize.

    Returns D^(-1/2) A_tilde D^(-1/2) as a SciPy COO matrix. Existing loops
    remain weight 1, rather than being counted twice when loops are added.
    """
    directed = sp.coo_matrix(
        (np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])),
        shape=(num_nodes, num_nodes), dtype=np.float32).tocsr()
    directed.sum_duplicates()
    directed.data.fill(1.0)
    adjacency = directed.maximum(directed.T).tocsr()
    adjacency.setdiag(1.0)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = sp.diags(np.power(degree, -0.5))
    normalized = (scale @ adjacency @ scale).tocoo().astype(np.float32)
    normalized.sum_duplicates()
    return normalized


class Dataset_Loader(dataset):
    def __init__(self, seed=42, dName=None, dDescription=None,
                 validation_per_class=10, split_file=None):
        name = (dName or 'cora').lower()
        if name not in DATASET_SPECS:
            raise ValueError(f'Unknown dataset {name!r}; choose cora, citeseer, or pubmed.')
        super().__init__(name, dDescription or 'citation graph node classification')
        self.seed = 42 if seed is None else int(seed)
        self.validation_per_class = validation_per_class
        self.split_file = Path(split_file) if split_file is not None else None
        self.dataset_source_folder_path = DATA_ROOT / name
        self.data = None
        self.stats = {}

    def _read_nodes(self, path):
        node_ids, features, names = [], [], []
        width = DATASET_SPECS[self.dataset_name]['features']
        with path.open(encoding='utf-8') as source:
            for line_number, line in enumerate(source, 1):
                parts = line.split()  # Handles both tabs and repeated spaces.
                if not parts:
                    continue
                if len(parts) != width + 2:
                    raise ValueError(f'{path}:{line_number}: expected {width + 2} columns, '
                                     f'found {len(parts)}.')
                node_ids.append(int(parts[0]))
                features.append(np.asarray(parts[1:-1], dtype=np.float32))
                names.append(parts[-1])
        if not node_ids:
            raise ValueError(f'{path} contains no nodes.')
        if len(set(node_ids)) != len(node_ids):
            raise ValueError(f'{path} contains duplicate node IDs.')
        X = np.stack(features)
        if not np.isfinite(X).all():
            raise ValueError(f'{path} contains nonfinite node features.')
        # Sorted labels give the same class IDs in every Python process.
        classes = sorted(set(names))
        if len(classes) != DATASET_SPECS[self.dataset_name]['classes']:
            raise ValueError(f'{path}: unexpected number of classes ({len(classes)}).')
        self.class_names = classes
        self.label_to_id = {name: i for i, name in enumerate(classes)}
        y = np.asarray([self.label_to_id[name] for name in names], dtype=np.int64)
        return np.asarray(node_ids, dtype=np.int64), X, y

    @staticmethod
    def _read_edges(path, idx_map):
        edges = []
        with path.open(encoding='utf-8') as source:
            for line_number, line in enumerate(source, 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 2:
                    raise ValueError(f'{path}:{line_number}: each link must contain two IDs.')
                try:
                    edges.append((idx_map[int(parts[0])], idx_map[int(parts[1])]))
                except KeyError as error:
                    raise ValueError(f'{path}:{line_number}: unknown node ID {error.args[0]}.') from error
        if not edges:
            raise ValueError(f'{path} contains no links.')
        return np.asarray(edges, dtype=np.int64)

    def _validate_splits(self, splits, y):
        spec = DATASET_SPECS[self.dataset_name]
        combined = []
        for key in ('idx_train', 'idx_val', 'idx_test', 'idx_unlabeled'):
            indices = splits[key]
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(f'{key} must be a one-dimensional integer array.')
            if indices.size and (indices.min() < 0 or indices.max() >= len(y)):
                raise ValueError(f'{key} contains an out-of-range node index.')
            combined.append(indices)
        combined = np.concatenate(combined)
        if len(combined) != len(y) or len(np.unique(combined)) != len(y):
            raise ValueError('Split sets must be disjoint and together account for every node.')
        for key, count in (('idx_train', spec['train_per_class']),
                           ('idx_test', spec['test_per_class']),
                           ('idx_val', self.validation_per_class)):
            counts = np.bincount(y[splits[key]], minlength=len(self.class_names))
            if not np.all(counts == count):
                raise ValueError(f'{key} must contain exactly {count} nodes per class.')

    def _load_splits(self, node_ids, y, fingerprints):
        spec = DATASET_SPECS[self.dataset_name]
        if self.split_file is None:
            splits = sample_splits(y, spec['train_per_class'], spec['test_per_class'],
                                   self.validation_per_class, self.seed)
        else:
            with np.load(self.split_file, allow_pickle=False) as saved:
                if str(saved['dataset_name'].item()) != self.dataset_name:
                    raise ValueError('Saved split belongs to a different dataset.')
                if (not np.array_equal(saved['node_ids'], node_ids)
                        or not np.array_equal(saved['labels'], y)
                        or saved['class_names'].tolist() != self.class_names):
                    raise ValueError('Saved split does not match this node order/class mapping.')
                for key, digest in fingerprints.items():
                    if str(saved[key].item()) != digest:
                        raise ValueError(f'Saved split fingerprint mismatch: {key}.')
                self.seed = int(saved['seed'].item())
                self.validation_per_class = int(saved['validation_per_class'].item())
                splits = {key: saved[key].copy() for key in
                          ('idx_train', 'idx_val', 'idx_test', 'idx_unlabeled')}
        self._validate_splits(splits, y)
        return splits

    def load(self):
        folder = Path(self.dataset_source_folder_path)
        for name in ('node', 'link'):
            if not (folder / name).is_file():
                raise FileNotFoundError(f'Missing {folder / name}. See STAGE5_PART_A_README.md.')
        node_ids, X, y = self._read_nodes(folder / 'node')
        idx_map = {int(node_id): row for row, node_id in enumerate(node_ids)}
        edges = self._read_edges(folder / 'link', idx_map)
        normalized = normalize_adjacency(edges, len(node_ids))
        fingerprints = {'node_sha256': file_sha256(folder / 'node'),
                        'link_sha256': file_sha256(folder / 'link')}
        splits = self._load_splits(node_ids, y, fingerprints)
        indices = np.vstack((normalized.row, normalized.col)).astype(np.int64)
        A = torch.sparse_coo_tensor(torch.from_numpy(indices),
                                    torch.from_numpy(normalized.data),
                                    normalized.shape, dtype=torch.float32).coalesce()
        self.stats = {
            'dataset': self.dataset_name, 'nodes': len(node_ids),
            'features': X.shape[1], 'classes': len(self.class_names),
            'class_names': self.class_names, 'raw_link_rows': len(edges),
            'raw_self_loop_rows': int(np.sum(edges[:, 0] == edges[:, 1])),
            'normalized_adjacency_nnz': int(A._nnz()),
            'undirected_edges_without_loops': (int(A._nnz()) - len(node_ids)) // 2,
            'seed': self.seed, 'validation_per_class': self.validation_per_class,
            'feature_preprocessing': 'original float32 features; no row normalization',
            'adjacency_preprocessing': 'binary, symmetrized, one self-loop per node; D^-1/2 A D^-1/2',
            'split_sizes': {key: len(value) for key, value in splits.items()},
            'class_counts': {
                name: {'total': int(np.sum(y == label)), **{
                    key.removeprefix('idx_'): int(np.sum(y[rows] == label))
                    for key, rows in splits.items()}}
                for label, name in enumerate(self.class_names)},
            **fingerprints,
        }
        self.node_ids = node_ids
        self.data = {
            'graph': {'node': idx_map, 'edge': edges, 'X': torch.from_numpy(X),
                      'y': torch.from_numpy(y), 'class_names': self.class_names,
                      'label_to_id': self.label_to_id,
                      'utility': {'A': A, 'reverse_idx': {
                          row: int(node_id) for row, node_id in enumerate(node_ids)}}},
            'train_test_val': {key: torch.from_numpy(value) for key, value in splits.items()},
            'metadata': self.stats,
        }
        return self.data

    def save_splits(self, path):
        if self.data is None:
            raise RuntimeError('Call load() before save_splits().')
        path = Path(path)
        if path.suffix != '.npz':
            raise ValueError('Split filename must end in .npz.')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{key: value.numpy() for key, value in self.data['train_test_val'].items()},
            node_ids=self.node_ids, labels=self.data['graph']['y'].numpy(),
            class_names=np.asarray(self.class_names), dataset_name=self.dataset_name,
            seed=self.seed, validation_per_class=self.validation_per_class,
            node_sha256=self.stats['node_sha256'], link_sha256=self.stats['link_sha256'])
        return path
