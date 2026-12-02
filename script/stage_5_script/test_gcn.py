"""Checks for the shared GCN (Method_GCN).

Run from the repository root:
  python -m unittest discover -s script/stage_5_script -p 'test_gcn.py' -v
"""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import normalize_adjacency
from local_code.stage_5_code.Method_GCN import GraphConvolution, Method_GCN, row_normalize


def toy_data(seed=0):
    """Two clusters of 10 nodes, each cluster one class, linked inside the cluster only."""
    rng = np.random.default_rng(seed)
    n = 20
    y = np.repeat([0, 1], 10)
    X = rng.random((n, 6)).astype(np.float32)
    X[:10, 0] += 2.0
    X[10:, 1] += 2.0
    edges = [(i, i + 1) for i in range(9)] + [(i, i + 1) for i in range(10, 19)]
    A = normalize_adjacency(np.array(edges), n)
    A_t = torch.sparse_coo_tensor(torch.tensor(np.vstack((A.row, A.col)), dtype=torch.long),
                                  torch.tensor(A.data), A.shape).coalesce()
    splits = {'idx_train': torch.tensor([0, 1, 10, 11]), 'idx_val': torch.tensor([2, 12]),
              'idx_test': torch.tensor([5, 6, 7, 15, 16, 17]),
              'idx_unlabeled': torch.tensor([3, 4, 8, 9, 13, 14, 18, 19])}
    return {'graph': {'X': torch.tensor(X), 'y': torch.tensor(y), 'class_names': ['a', 'b'],
                      'utility': {'A': A_t}}, 'train_test_val': splits}, A.toarray()


class LayerTests(unittest.TestCase):
    def test_graph_convolution_matches_dense_formula(self):
        data, A_dense = toy_data()
        layer = GraphConvolution(6, 3)
        X = data['graph']['X']
        expected = torch.tensor(A_dense, dtype=torch.float32) @ X @ layer.weight + layer.bias
        got = layer(X, data['graph']['utility']['A'])
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)

    def test_row_normalize(self):
        X = torch.tensor([[1., 3.], [0., 0.]])
        torch.testing.assert_close(row_normalize(X), torch.tensor([[0.25, 0.75], [0., 0.]]))


class ModelTests(unittest.TestCase):
    def test_shapes_and_layer_counts(self):
        data, _ = toy_data()
        for hidden, layers in (((), 1), ((16,), 2), ((16, 8), 3)):
            model = Method_GCN(hidden_dims=hidden, verbose=False, max_epoch=2)
            model.data = data
            out = model.run()
            self.assertEqual(len(model.layers), layers)
            self.assertEqual(tuple(out['logits'].shape), (20, 2))
            self.assertEqual(len(out['pred_y']), 6)

    def test_learns_toy_graph(self):
        data, _ = toy_data()
        model = Method_GCN(verbose=False, max_epoch=200, patience=None, learning_rate=0.05)
        model.data = data
        out = model.run()
        self.assertEqual((out['pred_y'] == out['true_y']).float().mean().item(), 1.0)

    def test_same_seed_same_result(self):
        data, _ = toy_data()
        runs = []
        for _ in range(2):
            model = Method_GCN(verbose=False, max_epoch=30, seed=7)
            model.data = data
            runs.append(model.run()['logits'])
        torch.testing.assert_close(runs[0], runs[1])

    def test_test_labels_never_used_for_training(self):
        data, _ = toy_data()
        model = Method_GCN(verbose=False, max_epoch=40, seed=3)
        model.data = data
        before = model.run()['logits']
        changed = {'graph': dict(data['graph']), 'train_test_val': data['train_test_val']}
        y = data['graph']['y'].clone()
        test = data['train_test_val']['idx_test']
        y[test] = 1 - y[test]                       # flip every test label
        changed['graph']['y'] = y
        model = Method_GCN(verbose=False, max_epoch=40, seed=3)
        model.data = changed
        after = model.run()['logits']
        torch.testing.assert_close(before, after)

    def test_no_graph_option_is_identity(self):
        data, _ = toy_data()
        model = Method_GCN(verbose=False, use_graph=False)
        model.data = data
        _, A, _, _ = model._inputs()
        torch.testing.assert_close(A.to_dense(), torch.eye(20))

    def test_unknown_setting_fails(self):
        with self.assertRaises(ValueError):
            Method_GCN(hiden_dims=(4,))


if __name__ == '__main__':
    unittest.main()
