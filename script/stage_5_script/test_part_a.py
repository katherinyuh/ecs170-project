"""Focused checks for split leakage, graph normalization, metrics and plot exports.

Run: python -m unittest discover -s script/stage_5_script -p 'test_part_a.py' -v
"""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import (
    normalize_adjacency, sample_splits,
)
from local_code.stage_5_code.Evaluate_Metrics import classification_metrics, evaluate_nodes
from local_code.stage_5_code.Plot_Utils import save_history, save_learning_curves


class SplitTests(unittest.TestCase):
    def test_balanced_disjoint_reproducible(self):
        y = np.repeat(np.arange(3), 50)
        a = sample_splits(y, 20, 15, 10, seed=42)
        b = sample_splits(y, 20, 15, 10, seed=42)
        c = sample_splits(y, 20, 15, 10, seed=43)
        for key, count in (('idx_train', 20), ('idx_test', 15), ('idx_val', 10), ('idx_unlabeled', 5)):
            np.testing.assert_array_equal(np.bincount(y[a[key]], minlength=3), [count] * 3)
            np.testing.assert_array_equal(a[key], b[key])
        joined = np.concatenate(list(a.values()))
        np.testing.assert_array_equal(np.sort(joined), np.arange(len(y)))
        self.assertFalse(np.array_equal(a['idx_train'], c['idx_train']))

    def test_insufficient_class_fails(self):
        with self.assertRaises(ValueError):
            sample_splits(np.zeros(29, dtype=int), 20, 10, 0)

    def test_zero_validation_and_invalid_count(self):
        self.assertEqual(len(sample_splits(np.zeros(30, dtype=int), 20, 10, 0)['idx_val']), 0)
        with self.assertRaises(ValueError):
            sample_splits(np.zeros(30, dtype=int), 20, 10, -1)


class AdjacencyTests(unittest.TestCase):
    def test_normalization_with_duplicate_links_existing_loop_and_isolated_node(self):
        edges = np.array([[0, 0], [0, 1], [0, 1], [1, 0], [1, 2]])
        binary = np.array([[1, 1, 0, 0], [1, 1, 1, 0],
                           [0, 1, 1, 0], [0, 0, 0, 1]], dtype=float)
        d = np.diag(1 / np.sqrt([2, 3, 2, 1]))
        np.testing.assert_allclose(normalize_adjacency(edges, 4).toarray(), d @ binary @ d,
                                   rtol=1e-6, atol=1e-7)


class MetricTests(unittest.TestCase):
    def test_known_multiclass_scores(self):
        results = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
        self.assertAlmostEqual(results['accuracy'], 0.75)
        self.assertAlmostEqual(results['precision_macro'], 5 / 6)
        self.assertAlmostEqual(results['recall_macro'], 0.75)
        self.assertAlmostEqual(results['f1_macro'], 11 / 15)
        self.assertEqual(results['confusion_matrix'], [[1, 1], [0, 2]])

    def test_evaluation_uses_only_selected_nodes(self):
        data = {'graph': {'y': torch.tensor([0, 1, 0, 1]), 'class_names': ['A', 'B']},
                'train_test_val': {'idx_test': torch.tensor([2, 3]), 'idx_train': torch.tensor([0, 1])}}
        logits = torch.tensor([[0., 1.], [1., 0.], [1., 0.], [0., 1.]])
        self.assertEqual(evaluate_nodes(data, logits, 'test')['accuracy'], 1.0)
        self.assertEqual(evaluate_nodes(data, logits, 'train')['accuracy'], 0.0)

    def test_undefined_predictions_and_bad_inputs(self):
        results = classification_metrics(np.array([0, 1]), np.array([0, 0]), 2)
        self.assertEqual(results['per_class'][1]['precision'], 0.0)
        with self.assertRaises(ValueError):
            classification_metrics(np.array([0, 1]), np.array([0.2, 0.8]), 2)
        with self.assertRaises(ValueError):
            classification_metrics(np.array([0, 1]), np.array([0, 2]), 2)


class PlotTests(unittest.TestCase):
    def test_png_and_csv_export(self):
        # Test fixture only, never reported as a model's experimental results.
        history = {'train_loss': [1.1, 0.8], 'val_loss': [1.2, 0.9],
                   'train_accuracy': [0.5, 0.7], 'val_accuracy': [0.4, 0.6]}
        with tempfile.TemporaryDirectory() as directory:
            image = save_learning_curves(history, Path(directory) / 'curve.png')
            self.assertEqual(image.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            csv_file = save_history(history, Path(directory) / 'history.csv')
            with csv_file.open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([r['epoch'] for r in rows], ['1', '2'])
            self.assertEqual(float(rows[1]['train_loss']), 0.8)

    def test_bad_history_fails(self):
        for history in ({'train_loss': []}, {'train_loss': [1.], 'val_loss': [1., 2.]},
                        {'train_loss': [float('nan')]},
                        {'train_loss': [1.], 'train_accuracy': [70.]}):
            with self.assertRaises(ValueError):
                save_learning_curves(history, '/unused.png')


if __name__ == '__main__':
    unittest.main()
