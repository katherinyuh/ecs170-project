"""Shared Stage 5 metrics. All scores are fractions in [0, 1]."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from local_code.base_class.evaluate import evaluate


def _numpy(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def classification_metrics(true_y, pred_y, num_classes):
    true_y, pred_y = _numpy(true_y), _numpy(pred_y)
    if true_y.ndim != 1 or pred_y.shape != true_y.shape or true_y.size == 0:
        raise ValueError('true_y and pred_y must be matching, nonempty 1D arrays.')
    for values in (true_y, pred_y):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError('Class IDs must be integers; convert logits with argmax first.')
        if values.min() < 0 or values.max() >= num_classes:
            raise ValueError('Class ID outside the declared class range.')
    labels = np.arange(num_classes)
    results = {'accuracy': float(accuracy_score(true_y, pred_y)), 'num_nodes': len(true_y)}
    for average in ('macro', 'micro', 'weighted'):
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_y, pred_y, labels=labels, average=average, zero_division=0)
        results.update({f'precision_{average}': float(precision),
                        f'recall_{average}': float(recall), f'f1_{average}': float(f1)})
    precision, recall, f1, support = precision_recall_fscore_support(
        true_y, pred_y, labels=labels, average=None, zero_division=0)
    results['per_class'] = [
        {'class_id': int(i), 'precision': float(precision[i]), 'recall': float(recall[i]),
         'f1': float(f1[i]), 'support': int(support[i])} for i in labels]
    results['confusion_matrix'] = confusion_matrix(true_y, pred_y, labels=labels).tolist()
    return results


def evaluate_nodes(data, predictions, split='test'):
    """Evaluate full-graph logits (N x C) or predicted IDs (N,) on one split."""
    if split not in ('train', 'val', 'test'):
        raise ValueError('split must be train, val, or test.')
    y = _numpy(data['graph']['y'])
    output = _numpy(predictions)
    num_classes = len(data['graph']['class_names'])
    if output.ndim == 2:
        if output.shape != (len(y), num_classes) or not np.isfinite(output).all():
            raise ValueError('Expected finite logits with shape (number of nodes, number of classes).')
        output = output.argmax(axis=1)
    if output.shape != y.shape:
        raise ValueError('Provide predictions for every graph node, in loader row order.')
    indices = _numpy(data['train_test_val'][f'idx_{split}'])
    results = classification_metrics(y[indices], output[indices], num_classes)
    results['split'] = split
    for row, name in zip(results['per_class'], data['graph']['class_names']):
        row['class_name'] = name
    return results


class Evaluate_Metrics(evaluate):
    """Framework adapter: data = {true_y, pred_y, num_classes}."""

    def evaluate(self):
        return classification_metrics(self.data['true_y'], self.data['pred_y'],
                                      self.data['num_classes'])
