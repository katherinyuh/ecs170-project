"""Save actual training history as CSV and loss/accuracy curves as PNG."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _validated_history(history):
    allowed = ('train_loss', 'val_loss', 'train_accuracy', 'val_accuracy')
    if 'train_loss' not in history:
        raise ValueError('History must contain train_loss.')
    arrays = {key: np.asarray(history[key], dtype=float) for key in allowed if key in history}
    length = arrays['train_loss'].size
    if length == 0 or any(a.ndim != 1 or a.size != length or not np.isfinite(a).all()
                          for a in arrays.values()):
        raise ValueError('History values must be finite, nonempty 1D sequences of equal length.')
    for key, values in arrays.items():
        if key.endswith('accuracy') and ((values < 0).any() or (values > 1).any()):
            raise ValueError('Accuracy history must use fractions between 0 and 1.')
    return arrays


def save_history(history, path):
    arrays = _validated_history(history)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['epoch', *arrays])
        for epoch, values in enumerate(zip(*arrays.values()), 1):
            writer.writerow([epoch, *values])
    return path


def save_learning_curves(history, path, title='GCN training'):
    arrays = _validated_history(history)
    has_accuracy = any(key.endswith('accuracy') for key in arrays)
    fig, axes = plt.subplots(1, 2 if has_accuracy else 1,
                             figsize=(10.5, 3.8) if has_accuracy else (6.2, 3.8), squeeze=False)
    epochs = np.arange(1, len(arrays['train_loss']) + 1)
    for column, metric in enumerate(('loss', 'accuracy') if has_accuracy else ('loss',)):
        ax = axes[0, column]
        for split in ('train', 'val'):
            key = f'{split}_{metric}'
            if key in arrays:
                ax.plot(epochs, arrays[key], label='Training' if split == 'train' else 'Validation',
                        linewidth=1.7)
        ax.set(xlabel='Epoch', ylabel=metric.capitalize())
        if metric == 'accuracy':
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path
