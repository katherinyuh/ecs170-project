'''
Concrete MethodModule class for Stage 5 node classification with a Graph
Convolutional Network (Kipf & Welling, 2017). Shared by Cora, Citeseer and
Pubmed: the input size and number of classes are read from the data, so the
same class works on all three.

One graph convolution layer:      H_next = A_hat @ H @ W + b
  A_hat = D^-1/2 (A + I) D^-1/2   (built by Part A's Dataset_Loader as graph['utility']['A'])

Default model (the 2-layer GCN from the paper):
  X -> Dropout -> GraphConv(in, 16) -> ReLU -> Dropout -> GraphConv(16, classes) -> class scores

Features: Part A's loader keeps the raw 0/1 word features. This model divides
each node's feature row by its sum before training (normalize_features=True, the
same preprocessing as the original GCN code). Set it to False to use raw features.

Training uses the whole graph in every step (every node passes messages to its
neighbors), but the loss only looks at the 20-per-class training nodes
(idx_train). The validation nodes (idx_val) pick the best epoch for early
stopping. The test nodes (idx_test) are only scored once, at the very end.
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import copy
import math
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from local_code.base_class.method import method


def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    # Sparse matrix multiply is not fully supported on Apple 'mps', so Macs use the CPU.
    return torch.device('cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def row_normalize(X):
    '''Divide each node's feature row by its sum (rows of all zeros stay zero).'''
    sums = X.sum(dim=1, keepdim=True)
    sums[sums == 0] = 1.0
    return X / sums


class GraphConvolution(nn.Module):
    '''One GCN layer: out = A_hat @ (H @ W) + b. A_hat is a sparse (N x N) tensor.'''

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        # Glorot / Xavier uniform, as in the original GCN code.
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, H, A):
        support = H @ self.weight                    # (N, out): transform each node's features
        out = torch.sparse.mm(A, support)            # (N, out): average over each node's neighbors + itself
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


class Method_GCN(method, nn.Module):
    data = None

    # ---- configurable settings (baseline = the paper's Cora setup) ----
    hidden_dims = (16,)          # one entry per hidden layer; () gives a 1-layer GCN
    dropout = 0.5
    learning_rate = 0.01
    weight_decay = 5e-4          # L2 penalty, applied to the first layer only (as in the paper)
    max_epoch = 200
    patience = 50                # stop if validation loss has not improved for this many epochs (None = never)
    normalize_features = True    # divide each node's features by their sum
    use_graph = True             # False replaces A_hat with I, which turns the model into a plain MLP
    seed = 42
    verbose = True
    print_every = 20

    def __init__(self, mName='GCN', mDescription='graph convolutional network', **config):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        for key, value in config.items():
            if not hasattr(Method_GCN, key):
                raise ValueError(f'Unknown GCN setting: {key}')
            setattr(self, key, value)
        self.hidden_dims = tuple(self.hidden_dims)
        self.layers = nn.ModuleList()
        self.history = {}
        self.best_epoch = None
        self.device = pick_device()

    # ------------------------------------------------------------------ model
    def build_model(self, in_features, num_classes):
        set_seed(self.seed)
        sizes = [in_features, *self.hidden_dims, num_classes]
        self.layers = nn.ModuleList(
            GraphConvolution(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1))
        self.to(self.device)

    def forward(self, X, A):
        H = X
        for i, layer in enumerate(self.layers):
            H = F.dropout(H, self.dropout, training=self.training)
            H = layer(H, A)
            if i < len(self.layers) - 1:
                H = F.relu(H)
        return H                                     # raw class scores (logits), shape (N, classes)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_table(self):
        rows = []
        for i, layer in enumerate(self.layers, 1):
            n = layer.weight.numel() + (layer.bias.numel() if layer.bias is not None else 0)
            rows.append({'layer': f'GraphConv {i}', 'shape': f'{layer.in_features} -> {layer.out_features}',
                         'parameters': n})
        return rows

    # ------------------------------------------------------------------- data
    def _inputs(self):
        graph = self.data['graph']
        X = graph['X'].float()
        if self.normalize_features:
            X = row_normalize(X)
        if self.use_graph:
            A = graph['utility']['A'].float().coalesce()
        else:
            n = X.shape[0]
            idx = torch.arange(n)
            A = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(n), (n, n)).coalesce()
        y = graph['y'].long()
        splits = {k: v.long() for k, v in self.data['train_test_val'].items()}
        return (X.to(self.device), A.to(self.device), y.to(self.device),
                {k: v.to(self.device) for k, v in splits.items()})

    # ---------------------------------------------------------------- training
    def fit(self):
        X, A, y, splits = self._inputs()
        idx_train, idx_val = splits['idx_train'], splits.get('idx_val')
        has_val = idx_val is not None and len(idx_val) > 0
        num_classes = len(self.data['graph']['class_names']) if 'class_names' in self.data['graph'] \
            else int(y.max().item()) + 1
        self.build_model(X.shape[1], num_classes)

        # Weight decay only on the first layer, like the original GCN.
        first, rest = list(self.layers[0].parameters()), [p for l in self.layers[1:] for p in l.parameters()]
        groups = [{'params': first, 'weight_decay': self.weight_decay}]
        if rest:
            groups.append({'params': rest, 'weight_decay': 0.0})
        optimizer = torch.optim.Adam(groups, lr=self.learning_rate)

        history = {'train_loss': [], 'train_accuracy': []}
        if has_val:
            history.update({'val_loss': [], 'val_accuracy': []})
        best_val, best_state, since_best = math.inf, None, 0
        start = time.time()
        for epoch in range(1, self.max_epoch + 1):
            self.train()
            optimizer.zero_grad()
            logits = self.forward(X, A)
            loss = F.cross_entropy(logits[idx_train], y[idx_train])
            loss.backward()
            optimizer.step()

            # Score this epoch with dropout off.
            self.eval()
            with torch.no_grad():
                logits = self.forward(X, A)
                train_loss = F.cross_entropy(logits[idx_train], y[idx_train]).item()
                train_acc = (logits[idx_train].argmax(1) == y[idx_train]).float().mean().item()
                history['train_loss'].append(train_loss)
                history['train_accuracy'].append(train_acc)
                if has_val:
                    val_loss = F.cross_entropy(logits[idx_val], y[idx_val]).item()
                    val_acc = (logits[idx_val].argmax(1) == y[idx_val]).float().mean().item()
                    history['val_loss'].append(val_loss)
                    history['val_accuracy'].append(val_acc)

            if has_val:
                if val_loss < best_val:
                    best_val, since_best, self.best_epoch = val_loss, 0, epoch
                    best_state = copy.deepcopy(self.state_dict())
                else:
                    since_best += 1
            if self.verbose and (epoch == 1 or epoch % self.print_every == 0):
                msg = f'Epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.3f}'
                if has_val:
                    msg += f' | val loss {val_loss:.4f} acc {val_acc:.3f}'
                print(msg)
            if has_val and self.patience is not None and since_best >= self.patience:
                if self.verbose:
                    print(f'Early stop at epoch {epoch}; best validation loss at epoch {self.best_epoch}.')
                break

        if best_state is not None:
            self.load_state_dict(best_state)       # keep the weights from the best validation epoch
        else:
            self.best_epoch = len(history['train_loss'])
        self.method_training_time = time.time() - start
        self.history = history
        return history

    def test(self):
        X, A, _, _ = self._inputs()
        self.eval()
        with torch.no_grad():
            logits = self.forward(X, A)
        return logits.cpu()

    def run(self):
        start = time.time()
        self.fit()
        t = time.time()
        logits = self.test()
        self.method_testing_time = time.time() - t
        self.method_running_time = time.time() - start
        idx_test = self.data['train_test_val']['idx_test'].long()
        y = self.data['graph']['y'].long()
        return {'logits': logits, 'pred_y': logits.argmax(1)[idx_test], 'true_y': y[idx_test],
                'history': self.history, 'best_epoch': self.best_epoch}
