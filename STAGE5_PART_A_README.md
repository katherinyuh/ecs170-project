# Stage 5 — Part A: graph data and shared utilities

Part A prepares Cora, Citeseer, and Pubmed for the team's GCN experiments.
It includes a loader compatible with the instructor's return format, reproducible
class-balanced splits, evaluation functions, plotting functions, and validation
scripts. The GCN implementation and its training experiments belong to Parts B–D.

## Quick start

Extract `Stage5_PartA.zip` into the root of the existing `ecs170-project` repository.
It includes the correctly organized instructor data, so files do not need renaming.
Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
python script/stage_5_script/check_graph_data.py
python -m unittest discover -s script/stage_5_script -p test_part_a.py -v
```

Alternatively, open `Stage5_PartA_Colab.ipynb` in Google Colab and run its cells.
The notebook asks for `Stage5_PartA.zip` and runs the same preparation and checks.
It does not train a GCN.

To recreate the saved splits and summaries from the organized files:

```bash
python script/stage_5_script/prepare_graph_data.py
```

If starting from the original downloads instead, this command also organizes them:

```bash
python script/stage_5_script/prepare_graph_data.py --source /path/to/downloads
```

`--source` accepts either dataset folders such as `downloads/cora/node` and
`downloads/cora/link`, or the six uploaded files `node`, `node(1)`, `node(2)`,
`link`, `link(1)`, `link(2)`. Datasets are identified by feature count, not by
assuming the numbering indicates a particular dataset. The attached files map to:

| Dataset | Uploaded node file | Uploaded link file |
|---|---|---|
| Cora | `node(1)` | `link(1)` |
| Citeseer | `node` | `link` |
| Pubmed | `node(2)` | `link(2)` |

The organized paths are `data/stage_5_data/{cora,citeseer,pubmed}/{node,link}`.

## Required splits and team settings

| Dataset | Nodes | Features | Classes | Raw link rows | Train | Validation | Test | Remaining |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 7 | 5,429 | 140 | 70 | 1,050 | 1,448 |
| Citeseer | 3,312 | 3,703 | 6 | 4,715 | 120 | 60 | 1,200 | 1,932 |
| Pubmed | 19,717 | 500 | 3 | 44,324 | 60 | 30 | 600 | 19,027 |

- Training: exactly 20 randomly selected nodes per class for every dataset.
- Testing: 150 per class for Cora; 200 per class for Citeseer and Pubmed.
- Validation: 10 per class, a team choice added for model selection. The instructor
  README specifies training/testing counts, not this validation count.
- Seed: 42, using NumPy `default_rng`. Classes are sorted before encoding and
  sampling. Each split is shuffled after class-balanced sampling.
- Training, validation, testing, and remaining node indices do not overlap.
- All nodes and links stay in the graph. Remaining nodes are treated as unlabeled
  for training; their labels are not training targets.

Use the supplied `stage5_part_a_outputs/*_splits.npz` files for every baseline and
ablation. The loader verifies the original node order, class mapping, and SHA-256
fingerprints before applying a saved split. Only regenerate a split deliberately,
and rerun all experiments if the agreed split changes.

Ten validation nodes/class fits Cora's smallest class, Rule_Learning: its 180
nodes are divided into 20 training, 150 testing, and 10 validation nodes.

## Graph preparation

Each whitespace-separated node row is `<node_id> <features...> <class_label>`.
Original IDs are mapped to contiguous row indices, with a reverse lookup retained.
The loader uses the original features as float32, without feature row normalization.
It encodes labels as int64 using sorted class names.

The instructor describes link rows `A B` as citations from B to A. Following the
provided loader's approach, graph connectivity is symmetrized for GCN message
passing. Duplicate/reciprocal links become binary connections. Each node receives
one self-loop, including nodes that already have a self-link. This avoids doubling
the 124 existing self-links in the uploaded Citeseer file.

Let `A_tilde` be this binary, symmetric adjacency including self-loops. We return
`D^(-1/2) A_tilde D^(-1/2)`, where D contains its row degrees. The result is a
coalesced PyTorch sparse COO tensor; a dense N-by-N adjacency is never created.
The raw link-row counts in the table differ from unique undirected edge counts
because raw rows can contain reciprocal links and self-links.

## Interface for Parts B–D

```python
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

loader = Dataset_Loader(
    dName='cora',  # or 'citeseer' / 'pubmed'
    split_file='stage5_part_a_outputs/cora_splits.npz',
)
data = loader.load()
graph = data['graph']
split = data['train_test_val']
X, y, A = graph['X'], graph['y'], graph['utility']['A']
idx_train, idx_val, idx_test = split['idx_train'], split['idx_val'], split['idx_test']
```

| Value | Meaning |
|---|---|
| `X` | float32 tensor, N nodes by F features |
| `y` | int64 tensor, length N; encoded class IDs |
| `A` | float32 sparse normalized adjacency, N by N |
| `graph['edge']` | Raw link endpoints mapped to contiguous row indices |
| `graph['class_names']` | Class name at each encoded class ID |
| `graph['node']` | Original integer node ID → row index |
| `graph['utility']['reverse_idx']` | Row index → original integer node ID |
| `idx_train`, `idx_val`, `idx_test` | int64 tensors of disjoint node row indices |
| `split['idx_unlabeled']` | Remaining graph node indices |
| `data['metadata']` | Dataset counts, split counts, preprocessing, and fingerprints |

The model should accept all node features and the full adjacency, and return logits
with shape `(N, number_of_classes)`. For example, once the team's model exists:

```python
import torch.nn.functional as F

logits = model(X, A)  # Adapt argument order to the team's GCN implementation.
loss = F.cross_entropy(logits[idx_train], y[idx_train])
```

Choose architecture/settings and checkpoints using validation loss/metrics. After
that choice, evaluate the selected model on test nodes. The full graph's features
and links are available for transductive message passing, while the training loss
uses only training labels.

```python
import json
import torch
from local_code.stage_5_code.Evaluate_Metrics import evaluate_nodes

model.eval()
with torch.no_grad():
    logits = model(X, A)
metrics = evaluate_nodes(data, logits, split='test')
print(json.dumps(metrics, indent=2))
```

The main report scores are `accuracy`, `precision_macro`, `recall_macro`, and
`f1_macro`. Scores are fractions in [0,1]; multiply by 100 if reporting percentages.
Macro scores give equal weight to each class. Micro/weighted scores, per-class
metrics, and a confusion matrix are also returned. An undefined precision/recall/F1
is assigned zero. The evaluator indexes the requested split automatically.

## Save actual learning curves

At each training epoch, record training loss and, if desired, validation loss and
training/validation accuracy. Accuracy values must be fractions, not percentages.

```python
from local_code.stage_5_code.Plot_Utils import save_history, save_learning_curves

history = {
    'train_loss': train_losses,
    'val_loss': val_losses,
    'train_accuracy': train_accuracies,
    'val_accuracy': val_accuracies,
}
save_history(history, 'result/stage_5_result/cora/baseline/history.csv')
save_learning_curves(history, 'result/stage_5_result/cora/baseline/learning_curves.png',
                     title='Cora — GCN baseline')
```

Only `train_loss` is mandatory. The loss plot uses epoch on the x-axis and loss on
the y-axis, as the report template requests. Part A includes these plotting
functions; experimental learning curves and model scores are produced by the
dataset owners when they train their models.

## Files to share and upload

Upload these paths to the existing repository, preserving folder structure:

- `local_code/stage_5_code/Dataset_Loader_Node_Classification.py`
- `local_code/stage_5_code/Evaluate_Metrics.py`
- `local_code/stage_5_code/Plot_Utils.py`
- `script/stage_5_script/` (preparation/check/test scripts)
- `stage5_part_a_outputs/` (the three split files, summaries and validation record)
- `STAGE5_PART_A_README.md`, `STAGE5_PART_A_REPORT_SECTIONS.md`
- `Stage5_PartA_Colab.ipynb`
- Updated `requirements.txt` (adds SciPy)

The full download also includes the original `local_code` package/base-class files
needed to run it separately. Those files are unchanged from the repository.
Raw `data/` files stay local; they are already covered by the repository's
`.gitignore`. Share the complete zip with teammates who need the data. Generated
model results can follow the existing `result/stage_5_result/` convention.

Part A's fixed splits and summaries use `stage5_part_a_outputs/` so they can be
tracked normally even though the project's general `result/` folder is ignored.
`STAGE5_PART_A_REPORT_SECTIONS.md` contains concise text for the report editor.
