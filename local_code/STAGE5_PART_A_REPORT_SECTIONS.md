# Stage 5 — Part A report contributions

The following text covers data preparation and shared evaluation. Combine it with
the model descriptions and experimental results from Parts B–D, following the
five-page report limit. The validation split is our experimental choice.

## Section 3.1: Dataset description and partitioning

We used the instructor-provided Cora, Citeseer, and Pubmed citation graphs. Each
node file contains one node ID, its feature vector, and its class label per row;
each link file contains pairs of node IDs. Cora has 2,708 nodes with 1,433 features
and seven classes, Citeseer has 3,312 nodes with 3,703 features and six classes,
and Pubmed has 19,717 nodes with 500 features and three classes.

| Dataset | Raw link rows | Training | Validation | Testing |
|---|---:|---:|---:|---:|
| Cora | 5,429 | 140 | 70 | 1,050 |
| Citeseer | 4,715 | 120 | 60 | 1,200 |
| Pubmed | 44,324 | 60 | 30 | 600 |

Following the dataset README, we randomly sampled 20 training nodes per class.
The test sets contain 150 nodes per class for Cora and 200 nodes per class for
Citeseer and Pubmed. We additionally reserved 10 validation nodes per class from
the remaining nodes for model selection. We used NumPy's default random generator
with seed 42 and saved the node indices so every model configuration can use the
same splits. All sets are disjoint. Remaining nodes stay in the graph but their
labels are not training targets.

## Section 3.2: Data preprocessing

We mapped original node IDs to contiguous indices and encoded class names in
sorted order. Features retain their original values and are converted to float32;
class labels and split indices use int64. Following the provided loader's graph
approach, we symmetrized the connections, merged duplicate links, added one
self-loop to each node, and applied symmetric degree normalization,
`D^(-1/2) A_tilde D^(-1/2)`. Existing self-links retain weight one. The normalized
adjacency is stored as a sparse COO tensor. All nodes and links are available for
transductive message passing, while classification loss uses only training nodes.

## Section 3.3: Evaluation metrics

We provide shared functions to calculate classification accuracy and macro
precision, recall, and F1 on the selected node split. Accuracy is the proportion
of correct predictions, and each macro metric is the unweighted mean of its
per-class scores. Undefined per-class scores are assigned zero. The functions
also return micro/weighted scores and a confusion matrix. Validation metrics
support model selection; final test metrics must be supplied by the dataset
owners after training.

## Validation completed for Part A

The preparation checks cover the instructor's dataset dimensions, required
per-class split counts, split disjointness, reproducibility, node ID mapping,
finite tensors, sparse adjacency, and sparse multiplication/backpropagation.
Separate utility tests check graph normalization, known metric values, selection
of evaluation nodes, and PNG/CSV exports. These checks validate the preparation
pipeline; GCN learning curves, model scores, architecture, and ablation findings
are supplied by the other parts.
