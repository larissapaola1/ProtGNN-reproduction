> **Reproduction copy.** This is a reproduction of ProtGNN for Graph Deep Learning.
> Original repo: https://github.com/zaixizhang/ProtGNN
# ProtGNN experimental settings and reproduction changes

This README first lists the settings reported in the paper, then explains how this reproduction applies them. Line numbers refer to the current code and may shift after edits.

Paper: [ProtGNN: Towards Self-Explaining Graph Neural Networks](https://arxiv.org/pdf/2112.00911)

## Extension experiments

The [executed notebook](notebooks/protgnn_extensions.ipynb) tests bridge detection and marked edges, ten-class image classification on CIFAR-10 superpixel graphs, and a monitor for scripted answers under review. The [corrected results and reproduction commands](Results/Corrected-Extensions/README.md) cover all three seeds. The [historical results](Results/Extension-Summary/README.md) record the earlier protocol.

## 1. Experimental settings reported in the paper

### Shared settings

- **GNN backbones:** GCN, GAT, and GIN.
- **Datasets:** MUTAG, BBBP, Graph-SST2, Graph-Twitter, and BA-Shape. BA-Shape is a node-classification task; the other listed datasets are graph-classification tasks.
- **Train / validation / test split:** 80% / 10% / 10%.
- **Repeated runs:** 3 independent runs using random data splits; results are reported as mean and standard deviation.
- **Optimizer:** Adam, learning rate `0.005`.
- **Training duration:** up to 500 epochs, with early stopping based on validation accuracy. The paper does not specify the early-stopping patience.
- **Hardware reported:** one Tesla V100 GPU.

### Original GNN

- Standard GNN classifier using the selected backbone (GCN, GAT, or GIN).
- No prototype layer or prototype losses: cluster (`Clst`), separation (`Sep`), or diversity (`Div`).

### ProtGNN

- Prototype layer enabled; `m = 5` prototypes per class.
- Loss weights: `λ₁ = 0.10` for cluster loss, `λ₂ = 0.05` for separation loss, and `λ₃ = 0.01` for diversity loss.
- Diversity threshold: `s_max = 0.3`.
- Prototype projection: starts at epoch `T_p = 100`, then repeats every `τ = 50` epochs.
- MCTS projection: `λ = 5`, 20 iterations, at most 10 child expansions per node, and `N_min = 5`.

### ProtGNN+

- Includes the ProtGNN prototype and projection settings, plus the conditional subgraph-sampling module.
- Sampling warm-up: `T_w = 200` epochs.
- Edge-weight learner: three-layer neural network.
- Budget penalty weight: `λ_b = 0.01`; subgraph budget: `B = 10`.
- The paper says SGD is used to optimize the sampling objective in Eq. (14).


## 2. Running experiments

The [reproduction results archive](new_results/) contains the saved run outputs and plots.

1. Open `experiments/run_experiments.py` and choose the experiment by editing these constants near the top:
   ```python
   DATASET = "bbbp"                   # e.g. "MUTAG", "HIV", "Graph-SST2"
   MODEL = "GIN"                      # "GCN", "GAT", or "GIN"
   SEEDS = [1, 2, 3]
   RUN_STEPS = ["ProtGNN"]            # "Original" or "ProtGNN"
   ```
   Use `RUN_STEPS = ["Original", "ProtGNN"]` to run both. You can also select the dataset, model, variants, seeds, and epoch cap with CLI flags. Run `python3 experiments/run_experiments.py --help` to see the options.

2. From the repository root, with the project environment activated, run:
   ```bash
   PYTHONPATH=. python3 ./experiments/run_experiments.py
   ```

3. Find each run’s log and checkpoints under `experiments/<DATASET>/<VARIANT>/<MODEL>/seed_<SEED>/`. The runner also writes `summary.csv` and `summary.json` in the model folder. The default BBBP run writes under `experiments/bbbp/ProtGNN/GIN/`.

4. To print the collected accuracy and runtime tables after runs finish, run:
   ```bash
   python3 ./experiments/collect_results.py
   ```

   For a first-time HIV run, PyG downloads/processes the dataset under `datasets/`. BA-Shape is node classification; the runner selects `train_NC()` for it, and its node-classification model support differs from the graph-classification models.

### ProtGNN+ and embedding plots

Use `--variants 'ProtGNN+'` to enable graph-level conditional sampling. Graph
classification with GAT uses eight 16-channel attention heads for ProtGNN+,
giving 128-dimensional node embeddings and prototypes for the sampler.
Original and regular ProtGNN retain the existing GAT width.

```bash
python experiments/run_experiments.py --dataset Graph-SST2 --model GIN \
  --variants 'ProtGNN+' --results-dir /path/to/graph-sst2-plus
python experiments/collect_results.py --results-dir /path/to/graph-sst2-plus
python experiments/tsne.py --dataset MUTAG --model GAT --seed 1 --checkpoint best \
  --variant 'ProtGNN+' --results-dir new_results/Results
```

The plotting script saves a joint t-SNE and a prototype cosine heatmap.
It can visualize historical 100-dimensional GAT ProtGNN+ checkpoints.
Use a fresh results directory to train the 128-dimensional version.

### Projections visualizer

After training a ProtGNN run, set `DATASET`, `MODEL`, `VARIANT = "ProtGNN"`, and `SEED` in `projections/projections.py` to match its checkpoint. From the repository root, run:

```bash
python3 ./projections/projections.py
```

It saves prototype subgraph images and `projection_manifest.json` under `projections/results/<DATASET>/<VARIANT>/<MODEL>/seed_<SEED>/`. The current plotter supports MUTAG; HIV needs dataset-specific plotting support.


## 3. Changes made in this reproduction: how we did it

1. **Diversity-loss weight and threshold** (`models/train_gnns.py:208–217`)
   - **BEFORE:** The diversity-loss multiplier was `0.00`.
   - **FIX:** Changed it to `0.01` to match the paper; the threshold `s_max = 0.3` is hard-coded in the same block.

2. **Prototype projection schedule** (`Configures.py:96`; `models/train_gnns.py:166–168`)
   - **BEFORE:** Projection used the old schedule.
   - **FIX:** Start at epoch 100 and attempt projection every 50 epochs afterward.

3. **Original baseline projection** (`models/train_gnns.py:166–168`)
   - **BEFORE:** Original runs could enter ProtGNN’s prototype-projection block.
   - **FIX:** Require `model_args.enable_prot`, so Original skips prototype projection.

4. **MCTS projection settings** (`Configures.py:59–65`; `my_mcts.py:108–109`)
   - **BEFORE:** The code used 10 rollouts.
   - **FIX:** Set 20 iterations, `c_puct=5` (the paper’s MCTS `λ`), up to 10 child expansions, and `N_min=5`; the rollout count controls the MCTS loop.

5. **Seeded graph-classification splits** (`experiments/run_experiments.py:78`; `models/train_gnns.py:115–119`)
   - **BEFORE:** The loader used its default split seed of 5 for every run.
   - **FIX:** Pass the selected run seed to `get_dataloader`, so each recorded seed determines its split.

6. **Per-run checkpoints** (`experiments/run_experiments.py:81`; `models/train_gnns.py:125–129, 150–158`)
   - **BEFORE:** Runs for the same dataset could overwrite each other’s checkpoints.
   - **FIX:** Set and create a separate checkpoint folder for each run, with the dataset folder as a fallback for standalone training.

7. **Graph-classification test metrics** (`models/train_gnns.py:260–268`)
   - **BEFORE:** `train_GC` printed test results but returned no metrics to the runner.
   - **FIX:** Return test accuracy and loss so `run_experiments.py` can store them in summaries.

8. **Early stopping** (`experiments/run_experiments.py`)
   - The experiment runner disables early stopping and selects the checkpoint by validation accuracy.

9. **Maximum training epochs** (`experiments/run_experiments.py`)
   - The runner defaults to 500 epochs per seed. Use `--max-epochs` to set a smaller cap.

10. **Variant configuration** (`experiments/run_experiments.py`)
   - Original uses the backbone classifier. ProtGNN uses prototype similarities. For graph classification, ProtGNN+ also trains the conditional sampler after 200 warm-up epochs.

11. **Per-run training runtime** (`experiments/run_experiments.py:82–90, 104–108, 112–130`)
   - **BEFORE:** Elapsed runtime was not recorded in each run’s results.
   - **FIX:** Time the full `train_GC` call and save per-seed runtime and its mean.

12. **Efficiency-results table** (`experiments/collect_results.py:29–48, 63–71, 88–119, 141–158, 188–214`)
   - **BEFORE:** The collector printed only accuracy results.
   - **FIX:** Read stored runtimes and print a runtime table below the accuracy table; older runs without timing data show “no timing data.”

13. **t-SNE dependency** (`experiments/tsne.py:6, 126`)
   - **BEFORE:** Running t-SNE failed if scikit-learn was not installed.
   - **FIX:** Install it with `pip install scikit-learn`. It still needs to be added to `requirements.txt` for repeatable setup on another machine.

14. **Environment compatibility** (details in `REPRODUCTION_LOG.md`)
   - **BEFORE:** The released code hit compatibility/device issues with the local PyTorch/PyG versions and CPU setup.
   - **FIX:** Use the CPU/device adjustments, remove the unused PyG `topk` import, and create the missing log folder, as recorded in the reproduction log.

15. **MCTS projection candidate handling** (`models/train_gnns.py:172, 180, 184–185`)
   - **BEFORE:** The best score began at zero and `proj_prot` could remain unset, causing an `UnboundLocalError` when no score beat zero.
   - **FIX:** Initialize the score to negative infinity and `proj_prot` to `None`, ignore non-finite scores, and raise a clear error if no valid candidate exists before assignment.

16. **Original BA-Shape loss** (`models/train_gnns.py:381–402`)
   - **BEFORE:** Original BA-Shape training accessed `prototype_class_identity` and calculated prototype losses even though the Original GAT/GIN node models have no prototype layer, causing an `AttributeError` (or a distance-related `TypeError`).
   - **FIX:** Put both the prototype-class lookup and all prototype-loss calculations inside `if model_args.enable_prot:`. Original skips that block and trains with cross-entropy alone.

17. **Node-classification model return values** (`models/__init__.py:73–83`)
   - **BEFORE:** The wrapper expected four values, but GAT/GIN node-classification models return three (logits, probabilities, embeddings), causing an unpacking `ValueError`.
   - **FIX:** Accept either three or four values and use an empty prototype-distance list when the model returns three, allowing the Original node-classification path to continue.

## 4. Reproduction limits and deviations

- The runner currently uses three seeds like the paper. Randomness might give different results.
- The default configuration is BBBP, GIN, and ProtGNN. Pass CLI flags to select another combination.
- The ProtGNN+ sampler is implemented for graph classification. BA-Shapes uses the separate node-classification training path.
- In the default schedule, the first prototype projection is at epoch 150. A run with a smaller epoch cap can finish before that step.
- Runtime currently measures the full `train_GC` call, including data loading, training, projection, test evaluation, and checkpoint writing. Use the same timing method and machine for every method you compare.

## ProtGNN projection for disconnected BBBP graphs

At epoch 150, BBBP training reached its first scheduled prototype projection.
Some BBBP molecules have multiple connected components, so MCTS raised
`ValueError` before finishing projection. The training and evaluation splits
continue to use the original molecule graphs. Projection searches every
component using the existing per-tree rollout count and preserves node IDs
from the original molecule.

### `my_mcts.py`

```diff
- if not self.root or not nx.is_connected(self.topology):
-     raise ValueError("MCTS requires a nonempty connected input graph")
+ if not self.root:
+     raise ValueError("MCTS requires a nonempty input graph")
+ self.component_roots = [
+     tuple(sorted(component)) for component in nx.connected_components(self.topology)
+ ]

- def search_tree(graph, rollout_count, exploration):
-     root = graph.root
+ def search_tree(graph, root, rollout_count, exploration):

- job = search_tree(trees[graph_no], mcts_args.rollout, mcts_args.c_puct)
- pending.append((graph_no, prototype_id, job, next(job)))
+ tree = trees[graph_no]
+ for root in tree.component_roots:
+     job = search_tree(tree, root, mcts_args.rollout, mcts_args.c_puct)
+     pending.append((graph_no, prototype_id, job, next(job)))

- _, _, nodes, score, embedding = next(search_block(gnnNet, prototype.reshape(1, -1), [data], [[0]]))
+ candidates = search_block(gnnNet, prototype.reshape(1, -1), [data], [[0]])
+ _, _, nodes, score, embedding = max(
+     candidates, key=lambda candidate: (candidate[3], -len(candidate[2]))
+ )
```

### BA-Shapes ProtGNN changes by file

**`models/GIN.py` and `models/GAT.py`** add a prototype head to the node
classifier. The old linear classifier still handles Original. GAT uses
`heads_width = model_args.gat_heads if model_args.gat_concate else 1`
and `self.dense_dim = model_args.gat_hidden * heads_width` to match the
attention layer's output width.

```python
# In the node classifier constructor
self.enable_prot = model_args.enable_prot
if self.enable_prot:
    initialize_node_prototypes(
        self, self.dense_dim, output_dim, model_args.num_prototypes_per_class
    )
else:
    self.gnn_layers.append(nn.Linear(self.dense_dim, output_dim))

# In forward, before the Original classifier
if self.enable_prot:
    distances = squared_distances(emb, self.prototype_vectors)
    logits = self.last_layer(prototype_similarity(distances))
    return logits, self.Softmax(logits), emb, distances
```

**`models/prototype_math.py`** adds the shared initializer. It creates one
row per prototype with the node embedding's width. It initializes each
prototype's connection to its class to one and all other connections to zero.

```python
model.num_prototypes = num_classes * prototypes_per_class
model.prototype_shape = (model.num_prototypes, embedding_dim)
model.prototype_vectors = torch.nn.Parameter(torch.rand(model.prototype_shape))
model.last_layer = torch.nn.Linear(model.num_prototypes, num_classes, bias=False)
labels = torch.arange(num_classes).repeat_interleave(prototypes_per_class)
identity = F.one_hot(labels, num_classes).to(model.prototype_vectors.dtype)
model.register_buffer("prototype_class_identity", identity, persistent=False)
with torch.no_grad():
    model.last_layer.weight.copy_(identity.T)
```

**`models/train_gnns.py`** uses the existing prototype cost function for
all three node backbones. Previously, multiplying by a zero mask could make
an ineligible prototype win the minimum, and the cost used all node labels.
The corrected loss retains the node training coefficients.

```python
cluster_cost, separation_cost, diversity = prototype_costs(
    min_distances[data.train_mask],
    data.y[data.train_mask],
    node_model.prototype_vectors,
    node_model.prototype_class_identity,
)
loss = loss + 0.1 * cluster_cost + 0.1 * separation_cost + 0.001 * diversity
```
