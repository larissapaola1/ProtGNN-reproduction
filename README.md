> **Reproduction copy.** This is a reproduction of ProtGNN for Graph Deep Learning.
> Original repo: https://github.com/zaixizhang/ProtGNN
# ProtGNN experimental settings and reproduction changes

This README first lists the settings reported in the paper, then explains how this reproduction applies them. Line numbers refer to the current code and may shift after edits.

Paper: [ProtGNN: Towards Self-Explaining Graph Neural Networks](https://arxiv.org/pdf/2112.00911)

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
- Prototype projection: `T_p = 100` and `τ = 50`. Algorithm 1 requires `t > T_p`, so the first projection is at epoch 150.
- MCTS projection: `λ = 5`, 20 iterations, at most 10 child expansions per node, and `N_min = 5`.

### ProtGNN+

- Includes the ProtGNN prototype and projection settings, plus the conditional subgraph-sampling module.
- Sampling warm-up: `T_w = 200` epochs.
- Edge-weight learner: three-layer neural network.
- Budget penalty weight: `λ_b = 0.01`; subgraph budget: `B = 10`.
- The paper says SGD is used to optimize the sampling objective in Eq. (14).


## 2. Running experiments

Run from the repository root with the project environment activated:

```bash
python Results/run_experiments.py --dataset Graph-SST2 --model GIN \
  --variants 'ProtGNN+' --seeds 1 2 3 --max-epochs 500 \
  --results-dir Results_protgnn_plus_corrected
python Results/collect_results.py --results-dir Results_protgnn_plus_corrected
```

The runner accepts `--dataset`, `--model`, `--variants`, and `--seeds` independently. Use `--data-dir` to point to a shared datasets directory. Logs and checkpoints are stored under `<results-dir>/<dataset>/<variant>/<model>/seed_<seed>/`.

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

5. **Seeded graph-classification splits** (`Results/run_experiments.py:78`; `models/train_gnns.py:115–119`)
   - **BEFORE:** The loader used its default split seed of 5 for every run.
   - **FIX:** Pass the selected run seed to `get_dataloader`, so each recorded seed determines its split.

6. **Per-run checkpoints** (`Results/run_experiments.py:81`; `models/train_gnns.py:125–129, 150–158`)
   - **BEFORE:** Runs for the same dataset could overwrite each other’s checkpoints.
   - **FIX:** Set and create a separate checkpoint folder for each run, with the dataset folder as a fallback for standalone training.

7. **Graph-classification test metrics** (`models/train_gnns.py:260–268`)
   - **BEFORE:** `train_GC` printed test results but returned no metrics to the runner.
   - **FIX:** Return test accuracy and loss so `run_experiments.py` can store them in summaries.

8. **Early-stopping patience** (`Configures.py:90`)
   - **BEFORE:** Patience was 80 epochs.
   - **FIX:** Set it to 100 to give training a chance to reach the first projection at epoch 100. The paper does not specify patience, so this is a reproduction choice.

9. **Maximum training epochs** (`Results/run_experiments.py:56–59`)
   - **BEFORE:** The runner could use a different epoch limit.
   - **FIX:** Set `train_args.max_epochs = 500`, matching the paper’s maximum; early stopping can still end a run sooner.

10. **Variant configuration** (`Results/run_experiments.py:30–53`)
   - **BEFORE:** The runner did not consistently select the intended Original and ProtGNN settings.
   - **FIX:** Set `enable_prot=False` for Original and `enable_prot=True` for ProtGNN; set ProtGNN+ warm-up to 200 epochs. ProtGNN+ sampling itself remains unimplemented, as described below.

11. **Per-run training runtime** (`Results/run_experiments.py:82–90, 104–108, 112–130`)
   - **BEFORE:** Elapsed runtime was not recorded in each run’s results.
   - **FIX:** Time the full `train_GC` call and save per-seed runtime and its mean.

12. **Efficiency-results table** (`Results/collect_results.py:29–48, 63–71, 88–119, 141–158, 188–214`)
   - **BEFORE:** The collector printed only accuracy results.
   - **FIX:** Read stored runtimes and print a runtime table below the accuracy table; older runs without timing data show “no timing data.”

13. **t-SNE dependency** (`Results/tsne.py:6, 126`)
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

- The default seeds are 1, 2, and 3. The paper reports three runs on random splits.
- ProtGNN+ supports graph classification. BA-Shapes node classification supports Original and ProtGNN, including node-level MCTS projection for ProtGNN. The node-level ProtGNN+ sampler is still missing.
- The runner trains to the epoch cap with early stopping disabled. It selects the final checkpoint by validation accuracy. For ProtGNN+, only epochs after sampler warm-up are eligible.
- Check for `projection_150.json` in the run directory to confirm that the first scheduled projection completed.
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

## Run the experiment matrix on USI Rosa

[`tools/run_rosa.sh`](tools/run_rosa.sh) adds a Slurm array for the datasets
present in this checkout. Each task uses one dataset, backbone, and variant,
then runs seeds 1, 2, and 3 sequentially under the runner's existing group lock.
Each seed has a 500-epoch limit with early stopping disabled.

| Dataset | Original | ProtGNN |
| --- | --- | --- |
| BBBP, MUTAG, Graph-SST2, HIV, BA-2Motifs | GCN, GIN, GAT | GCN, GIN, GAT |
| BA-Shapes | GCN, GIN, GAT | GCN, GIN, GAT |

This gives 36 array tasks and 108 seed runs. To submit only the three
BA-Shapes ProtGNN groups, use `sbatch --array=31,33,35 tools/run_rosa.sh`.
Graph-Twitter is absent from the local data and the array. The runner records whether the Graph-SST2 bytes match
the verified author file in each run's protocol.

Connect to the USI network or VPN and sign in at `rosa.usi.ch`. Transfer the
current source, including local changes, and the processed dataset folders.
Create a Linux Python environment on Rosa using a compatible Python and the
packages in `requirements.txt`. For GPU jobs, install a PyTorch CUDA build
compatible with the allocated GPU and driver. Keep CPU and GPU results in
separate directories because the runner records the device and package versions
in the checkpoint protocol. See the [USI Rosa guide](https://www.ci.inf.usi.ch/research/resources/).

From the repository root on Rosa, with the environment active:

```bash
bash tools/run_rosa.sh --list
sinfo
PROTGNN_MAX_EPOCHS=1 PROTGNN_RESULTS_DIR="$PWD/Results_rosa_smoke" \
    sbatch --array=1 tools/run_rosa.sh
sbatch tools/run_rosa.sh
squeue -u "$USER"
```

Wait for the smoke job before submitting the full array. The default asks
for four CPUs and 16 GB per task, a 24-hour wall-time limit, and up to four
concurrent tasks. Adjust these Slurm options to your allocation. To use a
GPU, check the partition and resource names with `sinfo`, then use the
appropriate flags, for example:

```bash
PROTGNN_REQUIRE_CUDA=1 PROTGNN_RESULTS_DIR="$PWD/Results_rosa_gpu" \
    sbatch --partition=gpu --gres=gpu:1 --array=1%1 tools/run_rosa.sh
```

This runs one full BBBP ProtGNN group to validate CUDA, including projection.
Use `--array=0-35%2` for the full GPU array after the pilot. ProtGNN's search
also uses CPU time and can take much longer than a normal training epoch.

Slurm output goes to `slurm-protgnn-<job>_<task>.out`. Per-seed logs and
checkpoints go under `Results_rosa/<dataset>/<variant>/<model>/seed_<seed>`
by default, with a summary CSV and JSON in each model folder. For interrupted
graph-classification runs, resubmit the same task with the same environment
and results directory to reuse completed seeds and resume from the last
recovery checkpoint. BA-Shapes can reuse completed seeds, but interrupted
node-classification seeds restart. A half-finished prototype projection is
repeated on resume. Use `PROTGNN_DATA_DIR`, `PROTGNN_RESULTS_DIR`, or
`PROTGNN_PYTHON` to select a different data path, output path, or interpreter.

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

**`tools/run_rosa.sh`** removes the GIN/GAT exclusion and extends
`#SBATCH --array=0-33%4` to `#SBATCH --array=0-35%4`. The BA-Shapes jobs
use its supplied node masks and learn node prototypes. MCTS graph projection
runs in the graph-classification path only.


## Corrected ProtGNN+ experiment

The runner defaults to Graph-SST2, GIN, ProtGNN+, and seeds 1, 2, and 3.
It uses a 500-epoch cap with early stopping disabled. Sampling starts at
epoch 201 after the 200-epoch warm-up. Graph projection starts at epoch
150 and repeats every 50 epochs.

```bash
python Results/run_experiments.py --dataset Graph-SST2 --model GIN \
  --variants 'ProtGNN+' --seeds 1 2 3 --max-epochs 500 \
  --results-dir Results_protgnn_plus_corrected
python Results/collect_results.py --results-dir Results_protgnn_plus_corrected
```

The collector accepts the same results directory as the runner. The sampler
implementation and BA-Shapes node training from main are included.


## GAT width for ProtGNN+

[Table 4 of the paper](https://arxiv.org/pdf/2112.00911#page=11) specifies
two 128-dimensional node embeddings and a 128-dimensional prototype as
the inputs to the sampler. The paper does not specify the GAT head layout.
This branch uses eight heads with 16 dimensions each for graph classification
with ProtGNN+, yielding 128 dimensions without an extra projection layer.

**`models/GAT.py`** selects the wider encoder and prototypes only when
ProtGNN+ is enabled with prototypes:

```python
# before: all graph-classification GAT variants used 10 heads of width 10.
use_protgnn_plus = model_args.enable_prot and getattr(model_args, "enable_prot_plus", False)
gat_heads = 8 if use_protgnn_plus else model_args.gat_heads
gat_hidden = 16 if use_protgnn_plus else model_args.gat_hidden
gat_concat = use_protgnn_plus or model_args.gat_concate
self.dense_dim = gat_hidden * gat_heads
prototype_dim = self.dense_dim if use_protgnn_plus else 100
self.prototype_shape = (output_dim * model_args.num_prototypes_per_class, prototype_dim)  # after
```

The runner sizes the sampler from the prototypes, so its GAT ProtGNN+ input
is now `128 + 128 + 128 = 384`. Original and regular ProtGNN retain the
100-dimensional GAT architecture and checkpoint shapes.

**`models/protgnn_plus.py`** documents the existing sampler's support for
explicit input widths. **`projections/projections.py`** reads the prototype
width from a saved checkpoint before rebuilding the model:

```python
prototype_dim = checkpoint["net"]["model.prototype_vectors"].size(1)
model_args.enable_prot_plus = VARIANT == "ProtGNN+" and (
    model_args.model_name != "gat" or prototype_dim == 128
)
```

This supports visualization of earlier 100-dimensional GAT ProtGNN+
checkpoints. Start new 128-dimensional GAT ProtGNN+ training in a separate
results directory because the old optimizer and model state have different
tensor shapes.

### Visualization checkpoint device

`projections/projections.py` loads the checkpoint on CPU and now moves the
restored model to the device used by its input graphs before running MCTS.

```python
# before: model.eval() ran directly after restoring the CPU checkpoint.
model.to_device()  # after: align model weights and graph inputs.
model.eval()
```

### t-SNE and prototype cosine charts

`Results/tsne.py` restores the graph-level plotting script from the
`tsne_update` revision. It uses pooled graph embeddings and the checkpoint's
prototype vectors in a joint t-SNE. The cosine heatmap uses the original
prototype vectors. It accepts a separate results directory and dataset
directory so saved 500-epoch runs can be plotted directly.

```bash
python Results/tsne.py --dataset MUTAG --model GCN --seed 1 --checkpoint best \
  --results-dir /path/to/Results_mac_MUTAG_ProtGNN_500 --data-dir /path/to/datasets
```

The figures are written under `<results-dir>/charts/<dataset>/<model>/seed_<seed>/`.
The title shows the checkpoint's epoch and the saved test accuracy when
the checkpoint is the one evaluated in the final test. For a checkpoint
that predates the first MCTS projection, the title also identifies that stage.
Gray heatmap cells mark undefined cosine similarity for zero prototype vectors.
