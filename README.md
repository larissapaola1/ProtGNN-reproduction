> **Reproduction copy.** This is a reproduction of ProtGNN for Graph Deep Learning.
> Original repo: https://github.com/zaixizhang/ProtGNN
# ProtGNN experimental settings and reproduction changes

This README first lists the settings reported in the paper, then explains how this reproduction applies them. Line numbers refer to the current code and may shift after edits.

Update the change log in this README with every project change. Record the previous behavior, the new behavior, the affected files and lines, and the checks run. Record any differences from the paper or effects on existing results.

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
- Prototype projection: starts at epoch `T_p = 100`, then repeats every `τ = 50` epochs.
- MCTS projection: `λ = 5`, 20 iterations, at most 10 child expansions per node, and `N_min = 5`.

### ProtGNN+

- Includes the ProtGNN prototype and projection settings, plus the conditional subgraph-sampling module.
- Sampling warm-up: `T_w = 200` epochs.
- Edge-weight learner: three-layer neural network.
- Budget penalty weight: `λ_b = 0.01`; subgraph budget: `B = 10`.
- The paper says SGD is used to optimize the sampling objective in Eq. (14).


## 2. Running experiments

1. Open `Results/run_experiments.py` and choose the experiment by editing these constants near the top:
   ```python
   DATASET = "MUTAG"                  # e.g. "MUTAG", "bbbp", "Graph-SST2"
   MODEL = "GCN"                      # "GCN", "GAT", or "GIN"
   SEEDS = [1]                        # use [1, 2, 3] for three runs
   RUN_STEPS = ["ProtGNN+"]           # "Original", "ProtGNN", or "ProtGNN+"
   ```
   The runner supports ProtGNN+ for graph classification. Set `SEEDS = [1, 2, 3]` for the paper’s three-run protocol and choose the variants to compare. For a ProtGNN+ run, check for `Sampler phase started at epoch 200` and subsequent `Sampler Epoch:` entries. The best checkpoint should include a `sampler` state. Running the same dataset, variant, model, and seed again overwrites its output files.

2. From the repository root, with the project environment activated, run:
   ```bash
   PYTHONPATH=. python3 ./Results/run_experiments.py
   ```

3. Find each run’s log and checkpoints under `Results/<DATASET>/<VARIANT>/<MODEL>/seed_<SEED>/`. The runner also writes `summary.csv` and `summary.json` in the model folder. The current selection writes to `Results/MUTAG/ProtGNN+/GCN/`.

4. To print the collected accuracy and runtime tables after runs finish, run:
   ```bash
   python3 ./Results/collect_results.py
   ```

   For a first-time HIV run, PyG downloads/processes the dataset under `datasets/`. BA-Shape is node classification; the runner selects `train_NC()` for it, and its node-classification model support differs from the graph-classification models.

### Projections visualizer

To reproduce the style of Figure 4 with a saved BBBP GCN checkpoint, run this from the repository root with the project environment active:

```bash
python Results/tsne.py --dataset bbbp --seed 1 --checkpoint latest
```

Change `--dataset` to select another saved ProtGNN GCN run. Dataset names are case-insensitive. For example:

```bash
python Results/tsne.py --dataset MUTAG --seed 1
python Results/tsne.py --dataset Graph-SST2 --seed 1 --max-graphs 2000
```

`--max-graphs` optionally samples the graph dots with a fixed seed for faster t-SNE on larger datasets. All prototypes still appear in both figures. A sampled plot's default filename records the sample size.

Use `--model GIN` or `--model GAT` to plot a saved run with another backbone. The default is `GCN`, and model names are case-insensitive.

```bash
python Results/tsne.py --dataset MUTAG --model GIN --seed 1
python Results/tsne.py --dataset MUTAG --model GAT --seed 1
```

The script writes `embedding_latest_epoch_100_tsne.png` and `embedding_latest_epoch_100_cosine.png` to `Results/charts/bbbp/GCN/seed_1/`. The general layout is `Results/charts/<dataset>/<GNN>/seed_<seed>/`. With `--checkpoint best`, it plots the validation-selected model and includes `best` and that checkpoint's epoch in both filenames. For these BBBP checkpoints, `best` was saved at epoch 0 and `latest` at epoch 100. Use `--dataset MUTAG` for MUTAG or `--output PATH` for a custom t-SNE PNG path. The heatmap is saved beside it.

Dots are whole-graph embeddings colored by their dataset labels. Stars are prototypes colored by their assigned classes. Both go through the same t-SNE fit. The heatmap instead compares the original prototype vectors. Cosine similarity is the dot product after dividing each vector by its length. Values near 1 indicate similar directions, 0 indicates perpendicular directions, and −1 indicates opposite directions. The diagonal is each vector compared with itself. Dark dividers separate the assigned classes. The terminal reports counts of unique same-class pairs above the diversity-loss threshold of 0.30 and at or above the diagnostic cutoff of 0.95.

After training, set `DATASET`, `MODEL`, `VARIANT` (`"ProtGNN"` or `"ProtGNN+"`), and `SEED` in `projections/projections.py` to match its checkpoint. From the repository root, run:

```bash
python3 ./projections/projections.py
```

It saves prototype subgraph images and `projection_manifest.json` under `projections/results/<DATASET>/<VARIANT>/<MODEL>/seed_<SEED>/`. The plotter supports MUTAG and draws MCTS matches from the training set. A separate plotting workflow would be needed to draw the sampler’s edge masks on test graphs as in the paper.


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
   - **FIX:** Use `enable_prot` for prototype learning and `enable_prot_plus` to activate the sampler. Keep the 10-epoch classifier warm-up separate from the 200-epoch sampler warm-up.

11. **Per-run training runtime** (`Results/run_experiments.py:82–90, 104–108, 112–130`)
   - **BEFORE:** Elapsed runtime was not recorded in each run’s results.
   - **FIX:** Time the full `train_GC` call and save per-seed runtime and its mean.

12. **Efficiency-results table** (`Results/collect_results.py:29–48, 63–71, 88–119, 141–158, 188–214`)
   - **BEFORE:** The collector printed only accuracy results.
   - **FIX:** Read stored runtimes and print a runtime table below the accuracy table; older runs without timing data show “no timing data.”

13. **t-SNE embeddings and prototypes** ([`Results/tsne.py`](Results/tsne.py), lines 25–99; [`requirements.txt`](requirements.txt), line 5)
   - **BEFORE:** The notebook-style draft had placeholder data and model loading; its fallback read class probabilities from `out[1]`.
   - **FIX:** Load the local data, restore a saved ProtGNN GCN model, extract the fourth forward return value, and fit t-SNE jointly with the learned prototypes. Add the tested scikit-learn version to the requirements.

   ```python
   model.load_state_dict(checkpoint["net"])
   _, _, _, graph_embedding, _ = model(batch)
   prototypes = model.model.prototype_vectors.detach().cpu().numpy()
   points = np.vstack((graphs, prototypes))
   ```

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

## 4. ProtGNN+ implementation changes by file

This section records the original integration edits from the project notes and the later fixes. Line numbers refer to the current branch.

Expand the code under each file name to see the implementation. In the diffs, `+` marks added lines and `-` marks removed lines relative to the branch's base commit. The sampler is a new file, so its full source is shown. These are snapshots of the code at the time of this update.

### [Configures.py](Configures.py)

<details>
<summary>Show the exact code diff</summary>

```diff
@@ -48,3 +48,8 @@ class ModelParser():
         self.num_gat_layer = 3
-
+        self.enable_prot_plus = False    #addition for protgnn+: change turn the sampler on/off
+        self.budget = 10                 #addition for protgnn+: B in Eq. 14
+        self.lambda_b = 0.01             #addition for protgnn+: λ_b in Eq. 14
+        self.budget_undirected = True     # count each undirected edge once in the budget
+
+

@@ -98,2 +103,4 @@ class TrainParser():
         self.nearest_graphs = 10                       # number of graphs in projection
+        self.sampler_lr = 0.005                        # my choice; the paper only says "SGD"
+
```

</details>

The initial integration added the sampler settings that the earlier training path lacked.

| Lines | Setting added | Purpose |
|---|---|---|
| 49 | `self.enable_prot_plus = False` | Keeps the sampler opt-in. The experiment runner enables it for the ProtGNN+ variant. |
| 50 | `self.budget = 10` | Sets the soft subgraph budget `B` in Eq. (14). |
| 51 | `self.lambda_b = 0.01` | Sets the budget penalty weight from the paper. |
| 52 | `self.budget_undirected = True` | Counts each undirected bond once when it is stored in both directions. |
| 104 | `self.sampler_lr = 0.005` in `TrainParser` | Sets the SGD learning rate chosen for this reproduction. The paper does not report a sampler learning rate. |

### [models/train_gnns.py](models/train_gnns.py)

<details>
<summary>Show the exact code diff</summary>

```diff
@@ -15,3 +15,4 @@ from my_mcts import mcts
 from tqdm import tqdm
-
+from models.protgnn_plus import (ConditionalSubgraphSampler, train_sampler_epoch, ##change: add protgnn+
+                                pruned_logits, sanity_check_masking)              ##change: add protgnn+

@@ -107,2 +108,7 @@ elayers.to(model_args.device)
 def train_GC(clst, sep):
+    #before: ProtGNN+ could be requested without enough epochs to train its sampler.
+    #after: check the epoch limit before loading data or writing checkpoints.
+    if model_args.enable_prot and model_args.enable_prot_plus:
+        if train_args.max_epochs <= train_args.sampling_epochs:
+            raise ValueError("ProtGNN+ requires max_epochs > sampling_epochs.")
     # attention the multi-task here
@@ -134,2 +140,9 @@ def train_GC(clst, sep):
     optimizer = Adam(gnnNets.parameters(), lr=train_args.learning_rate, weight_decay=train_args.weight_decay)
+    plus = model_args.enable_prot and model_args.enable_prot_plus                           #protgnn addition
+    sampler = sampler_opt = None                                                            #protgnn addition
+    plus_started = False                                                                    #protgnn addition
+    if plus:                                                                                #protgnn addition
+        dim = gnnNets.model.prototype_vectors.size(1)                                       #protgnn addition
+        sampler = ConditionalSubgraphSampler(dim, dim).to(model_args.device)                #protgnn addition
+        sampler_opt = torch.optim.SGD(sampler.parameters(), lr=train_args.sampler_lr)       #protgnn addition

@@ -144,3 +157,4 @@ def train_GC(clst, sep):

-    best_acc = 0.0
+    #before: best_acc = 0.0
+    best_acc = float("-inf")  #after: allow a first checkpoint with 0% accuracy.
     data_size = len(dataset)
@@ -236,2 +250,17 @@ def train_GC(clst, sep):

+        plus_active = plus and epoch >= train_args.sampling_epochs                                      #changes for protgnn+
+        if plus_active:                                                                                 #changes for protgnn+
+            if not plus_started:                                                                        #changes for protgnn+
+                plus_started = True                                                                     #changes for protgnn+
+                #before: best_acc, early_stop_count = 0.0, 0
+                best_acc, early_stop_count = float("-inf"), 0  #after: always save the first sampler checkpoint.
+                sanity_check_masking(gnnNets, next(iter(dataloader['train'])))                          #changes for protgnn+
+                print(f"Sampler phase started at epoch {epoch}")                                        #changes for protgnn+
+            s_loss = train_sampler_epoch(gnnNets, sampler, sampler_opt, dataloader['train'],            #changes for protgnn+
+                                        model_args.budget, model_args.lambda_b,                         #changes for protgnn+
+                                        model_args.budget_undirected)                                   #changes for protgnn+
+            print(f"Sampler Epoch:{epoch} | Loss: {s_loss:.4f}")                                        #changes for protgnn+
+
+
+
         # report train msg
@@ -242,3 +271,3 @@ def train_GC(clst, sep):
         # report eval msg
-        eval_state = evaluate_GC(dataloader['eval'], gnnNets, criterion)
+        eval_state = evaluate_GC(dataloader['eval'], gnnNets, criterion, sampler if plus_active else None) #changes for protgnn+
         print(f"Eval Epoch: {epoch} | Loss: {eval_state['loss']:.3f} | Acc: {eval_state['acc']:.3f}")
@@ -254,3 +283,4 @@ def train_GC(clst, sep):

-        if early_stop_count > train_args.early_stopping:
+        #before: if early_stop_count > train_args.early_stopping:
+        if early_stop_count > train_args.early_stopping and (not plus or plus_started):  #after
             break
@@ -261,3 +291,4 @@ def train_GC(clst, sep):
         if is_best or epoch % train_args.save_epoch == 0:
-            save_best(ckpt_dir, epoch, gnnNets, model_args.model_name, eval_state['acc'], is_best)
+            save_best(ckpt_dir, epoch, gnnNets, model_args.model_name, eval_state['acc'],
+                        is_best, sampler if plus_active else None) #changes: protgnn+

@@ -268,3 +299,7 @@ def train_GC(clst, sep):
     gnnNets.update_state_dict(checkpoint['net'])
-    test_state, _, _ = test_GC(dataloader['test'], gnnNets, criterion)
+    #addition for protgnn+
+    if plus_started:
+        sampler.load_state_dict(checkpoint['sampler'])
+    test_state, _, _ = test_GC(dataloader['test'], gnnNets, criterion, sampler if plus_started else None) #added sampler
+
     print(f"Test: | Loss: {test_state['loss']:.3f} | Acc: {test_state['acc']:.3f}")
@@ -274,3 +309,3 @@ def train_GC(clst, sep):

-def evaluate_GC(eval_dataloader, gnnNets, criterion):
+def evaluate_GC(eval_dataloader, gnnNets, criterion, sampler=None):         #addition for protgnn+
     acc = []
@@ -280,3 +315,6 @@ def evaluate_GC(eval_dataloader, gnnNets, criterion):
         for batch in eval_dataloader:
-            logits, probs, _, _, _ = gnnNets(batch)
+            if sampler is None: #addition for protgnn+                      #addition for protgnn+
+                logits, probs, _, _, _ = gnnNets(batch)                     #addition for protgnn+
+            else:                                                           #addition for protgnn+
+                logits, probs = pruned_logits(gnnNets, sampler, batch)      #addition for protgnn+
             loss = criterion(logits, batch.y)
@@ -294,3 +332,3 @@ def evaluate_GC(eval_dataloader, gnnNets, criterion):

-def test_GC(test_dataloader, gnnNets, criterion):
+def test_GC(test_dataloader, gnnNets, criterion, sampler=None):             ##update: change for protgnn+
     acc = []
@@ -302,3 +340,6 @@ def test_GC(test_dataloader, gnnNets, criterion):
         for batch in test_dataloader:
-            logits, probs, _, _, _ = gnnNets(batch)
+            if sampler is None:                                             ##update: change for protgnn+
+                logits, probs, _, _, _ = gnnNets(batch)                     ##update: change for protgnn+
+            else:                                                           ##update: change for protgnn+
+                logits, probs = pruned_logits(gnnNets, sampler, batch)      ##update: change for protgnn+
             loss = criterion(logits, batch.y)
@@ -344,2 +385,6 @@ def predict_GC(test_dataloader, gnnNets):
 def train_NC():
+    #before: entered node training with an incomplete ProtGNN+ sampler path.
+    #after: reject the unsupported variant before writing checkpoints.
+    if model_args.enable_prot and model_args.enable_prot_plus:
+        raise NotImplementedError("ProtGNN+ sampling is implemented for graph classification only.")
     print('start loading data====================')
@@ -359,7 +404,5 @@ def train_NC():
     # save path for model
-    if not os.path.isdir('checkpoint'):
-        os.mkdir('checkpoint')
-    if not os.path.isdir(os.path.join('checkpoint', f"{data_args.dataset_name}")):
-        os.mkdir(os.path.join('checkpoint', f"{data_args.dataset_name}"))
-    ckpt_dir = f"./checkpoint/{data_args.dataset_name}/"
+    #before: ckpt_dir = f"./checkpoint/{data_args.dataset_name}/"
+    ckpt_dir = getattr(train_args, "save_dir", os.path.join("checkpoint", data_args.dataset_name))  #after
+    os.makedirs(ckpt_dir, exist_ok=True)

@@ -370,5 +413,8 @@ def train_NC():
     optimizer = Adam(gnnNets_NC.parameters(), lr=train_args.learning_rate, weight_decay=train_args.weight_decay)
+    #before: dim = gnnNets.model.prototype_vectors.size(1)  (unused node sampler setup)
+    #after: node training uses only its existing GNN and optimizer.

     best_val_loss = float('inf')
-    best_acc = 0
+    #before: best_acc = 0
+    best_acc = float("-inf")  #after
     val_loss_history = []
@@ -426,3 +472,4 @@ def train_NC():

-        if early_stop_count > train_args.early_stopping:
+        #before: if early_stop_count > train_args.early_stopping and (not plus or plus_started):
+        if early_stop_count > train_args.early_stopping:  #after
             break
@@ -432,3 +479,4 @@ def train_NC():
         if is_best or epoch % train_args.save_epoch == 0:
-            save_best(ckpt_dir, epoch, gnnNets_NC, model_args.model_name, eval_info['val_acc'], is_best)
+            #before: save_best(ckpt_dir, epoch, gnnNets, model_args.model_name, eval_state['acc'], is_best, sampler if plus_active else None)
+            save_best(ckpt_dir, epoch, gnnNets_NC, model_args.model_name, eval_info['val_acc'], is_best)  #after
             print(f'Epoch {epoch}, Train Loss: {eval_info["train_loss"]:.4f}, '
@@ -440,3 +488,4 @@ def train_NC():
     # report test msg
-    checkpoint = torch.load(os.path.join(ckpt_dir, f'{model_args.model_name}_best.pth'))
+    #before: checkpoint = torch.load(os.path.join(ckpt_dir, f'{model_args.model_name}_best.pth'))
+    checkpoint = torch.load(os.path.join(ckpt_dir, f'{model_args.model_name}_best.pth'), weights_only=False)  #after
     gnnNets_NC.update_state_dict(checkpoint['net'])
@@ -444,2 +493,4 @@ def train_NC():
     print(f'Test Loss: {eval_info["test_loss"]:.4f}, Test Accuracy: {eval_info["test_acc"]:.3f}')
+    #before: the function only printed the test metrics.
+    return {"test_acc": eval_info["test_acc"], "test_loss": eval_info["test_loss"]}  #after

@@ -465,3 +516,3 @@ def evaluate_NC(data, gnnNets_NC, criterion):

-def save_best(ckpt_dir, epoch, gnnNets, model_name, eval_acc, is_best):
+def save_best(ckpt_dir, epoch, gnnNets, model_name, eval_acc, is_best, sampler=None): #added sampler for protgnn+
     print('saving....')
@@ -473,2 +524,4 @@ def save_best(ckpt_dir, epoch, gnnNets, model_name, eval_acc, is_best):
     }
+    if sampler is not None:                                                 #change for protgnn+
+        state['sampler']= sampler.state_dict()                              #change for protgnn+
     pth_name = f"{model_name}_latest.pth"
```

</details>

The initial integration connected the sampler to graph training, evaluation, and checkpoints. Before these edits, the training path evaluated whole-graph similarities.

| Lines | Initial integration edit |
|---|---|
| 16–17 | Imported `ConditionalSubgraphSampler`, `train_sampler_epoch`, `pruned_logits`, and `sanity_check_masking`. |
| 141–147 | After creating the main optimizer in `train_GC`, checked both prototype flags, initialized `plus_started=False`, and created the sampler from the prototype width with a separate SGD optimizer. |
| 251–262 | Started the sampler at `sampling_epochs`, reset validation tracking, checked that masking affects the model, and trained the sampler with the configured budget and penalty. Logged both the start of the phase and its per-epoch loss. MCTS still handles projection. |
| 272, 310–320 | Passed `sampler if plus_active else None` to validation. `evaluate_GC(..., sampler=None)` uses the ordinary model during warm-up and `pruned_logits` during the sampler phase. |
| 292–293, 517–526 | Passed the sampler to `save_best` during the sampler phase. The checkpoint stores its state under `sampler` alongside the GNN state. |
| 298–303, 333–345 | Reloaded the locally generated best checkpoint with `weights_only=False`, restored `checkpoint['net']`, and restored `checkpoint['sampler']` once sampling had started. `test_GC(..., sampler=None)` uses `pruned_logits` when given the sampler. |

Later fixes, marked with `#before` and `#after` in the source:

| Lines | Before | After |
|---|---|---|
| 109–113 | A run could request ProtGNN+ with too few epochs for any sampler update. | Require `max_epochs > sampling_epochs` before loading data or writing checkpoints. |
| 158–159, 255–256 | The initial integration reset `best_acc` to `0.0`, so a phase starting at 0% validation accuracy could fail to save its first best checkpoint. | Start each phase at negative infinity and reset patience when sampling starts. |
| 284–285 | Graph training could stop during sampler warm-up. | Use `and (not plus or plus_started)` in `train_GC` so ProtGNN+ can reach its sampler phase. |
| 386–389, 414–419, 473–481 | The node path contained a partial sampler setup, a sampler-aware stop condition, and a checkpoint call with undefined variables. | Reject ProtGNN+ node runs at entry. Use the node model, node validation accuracy, and ordinary early stopping for node runs. |
| 405–407, 489–495 | Node runs used the dataset-wide checkpoint directory and only printed test metrics. | Respect the runner’s per-seed directory, reload the trusted checkpoint, and return accuracy and loss. |

Synthetic checks verified that GCN reaches the sampler phase despite flat 0% validation accuracy and zero patience, saves and reloads the sampler checkpoint, and rejects an insufficient epoch limit. Ordinary GCN node training also passed a checkpoint and test-metrics check.

### [models/protgnn_plus.py](models/protgnn_plus.py)

<details>
<summary>Show the full added Python module</summary>

```python
"""Conditional subgraph sampling for ProtGNN+.

Implements the sampler in Eq. (13)-(14) of the ProtGNN paper.  The
sampler scores each edge conditioned on a prototype, and uses PyG's
message-passing explain mode to make those scores act as differentiable
edge weights during a masked forward pass.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import MessagePassing

def per_graph_budget_penalty(edge_mask, edge_index, batch, budget, undirected=True):
    graph_id = batch[edge_index[0]]
    num_graphs = int(batch.max()) + 1
    total = edge_mask.new_zeros(num_graphs).index_add(0, graph_id, edge_mask)
    if undirected:
        total = total / 2
    return torch.relu(total - budget).mean()


def pruned_distances(gnnNets, sampler, batch, node_emb):
    """Distance to each prototype, from that prototype's own masked pass."""
    prototypes = gnnNets.model.prototype_vectors
    dists, masks = [], []
    for k in range(prototypes.size(0)):
        mask = sampler(node_emb, batch.edge_index, prototypes[k].detach())
        with masked_message_passing(gnnNets, mask, batch.edge_index):
            min_d = gnnNets(batch)[4]
        dists.append(min_d[:, k])
        masks.append(mask)
    return torch.stack(dists, dim=1), masks


def pruned_logits(gnnNets, sampler, batch):
    with torch.no_grad():
        node_emb = gnnNets(batch)[2]
        d, _ = pruned_distances(gnnNets, sampler, batch, node_emb)
        logits = gnnNets.model.last_layer(torch.log((d + 1) / (d + 1e-4)))
    return logits, F.softmax(logits, dim=-1)


def train_sampler_epoch(gnnNets, sampler, optimizer, loader, budget, lambda_b, undirected):
    """Eq. 14: only the sampler's parameters are updated."""
    gnnNets.eval()
    losses = []
    for batch in loader:
        with torch.no_grad():
            node_emb = gnnNets(batch)[2]
        d, masks = pruned_distances(gnnNets, sampler, batch, node_emb)
        sim = torch.log((d + 1) / (d + 1e-4))
        rb = torch.stack([per_graph_budget_penalty(m, batch.edge_index, batch.batch,
                                                   budget, undirected) for m in masks]).mean()
        loss = -sim.mean() + lambda_b * rb
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    gnnNets.zero_grad()
    gnnNets.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sanity_check_masking(gnnNets, batch):
    gnnNets.eval()
    logits, _, node_emb, _, d = gnnNets(batch)
    assert node_emb.size(0) == batch.num_nodes, "3rd return value is not node embeddings"
    E, dev = batch.edge_index.size(1), batch.edge_index.device
    with masked_message_passing(gnnNets, torch.ones(E, device=dev), batch.edge_index):
        ones = gnnNets(batch)[0]
    with masked_message_passing(gnnNets, torch.zeros(E, device=dev), batch.edge_index):
        zeros = gnnNets(batch)[0]
    assert torch.allclose(logits, ones, atol=1e-5), "all-ones mask changed the output"
    assert not torch.allclose(logits, zeros, atol=1e-5), "mask has no effect: a layer ignores it"
    rebuilt = gnnNets.model.last_layer(torch.log((d + 1) / (d + 1e-4)))
    assert torch.allclose(logits, rebuilt, atol=1e-4), "logits != last_layer(log-similarity)"


class ConditionalSubgraphSampler(nn.Module):
    """The edge MLP reported in Table 4.

    For the paper's GCN/GIN setup, all three inputs are 128-dimensional,
    giving the reported 384 -> 64 -> 8 -> 1 architecture. ``node_embedding_dim``
    remains explicit so this module can also run with this repository's
    100-dimensional multi-head GAT encoder.
    """

    def __init__(self, node_embedding_dim=128, prototype_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_embedding_dim * 2 + prototype_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, node_embeddings, edge_index, prototype):
        """Return one soft edge-selection value for every input edge."""
        source, target = edge_index
        features = torch.cat(
            (node_embeddings[source], node_embeddings[target],
             prototype.expand(edge_index.size(1), -1)),
            dim=-1,
        )
        mask = torch.sigmoid(self.mlp(features).squeeze(-1))
        return self._symmetrize(mask, edge_index, node_embeddings.size(0))

    @staticmethod
    def _symmetrize(mask, edge_index, num_nodes):
        """Apply E <- (E + E^T) / 2 for reverse edges that are present."""
        if mask.numel() == 0:
            return mask
        source, target = edge_index
        keys = source * num_nodes + target
        reverse_keys = target * num_nodes + source
        sorted_keys, order = torch.sort(keys)
        positions = torch.searchsorted(sorted_keys, reverse_keys)
        has_reverse = positions < sorted_keys.numel()
        safe_positions = positions.clamp(max=max(sorted_keys.numel() - 1, 0))
        has_reverse &= sorted_keys[safe_positions] == reverse_keys

        symmetric = mask.clone()
        reverse_values = mask[order[safe_positions]]
        symmetric[has_reverse] = 0.5 * (mask[has_reverse] + reverse_values[has_reverse])
        return symmetric

    @staticmethod
    def budget_penalty(edge_mask, budget):
        return torch.relu(edge_mask.sum() - budget)




@contextmanager
def masked_message_passing(model, edge_mask, edge_index):
    layers = [m for m in model.modules() if isinstance(m, MessagePassing)]
    if not layers or not all(hasattr(l, "_edge_mask") for l in layers):
        raise RuntimeError("Needs PyG >= 2.3 MessagePassing explain internals")
    loop_mask = edge_index[0] != edge_index[1]
    previous = [(l, l.explain, l._edge_mask, l._loop_mask, l._apply_sigmoid) for l in layers]
    for l in layers:
        l.explain = True
        l._edge_mask = edge_mask
        l._loop_mask = loop_mask
        l._apply_sigmoid = False
    try:
        yield
    finally:
        for l, ex, em, lm, sg in previous:
            l.explain, l._edge_mask, l._loop_mask, l._apply_sigmoid = ex, em, lm, sg
```

</details>

The earlier edge MLP and mask helpers existed without a working training path. The new module scores input edges from both endpoint embeddings and one prototype, averages reverse edge scores, and applies the resulting mask during message passing. It trains the sampler with Eq. (14) and computes one masked similarity per prototype at evaluation. The MLP is `384 → 64 → 8 → 1` for GCN and GIN and `300 → 64 → 8 → 1` for the repository’s 100-dimensional GAT. Synthetic checks verified masking, sampler updates, and predictions for all three backbones (lines 16–155).

### [Results/run_experiments.py](Results/run_experiments.py)

<details>
<summary>Show the exact code diff</summary>

```diff
@@ -22,3 +22,3 @@ DATASET = "MUTAG" #MUTAG, bbbp, Graph-SST2, BA_2Motifs??
 MODEL = "GCN" #GCN, GAT, GIN
-SEEDS = [1, 2, 3] #random seeds
+SEEDS = [1] #2,3] #random seeds

@@ -26,3 +26,3 @@ SEEDS = [1, 2, 3] #random seeds
 # ["Original", "ProtGNN", "ProtGNN+"]
-RUN_STEPS = ["ProtGNN"]
+RUN_STEPS = ["ProtGNN+"]

@@ -31,7 +31,5 @@ def configure_variant(variant: str) -> None:
     # Reset sampling flags first so state never leaks from one run to the next
-    for attr in ("enable_prot_plus", "prot_plus", "subgraph_sampling"):
-        if hasattr(model_args, attr):
-            setattr(model_args, attr, False)
-        if hasattr(train_args, attr):
-            setattr(train_args, attr, False)
+    model_args.enable_prot_plus = False
+    train_args.sampling_epochs = 100          # unused unless ProtGNN+
+

@@ -45,8 +43,5 @@ def configure_variant(variant: str) -> None:
         model_args.enable_prot = True
-        train_args.warm_epochs = 200
-        for attr in ("enable_prot_plus", "prot_plus", "subgraph_sampling"):
-            if hasattr(model_args, attr):
-                setattr(model_args, attr, True)
-            if hasattr(train_args, attr):
-                setattr(train_args, attr, True)
+        model_args.enable_prot_plus = True
+        train_args.warm_epochs = 10          # leave ProtGNN's warm-up alone
+        train_args.sampling_epochs = 200     # T_w from the paper
     else:
```

</details>

Previously the ProtGNN+ selection changed the classifier warm-up without activating sampler training. The runner now sets `enable_prot_plus=True` for ProtGNN+, keeps the classifier warm-up at 10 epochs, and sets `sampling_epochs=200` for the sampler (lines 21–46).

### [projections/projections.py](projections/projections.py)

<details>
<summary>Show the exact code diff</summary>

```diff
@@ -7,6 +7,6 @@ if str(PROJECT_ROOT) not in sys.path:
     sys.path.insert(0, str(PROJECT_ROOT))
-
+import math
 import torch
 from torch_geometric.utils import to_networkx
-
+import random, numpy as np
 from Configures import data_args, model_args, train_args
@@ -17,2 +17,4 @@ from utils import PlotUtils

+
+
 # Choose a completed ProtGNN graph-classification run
@@ -20,6 +22,10 @@ DATASET = "MUTAG"       # e.g. "MUTAG", "bbbp", "BA_2Motifs"
 MODEL = "GCN"           # "GCN", "GAT", or "GIN"
-VARIANT = "ProtGNN"
+VARIANT = "ProtGNN+"
 SEED = 1

-if VARIANT != "ProtGNN":
+# stochastic, so the images change between runs
+random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
+
+
+if VARIANT not in ("ProtGNN", "ProtGNN+"):
     raise ValueError("This script needs a ProtGNN checkpoint with learned prototypes.")
@@ -76,9 +82,9 @@ for proto_idx in range(int(dataset.num_classes) * model_args.num_prototypes_per_
         coalition, similarity, _ = mcts(
-            graph_data, model, model.model.prototype_vectors[proto_idx]
-        )
+            graph_data, model, model.model.prototype_vectors[proto_idx].detach())
+
         matching_graphs += 1

-        if best is None or similarity > best[0]:
+        if math.isfinite(similarity) and (best is None or similarity > best[0]):
             best = (similarity, graph_idx, graph_data, coalition)
-
+
         if matching_graphs == 10:
@@ -105,2 +111,3 @@ for proto_idx in range(int(dataset.num_classes) * model_args.num_prototypes_per_
     })
+    (out_dir / "projection_manifest.json").write_text(json.dumps(projection_records, indent=2))
     print(f"Saved {image_path} — class: {class_name}, similarity={similarity:.4f}")
```

</details>

The plotter originally accepted only the ProtGNN results folder and wrote the manifest at the end. It now accepts both prototype variants, seeds the MCTS search, detaches prototype vectors for scoring, skips non-finite similarities, and writes the manifest as images are saved (lines 19–32 and 82–113).

### GCN reproduction corrections

GCN ProtGNN+ now initializes class connections to 1 for the prototype's class and 0 for other classes. The previous initializer used −0.5 for other classes. During sampler training and inference, GCN now uses the mask as edge weights before computing degree normalization. Previously it normalized the whole graph and then scaled its messages. This makes GCN encode the weighted adjacency directly. The GIN and GAT paths still use message masks.

The original three-seed MUTAG result was **46.7 ± 20.2%** on the test sets, compared with **73.3 ± 2.9%** in the paper. Re-evaluating the saved checkpoints on validation only gave **12, 8, 14 correct out of 18** with the old masking path and **11, 10, 14 out of 18** with weighted adjacency. Those checkpoints were trained with the previous code. A full retrain is needed to evaluate both changes together.

Synthetic checks verified the classifier initialization, all-ones mask equivalence, binary masks matching edge removal, sampler updates with the budget penalty inactive, and a short training run with sampler checkpoint reload and inference.

#### [models/GCN.py](models/GCN.py)

<details>
<summary>Show the exact code diff</summary>

```diff
@@ -74,3 +74,6 @@ class GCNNet(nn.Module):
         # initialize the last layer
-        self.set_last_layer_incorrect_connection(incorrect_strength=-0.5)
+        #before: self.set_last_layer_incorrect_connection(incorrect_strength=-0.5)
+        #after: use the paper's 1/0 initialization for new ProtGNN+ runs.
+        use_protgnn_plus = self.enable_prot and getattr(model_args, "enable_prot_plus", False)
+        self.set_last_layer_incorrect_connection(incorrect_strength=0.0 if use_protgnn_plus else -0.5)

@@ -101,3 +104,4 @@ class GCNNet(nn.Module):

-    def forward(self, data, protgnn_plus=False, similarity=None):
+    #before: def forward(self, data, protgnn_plus=False, similarity=None):
+    def forward(self, data, protgnn_plus=False, similarity=None, *, edge_weight=None):  #after
         if protgnn_plus:
@@ -108,8 +112,9 @@ class GCNNet(nn.Module):
         x, edge_index, batch = data.x, data.edge_index, data.batch
-        for i in range(self.num_gnn_layers):
-            if not self.gnn_layers[i].normalize:
-                edge_weight = torch.ones(edge_index.shape[1]).to(self.device)
-                x = self.gnn_layers[i](x, edge_index, edge_weight)
-            else:
-                x = self.gnn_layers[i](x, edge_index)
+        #before: convolutions used the original adjacency for degree normalization.
+        #after: normalize with the sampler's edge weights when provided.
+        for layer in self.gnn_layers:
+            weights = edge_weight
+            if weights is None and not layer.normalize:
+                weights = x.new_ones(edge_index.size(1))
+            x = layer(x, edge_index, edge_weight=weights)
             if self.emb_normlize:
```

</details>

#### [models/protgnn_plus.py](models/protgnn_plus.py)

<details>
<summary>Show the exact code diff</summary>

```diff
@@ -14,2 +14,3 @@ from torch import nn
 from torch_geometric.nn import MessagePassing
+from models.GCN import GCNNet  #after: select the weighted GCN path by backbone type.

@@ -24,2 +25,10 @@ def per_graph_budget_penalty(edge_mask, edge_index, batch, budget, undirected=Tr

+#before: all backbones applied masks to messages after their convolution weights were computed.
+def _masked_forward(gnnNets, batch, mask):  #after
+    if isinstance(gnnNets.model, GCNNet):
+        return gnnNets.model(batch, edge_weight=mask)
+    with masked_message_passing(gnnNets, mask, batch.edge_index):
+        return gnnNets(batch)
+
+
 def pruned_distances(gnnNets, sampler, batch, node_emb):
@@ -30,4 +39,4 @@ def pruned_distances(gnnNets, sampler, batch, node_emb):
         mask = sampler(node_emb, batch.edge_index, prototypes[k].detach())
-        with masked_message_passing(gnnNets, mask, batch.edge_index):
-            min_d = gnnNets(batch)[4]
+        #before: min_d = gnnNets(batch)[4] inside masked_message_passing.
+        min_d = _masked_forward(gnnNets, batch, mask)[4]  #after
         dists.append(min_d[:, k])
@@ -72,6 +81,6 @@ def sanity_check_masking(gnnNets, batch):
     E, dev = batch.edge_index.size(1), batch.edge_index.device
-    with masked_message_passing(gnnNets, torch.ones(E, device=dev), batch.edge_index):
-        ones = gnnNets(batch)[0]
-    with masked_message_passing(gnnNets, torch.zeros(E, device=dev), batch.edge_index):
-        zeros = gnnNets(batch)[0]
+    #before: the check always used the message-passing hooks.
+    #after: exercise the same masking path as training and inference.
+    ones = _masked_forward(gnnNets, batch, torch.ones(E, device=dev))[0]
+    zeros = _masked_forward(gnnNets, batch, torch.zeros(E, device=dev))[0]
     assert torch.allclose(logits, ones, atol=1e-5), "all-ones mask changed the output"
```

</details>

### t-SNE checkpoint selection and prototype heatmap

The plot previously always loaded `gcn_best.pth`. The updated [`Results/tsne.py`](Results/tsne.py) defaults to `latest`, accepts `--checkpoint best`, and includes the checkpoint type and epoch in the plot and filename (lines 60–85 and 138–147). It computes the pairwise cosine matrix directly from the saved prototypes (lines 25–32).

```python
#before: checkpoint_path = run_dir / "gcn_best.pth"
checkpoint_path = run_dir / f"gcn_{args.checkpoint}.pth"  #after
unit_vectors = prototypes / norms
similarity = np.clip(unit_vectors @ unit_vectors.T, -1.0, 1.0)
```

### Chart output folders

[`Results/tsne.py`](Results/tsne.py) now saves figures under `Results/charts/<dataset>/<GNN>/seed_<seed>/` (lines 138–149). The script still reads checkpoints from the training run directory. The corresponding BBBP GCN chart folders contain best-checkpoint plots for seeds 1–3 and latest-checkpoint plots for seed 1.

```python
#before: output = args.output or run_dir / f"embedding_{args.checkpoint}_epoch_{epoch}_tsne.png"
#after: organize figures by dataset, backbone, and seed under Results/charts.
chart_dir = PROJECT_ROOT / "Results" / "charts" / args.dataset / config.model_name.upper() / f"seed_{args.seed}"
output = args.output or chart_dir / f"embedding_{args.checkpoint}_epoch_{epoch}_tsne.png"
```

### Dataset selection for charts

[`Results/tsne.py`](Results/tsne.py) previously restricted `--dataset` to BBBP and MUTAG. It now resolves the name against local graph-classification ProtGNN GCN checkpoints, keeps the folder's spelling in output paths, and uses numeric class labels when domain labels are unavailable. `--max-graphs` adds optional fixed-seed sampling.

```python
#before: parser.add_argument("--dataset", choices=("bbbp", "MUTAG"), default="bbbp")
parser.add_argument("--dataset", default="bbbp", help="Dataset with a local ProtGNN GCN run")  #after
dataset_name = datasets.get(args.dataset.casefold())
```

### Backbone selection for charts

[`Results/tsne.py`](Results/tsne.py) previously loaded only GCN runs. The new `--model` option selects the checkpoint prefix, the backbone used to extract embeddings, and the model name in the chart title and output folder.

```python
#before: config.model_name = "gcn"
model_name = args.model.lower()
run_dir = results_dir / dataset_name / "ProtGNN" / args.model / f"seed_{args.seed}"
checkpoint_path = run_dir / f"{model_name}_{args.checkpoint}.pth"
config.model_name = model_name  #after
```

### ProtGNN+ mask check at sampler startup

[`models/protgnn_plus.py`](models/protgnn_plus.py) (lines 78–105) previously raised an exception whenever an all-zero mask left the final class scores almost unchanged on one training batch. BA-2Motifs/GCN hit that condition at the sampler start. The check now logs how much the graph embeddings and logits change. An all-ones mask must still reproduce the unmasked output, and a zero-mask forward pass must still produce finite values.

```python
#before: assert not torch.allclose(logits, zeros, atol=1e-5), "mask has no effect: a layer ignores it"
#after: similar logits can occur even when the mask changes the graph embedding.
if torch.allclose(logits, zeros[0], atol=1e-5):
    embedding_delta = (graph_emb - zeros[3]).abs().max().item()
    logits_delta = (logits - zeros[0]).abs().max().item()
```

Verification used the saved epoch-190 BA-2Motifs GCN checkpoint and a real training batch. A zero mask matched explicit edge removal, the startup check warned and returned, and a sampler update ran with finite loss. The batch had identical node feature rows and zero gradient from the similarity term alone. The budget term can still update the sampler, so completing an update does not establish that it learned useful subgraphs. The full run has yet to be verified.

## 5. Reproduction limits and deviations

- The current runner selection is MUTAG, GCN, ProtGNN+, and seed 1. Use three seeds for a mean and standard deviation comparable with the paper.
- ProtGNN+ currently covers graph classification. Its BA-Shape node-classification sampler and test-graph explanation plotting remain to be implemented.
- The earlier MUTAG/GCN seed 1 log under `ProtGNN+` ended at epoch 148. Its 75% test accuracy belongs to the whole-graph ProtGNN phase. The full MUTAG run with the early-stopping fix has yet to be verified.
- Check each ProtGNN log for “Projection of prototype completed.” If early stopping ends a run before epoch 100, its prototypes were not projected.
- Runtime currently measures the full `train_GC` call, including data loading, training, projection, test evaluation, and checkpoint writing. Use the same timing method and machine for every method you compare.

