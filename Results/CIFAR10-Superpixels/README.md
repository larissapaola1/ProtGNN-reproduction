# CIFAR-10 as a graph of image regions

The plain GCN averaged **41.17%** test accuracy and ProtGNN **36.57%** on the same 1,000 images. The prototype head gives an exact breakdown of individual decisions. In the illustrated error, its strongest frog prototype helped it call an airplane a frog. [Executed notebook](../../notebooks/protgnn_extensions.ipynb)

| Seed | GCN best epoch | GCN accuracy | GCN macro-F1 | ProtGNN best epoch | ProtGNN accuracy | ProtGNN macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35 | 41.6% | .413 | 33 | 36.1% | .357 |
| 2 | 20 | 41.3% | .413 | 36 | 38.2% | .379 |
| 3 | 25 | 40.6% | .410 | 27 | 35.4% | .344 |
| Mean | | 41.17% | .412 | | 36.57% | .360 |

All epochs are zero-based. The paired difference in accuracy, ProtGNN minus GCN, was −4.60 percentage points. A class-stratified bootstrap of test images gave a 95% interval of −6.63 to −2.47 points, conditional on these three fitted seed pairs. The class matrices count 100 distinct test images per class, each evaluated three times. [Per-fit metrics and runtime](metrics.csv) · [Paired counts](paired_counts.csv) · [Bootstrap](paired_accuracy.json) · [Confusion matrices](confusion.png) · [Learning curves](curves.png)

## From photograph to graph

![An original airplane, its boundaries, its region-mean reconstruction and its graph](conversion.png)

We opened the prepared PyG dataset first. Its three splits hold 45,000, 5,000 and 10,000 graphs. Each item has three RGB means, two centroid coordinates, directed arcs, one edge weight per arc and a class. RGB spans [0, 1] and coordinates span [0, 31/32] in each split. For the first training graph, 708 of 880 arcs have a reverse. Its distributed fields contain no original image ID or pixel-to-node map. Its standalone figure shows its stored centroids and edges. [Measured fields, dimensions and ranges](prepared_audit.json) · [Prepared graph](prepared_graph.png) · [Benchmark source](https://github.com/graphdeeplearning/benchmarking-gnns/blob/b6c407712fa576e9699555e1e035d1e327ccae6c/data/superpixels.py)

Every score here uses **custom SLIC graphs** from official torchvision CIFAR-10. The source split plus zero-based image ID identifies a 32 × 32 RGB photograph. The manifest records its byte hash and original class. We used the benchmark validation partition (first 5,000 source training images), its remaining training partition and the official test set. We checked all 60,000 ordered labels against the prepared dataset. Seed 2112 selected 500/100/100 images per class without replacement. No identical image hash crosses these pilot folds. [Official CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [Split manifest](split_manifest.csv)

SLIC targets 64 regions using compactness 10, sigma 0.5 and connectivity enforcement. Node features are mean RGB and mean column and row divided by 31. If two regions touch along a pixel side we add both directed edges. Each graph keeps the source image label. The model receives the five standardized features and boundary edges. The pixel maps stay available for display. Means and population standard deviations were fitted on 274,933 training nodes. On test images, assigning every pixel its region's mean retained **86.06%** of within-image RGB variance. The channel RMSE was **20.15/255**. The average graph had **54.85 nodes and 130.05 undirected edges**. Local texture and exact boundary geometry are lost as model inputs. [Conversion code](../../extensions/cifar10_superpixels/data.py) · [Preprocessing](preprocessing.json) · [One row per image](conversion_stats.csv)

## Training and interpretation

The experiment calls the group's real `train_GC` with its unchanged encoder, both heads and graph losses. Its loader entry point receives explicit pilot subsets. We verify actual yielded IDs on every pass, and identical initial encoder weights and ordered batches across the two heads for each seed. We used three 128-channel GCN layers, global max pooling, Adam at .005, batches of 128 and 40 epochs. The first strict validation-accuracy maximum wins. The prototype head has five prototypes per class, ten warm-up epochs and the group's .10 cluster, .05 separation, .0005 cross-class L1 and .01 diversity coefficients. The plain model uses classification loss. Mean trainer wall times were 18.0 s (GCN) and 24.6 s (ProtGNN) on an RTX 5090 Laptop GPU. Those times include validation, checkpoint I/O and the selected-checkpoint test pass. Startup affects the first timing. [Group trainer](../../models/train_gnns.py) · [Explicit loader and training wrapper](../../extensions/cifar10_superpixels/train.py) · [Settings and package versions](settings.json)

The separate timing pilot used 300/100/100 images drawn entirely from training. Searching one 48-node example took 0.18 s at one rollout/three children, 0.57 s at three/three and 3.28 s at three/ten. The 40-epoch scored fits ended before the group's first scheduled projection at epoch 100. We retrieved examples for the strongest absolute prototype term in each displayed case. Of the 500 same-class training images we retained the top two by full-graph similarity, then ran the group's MCTS with three rollouts, up to three children and a 5–10-node search target. Excluded features were zero-filled with the graph edges retained. Retrieval never changed the checkpoint. [Timing pilot](profile.json) · [Retrieval candidates and retained node IDs](retrieved_examples.json)

| Seed 1 case | True class | ProtGNN decision and runner-up | Largest term | Retrieved training region |
|---|---|---|---|---|
| Test 11 | truck | truck .613, automobile .200 | P48, +4.611 | Truck 18369, 10 of 51 regions |
| Test 52 | airplane | frog .408, deer .159 | P31, +3.933 | Frog 22002, 10 of 57 regions |

We took the lowest official test index in each correctness group. Every prototype's contribution equals its similarity times the difference between the two actual classifier weights. All 50 contributions sum to each illustrated logit margin within 0.000001. A separate test-image heatmap sets one node's five features to the training mean and measures the change in the original class margin. The rightmost panel identifies a region in a different, retrieved **training** photograph. No pixel-level object-part labels were supplied. [Correct truck](case_correct.png) · [Airplane mistake](case_error.png) · [All signed terms](prototype_contributions.csv) · [Test-region interventions](test_node_effects.csv)

## Files and reproduction

| Files | Contents |
|---|---|
| [graphs.npz](graphs.npz), [split_manifest.csv](split_manifest.csv) | Rows align in manifest order. `node_offsets` slice the five raw node features in `x`. `edge_offsets` slice local directed indices in `edges`. `pixel_to_node[i]` maps every pixel in image i to its local node. UID is the raw training index or 50000 + raw test index. |
| [conversion_example.npz](conversion_example.npz), [prepared_first_graph.npz](prepared_first_graph.npz), [case_pixels.npz](case_pixels.npz) | Plot inputs for the conversion, prepared-graph diagnostic and two case studies. The case archive includes verified original images and region maps, keyed by UID. |
| `seed_{1,2,3}/{gcn,protgnn}/` | Best and latest group checkpoints, per-image test probabilities for all ten classes, predictions, runner-up, epoch curves, runtime, training log and actual loader hashes. |
| [curves.csv](curves.csv), [confusion.csv](confusion.csv), [cases.csv](cases.csv), [explanation_timing.json](explanation_timing.json) | Plot data, true/predicted class counts, case metadata and search runtime. Training accuracy and objective come from the trainer's three-decimal log. Validation uses the full returned accuracy and cross-entropy. |
| [verification.json](verification.json) | Pixel hashes, exact boundary and feature checks, stratified SLIC regeneration and CPU/GPU checkpoint replay. Float32 probability tolerance is .0002. CUDA replay reproduced all six sets of winners. Two near-tied ProtGNN decisions swapped on CPU, test 8102 for seed 1 and test 6274 for seed 2. The scored table uses the archived GPU predictions. |

The executed notebook reads the checked-in results and replays both illustrated decisions on CPU. To rebuild the graphs, profile, train all six fits and regenerate the figures, run the following in the repository root with the packages in `settings.json`. The first run downloads the official CIFAR and PyG archives to the specified cache.

```powershell
python -m extensions.cifar10_superpixels.run --data-root "$env:TEMP\protgnn-cifar" --output Results/CIFAR10-Superpixels-rerun
$env:CIFAR_PILOT_RESULTS = (Resolve-Path 'Results/CIFAR10-Superpixels-rerun').Path
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=240 --inplace notebooks/protgnn_extensions.ipynb
```

## Independent retraining check

We repeated the full command on the same GPU, rebuilding all 7,000 graphs and retraining both heads for seeds 1–3. The manifest, graph arrays, starting encoder hashes and ordered batches matched. Retrained GCN accuracies were **39.9%, 42.8%, 41.1%**. ProtGNN scored **35.8%, 39.5%, 39.5%**. The average lead for GCN was **3.00 percentage points** in the repeat and **4.60** in the primary run. Depending on head and seed, 574–755 of 1,000 individual winners agreed across refits. A fixed checkpoint therefore answers a different reproducibility question from fresh GPU training. The two runs use the same images and seeds. [Per-seed comparison](retraining_check/metrics.csv) · [Repeat predictions](retraining_check/predictions.csv.gz) · [Repeat checkpoints, curves, confusion counts and verification](retraining_check/)

The source revision before the image pilot is `a038428c36edd79da7c41968930fc0d7eb89abaa` on the local `atlas-baseline-notebook` branch. A pixel-classifier comparison and a fully projected run remain open.
