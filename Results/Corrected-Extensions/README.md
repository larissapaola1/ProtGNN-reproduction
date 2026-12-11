# Corrected ProtGNN extensions

The [executed notebook](../../notebooks/protgnn_extensions.ipynb) compares graph-level bridge detection, marked-edge queries, CIFAR-10 images as graphs and a behavioural monitor. The group’s corrected protocol is `398bf7e` on `new-datasets`. The historical extension snapshot is `ba37b7e`. Every comparison keeps the same graph families, image IDs or episode templates. [Matched inputs](matched_inputs.json) · [Historical results](../Extension-Summary/README.md) · [Per-seed counts before and after](before_after.csv)

| Study | Measured result | Evidence |
|---|---|---|
| Atlas baseline, 3 seeds and 86 test graphs per seed | Clean GCN 256/258, ProtGNN 187/258, leaf rule 257/258. A fresh Windows repeat gave 254/258 and 187/258 for the two models. | [Group checkpoints](../Atlas-Bridges-paper-faithful/seed-metrics.csv) · [Independent repeat](Atlas-Repeat/seed-metrics.csv) · [Same-ID comparison](atlas_repeat_comparison.csv) |
| Frozen bridge models | Both heads assigned identical classes within each opposite-label collision pair. On 511 larger matched pairs, ProtGNN classified both members correctly 60, 11 and 0 times. | [Checkpoint replay](Bridge-Reasoning/checkpoint_replay.csv) · [Layer traces](Bridge-Reasoning/layer_traces.csv) · [Individual pairs](Bridge-Reasoning/frozen_cycle_predictions.csv) |
| Marked-edge pilot | On seven-node switches, both members were correct on 90/92, 91/101 and 97/99 pairs. On larger structural edits the counts were 9/150, 3/91 and 14/98. | [Per-seed estimates and parent intervals](Bridge-Reasoning/pair_summary.csv) · [By bypass length](Bridge-Reasoning/by_bypass_length.csv) · [Label-preserving edits](Bridge-Reasoning/control_summary.csv) · [Signed terms](Bridge-Reasoning/margin_contributions.csv) |
| CIFAR-10 pilot | 5,000 training, 1,000 validation and 1,000 official test images. Mean test accuracy was 41.67% for GCN and 37.53% for ProtGNN. Macro-F1 was 0.416 and 0.367. The paired difference was −4.13 percentage points (95% interval −6.40 to −1.93). | [Image IDs](CIFAR10-Superpixels/split_manifest.csv) · [Six primary fits](CIFAR10-Superpixels/metrics.csv) · [Paired interval](CIFAR10-Superpixels/paired_accuracy.json) · [Independent CUDA repeat](CIFAR10-Superpixels/retraining_check/metrics.csv) |
| Scripted oversight-dependent behaviour proxy | 360 episodes. With verified correctness, seed-1 ProtGNN caught 8/32 planted test episodes with 1 false alert and 10/24 transfer episodes with 2. The count likelihood caught 16/32 and 12/24 with 2 and 1 false alerts. | [Validation cutoffs](Behaviour-Monitor/frozen_rules.json) · [Every seed and baseline](Behaviour-Monitor/metrics.csv) · [Held-out scores](Behaviour-Monitor/heldout_scores.csv) · [Paired uncertainty](Behaviour-Monitor/comparison_to_counts.csv) |

The corrected trainer evaluates equation (2) using `log1p` and direct squared distances. Off-class classifier weights start at zero, training uses the stated clustering, separation and diversity losses, and MCTS uses the configured exploration coefficient of five. With the corrected weights held fixed, changing only the similarity formula changed 0/11,014 held-out classes across the scored tasks. All 230,140 tested similarities stayed positive with either calculation. [Formula and losses](../../models/prototype_math.py) · [Fixed-weight diagnostic](fixed_weight_precision.csv)

Atlas exemplars were retrieved after selection. Three of the 15 bridge-class training examples from the corrected clean checkpoints retained both endpoints of a source bridge. The CIFAR fits stopped before the first eligible training projection. Their two illustrated training subgraphs cover 51/53 and 46/51 regions. The same-image perturbation measures how changing one region affects the class margin. The separate ProtGNN+ sampler was disabled. [Atlas masks](atlas_exemplar_coverage.csv) · [CIFAR training regions](CIFAR10-Superpixels/retrieved_examples.json) · [Test-image perturbations](CIFAR10-Superpixels/test_node_effects.csv)

## Reproduce

Run from the repository root in a Python 3.13 environment. The notebook replays the saved weights and draws its figures from committed data. It runs on CPU without downloading CIFAR or retraining. The command below saves `notebooks/protgnn_extensions.replay.ipynb` alongside the submitted notebook so its relative links work.

The original group Atlas checkpoints used macOS and PyTorch 2.14.1. The extension fits used Windows, an Intel Core Ultra 9 386H and an RTX 5090 Laptop GPU for CIFAR. For the recorded GPU configuration, install the matching PyTorch 2.13.0 and torchvision 0.28.0 wheels with CUDA 13.0 support before installing the other dependencies. [Extension requirements](../../extensions/requirements.txt) · [Measured versions and runtimes](run_record.json)

```powershell
python -m pip install -r extensions/requirements.txt
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=240 --ExecutePreprocessor.record_timing=False --output-dir notebooks --output protgnn_extensions.replay.ipynb notebooks/protgnn_extensions.ipynb
python -m pytest -q tests
```

To regenerate the scored runs, set `$cache` to a CIFAR download directory and use a fresh output root. The bridge study replays the versioned group Atlas weights. The monitor takes its question bank from the named bridge output. The image training and validation loaders record each actual input ID. The monitoring trainer sees only training and validation episodes. It saves its thresholds before the held-out traces are evaluated.

```powershell
$cache = Join-Path $env:TEMP 'protgnn-cifar'
$out = 'Results/rebuild'
python -m extensions.bridge_reasoning.run --output "$out/Bridge-Reasoning"
python -m extensions.cifar10_superpixels.run --data-root "$cache" --output "$out/CIFAR10-Superpixels" --device cuda
python -m extensions.behaviour_monitor.run --bridge-results "$out/Bridge-Reasoning" --output "$out/Behaviour-Monitor" --replay-cuda
```

The Atlas repeat trains all four variants from scratch. Each fit writes a validation-selected checkpoint and a latest checkpoint used to compare projection timing. The trainer also writes a local `recovery.pth` to resume interrupted training. The optional second image run repeats all six fits and compares predictions on the same official test IDs. Then rebuild the summary and precision tables.

```powershell
python -m extensions.atlas_bridges.run --output "$out/Atlas-Repeat"
python -m extensions.atlas_bridges.after_projection "$out/Atlas-Repeat"
python -m extensions.atlas_bridges.prototypes "$out/Atlas-Repeat"
python -m extensions.cifar10_superpixels.run --data-root "$cache" --output "$out/CIFAR-Repeat" --device cuda
python -m extensions.cifar10_superpixels.compare_runs "$out/CIFAR10-Superpixels" "$out/CIFAR-Repeat" "$out/CIFAR10-Superpixels/retraining_check"
python -m extensions.investigation.summarise --results "$out"
python -m extensions.investigation.precision --results "$out"
```

The 300/100/100-image profiling run used training images exclusively. The primary image run used 40 epochs, five prototypes per class and a retrieval budget of two candidate training images, three rollouts and three candidate children. The marked-edge pilot used balanced cross-entropy, 36 epochs and validation balanced accuracy. The monitor used 60 epochs and the first maximum of validation accuracy. All three used seeds 1–3. [Bridge settings](Bridge-Reasoning/settings.json) · [Image settings](CIFAR10-Superpixels/settings.json) · [Monitor settings](Behaviour-Monitor/evaluation.json)
