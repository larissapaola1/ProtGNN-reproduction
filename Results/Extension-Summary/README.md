# Historical extension results

These results were produced at `ba37b7e`. Use that revision to reproduce the runs below. The final `new-datasets` submission uses the corrected group protocol. [Final notebook](../../notebooks/protgnn_extensions.ipynb) · [Final results and commands](../Corrected-Extensions/README.md)

The [historical notebook](https://github.com/larissapaola1/ProtGNN-reproduction/blob/ba37b7e82abc6093b22bd48b0da7fcaca4b435f2/notebooks/protgnn_extensions.ipynb) shows the figures for this snapshot. The [principal counts](headline_counts.csv) give each numerator, denominator, seed, model and measurement. A bridge pair counts as correct only when both answers are correct. The [timing record](run_record.json) describes the independent verification runs.

| Evidence | Status and unit | Where to look |
|---|---|---|
| Atlas-Bridges | Historical group experiment. All 853 connected seven-vertex graphs. Seeds 1, 2 and 3 each scored 86 test graphs. | [Catalogue](../Atlas-Bridges/graphs.csv), [split IDs](../Atlas-Bridges/splits.csv), [fit times and epochs](../Atlas-Bridges/seed-metrics.csv), [exemplar coverage](../Atlas-Bridges/prototype-coverage.csv) |
| Bridge reasoning | Completed controlled suite. Six historical clean checkpoints replayed. Six new fits answer marked-edge queries. All 512 frozen pairs evaluated for each model and seed. | [Frozen checkpoint hashes and settings](../Bridge-Reasoning/settings.json), [topology splits](../Bridge-Reasoning/query_splits.csv), [pair results](../Bridge-Reasoning/pair_summary.csv), [bypass lengths](../Bridge-Reasoning/by_bypass_length.csv), [plots and per-pair files](../Bridge-Reasoning/README.md) |
| CIFAR-10 | Three-seed ten-class image pilot, 5,000/1,000/1,000. The training-only 300/100/100 profile is a budget smoke test. Independent retraining supplies a second set of six pilot fits. | [Image IDs and hashes](../CIFAR10-Superpixels/split_manifest.csv), [fit times, epochs and scores](../CIFAR10-Superpixels/metrics.csv), [budget profile](../CIFAR10-Superpixels/profile.json), [repeat](../CIFAR10-Superpixels/retraining_check/metrics.csv), [predictions and figures](../CIFAR10-Superpixels/README.md) |
| Behaviour monitoring | Completed course-sized pilot. 360 scripted episodes, 12 fitted networks, 3 transparent rules, 32 cue shuffles. Main held-out sets have 64 and 48 episodes. A further 24 always-correct episodes are scored separately. | [Episode IDs](../Behaviour-Monitor/episodes.csv), [source graph pools](../Behaviour-Monitor/graph_pools.csv), [actually submitted answers](../Behaviour-Monitor/responses.csv), [validation cutoffs](../Behaviour-Monitor/frozen_rules.json), [held-out predictions](../Behaviour-Monitor/heldout_scores.csv), [results and plots](../Behaviour-Monitor/README.md) |

## Environment and Git provenance

The historical branch was `rag`. The experiments ran under its earlier local name, `atlas-baseline-notebook`, from the group's Atlas snapshot `70c133ae6c039efe27ffe1e0c46912459b8755e6`. The notebook audit is `4a6fe59`, the bridge study is `a038428`, the CIFAR pilot is `a197074` and the monitoring pilot is `c5e1293`. The group also recorded results on `main` at `02571fb` and `sensitivity-analysis` at `8b81d50`.

Windows 11, Intel Core Ultra 9 386H, NVIDIA GeForce RTX 5090 Laptop GPU. The runs used Python 3.13.18, PyTorch 2.13.0+cu130, PyG 2.8.1, torchvision 0.28.0+cu130, NumPy 2.5.4, pandas 2.3.3, NetworkX 3.7, scikit-image 0.26.0, scikit-learn 1.7.1 and Matplotlib 3.10.9. The notebook launcher used nbconvert 7.16.4 with the model environment as its Python kernel. [Image environment](../CIFAR10-Superpixels/settings.json) · [Monitor environment](../Behaviour-Monitor/evaluation.json)

Atlas and bridge reasoning ran on one CPU thread. The six primary CIFAR fits ran on CUDA with two host threads. Their combined trainer time was 127.95 s, including validation, test and checkpoint writes. SLIC graph conversion took 8.30 s. Illustration and retrieval together took a further 6.16 s. The monitoring fits ran on one CPU thread, and all 12 were also replayed on CUDA. The separate full bridge and monitor verification commands took 69.36 s and 106.87 s. Bridge outputs matched in 49/49 files. Monitoring matched in 55/56, with a small float difference in the GPU diagnostics file and zero alert changes. These elapsed times have different scopes. [Atlas times](../Atlas-Bridges/seed-metrics.csv) · [CIFAR timing](../CIFAR10-Superpixels/explanation_timing.json) · [Monitor replay](../Behaviour-Monitor/device_replay.csv)

## Run the notebook

A fresh image audit rechecked 7,000 official source images, their features and their bidirectional boundaries, and regenerated 30 SLIC maps. All 6,000 CUDA decisions matched the archive. CPU replay changed two near-tied winners. This verification took 20.60 s, separately from training. [Audit timing and numerical differences](run_record.json)

Start at the feature worktree root. Use a Python 3 kernel with the packages above and Jupyter installed. The default reads the tracked outputs, including per-example predictions and the compressed image graphs. No training or downloads are needed. The notebook uses a temporary directory for regenerated figures.

```powershell
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=240 --inplace notebooks/protgnn_extensions.ipynb
```

## Regenerate the experiments

Use fresh output directories. The CIFAR data root can be a cache with `raw/` and `prepared/`, or an empty directory with access to the [official images](https://www.cs.toronto.edu/~kriz/cifar.html) and the [prepared superpixel benchmark](https://github.com/graphdeeplearning/benchmarking-gnns/blob/b6c407712fa576e9699555e1e035d1e327ccae6c/data/superpixels.py). The official test split is held out. Only the custom SLIC representation enters the scored pilot.

```powershell
python -m extensions.atlas_bridges.run --output Results/rebuild/Atlas-Bridges
python -m extensions.atlas_bridges.after_projection Results/rebuild/Atlas-Bridges
python -m extensions.atlas_bridges.prototypes Results/rebuild/Atlas-Bridges
python -m extensions.bridge_reasoning.run --output Results/rebuild/Bridge-Reasoning
python -m extensions.cifar10_superpixels.run --data-root "$env:TEMP/protgnn-cifar" --output Results/rebuild/CIFAR10-Superpixels --device cuda
python -m extensions.behaviour_monitor.run --output Results/rebuild/Behaviour-Monitor --replay-cuda
```

The bridge command reads the historical Atlas weights from `Results/Atlas-Bridges` and reconstructs the topology splits, fresh query fits and four controls/models. To repeat the independent CIFAR retraining comparison, use the following commands.

```powershell
python -m extensions.cifar10_superpixels.run --data-root "$env:TEMP/protgnn-cifar" --output Results/rebuild/CIFAR10-repeat --device cuda
python -m extensions.cifar10_superpixels.compare_runs Results/rebuild/CIFAR10-Superpixels Results/rebuild/CIFAR10-repeat Results/rebuild/CIFAR10-Superpixels/retraining_check
```

The notebook also accepts `BRIDGE_REASONING_RESULTS`, `CIFAR_PILOT_RESULTS` and `BEHAVIOUR_MONITOR_RESULTS` to inspect a fresh output directory for each study. The prose and committed headline table describe the archived primary runs. CUDA retraining can change predictions even with matching image IDs, starting encoders and batch orders. The independent repeat demonstrates that variation.
