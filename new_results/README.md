# Benchmark results

The group consolidated the benchmark archive on 11 December 2026. Start with a dataset, variant, backbone and seed under `Results/`. A completed benchmark run writes a held-out `result.json`. The neighbouring `protocol.json`, split IDs, log, checkpoint and projection records describe how that score was obtained, when available. A validation score or an unfinished log does not count as a test result. [Benchmark files](Results/) · [Settings and implementation](../docs/reproduction.md)

## Which results can I compare?

| Experiment | How to read it | Source |
|---|---|---|
| Earlier benchmark tables | The CSV retains 86 distinct seed records from the early protocols. Of these, 83 contain test accuracy and three have a blank score. Filter by `series`, dataset, variant and backbone before averaging. Accuracy is a fraction and runtime is in seconds. `source_commit` and `source_file` identify the original file, including its original precision. | [Earlier seed results](earlier-runs/benchmark_seeds.csv) · [Initial runs](https://github.com/larissapaola1/ProtGNN-reproduction/tree/02571fbd18d66f14e63a6d80658f382d94930d87/Results) |
| Current benchmark archive | The archive contains scores, checkpoints and partial runs for MUTAG, BBBP, Graph-SST2, BA-Shapes and HIV. Use the seed files for the protocol you are reporting. Three-seed means require three held-out scores from that protocol. | [Archived runs](Results/) |
| Graph-SST2, GIN + ProtGNN+ | Seed 1 scored 6,089/7,005 (86.92%) at its validation-selected epoch 240. Seed 2 has a checkpoint. The paper reports 92.3% ± 0.4 over three runs. The group has one held-out score for this configuration. | [Seed 1](Results/Graph-SST2/ProtGNN+/GIN/seed_1/result.json) · [Seed 2](Results/Graph-SST2/ProtGNN+/GIN/seed_2/) · [Original run notes](https://github.com/larissapaola1/ProtGNN-reproduction/blob/549e3fcce122a865b7d29fb8a4a34cea095c8f34/PAOLA_REPRODUCTION.md) · [Paper, Table 1](https://arxiv.org/pdf/2112.00911) |
| Graph-SST2, GCN + ProtGNN | Seeds 1 and 2 completed training. Seed 3 stopped during the final projection after 499 epochs. Its epoch-61 checkpoint scored 6,245/7,005 on the held-out set. Keep that audit separate when reporting completed-run timing. | [Completed seeds](Results/Graph-SST2/ProtGNN/GCN/summary.csv) · [Seed 3 audit](Results/Graph-SST2/ProtGNN/GCN/seed_3/best_checkpoint_audit.json) |
| Graph-SST2, GIN and GAT + regular ProtGNN | The early runs have held-out scores in the historical CSV. The later archive has a partial seed 1 for each backbone. Keeping the protocols separate avoids treating a validation checkpoint as another test result. | [Early scores](earlier-runs/benchmark_seeds.csv) · [Later GIN](Results/Graph-SST2/ProtGNN/GIN/seed_1/) · [Later GAT](Results/Graph-SST2/ProtGNN/GAT/seed_1/) |
| MUTAG sensitivity | Each sweep contains the same 33 settings × 3 data seeds. The first sweep is from `8b81d50`. The later sweep on `main` is from `dcc0ce0`. Of 99 matched settings and seeds, 25 have different test accuracies. For one prototype per class the means were 71.7% and 70.0%, respectively. Each is a separate experiment. | [First sweep](earlier-runs/sensitivity_seeds.csv) · [Its code, logs and checkpoints](https://github.com/larissapaola1/ProtGNN-reproduction/tree/8b81d50bb6033433a74bc8d18df6ee85464843b4/Results/sensitivity) · [Later sweep and logs](../experiments/sensitivity/) |

The historical CSV keeps the richer record when two exports refer to the same training log. The Graph-SST2 ProtGNN+ seed-1 result is available once in the current archive. The two earlier BBBP 500-epoch work folders contain partial checkpoints. The original branch retains those snapshots. Graph-Twitter and a matched BBBP sampler-versus-search timing comparison remain open. [Earlier BBBP snapshots](https://github.com/larissapaola1/ProtGNN-reproduction/tree/d990c1e9c0dbdfb8ecc2282446e94b169513404a/Results_500epochs_components)

## Figures and diagnostics

- **Molecular prototypes.** The projection manifests link prototype IDs to training graphs and atom indices. The older MUTAG ProtGNN+ folder includes ten exemplar images. [MUTAG projections](../projections/results/MUTAG/) · [HIV projections](../projections/results/HIV/) · [MUTAG sampler audit](diagnostics/mutag_gin_mask_flips.json)
- **Embeddings.** The earlier branch contributed 52 t-SNE and cosine plots. Later plots use their own checkpoint and seed names. MUTAG also stores plots alongside the individual runs. The BBBP image previously kept in the Final-Submission folder is linked directly. [Earlier plots](charts/earlier-tsne/) · [Later plots](charts/local_t-sne/) · [MUTAG runs](Results/MUTAG/) · [Selected BBBP plot](charts/local_t-sne/bbbp/GCN/seed_3/embedding_best_epoch_273_tsne.png)
- **New datasets.** The extension notebook and its per-seed tables live under the repository's top-level `Results/`. Those experiments have their own split manifests and evaluation protocols. [Extension results](../Results/Corrected-Extensions/README.md)

## Inspect and rerun

From the repository root, print the archived accuracy and runtime tables without writing into the archive. The collector prints completed seed records and eligible legacy logs. The separately audited Graph-SST2 seed 3 is linked above.

```bash
python experiments/collect_results.py --read-only --results-dir new_results/Results
```

To repeat the sensitivity study, the command below writes to a fresh output root. To run a paper benchmark, choose its dataset, backbone, variant and seeds with the [benchmark runner](../experiments/run_experiments.py). The [original ProtGNN+ branch](https://github.com/larissapaola1/ProtGNN-reproduction/tree/549e3fcce122a865b7d29fb8a4a34cea095c8f34) and the [GAT sampler revision](https://github.com/larissapaola1/ProtGNN-reproduction/tree/d990c1e9c0dbdfb8ecc2282446e94b169513404a) retain the exact sources for the earlier runs.

```bash
python experiments/sensitivity_analysis.py --results-dir Results/rebuild/sensitivity
```
