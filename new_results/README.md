# ProtGNN reproduction archive

The archive contains runs and results collected on 11 December 2026.

- [Results](Results/) organizes the raw run files by dataset, variant, model, and seed.
  [run_sources.csv](Results/run_sources.csv) records the source of each run.
- mac contains the original local run artifacts, including available checkpoints,
  splits, manifests, projection records, summaries, and training logs.
- rosa contains the original cluster run artifacts collected for the reproduction.
- github/549e3fc contains published Graph-SST2 ProtGNN+ GIN results, protocols,
  logs and projection records from commit 549e3fcce122a865b7d29fb8a4a34cea095c8f34.
- charts and diagnostics contain the figures and the MUTAG mask audit.
- The two top-level CSVs index the Mac and GitHub results. Rosa retains its
  original per-run result files, with separate roots for earlier and current protocols.

Graph-SST2 ProtGNN GCN seed 3 completed 499 epochs before we stopped its
final projection. The report uses the held-out evaluation of the epoch-61
checkpoint for that seed and excludes it from the completed-run timing mean.

Active training logs are snapshots taken during copying. Control markers,
locks, and cluster job output are kept out of the shared archive.
