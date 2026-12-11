# ProtGNN reproduction archive

The archive contains runs and results collected on 11 December 2026.

- [Results](Results/) groups the collected runs as
  `<dataset>/<variant>/<model>/seed_<n>/`. Each seed folder contains its
  available logs, checkpoints, splits, projection records, and held-out result.
- The Graph-SST2 ProtGNN+ GIN artifacts in Results come from the earlier
  run at commit `549e3fc`. Seed 1 has a held-out result and seed 2 is partial.
- charts and diagnostics contain the figures and the MUTAG mask audit.
- The archive retains per-run result files, with separate roots for earlier and current protocols.

Graph-SST2 ProtGNN GCN seed 3 completed 499 epochs before we stopped its
final projection. The report uses the held-out evaluation of the epoch-61
checkpoint for that seed and excludes it from the completed-run timing mean.

Active training logs are snapshots taken during copying. Control markers,
locks, and scheduler output stay local. Training logs omit machine-specific path prefixes.
