# Bridge reasoning results

Start with the [executed notebook](../../notebooks/protgnn_extensions.ipynb). It shows two exact counterexamples, tests matched structural edits and asks a new model about individual edges. The original group archive is [Atlas-Bridges](../Atlas-Bridges/README.md).

| Files | Unit and purpose |
|---|---|
| [checkpoint replay](checkpoint_replay.csv), [counterexamples](counterexamples.csv), [layer traces](layer_traces.csv) | Six frozen clean validation winners, both collision pairs, and numerical gaps at each layer and head |
| [cycle pairs](cycle_pairs.csv), [topologies](topologies.csv) | One counted pair per parent, pair of unlabelled member topologies and bypass length. Graph6 strings decode the stored topology IDs. Chord and cross endpoints use the constructed cycles' numbering. The three query-edge columns use the catalogue representatives' numbering. |
| [frozen pairs](frozen_cycle_predictions.csv) | One pair × model × seed, including archived membership of each member and its parent, probabilities, decisions and paired measures |
| [query splits](query_splits.csv), [edge queries](edge_queries.csv), [edge swaps](edge_swaps.csv) | Underlying topology families split before edge queries. An edge label, components and bypass length come from deleting that edge. |
| [query fits](query_models/), [query accuracy](query_accuracy.csv) | Each fit's validation history, best weights, held-out queries and, for the prototype model, ten retrieved training exemplars |
| [held-out cycle edits](query_cycle_predictions.csv), [held-out edge swaps](query_swap_predictions.csv) | Paired predictions for the endpoint-marked models and controls |
| [per-seed measures](pair_summary.csv), [by bypass length](by_bypass_length.csv) | Both-correct and directional counts, denominators, mean signed probability difference and parent-bootstrap intervals. Missing intervals mean fewer than five parents. |
| [control cases](control_cases.csv), [control summaries](control_summary.csv) | Unique parent-to-chord edits, fixed positive label |
| [illustrated cases](illustrated_cases.csv), [contributions](margin_contributions.csv), [input perturbations](edge_perturbations.csv) | Graphs and edge numbering used in the PNGs, every signed classifier contribution, and deletion effects on the illustrated inputs |
| [settings](settings.json) | Tested package versions, training budget, checkpoint hashes and numerical tolerances |

A pair is correct only if both decisions are correct. The signed probability difference is positive-member probability minus negative-member probability. A direction counts above 0.000001. The leaf control checks any leaf for graph classification and checks whether the queried edge touches a leaf for edge classification.

From the repository root, run the following in a Python environment containing the packages in the settings file. The command writes to a new directory.

```powershell
python -m extensions.bridge_reasoning.run --output Results/Bridge-Reasoning-rerun
```
