# ProtGNN reproduction and extensions

USI Graph Deep Learning project by Cristina Fernández-Simal Bernard, Paola Hernández Llamas and Roberto Ibanez Omar.

Can a graph classifier show which examples led to its decision? ProtGNN encodes a graph as a vector, compares it with learned prototypes, and weights the similarities to score each class. Projection searches for a training subgraph that represents a prototype. ProtGNN+ adds a sampler that can select different edges of the **current input** for each prototype. A retrieved training example and an explanation of a particular test input answer different questions. [Paper](https://arxiv.org/abs/2112.00911) · [Authors’ code](https://github.com/zaixizhang/ProtGNN)

## Where to start

| Question | What we did | Evidence |
|---|---|---|
| Can we reproduce the benchmarks? | Compared plain GCN, GIN and GAT with their prototype variants on molecular, sentiment and synthetic graph tasks. BA-Shapes predicts node labels. HIV extends the molecular benchmark. | [Results guide and run status](new_results/README.md) · [Training protocol](docs/reproduction.md) |
| How sensitive is ProtGNN on MUTAG? | Cristina varied six factors, one at a time, across 33 settings and three data seeds. The original sweep and the later run have separate records. | [Original 99 scores](new_results/earlier-runs/sensitivity_seeds.csv) · [Later 99 scores](experiments/sensitivity/all_results.json) · [Sweep code](experiments/sensitivity_analysis.py) |
| What does the sampler select? | Paola implemented conditional subgraph sampling and examined embeddings and projected examples. On Graph-SST2, corrected GIN + ProtGNN+ seed 1 classified 6,089 of 7,005 test graphs correctly (86.92%). Seed 2 has a partial checkpoint. | [Sampler](models/protgnn_plus.py) · [Held-out result](new_results/Results/Graph-SST2/ProtGNN+/GIN/seed_1/result.json) · [MUTAG mask audit](new_results/diagnostics/mutag_gin_mask_flips.json) |
| When do prototype explanations help? | Roberto tested bridge reasoning, marked-edge queries, CIFAR-10 superpixels and a monitor for scripted answers under review. The notebook shows the graph transformations, controls, individual decisions and failures. | [Executed notebook](notebooks/protgnn_extensions.ipynb) · [Original Atlas benchmark](Results/Atlas-Bridges/README.md) · [Corrected results and commands](Results/Corrected-Extensions/README.md) |

## What the extensions showed

- **Bridges.** Atlas graphs 449 and 450 have zero and two bridges. With the original node features, the GCN and ProtGNN give the same prediction within the pair at all three seeds. The encoder pools indistinguishable node representations before the prototypes see them. Marking the queried edge helped on seven-node graphs, but both-member accuracy fell on larger structural edits. [Layer traces](Results/Corrected-Extensions/Bridge-Reasoning/layer_traces.csv) · [Marked-edge results](Results/Corrected-Extensions/Bridge-Reasoning/pair_summary.csv)
- **Images.** Each CIFAR-10 image became a graph of neighbouring SLIC regions with mean RGB and position. On the same 1,000 official test images, mean accuracy across three seeds was 41.67% for GCN and 37.53% for ProtGNN. Signed prototype contributions explain the class margin. Masking a region of the test image measures the effect of that intervention. [Per-seed scores](Results/Corrected-Extensions/CIFAR10-Superpixels/metrics.csv) · [Region effects](Results/Corrected-Extensions/CIFAR10-Superpixels/test_node_effects.csv)
- **Monitoring.** With independently checked answers, seed-1 ProtGNN detected 8 of 32 planted test episodes with one false alert. The count-based rule detected 16 of 32 with two false alerts at its own validation-selected threshold. The labels describe scripted behaviour under a review cue. Intention remains unmeasured. [Scores for every seed and control](Results/Corrected-Extensions/Behaviour-Monitor/metrics.csv)

## Reproduce or extend

The submitted notebook opens with its figures already rendered. To replay it on CPU, install the extension environment and run the following commands from the repository root. The replay file is ignored by Git. Full retraining commands, seeds, hardware and uncertainty estimates are in the [extension results](Results/Corrected-Extensions/README.md).

```bash
python -m pip install -r extensions/requirements.txt
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=240 --output-dir notebooks --output protgnn_extensions.replay.ipynb notebooks/protgnn_extensions.ipynb
python -m pytest -q tests
```

Three follow-up experiments are open. For bridges, add an explicit alternate-path signal and test it on held-out graph families. For CIFAR-10, vary superpixel size on the same image IDs to measure the cost of losing texture. For monitoring, test the counting rule and the learned monitor on independently annotated, held-out agent transcripts. [Initial research plan](RESEARCH_PLAN.md)
