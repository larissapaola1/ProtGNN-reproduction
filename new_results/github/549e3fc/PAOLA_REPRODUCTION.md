# Paola’s ProtGNN+ reproduction

This is the Graph-SST2 / GIN / ProtGNN+ entry in Table 1 of Zhang et al. The default command runs Paola’s seed 1. The three-seed command reproduces the published evaluation design. The paper reports 92.3% ± 0.4 percentage points test accuracy over three random splits. The exact authors’ seeds and split indices are unspecified.

Reference: Zhang, Liu, Wang, Lu and Lee, *ProtGNN: Towards Self-Explaining Graph Neural Networks*. The protocol follows the 13-page local preprint `2112.00911v1.pdf`, including its appendix. [Paper and version](https://arxiv.org/abs/2112.00911v1) · [Authors’ data and code](https://github.com/zaixizhang/ProtGNN) · [Team’s base revision](https://github.com/larissapaola1/ProtGNN-reproduction/commit/786b6ddefe4976a7f6cfd165e54d99602c517947)

## Run from the bundled source

Use Python 3.13.18 and the versions in `requirements-graph-sst2.txt` to match the local environment. The observed PyTorch build was `2.13.0+cu130` with PyG `2.8.1`. Use the CUDA-enabled PyTorch wheel for the GPU platform. The original branch’s separate `requirements.txt` records a different environment.

```bash
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-graph-sst2.txt
```

Extract the Graph-SST2 dataset linked from the authors’ or DIG dataset release, keeping its original node features and labels. Put the six `Graph-SST2_*` raw files under `datasets/Graph-SST2/raw/`, or place the existing `data.pt` under `datasets/Graph-SST2/processed/`. The preparation command can use either layout. An external dataset directory can be supplied to both commands. [Dataset mirror used for this run](https://drive.google.com/file/d/1-PiLsjepzT8AboGMYLdVHmmXPpgR8eK1/view)

```bash
python tools/prepare_graph_sst2.py --data-dir datasets
python tests/test_paper_protocol.py
python Results/run_experiments.py --data-dir datasets --seeds 1 2 3
```

To run only Paola’s requested seed, use `python Results/run_experiments.py --data-dir datasets`. The training program uses CUDA when available. Each seed’s `protocol.json` records the device, framework versions, source fingerprint, dataset digest and settings. On Roberto’s computer, `Continue_Paola_ProtGNN.cmd` starts or resumes the three-seed queue. The Windows launcher and data locations are machine-specific.

## Corrections and rationale

| Component | Previous behavior | Corrected implementation |
|---|---|---|
| Similarity, Eq. (2) | Large FP32 squared distances made `(d+1)/(d+epsilon)` round to exactly 1. The resulting zero scores tied class logits. The Gram identity could also cancel when two embeddings were close. | Direct coordinate differences give nonnegative squared distances. `log1p((1-epsilon)/(d+epsilon))`, with epsilon 0.0001, preserves the same mathematical function. The encoder, sampler training, prediction and projection use it. |
| Classifier and objective, Eqs. (3–6) | GIN initialized cross-class weights to −0.5, added an L1 penalty and clipped gradients. The branch froze the classifier for ten epochs. | Within-class connections start at 1, cross-class at 0. From epoch 1, Adam optimizes cross-entropy + 0.10 cluster + 0.05 separation + 0.01 diversity. The cosine threshold is 0.3. The negative sign in separation is intentional, following Eq. (5). |
| Projection, Eqs. (7–11) | The tree used exploration 10 despite the configured 5. A terminal root could return an unevaluated zero. The branch considered ten same-class graphs per prototype and zeroed excluded features while retaining their nodes and edges. | Score connected, induced subgraphs with the frozen encoder. Search every same-class training graph using 20 MCTS rollouts, exploration 5, up to 10 children and terminal size 5. Score terminal roots explicitly. Update all prototypes after the search and save source graph and node IDs. |
| Order, Algorithm 1 | Projections ran before the epoch’s base-model update. The code mixed zero-based epoch logs with phase thresholds. | One-based epochs follow base update, eligible projection, then sampler update. Reading `t > 100` and `t % 50 == 0` literally gives the first projection at 150. The first sampler update is at 201. |
| Conditional sampler, Eqs. (13–14) and Appendix Table 4 | The team had already implemented the 384 → 64 → 8 → 1 edge MLP. Its objective also used the unstable logarithm. | Keep the symmetric soft edge masks, per-prototype masked forward and SGD. Freeze backbone weights during the sampler backward pass. Count each undirected edge once for budget 10 with penalty 0.01. Validation and test use the sampler after activation. |
| Evaluation and recovery | The original runner selected one seed and emitted a standard deviation of zero for it. Old and corrected model trajectories must remain distinguishable. | Fixed independent seed/split pairs 1, 2, 3 run serially. Persist exact indices, code/data fingerprints and RNG state. Select a validation checkpoint from the active target phase. Report per-seed test accuracy, mean and sample SD. SD is undefined for one seed. |

## Reconstruction choices

The paper specifies up to 500 epochs and validation-based early stopping. Batch size 24, patience 100, the sampler SGD learning rate of 0.005, numeric seed IDs and the tie rule for equal-scoring tree actions are documented choices. The base GIN has three 128-dimensional layers and max pooling. Deterministic CUDA operations are enabled. The authors used one Tesla V100. This run uses one RTX 5090 Laptop GPU.

The paper describes random 80/10/10 splits. The seed-1 split contains 56,033 training, 7,004 validation and 7,005 test graphs. Its graph IDs match the original Paola run exactly. The archive also supplies a distinct predefined split. In this random split, 47 test graphs share an exact token sequence with a training graph. Retain this distinction when comparing with other SST-2 evaluations.

Full training-set projection is more expensive than the branch’s ten-candidate shortcut. Searches batch the encoder work and reuse subgraph embeddings across same-class prototypes. No published wall-clock estimate applies to this configuration. Table 2 concerns BBBP and a different efficiency comparison.

## Outputs and restart

Outputs are under `Results/Graph-SST2/ProtGNN+/GIN/`. Each seed has a log, split indices, protocol manifest, atomic recovery checkpoint and a `result.json` after its held-out test. A projection manifest records the selected training graphs and subgraphs. The row-level `summary.json` and `summary.csv` are updated after completed seeds. `complete` becomes true after every requested seed finishes.

Running the same command resumes a compatible checkpoint. A second writer to the same experiment folder is refused. To pause a running seed at a checkpoint boundary, create `PAUSE_AFTER_EPOCH` inside its seed folder. Remove that marker and rerun the same command to continue. A source or environment change requires a different results directory.

## Recheck the archived baseline

The bundled `evidence/baseline_gin_best.pth` is the best validation checkpoint from the old sampler phase, epoch 205. To reproduce the full-validation rounding comparison on CPU from the bundle root, run the following command. It scores validation only and leaves model weights fixed.

```bash
python tools/audit_rounding.py --data-dir datasets --checkpoint evidence/baseline_gin_best.pth
```

The baseline was stopped at completed epoch 242 and archived. Its final test was never evaluated. The accompanying PDF gives the verified counts and the corrected run’s launch snapshot.
