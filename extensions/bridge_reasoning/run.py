"""Run the full bridge study from the repository root into a new directory."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch_geometric

from . import analysis, edge_query, figures, frozen, prepare
from .common import ATLAS, ATLAS_COMMIT, ATOL, DIRECTION_TOL, SEEDS


def write_settings(out):
    weights = {}
    for variant in ("Original", "ProtGNN"):
        for seed in SEEDS:
            path = ATLAS / variant / "GCN" / f"seed_{seed}" / "gcn_best.pth"
            weights[path.relative_to(ATLAS).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    values = dict(
        atlas_commit=ATLAS_COMMIT,
        atlas_results=ATLAS.name,
        notebook_start_commit="4a6fe59169302708c187d018a84d1613aeab6e6a",
        seeds=list(SEEDS),
        archived_checkpoint_sha256=weights,
        python=platform.python_version(),
        torch=torch.__version__,
        torch_geometric=torch_geometric.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        networkx=nx.__version__,
        device="cpu",
        torch_threads=1,
        absolute_tolerance=ATOL,
        raw_squared_distance_relative_tolerance=1e-6,
        direction_tolerance=DIRECTION_TOL,
        query_epochs=edge_query.EPOCHS,
        steps_per_epoch=edge_query.STEPS,
        batch_size=edge_query.BATCH_SIZE,
        learning_rate=edge_query.LEARNING_RATE,
        objective="balanced minibatch cross-entropy",
        query_checkpoint="earliest highest validation balanced accuracy",
        cluster_bootstrap_draws=2000,
        cluster_bootstrap_seed=2026,
    )
    (out / "settings.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new results directory")
    out = parser.parse_args().output
    prepare.prepare(out)
    write_settings(out)
    frozen.run(out)
    edge_query.run(out)
    analysis.run(out)
    figures.run(out)


if __name__ == "__main__":
    main()
