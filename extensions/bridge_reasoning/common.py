"""Use the group's real GCN and its heads for both tasks."""

from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy._core.multiarray import scalar
from torch_geometric.data import Batch, Data

from Configures import model_args
from models import GnnNets

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "Results" / "Atlas-Bridges-paper-faithful"
ATLAS_COMMIT = "398bf7eca53da2c9be3a5d7371e493b01d1faea8"
SEEDS = (1, 2, 3)
MODELS = ("GCN", "ProtGNN")
ATOL = 1e-4  # Absolute float32 tolerance for the full layer traces.
DIRECTION_TOL = 1e-6


def encode(graph, query=None):
    nodes = list(range(len(graph)))
    assert set(graph) == set(nodes)
    features = [[1.0, graph.degree[v] / 6, 0.0] for v in nodes]
    if query is not None:
        assert graph.has_edge(*query)
        for v, row in enumerate(features):
            row.append(float(v in query))
    edges = torch.tensor(list(graph.to_directed().edges), dtype=torch.long).T.contiguous()
    return Data(x=torch.tensor(features, dtype=torch.float32), edge_index=edges)


def make_model(name, dimensions):
    args = copy(model_args)
    args.model_name = "gcn"
    args.device = torch.device("cpu")
    args.enable_prot = name == "ProtGNN"
    return GnnNets(dimensions, 2, args)


def load_frozen(name, seed):
    variant = "Original" if name == "GCN" else name
    folder = ATLAS / variant / "GCN" / f"seed_{seed}"
    with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype("float64"))]):
        checkpoint = torch.load(folder / "gcn_best.pth", weights_only=True, map_location="cpu")
    model = make_model(name, 3)
    model.load_state_dict(checkpoint["net"])
    model.eval()
    return model, folder, checkpoint["epoch"]


@torch.no_grad()
def scores(model, data, batch_size=128):
    probabilities, decisions = [], []
    for start in range(0, len(data), batch_size):
        batch = Batch.from_data_list(data[start : start + batch_size])
        logits, probs, _, _, _ = model(batch)
        probabilities.extend(probs[:, 1].tolist())
        decisions.extend(logits.argmax(dim=1).tolist())
    return np.asarray(probabilities), np.asarray(decisions)


@torch.no_grad()
def inspect_pair(model, data):
    batch = Batch.from_data_list(data)
    stages = [batch.x.detach()]

    def capture(module, inputs, output):
        stages.append(output.detach())

    hook = model.model.gnn_non_linear.register_forward_hook(capture)
    try:
        logits, probabilities, _, pooled, distances = model(batch)
    finally:
        hook.remove()
    result = {"pool": pooled, "logits": logits, "probabilities": probabilities}
    if model.model.enable_prot:
        similarities, _ = model.model.prototype_distances(pooled)
        weights = model.model.last_layer.weight
        contributions = similarities * (weights[1] - weights[0])
        torch.testing.assert_close(
            contributions.sum(1), logits[:, 1] - logits[:, 0], atol=1e-5, rtol=1e-5
        )
        result.update(distances=distances, similarities=similarities, contributions=contributions)
    return stages, result


def dataset_from_disk(out):
    import networkx as nx

    table = pd.read_csv(out / "topologies.csv")
    return {row.topology: nx.from_graph6_bytes(row.graph6.encode()) for row in table.itertuples()}


def write_table(frame, path):
    frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
