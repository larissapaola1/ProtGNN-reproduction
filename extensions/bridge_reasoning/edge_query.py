"""Fit new endpoint-marked queries. Each underlying family was split before queries existed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from .common import MODELS, SEEDS, dataset_from_disk, encode, make_model, scores, write_table
from .graphs import read_edge

EPOCHS = 36
BATCH_SIZE = 64
STEPS = 24
LEARNING_RATE = 0.001


def balanced_accuracy(labels, predictions):
    return float(np.mean([(predictions[labels == c] == c).mean() for c in (0, 1)]))


@torch.no_grad()
def initialise_prototypes(model, rows, data, rng):
    # Five real training graph/query embeddings per class provide the starting scale.
    indices = []
    for label in (0, 1):
        same = rows[rows.label == label]
        names = rng.choice(same.topology.unique(), 5, replace=False)
        indices.extend(rng.choice(same.index[same.topology == name]) for name in names)
    _, _, _, vectors, _ = model(Batch.from_data_list([data[i] for i in indices]))
    model.model.prototype_vectors.copy_(vectors)


@torch.no_grad()
def training_exemplars(model, rows, data):
    # Exhaustive nearest whole training query within the prototype's assigned class.
    similarities = []
    indices = rows.index.to_list()
    for start in range(0, len(indices), 128):
        batch = Batch.from_data_list([data[i] for i in indices[start : start + 128]])
        _, _, _, pooled, _ = model(batch)
        sim, _ = model.model.prototype_distances(pooled)
        similarities.append(sim.numpy())
    values = np.concatenate(similarities)
    found = []
    for proto in range(values.shape[1]):
        label = proto // 5
        selected = np.where(rows.label.to_numpy() == label, values[:, proto], -np.inf).argmax()
        row = rows.iloc[selected]
        found.append(
            dict(
                prototype=proto,
                label=label,
                topology=row.topology,
                edge=row.edge,
                similarity=values[selected, proto],
            )
        )
    return pd.DataFrame(found)


def fit(out, seed, name, queries, data, manifest):
    folder = out / "query_models" / name / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    split = queries.topology.map(manifest.set_index("topology").split)
    assert split.notna().all()
    train = queries[split == "train"]
    valid = queries[split == "validation"]
    test = queries[split == "test"]
    classes = [train.index[train.label == c].to_numpy() for c in (0, 1)]
    labels = torch.tensor(queries.label.to_numpy(), dtype=torch.long)
    val_graphs = [data[i] for i in valid.index]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(name, 4)
    if name == "ProtGNN":
        initialise_prototypes(model, train, data, np.random.default_rng(1000 + seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best = -1.0
    history = []
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for _ in range(STEPS):
            ids = np.concatenate([rng.choice(pool, BATCH_SIZE // 2) for pool in classes])
            rng.shuffle(ids)
            batch = Batch.from_data_list([data[i] for i in ids])
            logits = model(batch)[0]
            loss = torch.nn.functional.cross_entropy(logits, labels[ids])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss for {name}, seed {seed}, epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        _, val_pred = scores(model, val_graphs)
        val_score = balanced_accuracy(valid.label.to_numpy(), val_pred)
        history.append(
            dict(epoch=epoch, train_loss=np.mean(losses), validation_balanced_accuracy=val_score)
        )
        if val_score > best:
            best = val_score
            torch.save(
                dict(net=model.state_dict(), epoch=epoch, val_balanced_accuracy=best),
                folder / "best.pth",
            )
    write_table(pd.DataFrame(history), folder / "history.csv")
    saved = torch.load(folder / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["net"])
    model.eval()
    prob, pred = scores(model, [data[i] for i in test.index])
    heldout = test[["topology", "edge", "label"]].copy()
    heldout["p_bridge"], heldout["decision"] = prob, pred
    write_table(heldout, folder / "heldout.csv")
    if name == "ProtGNN":
        write_table(training_exemplars(model, train, data), folder / "training_exemplars.csv")
    print(
        f"{name}, seed {seed}: epoch {saved['epoch']}, validation BA {best:.4f}, "
        f"{len(test)} held-out queries",
        flush=True,
    )


def run(out, seeds=SEEDS, models=MODELS):
    torch.set_num_threads(1)
    graphs = dataset_from_disk(out)
    queries = pd.read_csv(out / "edge_queries.csv")
    manifest = pd.read_csv(out / "query_splits.csv")
    data = [encode(graphs[r.topology], read_edge(r.edge)) for r in queries.itertuples()]
    for seed in seeds:
        for name in models:
            fit(out, seed, name, queries, data, manifest[manifest.seed == seed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    run(args.output, args.seeds, args.models)
