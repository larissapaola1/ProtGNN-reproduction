"""Rebuild CIFAR plot data from the six per-image prediction files and fit histories."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch_geometric.data import Batch

from extensions.cifar10_superpixels.data import CLASSES, image_hash, load_graphs
from extensions.cifar10_superpixels.train import restore
from my_mcts import GraphSearch
from .bridge import compare


def image_scores(folder):
    ids = pd.read_csv(folder / "split_manifest.csv")
    assert ids.uid.is_unique and ids.groupby("sha256").split.nunique().eq(1).all()
    assert (ids.split.eq("test") == ids.source_split.eq("test")).all()
    metrics = pd.read_csv(folder / "metrics.csv")
    predictions, matrices, curves = [], [], []
    for r in metrics.itertuples():
        fit = folder / f"seed_{r.seed}" / r.model.lower()
        p = pd.read_csv(fit / "predictions.csv").sort_values("uid").reset_index(drop=True)
        truth = ids[ids.split == "test"].sort_values("uid").reset_index(drop=True)
        assert p[["uid", "image_id", "label"]].equals(truth[["uid", "image_id", "label"]])
        probabilities = p[["p_" + c for c in CLASSES]].to_numpy()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=3e-7)
        # Float probabilities can round to a tie; the recorded ordering uses logits.
        np.testing.assert_allclose(probabilities.max(axis=1), probabilities[np.arange(len(p)), p.predicted],
                                   atol=1e-7, rtol=0)
        p["correct"] = p.predicted == p.label
        np.testing.assert_allclose([p.correct.mean(), f1_score(p.label, p.predicted, average="macro")],
                                   [r.accuracy, r.macro_f1])
        predictions.append(p.assign(model=r.model, seed=r.seed))
        counts = confusion_matrix(p.label, p.predicted, labels=range(10))
        matrices.extend((r.model, r.seed, a, b, counts[i, j]) for i, a in enumerate(CLASSES)
                        for j, b in enumerate(CLASSES))
        history = pd.read_csv(fit / "curves.csv")
        best = history.loc[history.val_acc.idxmax()]
        assert best.epoch == r.best_epoch and np.isclose(best.val_acc, r.val_accuracy)
        curves.append(history.assign(model=r.model, seed=r.seed))
    curves = pd.concat(curves, ignore_index=True)
    cm = pd.DataFrame(matrices, columns=["model", "seed", "truth", "prediction", "count"])
    compare(cm, pd.read_csv(folder / "confusion.csv"), ["model", "seed", "truth", "prediction"], ["count"])
    compare(curves, pd.read_csv(folder / "curves.csv"), ["model", "seed", "epoch"],
            ["train_objective", "train_acc", "val_ce", "val_acc", "diversity"])
    predictions = pd.concat(predictions, ignore_index=True)
    wide = predictions.pivot(index=["label", "uid"], columns=["model", "seed"], values="correct").astype(float)
    difference = (wide["ProtGNN"] - wide["GCN"]).mean(axis=1)
    rng = np.random.default_rng(2112)
    draws = np.zeros(3000)
    for _, g in difference.groupby(level="label"):
        draws += rng.choice(g.to_numpy(), (len(draws), len(g))).mean(axis=1) / 10
    paired = json.loads((folder / "paired_accuracy.json").read_text())
    np.testing.assert_allclose([difference.mean(), *np.quantile(draws, [.025, .975])],
                               [paired["protgnn_minus_gcn"], *paired["interval_95"]])
    return ids, predictions, metrics, curves, cm, paired


@torch.no_grad()
def image_cases(folder, predictions):
    torch.set_num_threads(2)  # Same CPU reduction order as the archived image explanations.
    ids, graphs = load_graphs(folder)
    by_id = dict(zip(ids.uid, graphs))
    manifest = ids.set_index("uid")
    cases = pd.read_csv(folder / "cases.csv")
    terms = pd.read_csv(folder / "prototype_contributions.csv")
    effects = pd.read_csv(folder / "test_node_effects.csv")
    retrieved = json.loads((folder / "retrieved_examples.json").read_text())
    net, _ = restore(folder / "seed_1" / "protgnn", True, torch.device("cpu"))
    with np.load(folder / "case_pixels.npz") as data:
        pixels = dict(data)
    for record in retrieved:
        assert manifest.loc[record["uid"], "split"] == "train"
        assert all(0 <= node < record["nodes_total"] for node in record["nodes"])
        region = GraphSearch(by_id[record["uid"]]).induced(tuple(record["nodes"]))
        vector = net(Batch.from_data_list([region]))[3]
        similarity = net.model.prototype_distances(vector)[0][0, record["prototype"]].item()
        np.testing.assert_allclose(similarity, record["subgraph_similarity"], rtol=1e-5, atol=2e-7)
    for case in cases.itertuples():
        available = predictions[(predictions.model == "ProtGNN") & (predictions.seed == case.seed)
                                & (predictions.correct == (case.case == "correct"))]
        assert case.image_id == available.image_id.min()
        graph = by_id[case.uid]
        assert image_hash(pixels[f"image_{case.uid}"]) == manifest.loc[case.uid, "sha256"]
        logits, _, _, pooled, _ = net(Batch.from_data_list([graph]))
        win, runner = CLASSES.index(case.winner), CLASSES.index(case.runner)
        margin = logits[0, win] - logits[0, runner]
        sim = net.model.prototype_distances(pooled)[0][0]
        weights = net.model.last_layer.weight
        contributions = (weights[win] - weights[runner]) * sim
        np.testing.assert_allclose(contributions.numpy(), terms[terms.case == case.case].contribution, atol=2e-6)
        np.testing.assert_allclose([margin.item(), contributions.double().sum().item()], case.margin, atol=2e-6)
        variants = []
        for node in range(graph.num_nodes):
            changed = graph.clone()
            changed.x[node] = 0
            variants.append(changed)
        after = net(Batch.from_data_list(variants))[0]
        drops = margin - (after[:, win] - after[:, runner])
        np.testing.assert_allclose(drops.numpy(), effects[effects.case == case.case].margin_drop, atol=2e-5)
        best = next(r for r in retrieved if r["case"] == case.case and r["selected"])
        assert best["uid"] == case.exemplar_uid and best["prototype"] == contributions.abs().argmax().item()
        assert image_hash(pixels[f"image_{best['uid']}"]) == manifest.loc[best["uid"], "sha256"]
    return cases, terms, effects, retrieved, pixels
