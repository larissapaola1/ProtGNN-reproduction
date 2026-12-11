"""Feed explicit CIFAR image IDs to the group's graph-classification trainer."""
import time
from copy import copy
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from Configures import model_args, mcts_args
from models import GnnNets
from extensions.pilot_training import fit_development, ids_hash
from my_mcts import mcts
from .data import CLASSES, write_json


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def restore(run, proto, device):
    args = copy(model_args)
    args.enable_prot, args.device = proto, device
    net = GnnNets(5, 10, args).to(device)
    checkpoint = torch.load(run / "gcn_best.pth", weights_only=False, map_location=device)
    net.load_state_dict(checkpoint["net"], strict=True)
    net.eval()
    return net, checkpoint


@torch.no_grad()
def predict(net, data, indices, batch_size):
    rows = []
    for batch in DataLoader(Subset(data, indices), batch_size=batch_size, shuffle=False):
        logits, probs, _, _, _ = net(batch)
        scores = probs.cpu().numpy()
        ranks = np.argsort(-logits.cpu().numpy(), axis=1, kind="stable")
        for uid, y, rank, score in zip(batch.uid.tolist(), batch.y.tolist(), ranks, scores):
            rows.append(dict(uid=uid, label=y, predicted=int(rank[0]), runner_up=int(rank[1]),
                             **dict(zip(["p_" + name for name in CLASSES], score.tolist()))))
    return pd.DataFrame(rows)


def fit(run, df, data, splits, seed, proto, epochs, batch_size, device):
    run.mkdir(parents=True, exist_ok=True)
    synchronize(device)
    start = time.perf_counter()
    history, audit, encoder_hash, _ = fit_development(
        data, splits["train"], splits["val"], classes=10, seed=seed, proto=proto,
        epochs=epochs, batch_size=batch_size, lr=0.005, device=device,
        weights=run / "gcn_best.pth", log=run / "training.log",
    )
    history.to_csv(run / "curves.csv", index=False)
    net, ckpt = restore(run, proto, device)
    synchronize(device)
    test_start = time.perf_counter()
    pred = predict(net, data, splits["test"], batch_size)
    synchronize(device)
    inference_seconds = time.perf_counter() - test_start
    train_seconds = time.perf_counter() - start
    expected = df.iloc[splits["test"]].uid.tolist()
    assert pred.uid.tolist() == expected and pred.uid.is_unique
    audit.append(dict(split="test", n=len(pred), order_hash=ids_hash(pred.uid),
                      membership_hash=ids_hash(sorted(pred.uid))))
    pd.DataFrame(audit).to_csv(run / "loader_audit.csv", index=False)
    pred = pred.merge(df[["uid", "source_split", "image_id", "label"]], on=["uid", "label"],
                      validate="one_to_one")
    acc = accuracy_score(pred.label, pred.predicted)
    assert len(pred) == len(splits["test"])
    pred.to_csv(run / "predictions.csv", index=False)
    summary = dict(seed=seed, model="ProtGNN" if proto else "GCN", epochs=epochs,
                   batch_size=batch_size, device=str(device), n_test=len(pred),
                   best_epoch=ckpt["epoch"], val_accuracy=float(ckpt["acc"]),
                   accuracy=float(acc), macro_f1=float(f1_score(pred.label, pred.predicted,
                                                               labels=range(10), average="macro",
                                                               zero_division=0)),
                   train_val_test_seconds=train_seconds, replay_seconds=inference_seconds, encoder_hash=encoder_hash)
    write_json(run / "metrics.json", summary)
    return summary


def splits_from_manifest(df):
    return {split: df.index[df.split == split].tolist() for split in ("train", "val", "test")}


@torch.no_grad()
def search(net, graph, proto_id, rollouts, children):
    with patch.multiple(mcts_args, rollout=rollouts, expand_atoms=children):
        start = time.perf_counter()
        ids, similarity, _ = mcts(graph, net, net.model.prototype_vectors[proto_id])
        elapsed = time.perf_counter() - start
    return dict(nodes=[int(i) for i in ids], similarity=float(similarity), seconds=elapsed)


def profile(cache, out, df, data, device):
    # All three diagnostic folds come from the pilot *training* split, including the final pass.
    folds = {k: [] for k in ("train", "val", "test")}
    for _, g in df[df.split == "train"].groupby("label"):
        idx = g.index.tolist()
        for k, start, stop in [("train", 0, 30), ("val", 30, 40), ("test", 40, 50)]:
            folds[k].extend(idx[start:stop])
    stats = []
    for proto in (False, True):
        folder = cache / ("profile-prot" if proto else "profile-gcn")
        stats.append(fit(folder, df, data, folds, 1, proto, 3, 128, device))
    net, _ = restore(cache / "profile-prot", True, torch.device("cpu"))
    i = folds["train"][0]
    times = []
    for rolls, children in [(1, 3), (3, 3), (3, 10)]:
        result = search(net, data[i], 0, rolls, children)
        times.append(dict(rollouts=rolls, children=children, uid=int(df.at[i, "uid"]),
                          graph_nodes=data[i].num_nodes, **result))
    write_json(out / "profile.json", dict(folds={k: len(v) for k,v in folds.items()},
               source="pilot training only", fits=stats, searches=times,
               gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
               torch_version=torch.__version__))


def scored_runs(out, df, data, device, epochs, seeds):
    splits = splits_from_manifest(df)
    rows = []
    for seed in seeds:
        runs = []
        for proto, slug in [(False, "gcn"), (True, "protgnn")]:
            folder = out / f"seed_{seed}" / slug
            summary = fit(folder, df, data, splits, seed, proto, epochs, 128, device)
            rows.append(summary)
            runs.append(pd.read_csv(folder / "loader_audit.csv"))
            print(f"seed {seed} {slug}: {summary['accuracy']:.3f}, {summary['train_val_test_seconds']:.1f}s",
                  flush=True)
        assert rows[-1]["encoder_hash"] == rows[-2]["encoder_hash"]
        pd.testing.assert_frame_equal(*runs)
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
