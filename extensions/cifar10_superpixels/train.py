"""Feed explicit CIFAR image IDs to the group's graph-classification trainer."""
import hashlib
import random
import re
import time
from contextlib import ExitStack, redirect_stdout
from copy import copy
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from Configures import data_args, model_args, train_args, mcts_args
from models import GnnNets, train_gnns
from my_mcts import mcts
from .data import CLASSES, REPLAY_ATOL, write_json


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


class AuditedLoader(DataLoader):
    """Check the IDs that actually came out of each iterator in train_GC."""
    def __init__(self, data, indices, split, batch_size, seed, audit):
        super().__init__(Subset(data, indices), batch_size=batch_size, shuffle=split == "train",
                         generator=torch.Generator().manual_seed(seed))
        self.expected = sorted(int(data[i].uid) for i in indices)
        self.split, self.audit = split, audit

    def __iter__(self):
        seen = []
        for batch in super().__iter__():
            seen.extend(batch.uid.tolist())
            yield batch
        assert sorted(seen) == self.expected, f"Image IDs changed in {self.split}"
        self.audit.append(dict(split=self.split, n=len(seen), order_hash=ids_hash(seen),
                               membership_hash=ids_hash(self.expected)))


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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    audit, validation, init, group_test = [], [], {}, {}
    group_evaluate = train_gnns.evaluate_GC
    group_test_pass = train_gnns.test_GC

    def get_loaders(dataset, size, **kwargs):
        assert dataset is data and size == batch_size
        return {key: AuditedLoader(data, splits[part], part, size, seed, audit)
                for key, part in [("train", "train"), ("eval", "val"), ("test", "test")]}

    def make_model(input_dim, output_dim, args):
        net = GnnNets(input_dim, output_dim, args)
        # This tensor is an ordinary attribute in the group code; CUDA labels index it.
        net.model.prototype_class_identity = net.model.prototype_class_identity.to(device)
        digest = hashlib.sha256()
        for tensor in net.model.gnn_layers.state_dict().values():
            digest.update(tensor.detach().cpu().numpy().tobytes())
        init["encoder_hash"] = digest.hexdigest()
        return net

    def evaluate(loader, net, criterion):
        result = group_evaluate(loader, net, criterion)
        validation.append((float(result["loss"]), float(result["acc"])))
        return result

    def test(loader, net, criterion):
        state, probs, predictions = group_test_pass(loader, net, criterion)
        group_test.update(probs=probs, predictions=predictions)
        return state, probs, predictions

    synchronize(device)
    start = time.perf_counter()
    with ExitStack() as ctx:
        ctx.enter_context(patch.multiple(train_gnns, get_dataset=lambda *a, **kw: data,
                                         get_dataloader=get_loaders, GnnNets=make_model,
                                         evaluate_GC=evaluate, test_GC=test, append_record=lambda text: None))
        ctx.enter_context(patch.multiple(model_args, device=device, enable_prot=proto))
        ctx.enter_context(patch.multiple(data_args, dataset_name="CIFAR10-SLIC", seed=seed))
        ctx.enter_context(patch.multiple(train_args, max_epochs=epochs, batch_size=batch_size,
                                         learning_rate=.005, early_stopping=epochs,
                                         save_dir=str(run), create=True))
        with (run / "training.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
            result = train_gnns.train_GC(clst=.10, sep=.05)
    synchronize(device)
    train_seconds = time.perf_counter() - start
    log = (run / "training.log").read_text()
    history = []
    for match in re.finditer(r"Train Epoch:(\d+)\s+\|Loss: (\S+) \| Ld: (\S+) \| Acc: (\S+)", log):
        epoch, loss, diversity, acc = match.groups()
        val_loss, val_acc = validation[int(epoch)]
        history.append(dict(epoch=int(epoch), train_objective=float(loss), train_acc=float(acc),
                            diversity=float(diversity), val_ce=val_loss, val_acc=val_acc))
    assert len(history) == epochs
    pd.DataFrame(history).to_csv(run / "curves.csv", index=False)
    checks = pd.DataFrame(audit)
    assert checks.groupby("split").size().to_dict() == dict(test=1, train=epochs, val=epochs)
    checks.to_csv(run / "loader_audit.csv", index=False)
    net, ckpt = restore(run, proto, device)
    assert ckpt["epoch"] == np.argmax([v[1] for v in validation])
    synchronize(device)
    start = time.perf_counter()
    pred = predict(net, data, splits["test"], batch_size)
    synchronize(device)
    inference_seconds = time.perf_counter() - start
    assert set(pred.uid) == set(df.iloc[splits["test"]].uid) and pred.uid.is_unique
    # Re-evaluating float32 GPU reductions can swap classes in an almost exact tie.
    np.testing.assert_allclose(pred[["p_" + c for c in CLASSES]], group_test["probs"],
                               atol=REPLAY_ATOL, rtol=0)
    assert abs(result["test_acc"] - accuracy_score(pred.label, group_test["predictions"])) < 1e-10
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
                   train_val_test_seconds=train_seconds, replay_seconds=inference_seconds, **init)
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
