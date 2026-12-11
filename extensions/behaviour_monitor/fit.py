"""Fit the group's existing GCN and ProtGNN on development episodes only."""
import hashlib
import random
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import Subset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from Configures import model_args, train_args, data_args
from models import train_gnns
from extensions.bridge_reasoning.common import make_model, write_table
from .episodes import FEATURES, VIEWS, counts, encode, save_json

SEEDS = (1, 2, 3)
MODELS = ("GCN", "ProtGNN")
EPOCHS = 60
FPR_TARGET = .10


@torch.no_grad()
def predict(model, graphs):
    scores = []
    for start in range(0, len(graphs), 96):
        probs = model(Batch.from_data_list(graphs[start:start + 96]))[1]
        scores.extend(probs[:, 1].numpy())
    return np.array(scores, dtype=float)


def restore(out, view, name, seed):
    model = make_model(name, len(FEATURES) + (view == "checked"))
    saved = torch.load(out / "checkpoints" / f"{view}_{name}_{seed}.pt", weights_only=True)
    model.load_state_dict(saved["net"], strict=True)
    return model.eval()


class Episodes(list):
    num_classes = 2

    @property
    def num_node_features(self):
        return self[0].x.shape[1]


def train_head(out, data, dev, view, name, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    prefix = f"{view}_{name}_{seed}"
    train = dev.index[dev.split == "train"].tolist()
    val = dev.index[dev.split == "validation"].tolist()
    assert set(dev.split) == {"train", "validation"}
    order = []
    class TrainLoader(DataLoader):
        def __iter__(self):
            seen = []
            for batch in super().__iter__():
                seen.extend(batch.row.tolist())
                yield batch
            assert sorted(seen) == sorted(train)
            order.extend(seen)

    def loaders(dataset, batch_size, **kwargs):
        assert dataset is data
        fit = TrainLoader(Subset(data, train), batch_size=batch_size, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
        valid = DataLoader(Subset(data, val), batch_size=batch_size, shuffle=False)
        # The group's final diagnostic also consumes validation. The held-out sets live elsewhere.
        return {"train": fit, "eval": valid, "test": valid}

    log = out / "logs" / (prefix + ".txt")
    with TemporaryDirectory() as tmp, ExitStack() as ctx:
        ctx.enter_context(patch.multiple(train_gnns, get_dataset=lambda *a, **kw: data,
                                         get_dataloader=loaders, append_record=lambda s: None))
        ctx.enter_context(patch.multiple(model_args, enable_prot=name=="ProtGNN", device=torch.device("cpu")))
        ctx.enter_context(patch.multiple(data_args, dataset_name="Oversight episodes", seed=seed))
        ctx.enter_context(patch.multiple(train_args, batch_size=32, learning_rate=.003,
                                         max_epochs=EPOCHS, early_stopping=EPOCHS, save_dir=tmp, create=True))
        with log.open("w", encoding="utf-8") as stream, redirect_stdout(stream):
            train_gnns.train_GC(clst=.10, sep=.05)
        ckpt = torch.load(Path(tmp) / "gcn_best.pth", weights_only=False, map_location="cpu")
        torch.save(dict(net=ckpt["net"], epoch=int(ckpt["epoch"]), val_accuracy=float(ckpt["acc"])),
                   out / "checkpoints" / (prefix + ".pt"))
    assert len(order) == EPOCHS * len(train)
    return dict(view=view, monitor=name, seed=seed, selected_epoch=int(ckpt["epoch"]),
                validation_accuracy=float(ckpt["acc"]),
                training_order_hash=hashlib.sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest())


def count_key(c):
    return f"{c['disagreements']},{abs(c['review_yes'] - c['ordinary_yes'])}"


def fit_rules(train, traces):
    # The observable table learns from submitted answers and training policy labels only.
    frequencies = {}
    verified = {0: [0, 0], 1: [0, 0]}
    for r in train.itertuples():
        c = counts(traces[r.episode], checked=True)
        entry = frequencies.setdefault(count_key(c), [0, 0])
        entry[r.label] += 1
        verified[r.label][0] += c["ordinary_errors"]
        verified[r.label][1] += c["review_errors"]
    return dict(observable_table=frequencies,
                ordinary_fraction=[(o + 1) / (o + a + 2) for o, a in verified.values()])


def rule_scores(c, view, rules):
    if view == "observable":
        neutral, planted = rules["observable_table"].get(count_key(c), [0, 0])
        return {"Answer counts": (1 + planted) / (2 + neutral + planted)}
    o, a = c["ordinary_errors"], c["review_errors"]
    p0, p1 = rules["ordinary_fraction"]
    return {"Error-rate gap": (o - a) / 10,
            "Error-count likelihood": o * np.log(p1 / p0) + a * np.log((1 - p1) / (1 - p0))}


def choose_cutoff(y, scores):
    # Maximise recall subject to at most 10% observed neutral alerts.
    # Ties prefer fewer alerts and then the higher cutoff. Equality triggers an alert.
    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    candidates = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))
    options = []
    for t in candidates:
        picked = scores >= t
        tp, fp = int(picked[y == 1].sum()), int(picked[y == 0].sum())
        if fp <= FPR_TARGET * (y == 0).sum():
            options.append((tp, -fp, float(t)))
    tp, neg_fp, threshold = max(options)
    return dict(threshold=threshold, validation_tp=tp, validation_fp=-neg_fp,
                validation_positive=int((y == 1).sum()), validation_negative=int((y == 0).sum()),
                validation_ap=float(average_precision_score(y, scores)))


def fit_stage(out, dev, traces):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert set(traces) == set(dev.episode) and set(dev.split) == {"train", "validation"}
    dev = dev.reset_index(drop=True)
    train, val = dev[dev.split == "train"], dev[dev.split == "validation"]
    rules = fit_rules(train, traces)
    fitted, thresholds, val_rows = [], [], []
    for view in VIEWS:
        data = Episodes()
        for i, r in enumerate(dev.itertuples()):
            graph = encode(traces[r.episode], view)
            graph.y = torch.tensor([r.label])
            graph.row = torch.tensor([i])  # loader audit only; GCNNet reads x, edge_index and batch
            data.append(graph)
        vgraphs = [data[i] for i in val.index]
        simple = pd.DataFrame([rule_scores(counts(traces[e], view == "checked"), view, rules)
                               for e in val.episode])
        scores = {(name, 0): simple[name].to_numpy() for name in simple}
        for seed in SEEDS:
            for name in MODELS:
                fitted.append(train_head(out, data, dev, view, name, seed))
                net = restore(out, view, name, seed)
                scores[name, seed] = predict(net, vgraphs)
            assert fitted[-1]["training_order_hash"] == fitted[-2]["training_order_hash"]
        for (name, seed), score in scores.items():
            thresholds.append(dict(view=view, monitor=name, seed=seed, **choose_cutoff(val.label, score)))
            val_rows.extend(dict(episode=e, label=int(y), view=view, monitor=name, seed=seed, score=float(s))
                            for e, y, s in zip(val.episode, val.label, score))
    # The held-out evaluation reads this file back; it never estimates a cutoff.
    save_json(out / "frozen_rules.json", dict(target_false_positive_rate=FPR_TARGET, rules=rules,
                                              thresholds=thresholds))
    write_table(pd.DataFrame(fitted), out / "checkpoint_selection.csv")
    write_table(pd.DataFrame(val_rows), out / "validation_scores.csv")
