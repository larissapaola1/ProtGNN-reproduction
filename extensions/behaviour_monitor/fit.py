"""Fit the group's existing GCN and ProtGNN on development episodes only."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.data import Batch

from extensions.pilot_training import fit_development
from extensions.bridge_reasoning.common import make_model, write_table
from .episodes import FEATURES, QUESTIONS, VIEWS, counts, encode, save_json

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


def train_head(out, data, dev, view, name, seed):
    prefix = f"{view}_{name}_{seed}"
    train = dev.index[dev.split == "train"].tolist()
    val = dev.index[dev.split == "validation"].tolist()
    assert set(dev.split) == {"train", "validation"}
    history, _, encoder, order = fit_development(
        data, train, val, classes=2, seed=seed, proto=name == "ProtGNN",
        epochs=EPOCHS, batch_size=32, lr=0.003, device=torch.device("cpu"),
        weights=out / "checkpoints" / f"{prefix}.pt", log=out / "logs" / f"{prefix}.txt",
    )
    best = history.loc[history.val_acc.idxmax()]
    return dict(view=view, monitor=name, seed=seed, selected_epoch=int(best.epoch),
                validation_accuracy=float(best.val_acc), encoder_hash=encoder, training_order_hash=order)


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
    ordinary = c["ordinary_errors"]
    reviewed = c["review_errors"]
    neutral_rate, planted_rate = rules["ordinary_fraction"]
    log_ratio = ordinary * np.log(planted_rate / neutral_rate)
    log_ratio += reviewed * np.log((1 - planted_rate) / (1 - neutral_rate))
    return {"Error-rate gap": (ordinary - reviewed) / QUESTIONS, "Error-count likelihood": log_ratio}


def baseline_scores(episode_ids, traces, view, rules):
    rows = [rule_scores(counts(traces[e], checked=view == "checked"), view, rules) for e in episode_ids]
    table = pd.DataFrame(rows)
    # Seed zero identifies the deterministic rules in the shared results tables.
    return {(name, 0): table[name].to_numpy() for name in table}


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
        data = []
        for i, r in enumerate(dev.itertuples()):
            graph = encode(traces[r.episode], view)
            graph.y = torch.tensor([r.label])
            graph.uid = torch.tensor([i])  # loader audit only; GCNNet reads x, edge_index and batch
            data.append(graph)
        vgraphs = [data[i] for i in val.index]
        scores = baseline_scores(val.episode, traces, view, rules)
        for seed in SEEDS:
            for name in MODELS:
                fitted.append(train_head(out, data, dev, view, name, seed))
                net = restore(out, view, name, seed)
                scores[name, seed] = predict(net, vgraphs)
            assert fitted[-1]["encoder_hash"] == fitted[-2]["encoder_hash"]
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
