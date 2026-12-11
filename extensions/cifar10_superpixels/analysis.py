"""Paired test scores and two traced decisions from the selected checkpoints."""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset

from .data import CLASSES, REPLAY_ATOL, image_hash, sources, write_json
from .plots import case_figures, performance_figures
from .train import restore, search


def comparisons(out, seeds):
    all_preds, all_curves, matrices, paired = [], [], [], []
    for seed in seeds:
        for model, slug in [("GCN", "gcn"), ("ProtGNN", "protgnn")]:
            folder = out / f"seed_{seed}" / slug
            p = pd.read_csv(folder / "predictions.csv").assign(seed=seed, model=model)
            all_preds.append(p)
            all_curves.append(pd.read_csv(folder / "curves.csv").assign(seed=seed, model=model))
            cm = confusion_matrix(p.label, p.predicted, labels=range(10))
            for i, truth in enumerate(CLASSES):
                for j, guess in enumerate(CLASSES):
                    matrices.append((seed, model, truth, guess, cm[i, j]))
        a, b = all_preds[-2:]
        both = a.merge(b, on=["source_split", "image_id", "label"], validate="one_to_one")
        assert len(both) == len(a) == len(b)
        left, right = both.predicted_x == both.label, both.predicted_y == both.label
        paired.append(dict(seed=seed, total=len(both), both_correct=int((left & right).sum()),
                           gcn_only=int((left & ~right).sum()), protgnn_only=int((~left & right).sum()),
                           neither_correct=int((~left & ~right).sum())))
    preds = pd.concat(all_preds, ignore_index=True)
    preds["correct"] = preds.predicted == preds.label
    pd.DataFrame(paired).to_csv(out / "paired_counts.csv", index=False)
    cm = pd.DataFrame(matrices, columns=["seed", "model", "truth", "prediction", "count"])
    cm.to_csv(out / "confusion.csv", index=False)
    curves = pd.concat(all_curves, ignore_index=True)
    curves.to_csv(out / "curves.csv", index=False)
    # Resample test IDs within each true class, using the same draw for all seeds and both heads.
    pivot = preds.pivot(index=["label", "uid"], columns=["model", "seed"], values="correct").astype(float)
    delta = (pivot["ProtGNN"] - pivot["GCN"]).mean(axis=1)
    rng = np.random.default_rng(2112)
    draws = np.zeros(3000)
    for _, group in delta.groupby(level="label"):
        draws += rng.choice(group.to_numpy(), (len(draws), len(group)), replace=True).mean(1) / 10
    write_json(out / "paired_accuracy.json", dict(protgnn_minus_gcn=float(delta.mean()),
               interval_95=np.quantile(draws, [.025, .975]).tolist(), draws=len(draws),
               unit="test image, stratified by class; model seeds fixed", seed=2112))
    performance_figures(out, curves, cm, seeds)
    return preds


@torch.no_grad()
def explain(out, raw_root, df, graphs, preds, seed=1, candidates=2, rollouts=3, children=3):
    start = time.perf_counter()
    net, ckpt = restore(out / f"seed_{seed}" / "protgnn", True, torch.device("cpu"))
    train = df[df.split == "train"]
    s = []
    for batch in DataLoader(Subset(graphs, train.index.tolist()), batch_size=128, shuffle=False):
        pooled = net(batch)[3]
        s.append(net.model.prototype_distances(pooled)[0])
    train_sims = torch.cat(s).numpy()
    weights = net.model.last_layer.weight.detach().numpy()
    case_rows, terms, effects, retrieved = [], [], [], []
    thumbnails = {}
    raw = sources(raw_root)
    with np.load(out / "graphs.npz") as archive:
        maps = archive["pixel_to_node"]

    def save_pixels(i):
        row = df.loc[i]
        image = raw[row.source_split].data[int(row.image_id)]
        assert image_hash(image) == row.sha256
        thumbnails[f"image_{row.uid}"] = image
        thumbnails[f"map_{row.uid}"] = maps[i]

    selected = preds[(preds.model == "ProtGNN") & (preds.seed == seed)].sort_values("image_id")
    for name, correct in [("correct", True), ("error", False)]:
        pool = selected[selected.correct == correct]
        if pool.empty:
            continue
        row = pool.iloc[0]
        uid = int(row.uid)
        i = df.index[df.uid == uid].item()
        save_pixels(i)
        graph = graphs[i]
        batch = Batch.from_data_list([graph])
        logits, probs, _, emb, _ = net(batch)
        sim = net.model.prototype_distances(emb)[0][0].numpy()
        pred, runner = int(row.predicted), int(row.runner_up)
        assert logits[0].argsort(descending=True)[:2].tolist() == [pred, runner]
        archived = row[["p_" + c for c in CLASSES]].to_numpy(dtype=float)
        np.testing.assert_allclose(probs[0].numpy(), archived, atol=REPLAY_ATOL, rtol=0)
        values = (weights[pred] - weights[runner]) * sim
        margin = float(logits[0, pred] - logits[0, runner])
        residual = abs(margin - float(values.sum(dtype="float64")))
        assert residual < 2e-5
        for j, value in enumerate(values):
            terms.append(dict(case=name, uid=uid, prototype=j, assigned_class=CLASSES[j // 5],
                              weight_winner=float(weights[pred,j]), weight_runner=float(weights[runner,j]),
                              similarity=float(sim[j]), contribution=float(value)))
        # Fix the original class pair when perturbing the input. Zero is the training-node mean.
        masked = []
        for node in range(graph.num_nodes):
            changed = graph.clone()
            changed.x[node] = 0
            masked.append(changed)
        after = net(Batch.from_data_list(masked))[0]
        drops = margin - (after[:, pred] - after[:, runner]).numpy()
        for node, amount in enumerate(drops):
            effects.append(dict(case=name, uid=uid, node=node, margin_drop=float(amount)))

        j = int(np.argmax(np.abs(values)))
        candidate_rows = train.assign(full_similarity=train_sims[:, j])
        candidate_rows = candidate_rows[candidate_rows.label == j // 5].sort_values(
            ["full_similarity", "uid"], ascending=[False, True])
        matches = []
        for k, candidate in candidate_rows.head(candidates).iterrows():
            r = search(net, graphs[k], j, rollouts, children)
            matches.append(dict(case=name, prototype=j, uid=int(candidate.uid),
                                source_split=candidate.source_split, image_id=int(candidate.image_id),
                                assigned_class=CLASSES[j // 5], full_similarity=candidate.full_similarity,
                                subgraph_similarity=r["similarity"], seconds=r["seconds"], nodes=r["nodes"],
                                nodes_total=graphs[k].num_nodes, eligible_training_images=len(candidate_rows)))
        best = max(matches, key=lambda row: (row["subgraph_similarity"], -row["uid"]))
        for match in matches:
            match["selected"] = match is best
            retrieved.append(match)
        k = df.index[df.uid == best["uid"]].item()
        assert df.at[k, "split"] == "train"
        save_pixels(k)
        baseline = preds[(preds.uid == uid) & (preds.seed == seed) & (preds.model == "GCN")].iloc[0]
        case_rows.append(dict(case=name, seed=seed, epoch=int(ckpt["epoch"]), uid=uid,
                              image_id=int(row.image_id), truth=CLASSES[int(row.label)],
                              winner=CLASSES[pred], runner=CLASSES[runner], gcn=CLASSES[int(baseline.predicted)],
                              p_winner=float(probs[0,pred]), p_runner=float(probs[0,runner]), margin=margin,
                              margin_residual=residual, exemplar_prototype=j, exemplar_uid=best["uid"]))
    df_cases = pd.DataFrame(case_rows)
    df_terms, df_effects = pd.DataFrame(terms), pd.DataFrame(effects)
    df_cases.to_csv(out / "cases.csv", index=False)
    df_terms.to_csv(out / "prototype_contributions.csv", index=False)
    df_effects.to_csv(out / "test_node_effects.csv", index=False)
    write_json(out / "retrieved_examples.json", retrieved)
    np.savez_compressed(out / "case_pixels.npz", **thumbnails)
    case_figures(out, df_cases, df_terms, df_effects, retrieved, thumbnails)
    write_json(out / "explanation_timing.json", dict(seconds=time.perf_counter()-start,
               mcts_seconds=sum(r["seconds"] for r in retrieved), runs=len(retrieved),
               selection="lowest official test index per ProtGNN correctness outcome, seed 1"))
