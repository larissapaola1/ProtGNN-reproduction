"""Read-only checks behind the bridge tables in the reader notebook."""
import json
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
import torch

from extensions.atlas_bridges.atlas import load_graphs
from extensions.bridge_reasoning.analysis import grouped_interval
from extensions.bridge_reasoning.common import dataset_from_disk, load_frozen
from extensions.bridge_reasoning.frozen import counterexamples, verify_archive
from extensions.bridge_reasoning.graphs import edge_answer, read_edge


def compare(actual, saved, keys, columns):
    """Align named rows before comparing numbers, including missing intervals."""
    a = actual.set_index(keys).sort_index()
    b = saved.set_index(keys).sort_index()
    assert a.index.is_unique and a.index.equals(b.index), keys
    for column in columns:
        np.testing.assert_allclose(a[column], b[column], rtol=1e-7, atol=1e-9, err_msg=column)


def atlas_scores(folder):
    graphs = pd.read_csv(folder / "graphs.csv").set_index("atlas_id")
    catalogue = nx.graph_atlas_g()
    loaded, _ = load_graphs()
    encoded = {g.atlas_id: g for g in loaded}
    assert set(encoded) == set(graphs.index)
    for i, row in graphs.iterrows():
        graph = catalogue[i]
        assert len(graph) == 7 and nx.is_connected(graph)
        assert nx.to_graph6_bytes(graph, header=False).decode().strip() == row.graph6
        assert bool(list(nx.bridges(graph))) == row.has_bridge
        assert (min(dict(graph.degree).values()) == 1) == row.has_leaf
        data = encoded[i]
        features = [[1, graph.degree[v] / 6, 0] for v in sorted(graph)]
        np.testing.assert_allclose(data.x.numpy(), features, atol=1e-7)
        assert set(map(tuple, data.edge_index.T.tolist())) == set(graph.to_directed().edges)
    splits = pd.read_csv(folder / "splits.csv")
    saved = pd.read_csv(folder / "seed-metrics.csv")
    rows = []
    for run in saved.itertuples():
        part = splits[splits.seed == run.seed]
        assert set(part.atlas_id) == set(graphs.index) and part.atlas_id.is_unique
        out = folder / run.variant / "GCN" / f"seed_{run.seed}"
        p = pd.read_csv(out / "predictions.csv").set_index("atlas_id")
        assert p.index.is_unique and set(p.index) == set(part[part.split == "test"].atlas_id)
        assert p.label.equals(graphs.loc[p.index, "has_bridge"])
        scores = {}
        for view in ("observed", "masked", "aligned", "reversed"):
            scores[view + "_acc"] = p[view + "_pred"].eq(p.label).mean()
        scores["leaf_rule_acc"] = p.has_leaf.eq(p.label).mean()
        majority = graphs.loc[part[part.split == "train"].atlas_id, "has_bridge"].mode().item()
        scores["majority_acc"] = p.label.eq(majority).mean()
        scores["prediction_flip"] = p.aligned_pred.ne(p.reversed_pred).mean()
        if run.variant.startswith("ProtGNN"):
            scores["nearest_proto_flip"] = p.aligned_nearest_proto.ne(p.reversed_nearest_proto).mean()
        for key, value in scores.items():
            np.testing.assert_allclose(value, getattr(run, key))
        rows.append(dict(variant=run.variant, seed=run.seed, n=len(p), epoch=run.best_epoch,
                         seconds=run.runtime_seconds, **scores))
    covered = []
    for run in saved[saved.variant.str.startswith("ProtGNN")].itertuples():
        folder_seed = folder / run.variant / "GCN" / f"seed_{run.seed}"
        examples = json.loads((folder_seed / "prototypes.json").read_text())
        training = set(splits[(splits.seed == run.seed) & (splits.split == "train")].atlas_id)
        for ex in examples:
            assert ex["atlas_id"] in training
            if ex["class"] != 1:
                continue
            graph = catalogue[ex["atlas_id"]]
            bridges = list(nx.bridges(graph))
            size = len(ex["nodes"])
            def hits(nodes):
                return any(u in nodes and v in nodes for u, v in bridges)
            choices = [s for s in combinations(graph, size) if nx.is_connected(graph.subgraph(s))]
            covered.append(dict(variant=run.variant, seed=run.seed, prototype=ex["prototype"],
                                atlas_id=ex["atlas_id"], size=size, retains_bridge=int(hits(ex["nodes"])),
                                random_connected_hit_rate=np.mean([hits(nodes) for nodes in choices])))
    coverage = pd.DataFrame(covered)
    if (folder / "prototype-coverage.csv").exists():
        compare(coverage, pd.read_csv(folder / "prototype-coverage.csv"), ["variant", "seed", "prototype"],
                ["atlas_id", "size", "retains_bridge", "random_connected_hit_rate"])

    return graphs, splits, pd.DataFrame(rows), coverage


def replay(folder, splits):
    torch.set_num_threads(1)
    graphs = dataset_from_disk(folder)
    data, _ = load_graphs()
    inputs = {g.atlas_id: g for g in data}
    decisions, traces, audits = [], [], []
    for seed in sorted(splits.seed.unique()):
        membership = splits[splits.seed == seed].set_index("atlas_id").split
        membership = {f"A{i}": part for i, part in membership.items()}
        for name in ("GCN", "ProtGNN"):
            model, weights, epoch = load_frozen(name, seed)
            audits.append(verify_archive(model, weights, seed, name, epoch, inputs, graphs))
            scores, layers = counterexamples(model, name, seed, epoch, graphs, membership)
            decisions.extend(scores)
            traces.extend(layers)
    decisions, traces = pd.DataFrame(decisions), pd.DataFrame(traces)
    compare(decisions, pd.read_csv(folder / "counterexamples.csv"), ["graph", "model", "seed"],
            ["epoch", "bridge_count", "logit_0", "logit_1", "p_bridge", "decision"])
    compare(traces, pd.read_csv(folder / "layer_traces.csv"), ["example", "stage", "role", "model", "seed"],
            ["max_gap", "left_norm", "right_norm"])
    return graphs, decisions, traces, pd.DataFrame(audits)


def check_pairs(folder, graphs):
    pairs = pd.read_csv(folder / "cycle_pairs.csv")
    for r in pairs.itertuples():
        base, pos, neg = (graphs[k] for k in (r.base_id, r.pos_id, r.neg_id))
        assert len(pos) == len(neg) == len(base) == r.n
        assert pos.number_of_edges() == neg.number_of_edges() == base.number_of_edges() + 1
        assert sorted(dict(pos.degree).values()) == sorted(dict(neg.degree).values())
        assert min(dict(pos.degree).values()) >= 2 and list(nx.bridges(pos)) and not list(nx.bridges(neg))
        assert edge_answer(pos, read_edge(r.pos_edge))[0] == 1
        assert edge_answer(neg, read_edge(r.neg_edge)) == (0, 1, r.bypass)
    splits = pd.read_csv(folder / "query_splits.csv")
    assert splits.groupby(["seed", "family"]).split.nunique().eq(1).all()
    summary = pd.read_csv(folder / "pair_summary.csv")
    lengths = pd.read_csv(folder / "by_bypass_length.csv")
    tables = []
    for table, task in [("frozen_cycle", "frozen cycles"), ("query_cycle", "query cycles"),
                        ("query_swap", "query swaps")]:
        frame = pd.read_csv(folder / f"{table}_predictions.csv").assign(task=task)
        frame["size"] = np.where(frame.n == 7, "seven", "larger")
        assert frame.both_correct.equals(frame.pred_pos.eq(1) & frame.pred_neg.eq(0))
        np.testing.assert_allclose(frame.p_pos - frame.p_neg, frame.delta, atol=2e-12)
        assert (frame.delta > 1e-6).equals(frame.expected_direction)
        if task != "frozen cycles":
            for seed, rows in frame.groupby("seed"):
                heldout = set(splits[(splits.seed == seed) & (splits.split == "test")].topology)
                assert set(rows.pos_id) | set(rows.neg_id) <= heldout
        tables.append(frame)
    all_rows = pd.concat(tables, ignore_index=True)
    for table, extra in [(summary, "subset"), (lengths, "bypass")]:
        for r in table.itertuples():
            g = all_rows[(all_rows.task == r.task) & (all_rows.model == r.model)
                         & (all_rows.seed == r.seed) & (all_rows["size"] == r.size)]
            if extra == "bypass":
                g = g[g.bypass == r.bypass]
            elif r.subset in ("degree matched", "degree unmatched"):
                g = g[g.degree_matched == (r.subset == "degree matched")]
            elif r.subset in ("both outside train", "strictly unseen trio"):
                flag = "both_outside_train" if r.subset == "both outside train" else "strict_unseen_family"
                g = g[g[flag].eq(True)]
            assert (len(g), g.parent.nunique(), g.both_correct.sum(), g.expected_direction.sum()) == (
                r.pairs, r.parents, r.correct, r.directional)
            for key, value in grouped_interval(g, ["both_correct", "expected_direction", "delta"]).items():
                np.testing.assert_allclose(value, getattr(r, key), atol=2e-11)
    controls = pd.read_csv(folder / "control_cases.csv")
    assert (controls.pred_pos == controls.pred_base).equals(controls.stable)
    assert ((controls.pred_pos == 1) & (controls.pred_base == 1)).equals(controls.both_correct)
    return pairs, all_rows, summary, lengths, controls
