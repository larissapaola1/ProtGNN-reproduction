"""Frozen checkpoint replay, layer-by-layer counterexamples and matched cycle scores."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

from extensions.atlas_bridges.atlas import load_graphs
from extensions.atlas_bridges.audit import audit_predictions
from .common import (
    ATLAS,
    ATOL,
    MODELS,
    SEEDS,
    dataset_from_disk,
    encode,
    inspect_pair,
    load_frozen,
    scores,
    write_table,
)
from .graphs import edge_name, regular_examples, roles, source_bridges


def verify_archive(model, folder, seed, name, epoch, original, graphs):
    saved = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
    actual = pd.DataFrame(audit_predictions(model, [original[i] for i in saved.atlas_id]))
    probability = [name for name in actual if name.endswith("_p_bridge")]
    discrete = actual.columns.difference(probability)
    np.testing.assert_array_equal(actual[discrete], saved[discrete])
    native_error = float((actual[probability] - saved[probability]).abs().max().max())
    assert native_error <= 2e-6, (name, seed, native_error)
    # Check the independent graph6 -> PyG encoder used for all new inputs as well.
    new_p, new_pred = scores(model, [encode(graphs[f"A{i}"]) for i in saved.atlas_id])
    np.testing.assert_array_equal(new_pred, saved.observed_pred)
    error = abs(new_p - saved.observed_p_bridge).max()
    assert error <= ATOL
    return dict(
        model=name,
        seed=seed,
        epoch=epoch,
        n=len(saved),
        archived_views=4,
        native_max_error=native_error,
        graph6_clean_max_error=error,
    )


def counterexamples(model, name, seed, epoch, graphs, membership):
    joined, prism = regular_examples()
    seven = [graphs["A449"], graphs["A450"]]
    role_maps = [roles(g) for g in seven]
    expected = {"J": ["M", "S", "S"], "M": ["J", "J"], "S": ["J", "S"]}
    for g, types in zip(seven, role_maps):
        assert sorted(types.values()) == sorted("JJMSSSS")
        for v in g:
            assert sorted(types[u] for u in g[v]) == expected[types[v]]
    assert all(
        nx.is_connected(g)
        and len(g) == 10
        and g.number_of_edges() == 15
        and set(dict(g.degree).values()) == {3}
        for g in (joined, prism)
    )
    studies = [
        ("Atlas 7", ["A449", "A450"], seven, role_maps, [0, 2]),
        (
            "Regular 10",
            ["joined K4", "prism"],
            [joined, prism],
            [{v: "all" for v in g} for g in (joined, prism)],
            [1, 0],
        ),
    ]
    outputs, traces = [], []
    for study, ids, pair, types, counts in studies:
        bridge_lists = [source_bridges(g) for g in pair]
        assert list(map(len, bridge_lists)) == counts
        stages, result = inspect_pair(model, [encode(g) for g in pair])
        for i, topology in enumerate(ids):
            probabilities, logits = result["probabilities"][i], result["logits"][i]
            nearest = int(result["distances"][i].argmin()) if name == "ProtGNN" else None
            outputs.append(
                dict(
                    example=study,
                    graph=topology,
                    model=name,
                    seed=seed,
                    epoch=epoch,
                    split=membership.get(topology, "out-of-size"),
                    n=len(pair[i]),
                    bridge_count=counts[i],
                    bridges=" ".join(map(edge_name, bridge_lists[i])),
                    logit_0=logits[0].item(),
                    logit_1=logits[1].item(),
                    p_bridge=probabilities[1].item(),
                    decision=int(logits.argmax()),
                    nearest=nearest,
                )
            )
        n = len(pair[0])
        for layer, stage in enumerate(stages):
            for role in sorted(set(types[0].values())):
                left = stage[[v for v in range(n) if types[0][v] == role]]
                right = stage[[n + v for v in range(n) if types[1][v] == role]]
                both = torch.cat([left, right])
                gap = (both.amax(0) - both.amin(0)).max().item()
                traces.append(
                    dict(
                        example=study,
                        model=name,
                        seed=seed,
                        stage=f"layer {layer}",
                        role=role,
                        left_norm=left[0].norm().item(),
                        right_norm=right[0].norm().item(),
                        max_gap=gap,
                    )
                )
        for stage, values in result.items():
            gap = (values[0] - values[1]).abs().max().item()
            if stage == "distances":
                # Squared distances reach about 1,500 in these checkpoints.
                torch.testing.assert_close(values[0], values[1], atol=ATOL, rtol=1e-6)
            traces.append(
                dict(
                    example=study,
                    model=name,
                    seed=seed,
                    stage=stage,
                    role="graph",
                    left_norm=values[0].norm().item(),
                    right_norm=values[1].norm().item(),
                    max_gap=gap,
                )
            )
    assert max(row["max_gap"] for row in traces if row["stage"] != "distances") <= ATOL
    return outputs, traces


def run(out):
    torch.set_num_threads(1)
    graphs = dataset_from_disk(out)
    pairs = pd.read_csv(out / "cycle_pairs.csv")
    topologies = sorted(set(pairs.base_id) | set(pairs.pos_id) | set(pairs.neg_id))
    data = [encode(graphs[i]) for i in topologies]
    labels = np.array([int(bool(source_bridges(graphs[i]))) for i in topologies])
    leaves = np.array([int(any(d == 1 for _, d in graphs[i].degree)) for i in topologies])
    actual_atlas, _ = load_graphs()
    original = {g.atlas_id: g for g in actual_atlas}
    splits = pd.read_csv(ATLAS / "splits.csv")
    archive_checks, outputs, traces, records = [], [], [], []
    for seed in SEEDS:
        subset = splits[splits.seed == seed]
        membership = dict(zip("A" + subset.atlas_id.astype(str), subset.split))
        assert all(membership[i] != "test" for i in ("A449", "A450"))
        predictions = {"Leaf rule": (leaves, leaves), "Oracle": (labels, labels)}
        for name in MODELS:
            model, folder, epoch = load_frozen(name, seed)
            archive_checks.append(verify_archive(model, folder, seed, name, epoch, original, graphs))
            examples, layers = counterexamples(model, name, seed, epoch, graphs, membership)
            outputs.extend(examples)
            traces.extend(layers)
            predictions[name] = scores(model, data)
        for name, (probabilities, decisions) in predictions.items():
            p = dict(zip(topologies, probabilities))
            pred = dict(zip(topologies, decisions))
            frame = pairs.copy()
            for member in ["base", "pos", "neg"]:
                ids = frame[member + "_id"]
                frame["p_" + member] = ids.map(p)
                frame["pred_" + member] = ids.map(pred)
                frame["split_" + member] = ids.map(membership).fillna("out-of-size")
            frame["both_outside_train"] = ~frame[["split_pos", "split_neg"]].eq("train").any(axis=1)
            frame["strict_unseen_family"] = (
                ~frame[["split_base", "split_pos", "split_neg"]].isin(["train", "eval"]).any(axis=1)
            )
            records.append(frame.assign(seed=seed, model=name))
    write_table(pd.DataFrame(archive_checks), out / "checkpoint_replay.csv")
    write_table(pd.DataFrame(outputs), out / "counterexamples.csv")
    write_table(pd.DataFrame(traces), out / "layer_traces.csv")
    write_table(pd.concat(records), out / "frozen_cycle_predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
