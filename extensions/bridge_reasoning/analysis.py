"""Pair-level measures and uncertainty from resampling whole parents within a seed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DIRECTION_TOL, MODELS, SEEDS, write_table


def pair_measures(frame):
    frame = frame.copy()
    frame["both_correct"] = (frame.pred_pos == 1) & (frame.pred_neg == 0)
    frame["delta"] = frame.p_pos - frame.p_neg
    frame["expected_direction"] = frame.delta > DIRECTION_TOL
    frame["tie"] = frame.delta.abs() <= DIRECTION_TOL
    return frame


def lookup(table, ids, edges, column):
    keys = pd.MultiIndex.from_arrays([ids, edges], names=["topology", "edge"])
    return table.loc[keys, column].to_numpy()


def queried_results(out):
    splits = pd.read_csv(out / "query_splits.csv")
    queries = pd.read_csv(out / "edge_queries.csv")
    pairs = pd.read_csv(out / "cycle_pairs.csv")
    swaps = pd.read_csv(out / "edge_swaps.csv")
    family = splits[splits.seed == 1].set_index("topology").family
    swaps["parent"] = swaps.topology.map(family)
    swaps["pos_id"] = swaps["neg_id"] = swaps.topology
    swaps["pair_id"] = swaps.topology + ":" + swaps.pos_edge + ":" + swaps.neg_edge
    cycle_rows, swap_rows, overall = [], [], []
    for seed in SEEDS:
        partition = splits[splits.seed == seed].set_index("topology").split
        cycles = pairs[pairs.pos_id.map(partition) == "test"].copy()
        assert (
            cycles.base_id.map(partition).eq("test").all()
            and cycles.neg_id.map(partition).eq("test").all()
        )
        selected_swaps = swaps[swaps.topology.map(partition) == "test"]
        heldout = queries[queries.topology.map(partition) == "test"].set_index(["topology", "edge"])
        observed = {}
        for name in MODELS:
            path = out / "query_models" / name / f"seed_{seed}" / "heldout.csv"
            table = pd.read_csv(path).set_index(["topology", "edge"]).reindex(heldout.index)
            assert table.label.equals(heldout.label) and not table.isna().any().any()
            observed[name] = table
        for name, prediction in [("Leaf rule", heldout.d_low.eq(1)), ("Oracle", heldout.label)]:
            observed[name] = pd.DataFrame(
                {"p_bridge": prediction.astype(float), "decision": prediction.astype(int)}
            )
        for name, table in observed.items():
            for size, sample in [
                ("seven", heldout[heldout.n == 7]),
                ("larger", heldout[heldout.n > 7]),
                ("all", heldout),
            ]:
                decision = table.loc[sample.index, "decision"]
                correct = decision == sample.label
                overall.append(
                    dict(
                        model=name,
                        seed=seed,
                        size=size,
                        queries=len(sample),
                        positive=int(sample.label.sum()),
                        topologies=sample.index.get_level_values("topology").nunique(),
                        accuracy=correct.mean(),
                        balanced_accuracy=correct.groupby(sample.label).mean().mean(),
                    )
                )
            for source, members, destination in [
                (cycles, ["base", "pos", "neg"], cycle_rows),
                (selected_swaps, ["pos", "neg"], swap_rows),
            ]:
                frame = source.copy()
                for m in members:
                    ids, edges = frame[m + "_id"], frame[m + "_edge"]
                    expected = 0 if m == "neg" else 1
                    assert (lookup(heldout, ids, edges, "label") == expected).all()
                    if m == "neg":
                        assert (lookup(heldout, ids, edges, "bypass") == frame.bypass).all()
                    frame["p_" + m] = lookup(table, ids, edges, "p_bridge")
                    frame["pred_" + m] = lookup(table, ids, edges, "decision")
                destination.append(frame.assign(seed=seed, model=name))
    write_table(pd.DataFrame(overall), out / "query_accuracy.csv")
    return pair_measures(pd.concat(cycle_rows)), pair_measures(pd.concat(swap_rows))


def grouped_interval(frame, columns):
    # Ratio of resampled parent sums to resampled counts keeps the reported pair-weighted estimand.
    groups = frame.groupby("parent")
    if len(groups) < 5:
        return {}
    sums = groups[columns].sum().to_numpy(dtype=float)
    counts = groups.size().to_numpy()
    indices = np.random.default_rng(2026).integers(0, len(counts), size=(2000, len(counts)))
    values = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
    bounds = np.quantile(values, [0.025, 0.975], axis=0)
    return {
        column + suffix: bounds[i, j]
        for j, column in enumerate(columns)
        for i, suffix in enumerate(["_lo", "_hi"])
    }


def pair_summary(frame):
    columns = ["both_correct", "expected_direction", "delta"]
    return dict(
        pairs=len(frame),
        parents=frame.parent.nunique(),
        member_topologies=len(set(frame.pos_id) | set(frame.neg_id)),
        correct=int(frame.both_correct.sum()),
        directional=int(frame.expected_direction.sum()),
        ties=int(frame.tie.sum()),
        **frame[columns].mean().to_dict(),
        **grouped_interval(frame, columns),
    )


def control_cases(frame, task):
    # The same parent/chord combination can have many different bypass partners. Count it once.
    keys = ["model", "seed", "parent", "base_id", "pos_id"]
    controls = frame.drop_duplicates(keys).copy()
    controls["task"] = task
    controls["stable"] = controls.pred_base == controls.pred_pos
    controls["both_correct"] = (controls.pred_base == 1) & (controls.pred_pos == 1)
    controls["delta"] = controls.p_pos - controls.p_base
    controls["absolute_delta"] = controls.delta.abs()
    return controls[
        keys
        + [
            "task",
            "n",
            "base_edge",
            "pos_edge",
            "p_base",
            "p_pos",
            "pred_base",
            "pred_pos",
            "stable",
            "both_correct",
            "delta",
            "absolute_delta",
        ]
    ]


def run(out):
    frozen = pair_measures(pd.read_csv(out / "frozen_cycle_predictions.csv"))
    marked, swaps = queried_results(out)
    write_table(frozen, out / "frozen_cycle_predictions.csv")
    write_table(marked, out / "query_cycle_predictions.csv")
    write_table(swaps, out / "query_swap_predictions.csv")
    summaries, lengths = [], []
    for task, data in [("frozen cycles", frozen), ("query cycles", marked), ("query swaps", swaps)]:
        for (model, seed), rows in data.groupby(["model", "seed"]):
            for size, sample in [("seven", rows[rows.n == 7]), ("larger", rows[rows.n > 7])]:
                info = dict(task=task, model=model, seed=seed, size=size)
                subsets = {"all": sample}
                if task == "frozen cycles":
                    subsets["both outside train"] = sample[sample.both_outside_train]
                    subsets["strictly unseen trio"] = sample[sample.strict_unseen_family]
                if task == "query swaps":
                    subsets["degree matched"] = sample[sample.degree_matched]
                    subsets["degree unmatched"] = sample[~sample.degree_matched]
                for subset, group in subsets.items():
                    summaries.append({**info, "subset": subset, **pair_summary(group)})
                for bypass, group in sample.groupby("bypass"):
                    lengths.append({**info, "bypass": bypass, **pair_summary(group)})
    write_table(pd.DataFrame(summaries), out / "pair_summary.csv")
    write_table(pd.DataFrame(lengths), out / "by_bypass_length.csv")
    controls = pd.concat([control_cases(frozen, "frozen cycles"), control_cases(marked, "query cycles")])
    write_table(controls, out / "control_cases.csv")
    controls["size"] = np.where(controls.n == 7, "seven", "larger")
    keys = ["task", "model", "seed", "size"]
    records = []
    for values, group in controls.groupby(keys):
        cols = ["stable", "both_correct", "delta", "absolute_delta"]
        records.append(
            {
                **dict(zip(keys, values)),
                "edits": len(group),
                "parents": group.parent.nunique(),
                "stable_count": int(group.stable.sum()),
                "correct_count": int(group.both_correct.sum()),
                **group[cols].mean().to_dict(),
                **grouped_interval(group, cols),
            }
        )
    write_table(pd.DataFrame(records), out / "control_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
