"""Build the report counts and compare identical study inputs across the two protocols."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extensions.bridge_reasoning.common import ATLAS, ROOT
from .bridge import atlas_scores
from .headlines import headline_counts
from .images import image_scores


def check_inputs(historical, current):
    sources = {
        "Bridge-Reasoning": ["topologies.csv", "cycle_pairs.csv", "edge_queries.csv", "query_splits.csv"],
        "CIFAR10-Superpixels": ["split_manifest.csv", "conversion_stats.csv"],
        "Behaviour-Monitor": ["episodes.csv", "responses.csv", "graph_pools.csv", "question_bank.csv"],
    }
    checked = {}
    for study, files in sources.items():
        for name in files:
            old = pd.read_csv(historical / study / name)
            new = pd.read_csv(current / study / name)
            pd.testing.assert_frame_equal(old, new, check_exact=True)
            checked[f"{study}/{name}"] = len(new)
    for seed in (1, 2, 3):
        for head in ("gcn", "protgnn"):
            path = Path("CIFAR10-Superpixels") / f"seed_{seed}" / head / "loader_audit.csv"
            first = pd.read_csv(historical / path)
            pd.testing.assert_frame_equal(first, pd.read_csv(current / path), check_exact=True)
            checked[path.as_posix()] = len(first)
    path = Path("Behaviour-Monitor/checkpoint_selection.csv")
    keys = ["view", "monitor", "seed"]
    first = pd.read_csv(historical / path).set_index(keys).sort_index()
    second = pd.read_csv(current / path).set_index(keys).sort_index()
    pd.testing.assert_series_equal(first.training_order_hash, second.training_order_hash)
    checked["monitor_training_orders"] = len(first)
    images = Path("CIFAR10-Superpixels/graphs.npz")
    with np.load(historical / images) as old, np.load(current / images) as new:
        assert set(old.files) == set(new.files)
        for field in old.files:
            np.testing.assert_array_equal(old[field], new[field])
        checked[str(images.as_posix())] = "all features, edges, offsets and pixel maps match"
    for name in ("graphs.csv", "splits.csv"):
        old = pd.read_csv(historical / "Atlas-Bridges" / name)
        pd.testing.assert_frame_equal(old, pd.read_csv(ATLAS / name), check_exact=True)
        checked[f"Atlas-Bridges/{name}"] = len(old)
    return checked


def compare_atlas_repeat(current):
    repeat = current / "Atlas-Repeat"
    for name in ("graphs.csv", "splits.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(ATLAS / name), pd.read_csv(repeat / name), check_exact=True)
    rows = []
    for folder in sorted(repeat.glob("*/GCN/seed_*")):
        relative = folder.relative_to(repeat)
        archived = pd.read_csv(ATLAS / relative / "predictions.csv")
        fresh = pd.read_csv(folder / "predictions.csv")
        pd.testing.assert_frame_equal(archived[["atlas_id", "label"]], fresh[["atlas_id", "label"]])
        for view in ("observed", "masked", "aligned", "reversed"):
            decision = view + "_pred"
            rows.append(dict(variant=relative.parts[0], seed=int(folder.name.split("_")[1]), view=view,
                             n=len(fresh), archive_correct=(archived[decision] == archived.label).sum(),
                             repeat_correct=(fresh[decision] == fresh.label).sum(),
                             changed_predictions=(archived[decision] != fresh[decision]).sum()))
    pd.DataFrame(rows).to_csv(current / "atlas_repeat_comparison.csv", index=False)


def summarise(current):
    if (current / "Atlas-Repeat").is_dir():
        compare_atlas_repeat(current)
    historical = ROOT / "Results"
    checked = check_inputs(historical, current)
    (current / "matched_inputs.json").write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8")
    _, _, scores, coverage = atlas_scores(ATLAS)
    coverage.to_csv(current / "atlas_exemplar_coverage.csv", index=False)
    _, predictions, _, _, _, _ = image_scores(current / "CIFAR10-Superpixels")
    pairs = pd.read_csv(current / "Bridge-Reasoning" / "pair_summary.csv")
    monitor = pd.read_csv(current / "Behaviour-Monitor" / "metrics.csv")
    keys = ["task", "model", "seed", "measurement"]
    latest = headline_counts(scores, pairs, predictions, monitor).sort_values(keys)
    latest.to_csv(current / "headline_counts.csv", index=False)
    old = pd.read_csv(historical / "Extension-Summary" / "headline_counts.csv")
    comparison = old.merge(latest, on=keys, how="outer", validate="one_to_one",
                           suffixes=("_historical", "_corrected"))
    assert comparison.notna().all().all()
    assert comparison.denominator_historical.equals(comparison.denominator_corrected)
    comparison = comparison.rename(columns={"denominator_historical": "denominator"})
    comparison.drop(columns="denominator_corrected").to_csv(current / "before_after.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "Results" / "Corrected-Extensions")
    summarise(parser.parse_args().results)
