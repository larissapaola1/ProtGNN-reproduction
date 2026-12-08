"""Compare two complete runs with the same pilot IDs. Retain a compact retraining check."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .data import write_json


def compare(original, repeat, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("split_manifest.csv", "conversion_stats.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(original / name), pd.read_csv(repeat / name))
    with np.load(original / "graphs.npz") as a, np.load(repeat / "graphs.npz") as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    first, second = (pd.read_csv(root / "metrics.csv") for root in (original, repeat))
    metrics = first.merge(second, on=["seed", "model"], validate="one_to_one", suffixes=("_first", "_repeat"))
    assert (metrics.encoder_hash_first == metrics.encoder_hash_repeat).all()
    rows, predictions = [], []
    for r in metrics.itertuples():
        run = Path(f"seed_{r.seed}") / r.model.lower()
        audits = [pd.read_csv(root / run / "loader_audit.csv") for root in (original, repeat)]
        pd.testing.assert_frame_equal(*audits)
        a, b = [pd.read_csv(root / run / "predictions.csv").sort_values("uid") for root in (original, repeat)]
        pd.testing.assert_frame_equal(a[["uid", "source_split", "image_id", "label"]],
                                      b[["uid", "source_split", "image_id", "label"]])
        predictions.append(b.assign(seed=r.seed, model=r.model))
        rows.append(dict(seed=r.seed, model=r.model, first_epoch=r.best_epoch_first,
                         repeat_epoch=r.best_epoch_repeat, first_accuracy=r.accuracy_first,
                         repeat_accuracy=r.accuracy_repeat, first_macro_f1=r.macro_f1_first,
                         repeat_macro_f1=r.macro_f1_repeat, repeat_validation=r.val_accuracy_repeat,
                         same_test_winner=int((a.predicted == b.predicted).sum()), n_test=len(b),
                         repeat_seconds=r.train_val_test_seconds_repeat))
        shutil.copyfile(repeat / run / "gcn_best.pth", destination / f"seed_{r.seed}_{r.model.lower()}.pth")
    pd.DataFrame(rows).to_csv(destination / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(destination / "predictions.csv.gz", index=False,
                                  compression={"method":"gzip","mtime":0})
    for name in ("curves.csv", "confusion.csv", "paired_counts.csv", "verification.json"):
        shutil.copyfile(repeat / name, destination / name)
    write_json(destination / "checks.json", dict(same_manifest=True, same_graph_arrays=True,
               same_initial_encoder_by_seed=True, same_ordered_batches=True,
               reference_fits=len(first), repeated_fits=len(second)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "repeat", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.original, args.repeat, args.destination)
