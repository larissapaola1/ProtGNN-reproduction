"""Verify pixel/graph alignment, split membership and CPU replay against the archive."""
import numpy as np
import pandas as pd
import torch

from extensions.pilot_training import ids_hash
from .data import CLASSES, REPLAY_ATOL, convert, image_hash, load_graphs, sources, write_json
from .train import predict, restore


def verify(out, cache, seeds):
    raw = sources(cache)
    df, graphs = load_graphs(out)
    with np.load(out / "graphs.npz") as archive:
        x, e, labels = (archive[k] for k in ("x", "edges", "pixel_to_node"))
        xn, en = archive["node_offsets"], archive["edge_offsets"]
    yy, xx = np.indices((32, 32))
    for i, row in enumerate(df.itertuples()):
        image = raw[row.source_split].data[row.image_id]
        assert image_hash(image) == row.sha256 and raw[row.source_split].targets[row.image_id] == row.label
        mask = labels[i]
        ids = mask.ravel()
        counts = np.bincount(ids)
        expected = np.column_stack([np.bincount(ids, weights=channel.ravel()) / counts
                                    for channel in [*image.transpose(2, 0, 1) / 255, xx / 31, yy / 31]])
        np.testing.assert_allclose(expected, x[xn[i]:xn[i+1]], rtol=0, atol=6e-8)
        neighbours = set(zip(mask[:,1:].ravel().tolist(), mask[:,:-1].ravel().tolist()))
        neighbours.update(zip(mask[1:].ravel().tolist(), mask[:-1].ravel().tolist()))
        boundaries = {(u, v) for a, b in neighbours if a != b for u, v in [(a, b), (b, a)]}
        actual = e[:, en[i]:en[i+1]].T.tolist()
        assert len(actual) == len(boundaries) and set(map(tuple, actual)) == boundaries
    reruns = []
    for _, fold in df.groupby(["split", "label"]):
        i = fold.index[0]
        row = df.loc[i]
        _, _, regenerated, *_ = convert(raw[row.source_split].data[row.image_id])
        np.testing.assert_array_equal(regenerated, labels[i])
        reruns.append(int(row.uid))
    cols = ["p_" + name for name in CLASSES]
    test = df.index[df.split == "test"].tolist()
    actual_hashes = {s: ids_hash(sorted(g.uid.tolist())) for s, g in df.groupby("split")}
    checks, changed_ranks = [], []
    for seed in seeds:
        audits = []
        for proto, model in [(False, "gcn"), (True, "protgnn")]:
            folder = out / f"seed_{seed}" / model
            audit = pd.read_csv(folder / "loader_audit.csv")
            assert all(audit.membership_hash == audit.split.map(actual_hashes))
            audits.append(audit)
            saved = pd.read_csv(folder / "predictions.csv").set_index("uid").sort_index()
            for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
                net, checkpoint = restore(folder, proto, torch.device(device))
                replay = predict(net, graphs, test, 128).set_index("uid").sort_index()
                assert saved.index.equals(replay.index)
                max_error = float((saved[cols] - replay[cols]).abs().max().max())
                assert max_error < REPLAY_ATOL
                rank_counts = {}
                for rank in ["predicted", "runner_up"]:
                    different = saved[rank] != replay[rank]
                    rank_counts[rank + "_changes"] = int(different.sum())
                    for uid in saved.index[different]:
                        old, new = int(saved.at[uid, rank]), int(replay.at[uid, rank])
                        gap = abs(saved.at[uid, cols[old]] - saved.at[uid, cols[new]])
                        assert gap <= 2 * REPLAY_ATOL
                        changed_ranks.append(dict(seed=seed, model=model, device=device, uid=int(uid),
                                                  rank=rank, archived=CLASSES[old], replayed=CLASSES[new],
                                                  archived_probability_gap=gap))
                checks.append(dict(seed=seed, model=model, device=device, n=len(replay),
                                   probability_max_error=max_error, **rank_counts))
            curves = pd.read_csv(folder / "curves.csv")
            assert int(curves.loc[curves.val_acc.idxmax(), "epoch"]) == int(checkpoint["epoch"])
        pd.testing.assert_frame_equal(*audits)
    cross_duplicates = df.groupby("sha256").split.nunique().gt(1).sum()
    write_json(out / "verification.json", dict(checked_images=len(df), duplicate_ids=int(df.uid.duplicated().sum()),
               pixel_hashes_in_multiple_pilot_splits=int(cross_duplicates), deterministic_slic_uids=reruns,
               membership_hashes=actual_hashes, checkpoint_replays=checks, changed_ranks=changed_ranks,
               probability_absolute_tolerance=REPLAY_ATOL))
