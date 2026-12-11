"""CIFAR-10 source IDs, superpixels and the fixed pilot split."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
SPLIT_SEED = 2112
REPLAY_ATOL = 2e-4  # CPU/GPU reductions and squared-distance subtraction use float32.
SLIC = dict(n_segments=64, compactness=10.0, sigma=0.5, max_num_iter=10,
            convert2lab=True, enforce_connectivity=True, start_label=0, channel_axis=-1)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def image_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def sources(root):
    from torchvision.datasets import CIFAR10
    return {part: CIFAR10(Path(root) / "raw", train=part == "train", download=True)
            for part in ("train", "test")}


def audit_prepared(root, out):
    from torch_geometric.datasets import GNNBenchmarkDataset
    facts = {}
    label_sequences = {}
    for part in ("train", "val", "test"):
        ds = GNNBenchmarkDataset(str(Path(root) / "prepared"), "CIFAR10", split=part)
        sample = ds[0]
        arcs = set(map(tuple, sample.edge_index.T.tolist()))
        stored = ds._data
        label_sequences[part] = stored.y.view(-1).tolist()
        limits = {}
        for field in ("x", "pos", "edge_attr"):
            values = stored[field].reshape(stored[field].shape[0], -1)
            limits[field] = [values.amin(0).tolist(), values.amax(0).tolist()]
        facts[part] = dict(count=len(ds), keys=sorted(sample.keys()), ranges=limits,
                           first_label=sample.y.item(), first_nodes=sample.num_nodes,
                           first_arcs=len(arcs), first_reciprocated=sum((b, a) in arcs for a, b in arcs),
                           first_shapes={key: list(sample[key].shape) for key in sample.keys()})
        if part == "train":
            np.savez_compressed(out / "prepared_first_graph.npz", rgb=sample.x.numpy(),
                                pos=sample.pos.numpy(), arcs=sample.edge_index.numpy(),
                                weight=sample.edge_attr.numpy(), label=sample.y.numpy())
    return facts, label_sequences


def manifest(raw):
    rng = np.random.default_rng(SPLIT_SEED)
    rows = []
    # Upstream SuperPixDatasetDGL reserves the first 5,000 source training images.
    for split, source, start, stop, per_class in [
        ("train", "train", 5000, 50000, 500), ("val", "train", 0, 5000, 100),
        ("test", "test", 0, 10000, 100)
    ]:
        labels = np.asarray(raw[source].targets)
        ids = []
        for label in range(10):
            pool = np.flatnonzero(labels[start:stop] == label) + start
            ids.extend(rng.choice(pool, per_class, replace=False))
        for i in sorted(ids):
            y = int(labels[i])
            rows.append(dict(split=split, source_split=source, image_id=int(i),
                             uid=int(i) + (50000 if source == "test" else 0),
                             label=y, class_name=CLASSES[y], sha256=image_hash(raw[source].data[i])))
    df = pd.DataFrame(rows)
    assert df.uid.is_unique and len(df) == 7000
    return df


def convert(image):
    from skimage.segmentation import slic
    rgb = image.astype(np.float64) / 255
    _, labels = np.unique(slic(rgb, **SLIC), return_inverse=True)
    labels = labels.reshape(image.shape[:2])
    ids = labels.ravel()
    counts = np.bincount(ids)
    yy, xx = np.indices(labels.shape)
    channels = [*rgb.transpose(2, 0, 1), xx / 31, yy / 31]
    x = np.column_stack([np.bincount(ids, weights=v.ravel()) / counts for v in channels])
    # A common horizontal or vertical pixel boundary makes one undirected edge.
    a = np.concatenate([labels[:, :-1].ravel(), labels[:-1, :].ravel()])
    b = np.concatenate([labels[:, 1:].ravel(), labels[1:, :].ravel()])
    boundary = a != b
    pairs = np.sort(np.stack([a[boundary], b[boundary]]), axis=0)
    pairs = np.unique(pairs, axis=1)
    edges = np.concatenate([pairs, pairs[::-1]], axis=1)
    residual = ((rgb - x[labels, :3]) ** 2).mean()
    variance = ((rgb - rgb.mean(axis=(0, 1))) ** 2).mean()
    assert len(counts) <= 256 and counts.min() > 0
    return (x.astype("float32"), edges.astype("uint8"), labels.astype("uint8"),
            float(residual), float(variance))


def prepare(root, out):
    import time
    from .plots import conversion_figure
    out.mkdir(parents=True, exist_ok=True)
    facts, label_sequences = audit_prepared(root, out)
    raw = sources(root)
    labels = raw["train"].targets
    official = {"train": labels[5000:], "val": labels[:5000], "test": raw["test"].targets}
    for part in official:
        assert label_sequences[part] == official[part]
        facts[part]["raw_label_sequence_matches"] = True
    write_json(out / "prepared_audit.json", facts)
    df = manifest(raw)
    df.to_csv(out / "split_manifest.csv", index=False)
    feats, links, masks, stats = [], [], [], []
    start = time.perf_counter()
    for row in df.itertuples():
        image = raw[row.source_split].data[row.image_id]
        x, edges, labels, mse, variance = convert(image)
        feats.append(x)
        links.append(edges)
        masks.append(labels)
        stats.append((row.uid, row.split, row.class_name, len(x), edges.shape[1] // 2, mse, variance))
    xn = np.cumsum([0] + [len(x) for x in feats])
    en = np.cumsum([0] + [e.shape[1] for e in links])
    x = np.concatenate(feats)
    np.savez_compressed(out / "graphs.npz", x=x, edges=np.concatenate(links, axis=1),
                        node_offsets=xn, edge_offsets=en, pixel_to_node=np.stack(masks))
    train_nodes = np.concatenate([feats[i] for i in df.index[df.split == "train"]]).astype("float64")
    facts = dict(features=["R", "G", "B", "x", "y"], mean=train_nodes.mean(0).tolist(),
                 std=train_nodes.std(0).tolist(), fitted_training_nodes=len(train_nodes),
                 split_seed=SPLIT_SEED, slic=SLIC, conversion_seconds=time.perf_counter()-start)
    write_json(out / "preprocessing.json", facts)
    pd.DataFrame(stats, columns=["uid", "split", "class_name", "nodes", "undirected_edges",
                                  "rgb_mse", "rgb_variance"]).to_csv(out / "conversion_stats.csv", index=False)
    # First selected training airplane by source index, before either model is trained.
    i = df.index[(df.split == "train") & (df.label == 0)][0]
    image = raw["train"].data[df.at[i, "image_id"]]
    x2, e2, lab2, *_ = convert(image)
    assert np.array_equal(x2, feats[i]) and np.array_equal(e2, links[i]) and np.array_equal(lab2, masks[i])
    np.savez_compressed(out / "conversion_example.npz", uid=df.at[i, "uid"], image=image,
                        x=x2, edges=e2, labels=lab2)
    conversion_figure(out)


class Graphs(list):
    num_node_features = 5
    num_classes = 10


def load_graphs(out):
    df = pd.read_csv(out / "split_manifest.csv")
    prep = json.loads((out / "preprocessing.json").read_text())
    graphs = Graphs()
    with np.load(out / "graphs.npz") as data:
        x = torch.from_numpy(data["x"])
        mean, std = (torch.tensor(prep[k], dtype=torch.float32) for k in ("mean", "std"))
        x = (x - mean) / std
        edges = torch.from_numpy(data["edges"].astype("int64"))
        xn, en = data["node_offsets"], data["edge_offsets"]
        for i, row in enumerate(df.itertuples()):
            graphs.append(Data(x=x[xn[i]:xn[i+1]], edge_index=edges[:, en[i]:en[i+1]],
                               y=torch.tensor([row.label]), uid=torch.tensor([row.uid])))
    return df, graphs
