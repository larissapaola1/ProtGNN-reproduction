"""At fixed corrected weights, compare log1p and the ratio formula on the same distances."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Batch

from extensions.atlas_bridges.atlas import load_graphs
from extensions.behaviour_monitor import episodes, evaluate, fit
from extensions.bridge_reasoning import common
from extensions.bridge_reasoning.graphs import read_edge
from extensions.cifar10_superpixels import data as images, train


@torch.inference_mode()
def measure(model, data):
    zeros = changed = similarities = 0
    max_delta = 0.0
    model.eval()
    for start in range(0, len(data), 128):
        logits, probabilities, _, _, distances = model(Batch.from_data_list(data[start:start + 128]))
        head = model.model
        ratio = torch.log((distances + 1) / (distances + head.epsilon))
        stable = torch.log1p((1 - head.epsilon) / (distances + head.epsilon))
        torch.testing.assert_close(head.last_layer(stable), logits, rtol=0, atol=0)
        assert torch.isfinite(stable).all() and (stable > 0).all()
        alternative = head.last_layer(ratio)
        changed += (logits.argmax(1) != alternative.argmax(1)).sum().item()
        zeros += (ratio == 0).sum().item()
        similarities += ratio.numel()
        max_delta = max(max_delta, (probabilities - alternative.softmax(1)).abs().max().item())
    return dict(n=len(data), similarities=similarities, ratio_zeros=zeros, stable_zeros=0,
                changed_classes=changed, maximum_probability_difference=max_delta)


def run(results):
    torch.set_num_threads(1)
    atlas, _ = load_graphs()
    atlas = {g.atlas_id: g for g in atlas}
    bridge = results / "Bridge-Reasoning"
    topologies = common.dataset_from_disk(bridge)
    cifar = results / "CIFAR10-Superpixels"
    ids, graphs = images.load_graphs(cifar)
    test_images = [graphs[i] for i in ids.index[ids.split == "test"]]
    monitor = results / "Behaviour-Monitor"
    meta, traces = evaluate.load_traces(monitor)
    rows = []
    for seed in common.SEEDS:
        def check(name, net, inputs):
            rows.append(dict(task=name, seed=seed, **measure(net, inputs)))
        net, path, _ = common.load_frozen("ProtGNN", seed)
        pred = pd.read_csv(path / "predictions.csv")
        check("Atlas clean test", net, [atlas[i] for i in pred.atlas_id])
        folder = bridge / "query_models" / "ProtGNN" / f"seed_{seed}"
        edges = pd.read_csv(folder / "heldout.csv")
        net = common.make_model("ProtGNN", 4)
        net.load_state_dict(torch.load(folder / "best.pth", weights_only=True, map_location="cpu")["net"])
        check("Edge-query test", net, [common.encode(topologies[r.topology], read_edge(r.edge))
                                      for r in edges.itertuples()])
        net, _ = train.restore(cifar / f"seed_{seed}" / "protgnn", True, torch.device("cpu"))
        check("CIFAR test", net, test_images)
        for view in episodes.VIEWS:
            net = fit.restore(monitor, view, "ProtGNN", seed)
            for part in ("test", "transfer"):
                chosen = meta[(meta.split == part) & (meta.policy != "always_correct")]
                check(f"Monitor {view} {part}", net, [episodes.encode(traces[i], view) for i in chosen.episode])
    pd.DataFrame(rows).to_csv(results / "fixed_weight_precision.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=common.ROOT / "Results" / "Corrected-Extensions")
    run(parser.parse_args().results)
