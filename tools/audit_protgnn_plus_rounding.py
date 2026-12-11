"""Replay the archived seed-1 validation check on CPU with fixed weights and distances."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch_geometric.data import Batch
from torch_geometric.data.separate import separate
from Configures import model_args
from models import GnnNets
from models.protgnn_plus import ConditionalSubgraphSampler, _masked_forward
from models.prototype_math import similarity


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset, slices, _ = torch.load(args.data_dir / "Graph-SST2/processed/data.pt",
                                    weights_only=False, map_location="cpu", mmap=True)
    labels = dataset.y.view(-1)
    n = labels.numel()
    a, b = int(n * .8), int(n * .1)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    ids = order[a:a+b].tolist()
    majority = labels[order[:a]].bincount().argmax()
    model_args.device = torch.device("cpu")
    model_args.model_name = "gin"
    model_args.enable_prot = model_args.enable_prot_plus = True
    checkpoint = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    model = GnnNets(dataset.x.size(1), 2, model_args).eval()
    model.load_state_dict(checkpoint["net"])
    vectors = model.model.prototype_vectors
    sampler = ConditionalSubgraphSampler(vectors.size(1), vectors.size(1)).eval()
    sampler.load_state_dict(checkpoint["sampler"])
    report = dict(epoch=checkpoint["epoch"], validation_graphs=b, majority_correct=int((labels[ids]==majority).sum()),
                  scores=0, zeros=0, recovered=0, tied_logits=0, changed_predictions=0,
                  original_correct=0, stable_correct=0)
    for i in range(0, b, 24):
        items = [separate(cls=type(dataset), batch=dataset, idx=j, slice_dict=slices, decrement=False)
                 for j in ids[i:i+24]]
        batch = Batch.from_data_list(items)
        node_features = model(batch)[2]
        distances = []
        for k, vector in enumerate(vectors):
            mask = sampler(node_features, batch.edge_index, vector)
            h = _masked_forward(model, batch, mask)[3]
            # Reproduce the old sequence of FP32 operations before comparing the two log formulas.
            gram = -2 * torch.mm(h, vectors.T) + (h ** 2).sum(1, keepdim=True) + (vectors ** 2).sum(1, keepdim=True).T
            distances.append(gram[:, k])
        d = torch.stack(distances, 1)
        old = torch.log((d + 1) / (d + model.model.epsilon))
        new = similarity(d, model.model.epsilon)
        logits = model.model.last_layer(old)
        pred = logits.argmax(1)
        stable_pred = model.model.last_layer(new).argmax(1)
        report["scores"] += d.numel()
        report["zeros"] += int((old == 0).sum())
        report["recovered"] += int(((old == 0) & (new > 0)).sum())
        report["tied_logits"] += int((logits[:, 0] == logits[:, 1]).sum())
        report["changed_predictions"] += int((pred != stable_pred).sum())
        report["original_correct"] += int((pred == batch.y.view(-1)).sum())
        report["stable_correct"] += int((stable_pred == batch.y.view(-1)).sum())
    result = json.dumps(report, indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n",encoding="utf-8")


if __name__ == "__main__":
    main()
