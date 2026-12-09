"""Plot graph embeddings and pairwise prototype similarities for a ProtGNN run."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import torch
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Configures import ModelParser
from load_dataset import get_dataset
from models import GnnNets


def save_cosine_heatmap(prototypes, prototype_labels, title, output):
    #after: compare original vectors in embedding space, before running t-SNE.
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Cosine similarity requires finite, nonzero prototype vectors.")
    unit_vectors = prototypes / norms
    similarity = np.clip(unit_vectors @ unit_vectors.T, -1.0, 1.0)
    same_class = prototype_labels[:, None] == prototype_labels[None, :]
    pairs = similarity[np.triu(same_class, k=1)]

    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    heatmap = ax.imshow(similarity, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="none")
    fig.colorbar(heatmap, ax=ax, label="Cosine similarity")
    indices = np.arange(len(prototypes))
    ax.set(title=f"Prototype cosine similarity\n{title}", xlabel="Prototype index",
           ylabel="Prototype index", xticks=indices, yticks=indices)
    for boundary in np.flatnonzero(np.diff(prototype_labels)) + 0.5:
        ax.axhline(boundary, color="#26333d", linewidth=1.2)
        ax.axvline(boundary, color="#26333d", linewidth=1.2)
    if len(prototypes) <= 20:
        for (row, col), value in np.ndenumerate(similarity):
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(value) > 0.65 else "#26333d")
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved prototype cosine heatmap to {output}")
    print(f"Same-class pairs (excluding self): {np.count_nonzero(pairs > 0.3)}/{pairs.size} above 0.30; "
          f"{np.count_nonzero(pairs >= 0.95)}/{pairs.size} at or above 0.95.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    #before: parser.add_argument("--dataset", choices=("bbbp", "MUTAG"), default="bbbp")
    parser.add_argument("--dataset", default="bbbp", help="Dataset with a local ProtGNN run")  #after
    parser.add_argument("--model", type=str.upper, choices=("GCN", "GIN", "GAT"), default="GCN",
                        help="Backbone of the saved run (default: GCN)")  #after
    parser.add_argument("--seed", type=int, default=1, help="Training run seed")
    parser.add_argument("--max-graphs", type=int, help="Plot a reproducible sample of this many graphs")
    parser.add_argument("--checkpoint", choices=("latest", "best"), default="latest",
                        help="Saved model to plot (default: latest)")
    parser.add_argument("--output", type=Path, help="Override the output PNG path")
    args = parser.parse_args()

    #after: discover graph-classification runs and preserve their folder spelling.
    results_dir = PROJECT_ROOT / "Results"
    model_name = args.model.lower()
    #before: checkpoint discovery only searched ProtGNN/GCN/seed_*/gcn_*.pth.
    datasets = {path.parents[3].name.casefold(): path.parents[3].name
                for path in results_dir.glob(f"*/ProtGNN/{args.model}/seed_*/{model_name}_*.pth")  #after
                if path.parents[3].name.casefold() not in {"ba_shapes", "ba_community", "tree_cycle", "tree_grids"}}
    dataset_name = datasets.get(args.dataset.casefold())
    if dataset_name is None:
        parser.error(f"Dataset {args.dataset!r} has no supported ProtGNN {args.model} run. "
                     f"Available datasets: {', '.join(sorted(datasets.values())) or 'none'}")
    if args.max_graphs is not None and args.max_graphs < 1:
        parser.error("--max-graphs must be positive")
    #before: the run directory and checkpoint prefix were hard-coded to GCN.
    run_dir = results_dir / dataset_name / "ProtGNN" / args.model / f"seed_{args.seed}"  #after
    checkpoint_path = run_dir / f"{model_name}_{args.checkpoint}.pth"
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")

    dataset = get_dataset(str(PROJECT_ROOT / "datasets"), dataset_name)
    graphs_to_plot = dataset
    if args.max_graphs is not None and args.max_graphs < len(dataset):
        indices = np.random.default_rng(42).choice(len(dataset), args.max_graphs, replace=False)
        graphs_to_plot = torch.utils.data.Subset(dataset, sorted(indices.tolist()))
    loader = DataLoader(graphs_to_plot, batch_size=64, shuffle=False)
    config = ModelParser()
    config.device = torch.device("cpu")
    #before: config.model_name = "gcn"
    config.model_name = model_name  #after
    config.enable_prot = True

    #before: the draft left model initialization and dataset loading as placeholders.
    #after: rebuild the selected backbone and restore its model weights.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch = int(checkpoint["epoch"])
    title = (f"{dataset_name.upper()} | ProtGNN · {args.model} · Seed {args.seed}\n"
             f"{args.checkpoint.capitalize()} checkpoint · Epoch {epoch}")
    print(f"Loaded {checkpoint_path.name} (epoch {epoch})")
    if epoch < 100:
        print("This checkpoint predates epoch 100, the standard first MCTS projection in this repo.")
    state = checkpoint["net"]
    num_classes = int(dataset.num_classes)
    config.num_prototypes_per_class = state["model.prototype_vectors"].size(0) // num_classes
    model = GnnNets(dataset.num_node_features, num_classes, config)
    model.load_state_dict(state)
    model.eval()

    graph_embeddings, graph_labels = [], []
    with torch.inference_mode():
        for batch in loader:
            #before: out[1] was used as a fallback, but it contains probabilities.
            #after: the fourth return value is the pooled whole-graph embedding.
            _, _, _, graph_embedding, _ = model(batch)
            graph_embeddings.append(graph_embedding.cpu().numpy())
            graph_labels.append(batch.y.reshape(-1).cpu().numpy())

    graphs = np.concatenate(graph_embeddings)
    labels = np.concatenate(graph_labels)
    prototypes = model.model.prototype_vectors.detach().cpu().numpy()
    prototype_labels = model.model.prototype_class_identity.argmax(dim=1).cpu().numpy()

    # Fit t-SNE once so graphs and prototypes share the same 2D coordinates.
    points = np.vstack((graphs, prototypes))
    coords = TSNE(
        n_components=2,
        perplexity=min(30, (len(points) - 1) / 3),
        random_state=42,
        init="pca",
        learning_rate="auto",
    ).fit_transform(points)
    extent = np.ptp(coords, axis=0)
    coords = (coords - coords.min(axis=0)) / np.where(extent > 0, extent, 1)
    graph_xy, proto_xy = np.split(coords, [len(graphs)])

    #before: all datasets other than BBBP used the MUTAG class labels.
    class_names = {  #after
        "bbbp": ("Non-penetrating", "Penetrating"),
        "mutag": ("Non-mutagenic", "Mutagenic"),
    }.get(dataset_name.casefold(), tuple(f"Class {cls}" for cls in range(num_classes)))
    colors = ("#377eb8", "#e41a1c") if num_classes == 2 else plt.get_cmap("tab10")(np.arange(num_classes) % 10)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    for cls, color in enumerate(colors):
        selected = graph_xy[labels == cls]
        ax.scatter(*selected.T, s=12, color=color, alpha=0.65, linewidths=0,
                   label=class_names[cls])
    for cls, color in enumerate(colors):
        selected = proto_xy[prototype_labels == cls]
        ax.scatter(*selected.T, s=175, color=color, marker="*", edgecolors="black",
                   linewidths=1, zorder=3, label="Learned prototypes" if cls == 0 else None)

    ax.set(title=title,
           xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2",
           xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)

    #before: output = args.output or run_dir / f"embedding_{args.checkpoint}_epoch_{epoch}_tsne.png"
    #after: organize figures by dataset, backbone, and seed under Results/charts.
    chart_dir = results_dir / "tsne_charts" / dataset_name / config.model_name.upper() / f"seed_{args.seed}"
    output = args.output or chart_dir / f"embedding_{args.checkpoint}_epoch_{epoch}_tsne.png"
    if args.output is None and len(graphs_to_plot) < len(dataset):
        output = output.with_name(f"{output.stem.removesuffix('_tsne')}_sample_{len(graphs_to_plot)}_tsne.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {len(graphs)} graph embeddings and {len(prototypes)} prototypes to {output}")
    #after: save both figures beside each other for the selected checkpoint.
    stem = output.stem.removesuffix("_tsne")
    save_cosine_heatmap(prototypes, prototype_labels, title,
                        output.with_name(f"{stem}_cosine.png"))


if __name__ == "__main__":
    main()
