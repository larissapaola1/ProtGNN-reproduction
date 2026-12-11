"""Run the image pilot from the repository root. See the results README for the command."""
import argparse
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import analysis, data, train
from .plots import prepared_figure
from .verify import verify

SEEDS = [1, 2, 3]
EPOCHS = 40


def settings(out, device):
    packages = ["torch", "torchvision", "torch-geometric", "scikit-image", "numpy",
                "pandas", "matplotlib", "scikit-learn", "networkx"]
    data.write_json(out / "settings.json", dict(
        baseline_commit="398bf7eca53da2c9be3a5d7371e493b01d1faea8",
        benchmark_source_commit="b6c407712fa576e9699555e1e035d1e327ccae6c",
        python=platform.python_version(), packages={p: version(p) for p in packages},
        device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        cpu_threads=2, seeds=SEEDS, epochs=EPOCHS, batch_size=128, learning_rate=.005,
        optimizer="Adam", weight_decay=0, encoder=[128, 128, 128], pooling="max",
        checkpoint="first strict maximum of validation accuracy", warm_epochs=0,
        first_projection_epoch=150, projection_interval=50, completed_projections=0,
        prototypes_per_class=5, cluster=.10, separation=.05, off_class_l1=0, off_class_initial_weight=0, mcts_exploration=5, diversity=.01,
        exemplar_candidates_per_shown_prototype=2, shortlist="top whole-graph similarity in assigned class",
        exemplar_rollouts=3, exemplar_expand_children=3, search_stops_at_nodes=5,
        exemplar_selection="highest similarity among visited connected subgraphs, including the entire image",
        case_seed=1, case_rule="lowest official test index for each correctness outcome",
        input_ablation="replace all five standardized features of one region by zero; keep its edges"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="cache for official downloads")
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose an empty output directory to preserve earlier runs.")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    data.prepare(args.data_root, out)
    prepared_figure(out)
    df, graphs = data.load_graphs(out)
    with TemporaryDirectory(dir=args.data_root, prefix="cifar-profile-") as cache:
        train.profile(Path(cache), out, df, graphs, device)
    settings(out, device)
    train.scored_runs(out, df, graphs, device, EPOCHS, SEEDS)
    preds = analysis.comparisons(out, SEEDS)
    analysis.explain(out, args.data_root, df, graphs, preds)
    verify(out, args.data_root, SEEDS)
    print(f"Saved the split, checkpoints, predictions and figures to {out}")


if __name__ == "__main__":
    main()
