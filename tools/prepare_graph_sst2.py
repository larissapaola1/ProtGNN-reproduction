"""Prepare the authors' extracted Graph-SST2 raw files or verify an existing processed copy."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_dataset import get_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    root = parser.parse_args().data_dir.resolve()
    graph_root = root / "Graph-SST2"
    processed = graph_root / "processed" / "data.pt"
    if not processed.exists():
        suffixes = ("node_features.pkl", "node_indicator.txt", "edge_index.txt", "graph_labels.txt",
                    "split_indices.txt", "sentence_tokens.json")
        missing = [s for s in suffixes if not (graph_root / "raw" / ("Graph-SST2_" + s)).is_file()]
        if missing:
            parser.error(f"Extract the Graph-SST2 raw files to {graph_root / 'raw'}. Missing: {missing}")
    dataset = get_dataset(str(root), "Graph-SST2")
    if (len(dataset), dataset.num_features, dataset.num_classes) != (70042, 768, 2):
        raise ValueError("Expected 70,042 graphs with 768 input features and two classes")
    with processed.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"{len(dataset):,} graphs, {dataset.num_features} features, {dataset.num_classes} classes")
    print(f"Processed SHA-256: {digest}")


if __name__ == "__main__":
    main()
