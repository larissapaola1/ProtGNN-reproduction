"""Reproduce a Table 1 row. The default is Paola's Graph-SST2 / GIN / ProtGNN+ seed."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

# Must be set before torch creates its first CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch_geometric

from Configures import data_args, model_args, train_args
from experiment_recovery import read_checkpoint, write_json
from models.train_gnns import train_GC, train_NC


DATASET = "Graph-SST2"
MODEL = "GIN"
SEEDS = [1]
RUN_STEPS = ["ProtGNN+"]
SOURCE_COMMIT = "786b6ddefe4976a7f6cfd165e54d99602c517947"
PAPER_ID = "arXiv:2112.00911v1"
REFERENCE_PROCESSED_SHA = "fbe59d535c5a31aac5a23c1b8cacf23a17ac2d155d744921808cc473f205f42c"


def configure_variant(variant):
    model_args.enable_prot = variant != "Original"
    model_args.enable_prot_plus = variant == "ProtGNN+"
    train_args.sampling_epochs = 200
    train_args.max_epochs = 500


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_id(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def checkpoint_protocol_id(folder, protocol):
    """Allow exactly one archived checkpoint to cross a documented source update."""
    properties = folder / "protocol.json"
    saved = json.loads(properties.read_text(encoding="utf-8")) if properties.exists() else None
    transition = folder / "projection_continuation.json"
    current_id = protocol_id(protocol)
    if transition.is_file():
        record = json.loads(transition.read_text(encoding="utf-8"))
        previous = record["previous_protocol"]
        if (record["next_source_sha256"] != protocol["source_sha256"]
                or previous["source_sha256"] == protocol["source_sha256"]
                or {**previous, "source_sha256": protocol["source_sha256"]} != protocol
                or saved not in (previous, protocol)):
            raise ValueError(f"Projection continuation in {folder} differs from this run")
        checkpoint = folder / "recovery.pth"
        if checkpoint.is_file() and file_hash(checkpoint) == record["checkpoint_sha256"]:
            return protocol_id(previous)
        if not checkpoint.is_file() and not (folder / "result.json").is_file():
            raise ValueError(f"Missing continuation checkpoint in {folder}")
    if saved is not None and saved != protocol:
        raise RuntimeError(f"Existing protocol in {folder} differs. Select another results directory.")
    return current_id


def code_hash():
    files = [*ROOT.glob("*.py"), *(ROOT / "models").glob("*.py"), Path(__file__)]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


@contextmanager
def experiment_lock(folder):
    # The OS releases this lock if the process or laptop stops.
    with (folder / "experiment.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process owns the run in {folder}") from error
        yield


def publish_summary(folder, records, dataset, variant, model, requested):
    accs = [r["test_acc"] for r in records]
    summary = {"dataset": dataset, "variant": variant, "model": model,
               "seeds": [r["seed"] for r in records], "requested_seeds": list(requested),
               "complete": len(records) == len(requested), "runs": records,
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs, ddof=1)) if len(accs) >= 2 else None,
               "mean_runtime_seconds": float(np.mean([r["runtime_seconds"] for r in records]))}
    write_json(folder / "summary.json", summary)
    tmp = folder / "summary.csv.tmp"
    fields = ["seed","best_epoch","validation_acc","test_acc","runtime_seconds","log_file"]
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, folder / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--model", choices=["GIN","GCN","GAT"], default=MODEL)
    parser.add_argument("--variants", choices=["Original","ProtGNN","ProtGNN+"], nargs="+", default=RUN_STEPS)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("PROTGNN_DATA_DIR", ROOT / "datasets")))
    parser.add_argument("--results-dir", type=Path, default=ROOT / "Results")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Seeds must be distinct nonnegative 32-bit integers")
    data_dir = args.data_dir.resolve()
    data_args.dataset_name, data_args.dataset_dir = args.dataset, str(data_dir)
    model_args.model_name = args.model.lower()
    data_hash = None
    data_file = data_dir / args.dataset / "processed" / "data.pt"
    if data_file.exists():
        data_hash = file_hash(data_file)
    if args.dataset == "Graph-SST2" and not data_file.exists():
        raise FileNotFoundError("Supply the authors' processed Graph-SST2 data.pt with --data-dir")
    fingerprint = code_hash()
    for variant in args.variants:
        configure_variant(variant)
        folder = args.results_dir.resolve() / args.dataset / variant / args.model
        folder.mkdir(parents=True, exist_ok=True)
        with experiment_lock(folder):
            records = []
            for seed in args.seeds:
                seed_dir = folder / f"seed_{seed}"
                seed_dir.mkdir(exist_ok=True)
                data_args.seed = seed
                train_args.save_dir = str(seed_dir)
                set_seed(seed)
                device = str(model_args.device)
                gpu = torch.cuda.get_device_name(model_args.device) if model_args.device.type == "cuda" else None
                protocol = {"paper": PAPER_ID, "branch_base": SOURCE_COMMIT, "source_sha256": fingerprint,
                            "dataset": args.dataset, "processed_sha256": data_hash, "seed": seed,
                            "matches_verified_graph_sst2_bytes": data_hash == REFERENCE_PROCESSED_SHA if args.dataset == "Graph-SST2" else None,
                            "model": args.model, "variant": variant, "split": data_args.data_split_ratio,
                            "batch_size": train_args.batch_size, "max_epochs": train_args.max_epochs,
                            "patience": train_args.early_stopping, "learning_rate": train_args.learning_rate,
                            "sampling_start": 201, "projection_first": 150, "projection_period": 50,
                            "projection_candidates": "all matching-class training graphs",
                            "mcts_lambda": 5, "mcts_rollouts": 20, "mcts_max_children": 10, "mcts_min_nodes": 5,
                            "prototype_cost_weights": [0.10,0.05,0.01], "s_max": 0.3, "prototypes_per_class": 5,
                            "budget": 10, "budget_weight": 0.01, "sampler_sgd_lr": train_args.sampler_lr,
                            "device": device, "gpu": gpu, "cuda": torch.version.cuda,
                            "torch": str(torch.__version__), "pyg": torch_geometric.__version__,
                            "numpy": np.__version__, "python": platform.python_version(),
                            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
                run_id = protocol_id(protocol)
                properties = seed_dir / "protocol.json"
                recovery_id = checkpoint_protocol_id(seed_dir, protocol)
                if (seed_dir / "PAUSE_AFTER_EPOCH").exists():
                    raise SystemExit(f"Paused in {seed_dir}")
                result_file = seed_dir / "result.json"
                if result_file.exists():
                    record = json.loads(result_file.read_text(encoding="utf-8"))
                    if record["run_id"] != run_id:
                        raise ValueError("Result belongs to a different protocol")
                    if not properties.exists():
                        write_json(properties, protocol)
                else:
                    recovery = read_checkpoint(seed_dir, recovery_id)
                    write_json(properties, protocol)
                    log = seed_dir / "train.log"
                    previous = recovery["elapsed_seconds"] if recovery else 0.0
                    start = time.perf_counter()
                    print(f"Starting {variant} / {args.model} / seed {seed} on {device}: {log}", flush=True)
                    with log.open("a" if recovery else "w", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
                        print(f"{PAPER_ID} | {args.dataset} | {variant} | {args.model} | seed {seed}")
                        print(f"PyTorch {torch.__version__} | {device} | {gpu}")
                        print("Fresh initialization" if recovery is None else f"Resume after epoch {recovery['epoch']}")
                        if args.dataset.lower() == "ba_shapes":
                            value = train_NC()
                        else:
                            value = train_GC(0.10, 0.05, recovery, run_id, start, previous)
                        if not isinstance(value, dict) or "test_acc" not in value:
                            raise RuntimeError("Training did not return a test accuracy")
                        record = {**value,"seed":seed,"run_id":run_id,"log_file":str(log.relative_to(folder)),
                                  "runtime_seconds":previous + time.perf_counter() - start}
                    write_json(result_file, record)
                records.append(record)
                publish_summary(folder, records, args.dataset, variant, args.model, args.seeds)
                print(f"Completed seed {seed}: test {record['test_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
