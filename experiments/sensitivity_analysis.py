"""
sensitivity_analysis.py
=======================
Sensitivity study for ProtGNN on MUTAG. Runs 6 axes:

  1. Number of prototypes per class (m)
  2. Cluster loss weight            (lambda1)
  3. Separation loss weight         (lambda2)
  4. Diversity loss weight          (lambda3)
  5. Prototype initialisation seed
  6. Node feature vector configurations

Each axis varies one parameter while holding all others at baseline:
  m=5, clst=0.10, sep=0.05, div=0.01, smax=0.30, proto_seed=42

Usage:
    python experiments/sensitivity_analysis.py --results-dir Results/rebuild/sensitivity

Output:
    <results-dir>/<axis>/<param>/seed_<N>/train.log
    <results-dir>/<axis>/<param>/summary.json
    <results-dir>/all_results.json
"""

import argparse
import json
import os
import random
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "experiments" else SCRIPT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Configures import data_args, model_args, train_args

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET    = "MUTAG"
MODEL      = "gcn"
DATA_SEEDS = [1, 2, 3]

BASELINE = dict(
    num_prototypes = 5,
    clst           = 0.10,
    sep            = 0.05,
    div            = 0.01,
    smax           = 0.30,
    proto_seed     = 42,
)

PROTOTYPE_COUNTS = [1, 3, 5, 7, 10]
CLST_VALUES      = [0.0, 0.05, 0.10, 0.20, 0.50]
SEP_VALUES       = [0.0, 0.01, 0.05, 0.10, 0.20]
DIV_VALUES       = [0.0, 0.001, 0.01, 0.05, 0.10]
PROTO_SEEDS      = [0, 7, 42, 123, 999]

DEFAULT_OUTPUT = PROJECT_ROOT / "Results" / "rebuild" / "sensitivity"

# ---------------------------------------------------------------------------
# Chemical property tables for MUTAG
# Atom types: 0:C  1:N  2:O  3:F  4:I  5:Cl  6:Br
# ---------------------------------------------------------------------------
_ATOMIC_MASS        = np.array([12.0, 14.0, 16.0, 19.0, 127.0, 35.5,  80.0])
_ELECTRONEGATIVITY  = np.array([ 2.5,  3.0,  3.5,  4.0,   2.5,  3.0,   2.8])
_IS_HALOGEN         = np.array([ 0.0,  0.0,  0.0,  1.0,   1.0,  1.0,   1.0])
_IS_AROMATIC_PRONE  = np.array([ 1.0,  1.0,  0.0,  0.0,   0.0,  0.0,   0.0])
_VALENCE            = np.array([ 4.0,  3.0,  2.0,  1.0,   1.0,  1.0,   1.0])
_PERIOD             = np.array([ 2.0,  2.0,  2.0,  2.0,   5.0,  3.0,   4.0])

def _oh(t): return np.eye(7)[t]

FEATURE_CONFIGS = {
    "one_hot_only":
        lambda t: _oh(t),
    "one_hot+mass":
        lambda t: np.c_[_oh(t), _ATOMIC_MASS[t] / 127.0],
    "one_hot+EN":
        lambda t: np.c_[_oh(t), _ELECTRONEGATIVITY[t] / 4.0],
    "one_hot+halogen":
        lambda t: np.c_[_oh(t), _IS_HALOGEN[t]],
    "one_hot+mass+EN+halogen":
        lambda t: np.c_[_oh(t), _ATOMIC_MASS[t]/127.0,
                        _ELECTRONEGATIVITY[t]/4.0, _IS_HALOGEN[t]],
    "one_hot+valence+period+aromatic":
        lambda t: np.c_[_oh(t), _VALENCE[t]/4.0,
                        _PERIOD[t]/5.0, _IS_AROMATIC_PRONE[t]],
    "one_hot+all_chem":
        lambda t: np.c_[_oh(t), _ATOMIC_MASS[t]/127.0,
                        _ELECTRONEGATIVITY[t]/4.0, _IS_HALOGEN[t],
                        _VALENCE[t]/4.0, _PERIOD[t]/5.0, _IS_AROMATIC_PRONE[t]],
    "chem_only":
        lambda t: np.c_[_ATOMIC_MASS[t]/127.0,
                        _ELECTRONEGATIVITY[t]/4.0, _IS_HALOGEN[t]],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_data_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    data_args.seed = seed


def apply_baseline():
    model_args.num_prototypes_per_class = BASELINE["num_prototypes"]
    model_args.enable_prot = True
    model_args.model_name  = MODEL


def save_summary(out_dir, feat_or_param_key, records, extra=None):
    accs = [r["test_acc"] for r in records if r["test_acc"] is not None]
    summary = {
        feat_or_param_key[0]: feat_or_param_key[1],
        "data_seeds": DATA_SEEDS,
        "runs":       records,
        "mean_acc":   float(np.mean(accs))        if accs else None,
        "std_acc":    float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
    }
    if extra:
        summary.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

# ---------------------------------------------------------------------------
# Self-contained training loop
# Accepts div weight and smax as explicit arguments (not hard-coded).
# ---------------------------------------------------------------------------

def run_training(clst, sep, div, smax, feature_fn=None, feat_cache=None):
    """
    Train ProtGNN on MUTAG with the given hyperparameters.
    If feature_fn is provided, use a custom-featured dataset.
    Returns test accuracy (float) or None.
    """
    import torch.nn as nn
    from torch.optim import Adam
    from models import GnnNets
    from my_mcts import mcts as _mcts

    if feature_fn is not None:
        dataset = _build_mutag(feature_fn, feat_cache)
        from torch_geometric.data import DataLoader as PYGLoader
        from torch.utils.data import random_split
        n = len(dataset)
        n_tr = int(0.8 * n); n_ev = int(0.1 * n); n_te = n - n_tr - n_ev
        gen = torch.Generator().manual_seed(data_args.seed)
        tr, ev, te = random_split(dataset, [n_tr, n_ev, n_te], generator=gen)
        dl = {
            "train": PYGLoader(tr, batch_size=train_args.batch_size, shuffle=True),
            "eval":  PYGLoader(ev, batch_size=train_args.batch_size, shuffle=False),
            "test":  PYGLoader(te, batch_size=train_args.batch_size, shuffle=False),
        }
        tr_indices = list(tr.indices)
    else:
        from load_dataset import get_dataset, get_dataloader
        dataset = get_dataset(data_args.dataset_dir, data_args.dataset_name, task=data_args.task)
        dl = get_dataloader(dataset, train_args.batch_size,
                            data_split_ratio=data_args.data_split_ratio,
                            seed=data_args.seed)
        tr_indices = dl["train"].dataset.indices

    input_dim  = dataset.num_node_features
    output_dim = int(dataset.num_classes)

    net = GnnNets(input_dim, output_dim, model_args)
    ckpt = getattr(train_args, "save_dir", os.path.join("./checkpoint", DATASET))
    os.makedirs(ckpt, exist_ok=True)
    net.to_device()

    crit = nn.CrossEntropyLoss()
    opt  = Adam(net.parameters(), lr=train_args.learning_rate,
                weight_decay=train_args.weight_decay)

    best_acc = 0.0
    es_count = 0

    def _warm(m):
        for p in m.model.gnn_layers.parameters(): p.requires_grad = True
        m.model.prototype_vectors.requires_grad = True
        for p in m.model.last_layer.parameters(): p.requires_grad = False

    def _joint(m):
        for p in m.model.gnn_layers.parameters(): p.requires_grad = True
        m.model.prototype_vectors.requires_grad = True
        for p in m.model.last_layer.parameters(): p.requires_grad = True

    for epoch in range(train_args.max_epochs):
        # Prototype projection
        if model_args.enable_prot and epoch >= train_args.proj_epochs and epoch % 50 == 0:
            net.eval()
            for i in range(output_dim * model_args.num_prototypes_per_class):
                cnt = 0; bs = float("-inf"); pp = None
                lbl = i // model_args.num_prototypes_per_class
                for j in range(i * 10, len(tr_indices)):
                    d = dataset[tr_indices[j]]
                    if d.y == lbl:
                        cnt += 1
                        _, sim, prot = _mcts(d, net, net.model.prototype_vectors[i])
                        if np.isfinite(sim) and sim > bs:
                            bs = sim; pp = prot
                    if cnt >= 10:
                        if pp is not None:
                            net.model.prototype_vectors.data[i] = pp
                            print("Projection of prototype completed")
                        break

        net.train()
        (_warm if epoch < train_args.warm_epochs else _joint)(net)

        accs, losses = [], []
        for batch in dl["train"]:
            logits, _, _, _, md = net(batch)
            loss = crit(logits, batch.y)

            if model_args.enable_prot:
                ok = torch.t(net.model.prototype_class_identity[:, batch.y].bool()
                             ).to(model_args.device)
                cc = torch.mean(torch.min(
                    md[ok].reshape(-1, model_args.num_prototypes_per_class), dim=1)[0])
                sc = -torch.mean(torch.min(
                    md[~ok].reshape(-1, (output_dim-1)*model_args.num_prototypes_per_class),
                    dim=1)[0])
                l1 = ((net.model.last_layer.weight *
                       (1 - torch.t(net.model.prototype_class_identity).to(model_args.device))
                       ).norm(p=1))
                ld = torch.tensor(0., device=model_args.device)
                for k in range(output_dim):
                    p = F.normalize(
                        net.model.prototype_vectors[
                            k*model_args.num_prototypes_per_class:
                            (k+1)*model_args.num_prototypes_per_class],
                        p=2, dim=1)
                    m1 = torch.mm(p, torch.t(p)) - torch.eye(p.shape[0]).to(model_args.device) - smax
                    ld += torch.sum(torch.where(m1 > 0, m1, torch.zeros_like(m1)))
                loss = loss + clst*cc + sep*sc + 5e-4*l1 + div*ld

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_value_(net.parameters(), 2.0)
            opt.step()
            _, pred = torch.max(logits, -1)
            losses.append(loss.item()); accs.append(pred.eq(batch.y).cpu().numpy())

        print(f"Ep {epoch:3d} | Loss {np.mean(losses):.3f} | "
              f"Tr {np.concatenate(accs).mean():.3f}", flush=True)

        net.eval(); ev_preds = []
        with torch.no_grad():
            for batch in dl["eval"]:
                logits,_,_,_,_ = net(batch); _,pred = torch.max(logits,-1)
                ev_preds.append(pred.eq(batch.y).cpu().numpy())
        ea = np.concatenate(ev_preds).mean()
        print(f"          | Ev {ea:.3f}", flush=True)

        if ea > best_acc:
            best_acc = ea; es_count = 0
            net.to("cpu")
            torch.save({"net": net.state_dict(), "epoch": epoch, "acc": ea},
                       os.path.join(ckpt, f"{model_args.model_name}_best.pth"))
            net.to(model_args.device)
        else:
            es_count += 1
        if es_count > train_args.early_stopping:
            print(f"Early stop at epoch {epoch}"); break

    bp = os.path.join(ckpt, f"{model_args.model_name}_best.pth")
    if os.path.exists(bp):
        net.update_state_dict(torch.load(bp, weights_only=False)["net"])

    net.eval(); ta = []
    with torch.no_grad():
        for batch in dl["test"]:
            logits,_,_,_,_ = net(batch); _,pred = torch.max(logits,-1)
            ta.append(pred.eq(batch.y).cpu().numpy())
    test_acc = float(np.concatenate(ta).mean())
    print(f"Test acc: {test_acc:.3f}"); return test_acc


def _build_mutag(feature_fn, cache_root):
    """Build a MUTAG InMemoryDataset with custom node features."""
    from torch_geometric.data import Data, InMemoryDataset
    from torch_geometric.utils import dense_to_sparse

    raw = PROJECT_ROOT / "datasets" / "MUTAG" / "raw"

    class _DS(InMemoryDataset):
        def __init__(self, root):
            super().__init__(str(root))
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        def __len__(self): return len(self.slices["x"]) - 1
        @property
        def raw_dir(self): return str(raw)
        @property
        def raw_file_names(self):
            return ["MUTAG_A.txt","MUTAG_graph_labels.txt",
                    "MUTAG_graph_indicator.txt","MUTAG_node_labels.txt"]
        @property
        def processed_dir(self): return str(cache_root / "processed")
        @property
        def processed_file_names(self): return ["data.pt"]
        def download(self): pass
        def process(self):
            nodes = [int(x) for x in (raw/"MUTAG_node_labels.txt").read_text().splitlines()]
            adj   = np.zeros((len(nodes), len(nodes)))
            for line in (raw/"MUTAG_A.txt").read_text().splitlines():
                l, r = line.split(", "); adj[int(l)-1, int(r)-1] = 1
            gi = np.array([int(x) for x in (raw/"MUTAG_graph_indicator.txt").read_text().splitlines()])
            gl = [int(x) for x in (raw/"MUTAG_graph_labels.txt").read_text().splitlines()]
            dls = []
            for i in range(1, 189):
                idx = np.where(gi == i)[0]
                a   = adj[idx[0]:idx[0]+len(idx), idx[0]:idx[0]+len(idx)]
                t   = np.array(nodes[idx[0]:idx[0]+len(idx)])
                x   = feature_fn(t).astype(np.float32)
                dls.append(Data(x=torch.from_numpy(x),
                                edge_index=dense_to_sparse(torch.from_numpy(a))[0],
                                y=int(gl[i-1]==1)))
            os.makedirs(self.processed_dir, exist_ok=True)
            torch.save(self.collate(dls), self.processed_paths[0])

    return _DS(root=str(cache_root))


# ---------------------------------------------------------------------------
# Generic sweep runner
# ---------------------------------------------------------------------------

def run_sweep(output_dir, axis_label, configs, feature_fn=None, feat_cache_root=None):
    """
    configs: list of dicts with keys:
        param_label, num_prototypes, clst, sep, div, smax, proto_seed
        (missing keys fall back to BASELINE)
    If feature_fn is not None, uses that feature function for MUTAG.
    Returns list of all result records.
    """
    all_records = []
    for cfg in configs:
        label   = cfg["param_label"]
        records = []

        cache = (feat_cache_root / label) if feat_cache_root is not None else None

        for ds in DATA_SEEDS:
            print(f"  [{axis_label}] param={label} | data_seed={ds}", flush=True)
            apply_baseline()
            model_args.num_prototypes_per_class = cfg.get("num_prototypes", BASELINE["num_prototypes"])
            set_data_seed(ds)
            torch.manual_seed(cfg.get("proto_seed", BASELINE["proto_seed"]))

            data_args.dataset_name = DATASET
            train_args.max_epochs  = 500

            out_dir = output_dir / axis_label / label / f"seed_{ds}"
            out_dir.mkdir(parents=True, exist_ok=True)
            train_args.save_dir = str(out_dir)
            log_path = out_dir / "train.log"

            t0 = time.perf_counter()
            with open(log_path, "w", encoding="utf-8") as f, \
                 redirect_stdout(f), redirect_stderr(f):
                print(f"=== axis={axis_label} param={label} data_seed={ds} ===")
                for k in ("num_prototypes","clst","sep","div","smax","proto_seed"):
                    print(f"    {k}={cfg.get(k, BASELINE[k])}")
                test_acc = run_training(
                    clst       = cfg.get("clst",  BASELINE["clst"]),
                    sep        = cfg.get("sep",   BASELINE["sep"]),
                    div        = cfg.get("div",   BASELINE["div"]),
                    smax       = cfg.get("smax",  BASELINE["smax"]),
                    feature_fn = feature_fn,
                    feat_cache = cache,
                )
            runtime = time.perf_counter() - t0

            rec = {
                "axis": axis_label, "param": label, "data_seed": ds,
                "test_acc": test_acc, "runtime_s": round(runtime, 2),
                "log": str(log_path),
                **{k: cfg.get(k, BASELINE[k])
                   for k in ("num_prototypes","clst","sep","div","smax","proto_seed")},
            }
            records.append(rec); all_records.append(rec)

        summary = save_summary(
            output_dir / axis_label / label,
            ("param_label", label),
            records,
            extra={k: cfg.get(k, BASELINE[k])
                   for k in ("num_prototypes","clst","sep","div","smax","proto_seed")},
        )
        status = f"mean={summary['mean_acc']:.3f} ± {summary['std_acc']:.3f}" \
                 if summary["mean_acc"] is not None else "no data"
        print(f"    -> {status}")

    return all_records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(output_dir=DEFAULT_OUTPUT):
    output_dir.mkdir(parents=True, exist_ok=True)
    all_records = []

    # Axis 1: number of prototypes
    print("\n=== Axis 1: number of prototypes ===")
    all_records += run_sweep(output_dir, "num_prototypes", [
        {"param_label": f"m={m}", "num_prototypes": m}
        for m in PROTOTYPE_COUNTS
    ])

    # Axis 2: cluster loss weight
    print("\n=== Axis 2: cluster loss weight (lambda1) ===")
    all_records += run_sweep(output_dir, "lambda1_clst", [
        {"param_label": f"clst={v}", "clst": v}
        for v in CLST_VALUES
    ])

    # Axis 3: separation loss weight
    print("\n=== Axis 3: separation loss weight (lambda2) ===")
    all_records += run_sweep(output_dir, "lambda2_sep", [
        {"param_label": f"sep={v}", "sep": v}
        for v in SEP_VALUES
    ])

    # Axis 4: diversity loss weight
    print("\n=== Axis 4: diversity loss weight (lambda3) ===")
    all_records += run_sweep(output_dir, "lambda3_div", [
        {"param_label": f"div={v}", "div": v}
        for v in DIV_VALUES
    ])

    # Axis 5: prototype initialisation seed
    print("\n=== Axis 5: prototype initialisation seed ===")
    all_records += run_sweep(output_dir, "proto_seed", [
        {"param_label": f"proto_seed={s}", "proto_seed": s}
        for s in PROTO_SEEDS
    ])

    # Axis 6: feature vector configurations
    print("\n=== Axis 6: feature vector configurations ===")
    feat_cache = output_dir / "feature_vectors" / "_cache"
    feat_cache.mkdir(parents=True, exist_ok=True)
    for feat_name, feat_fn in FEATURE_CONFIGS.items():
        all_records += run_sweep(
            output_dir,
            "feature_vectors",
            [{"param_label": feat_name}],
            feature_fn      = feat_fn,
            feat_cache_root = feat_cache,
        )

    # Write consolidated output
    all_path = output_dir / "all_results.json"
    all_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"\nAll results written to {all_path}")

    # Print summary table
    print("\n--- Summary ---")
    print(f"{'Axis':<30} {'Param':<38} {'Mean Acc':>10} {'Std':>8}")
    print("-" * 90)
    for axis_dir in sorted(output_dir.iterdir()):
        if not axis_dir.is_dir() or axis_dir.name.startswith("_"):
            continue
        for param_dir in sorted(axis_dir.iterdir()):
            if param_dir.name.startswith("_"):
                continue
            sj = param_dir / "summary.json"
            if sj.exists():
                d    = json.loads(sj.read_text())
                mean = d.get("mean_acc")
                std  = d.get("std_acc", 0.0)
                lbl  = d.get("param_label") or d.get("feature_config") or param_dir.name
                if mean is not None:
                    print(f"{axis_dir.name:<30} {lbl:<38} {mean:>10.3f} {std:>8.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the six MUTAG sensitivity sweeps.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for new runs.")
    main(parser.parse_args().results_dir)
