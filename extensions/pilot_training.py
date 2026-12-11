"""Run the group's graph trainer on explicit training and validation IDs."""
import hashlib
import random
from contextlib import redirect_stdout
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from Configures import model_args, train_args
from models import GnnNets, train_gnns


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


class AuditedLoader(DataLoader):
    """Record the membership and order of the IDs actually submitted to the model."""

    def __init__(self, graphs, indices, split, batch_size, seed, audit):
        super().__init__(Subset(graphs, indices), batch_size=batch_size, shuffle=split == "train",
                         generator=torch.Generator().manual_seed(seed))
        self.expected = sorted(int(graphs[i].uid) for i in indices)
        self.split = split
        self.audit = audit
        self.order_digest = hashlib.sha256()

    def __iter__(self):
        seen = []
        for batch in super().__iter__():
            seen.extend(batch.uid.tolist())
            yield batch
        assert sorted(seen) == self.expected
        self.order_digest.update(np.asarray(seen, dtype="<i4").tobytes())
        self.audit.append(dict(split=self.split, n=len(seen), order_hash=ids_hash(seen),
                               membership_hash=ids_hash(self.expected)))


def fit_development(graphs, train, val, classes, seed, proto, epochs, batch_size, lr, device, weights, log):
    """Fit on the supplied indices and save the first best validation checkpoint."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = [graphs[i] for i in [*train, *val]]
    if len({int(g.uid) for g in data}) != len(data):
        raise ValueError("Training and validation must contain distinct IDs")
    audit = []
    loaders = {
        "train": AuditedLoader(data, range(len(train)), "train", batch_size, seed, audit),
        "eval": AuditedLoader(data, range(len(train), len(data)), "val", batch_size, seed, audit),
    }
    with (
        TemporaryDirectory() as scratch,
        patch.multiple(model_args, model_name="gcn", device=device, enable_prot=proto, enable_prot_plus=False),
        patch.object(train_args, "save_dir", scratch, create=True),
        patch.multiple(train_args, max_epochs=epochs, early_stopping=epochs, learning_rate=lr, batch_size=batch_size),
    ):
        net = GnnNets(data[0].num_node_features, classes, model_args)
        digest = hashlib.sha256()
        for value in net.model.gnn_layers.state_dict().values():
            digest.update(value.detach().cpu().numpy().tobytes())
        train_log = Path(scratch) / "train.log"
        with train_log.open("w", encoding="utf-8") as stream, redirect_stdout(stream):
            result = train_gnns.train_GC(clst=0.10, sep=0.05, development=(data, loaders, net))
        copyfile(train_log, log)
        copyfile(Path(scratch) / "gcn_best.pth", weights)
    history = pd.DataFrame(result["history"])
    assert list(history.epoch) == list(range(1, epochs + 1))
    assert int(history.loc[history.val_acc.idxmax(), "epoch"]) == result["best_epoch"]
    assert len(audit) == 2 * epochs
    return history, audit, digest.hexdigest(), loaders["train"].order_digest.hexdigest()
