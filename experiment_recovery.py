"""Atomic checkpoints and metadata for the paper reproduction."""

import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def atomic_save(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    if len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("The checkpoint requires the same number of CUDA devices")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def read_checkpoint(folder, run_id):
    checkpoint = folder / "recovery.pth"
    if not checkpoint.exists():
        return None
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    if state["run_id"] != run_id:
        raise ValueError("The checkpoint belongs to another protocol, dataset or seed")
    # Keep only the log prefix belonging to the last fully saved epoch.
    with (folder / "train.log").open("r+b") as stream:
        if stream.seek(0, os.SEEK_END) < state["log_offset"]:
            raise ValueError("Training log is shorter than its saved checkpoint")
        stream.truncate(state["log_offset"])
    return state


def cpu_weights(module):
    return {name: value.detach().to("cpu", copy=True) for name, value in module.state_dict().items()}
