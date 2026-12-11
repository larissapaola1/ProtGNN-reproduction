"""Guard the explicit development split used by the image and monitoring pilots."""
import pytest
import torch
from torch_geometric.data import Data

from extensions.pilot_training import fit_development, ids_hash


def graphs():
    edge = torch.tensor([[0, 1], [1, 0]])
    return [Data(x=torch.tensor([[1., i / 6], [1., i / 6]]), edge_index=edge,
                 y=torch.tensor([i % 2]), uid=torch.tensor([100 + i])) for i in range(6)]


def test_held_out_id_is_never_loaded(tmp_path):
    history, audit, _, _ = fit_development(
        graphs(), [0, 1, 2], [3, 4], 2, 1, True, 2, 2, .003, torch.device("cpu"),
        tmp_path / "best.pth", tmp_path / "train.log")
    assert len(history) == 2
    expected = {"train": ids_hash([100, 101, 102]), "val": ids_hash([103, 104])}
    assert [row["split"] for row in audit] == ["train", "val"] * 2
    assert all(row["membership_hash"] == expected[row["split"]] for row in audit)
    winner = torch.load(tmp_path / "best.pth", weights_only=True)
    assert winner["epoch"] == history.loc[history.val_acc.idxmax(), "epoch"]


def test_overlap_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="distinct IDs"):
        fit_development(graphs(), [0, 1], [1, 2], 2, 1, True, 2, 2, .003, torch.device("cpu"),
                        tmp_path / "best.pth", tmp_path / "train.log")
