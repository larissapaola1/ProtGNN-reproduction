"""Render bridge examples from saved systems without writing into any results archive."""

import numpy as np
import pandas as pd
import torch

from extensions.bridge_reasoning.figures import make_case


@torch.no_grad()
def bridge_case(folder, figures, graphs, rows, success):
    # Prefer matched endpoint degrees, then the lowest seed and pair ID.
    candidates = rows[(rows.task == "query swaps") & (rows.model == "ProtGNN") & (rows.both_correct == success)]
    chosen = candidates.sort_values(["degree_matched", "seed", "pair_id"], ascending=[False, True, True])
    row = next(chosen.itertuples())
    name = "query_swap_" + ("success" if success else "failure")
    terms, changed_edges, cases = [], [], []
    make_case(folder, graphs, name, row, True, True, terms, changed_edges, cases, output_dir=figures)
    for saved_name, records, keys, fields in [
        ("margin_contributions", terms, ["member", "unit"], ["weight_difference", "activation", "contribution", "margin"]),
        ("edge_perturbations", changed_edges, ["member", "edge"], ["margin_effect", "components_after"]),
        ("illustrated_cases", cases, ["member"], ["p_bridge"]),
    ]:
        saved = pd.read_csv(folder / f"{saved_name}.csv")
        expected = saved[saved.case == name].set_index(keys).sort_index()
        actual = pd.DataFrame(records).set_index(keys).sort_index()
        assert actual.index.equals(expected.index)
        np.testing.assert_allclose(actual[fields], expected[fields], atol=1e-6)
    return name + ".png"
