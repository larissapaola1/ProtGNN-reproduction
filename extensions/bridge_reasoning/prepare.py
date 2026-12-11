"""Save the catalogue, family splits and evaluation metadata in that order."""

from pathlib import Path
import argparse

import pandas as pd

from .common import ATLAS, SEEDS, write_table
from .graphs import Catalogue, cycle_pairs, edge_swaps, graph6, make_queries, split_topologies


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    archive = pd.read_csv(ATLAS / "graphs.csv")
    catalogue = Catalogue(archive)
    pairs = cycle_pairs(catalogue)
    splits = split_topologies(catalogue.graphs, pairs, SEEDS)
    write_table(splits, out / "query_splits.csv")
    topologies = pd.DataFrame(
        [
            dict(topology=name, n=len(g), edges=g.number_of_edges(), graph6=graph6(g))
            for name, g in catalogue.graphs.items()
        ]
    )
    write_table(topologies, out / "topologies.csv")
    write_table(pairs, out / "cycle_pairs.csv")
    queries = make_queries(catalogue.graphs)
    write_table(queries, out / "edge_queries.csv")
    write_table(edge_swaps(queries), out / "edge_swaps.csv")
    print(
        f"{len(topologies)} topologies, {len(pairs)} matched cycle pairs, {len(queries)} edge queries",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory")
    prepare(parser.parse_args().output)
