"""Construct the matched edits and split underlying graph families before querying edges."""

from collections import defaultdict
from itertools import combinations_with_replacement

import networkx as nx
import numpy as np
import pandas as pd


def edge_name(edge):
    a, b = sorted(edge)
    return f"{a}-{b}"


def read_edge(name):
    return tuple(map(int, name.split("-")))


def after_deletion(graph, edge):
    cut = graph.copy()
    cut.remove_edge(*edge)
    return cut


def edge_answer(graph, edge):
    cut = after_deletion(graph, edge)
    components = nx.number_connected_components(cut)
    if nx.has_path(cut, *edge):
        return 0, components, nx.shortest_path_length(cut, *edge)
    return 1, components, None


def source_bridges(graph):
    return [edge for edge in graph.edges if edge_answer(graph, edge)[0]]


def joined_cycles(a, b):
    graph = nx.disjoint_union(nx.cycle_graph(a), nx.cycle_graph(b))
    graph.add_edge(0, a)
    return graph


def regular_examples():
    block = nx.complete_graph(4)
    block.remove_edge(0, 1)
    block.add_edges_from([(0, 4), (4, 1)])
    joined = nx.disjoint_union(block, block)
    joined.add_edge(4, 9)
    return joined, nx.circular_ladder_graph(5)


def roles(graph):
    junctions = {v for v, d in graph.degree if d == 3}
    return {v: "J" if v in junctions else "M" if set(graph[v]) == junctions else "S" for v in graph}


def graph6(graph):
    return nx.to_graph6_bytes(graph, header=False).decode().strip()


class Catalogue:
    """Keep one labelled representative. Return a map into it for every edited copy."""

    def __init__(self, atlas_rows):
        self.graphs = {}
        self.buckets = defaultdict(list)
        self.known = {}
        self.next_id = 1
        for row in atlas_rows.itertuples():
            graph = nx.from_graph6_bytes(row.graph6.encode())
            self._add(f"A{row.atlas_id}", graph)

    def _add(self, name, graph):
        self.graphs[name] = graph
        self.buckets[self.signature(graph)].append(name)
        self.known[graph6(graph)] = (name, {v: v for v in graph})

    @staticmethod
    def signature(graph):
        # Only a filter. Equal hashes, e.g. Atlas 449/450, do not establish isomorphism.
        return len(graph), graph.number_of_edges(), nx.weisfeiler_lehman_graph_hash(graph)

    def identify(self, graph):
        code = graph6(graph)
        if code not in self.known:
            for name in self.buckets[self.signature(graph)]:
                matcher = nx.isomorphism.GraphMatcher(graph, self.graphs[name])
                if matcher.is_isomorphic():
                    self.known[code] = (name, dict(matcher.mapping))
                    break
            else:
                self._add(f"G{self.next_id:04}", graph)
                self.next_id += 1
        return self.known[code]

    def identify_query(self, graph, edge):
        name, mapping = self.identify(graph)
        return name, edge_name([mapping[v] for v in edge])


def cycle_pairs(catalogue):
    records = []
    seen = set()
    for a, b in combinations_with_replacement(range(3, 9), 2):
        if b == 3:  # A triangle has no chord.
            continue
        family = f"C{a}-C{b}"
        parent = joined_cycles(a, b)
        target = (0, a)
        parent_id, parent_edge = catalogue.identify_query(parent, target)
        sides = [(0, a, a, b)]
        if a != b:
            sides.append((a, b, 0, a))
        for offset, size, other, other_size in sides:
            # Reflecting a cycle around its target vertex gives the same anchor.
            for distance in range(1, size // 2 + 1):
                u = offset + distance
                for v in range(offset + 1, offset + size):
                    if u == v or parent.has_edge(u, v):
                        continue
                    positive = parent.copy()
                    positive.add_edge(u, v)
                    pos_id, pos_edge = catalogue.identify_query(positive, target)
                    for j in range(1, other_size // 2 + 1):
                        w = other + j
                        assert parent.degree[u] == parent.degree[v] == parent.degree[w] == 2
                        negative = parent.copy()
                        negative.add_edge(u, w)
                        neg_id, neg_edge = catalogue.identify_query(negative, target)
                        bypass = 1 + distance + j
                        key = family, pos_id, neg_id, bypass
                        if key in seen:
                            continue
                        seen.add(key)
                        assert set(positive) == set(negative) and len(positive) == a + b
                        assert positive.number_of_edges() == negative.number_of_edges()
                        degrees = sorted(dict(positive.degree).values())
                        assert degrees == sorted(dict(negative.degree).values()) and min(degrees) == 2
                        assert source_bridges(positive) == [target] and not source_bridges(negative)
                        assert edge_answer(negative, target) == (0, 1, bypass)
                        records.append(
                            dict(
                                pair_id=f"P{len(records)+1:04}",
                                parent=family,
                                a=a,
                                b=b,
                                n=a + b,
                                bypass=bypass,
                                chord=edge_name((u, v)),
                                cross=edge_name((u, w)),
                                base_id=parent_id,
                                pos_id=pos_id,
                                neg_id=neg_id,
                                base_edge=parent_edge,
                                pos_edge=pos_edge,
                                neg_edge=neg_edge,
                            )
                        )
    return pd.DataFrame(records)


def split_topologies(graphs, pairs, seeds):
    # Connected components also group any isomorphic sibling shared by two families.
    links = nx.Graph()
    links.add_nodes_from(graphs)
    for row in pairs.itertuples():
        links.add_edges_from((row.parent, name) for name in (row.base_id, row.pos_id, row.neg_id))
    groups = {}
    for component in nx.connected_components(links):
        parents = sorted(node for node in component if node.startswith("C"))
        name = "+".join(parents) if parents else min(component)
        groups.update({node: name for node in component if node in graphs})
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        split = {"C3-C4": "test"}  # One seven-node family; reserve it for all seeds.
        for kind in ["A", "C"]:
            names = sorted({g for g in groups.values() if g.startswith(kind) and g not in split})
            names = list(rng.permutation(names))
            test = round(len(names) * (0.25 if kind == "C" else 0.15))
            valid = round(len(names) * 0.15)
            for i, name in enumerate(names):
                split[name] = "test" if i < test else "validation" if i < test + valid else "train"
        for name, group in sorted(groups.items()):
            rows.append(dict(seed=seed, topology=name, family=group, split=split[group]))
    manifest = pd.DataFrame(rows)
    assert manifest.groupby(["seed", "family"]).split.nunique().eq(1).all()
    return manifest


def make_queries(graphs):
    rows = []
    for name, graph in graphs.items():
        for edge in sorted(tuple(sorted(e)) for e in graph.edges):
            label, parts, bypass = edge_answer(graph, edge)
            low, high = sorted(graph.degree[v] for v in edge)
            rows.append(
                dict(
                    topology=name,
                    n=len(graph),
                    edge=edge_name(edge),
                    label=label,
                    d_low=low,
                    d_high=high,
                    components=parts,
                    bypass=bypass,
                )
            )
    return pd.DataFrame(rows)


def edge_swaps(queries):
    """One deterministic non-bridge partner per bridge, closest endpoint degrees first."""
    records = []
    for name, group in queries.groupby("topology", sort=False):
        negatives = list(group[group.label == 0].itertuples())
        if not negatives:
            continue
        for pos in group[group.label == 1].itertuples():

            def mismatch(neg):
                return abs(pos.d_low - neg.d_low) + abs(pos.d_high - neg.d_high)

            neg = min(negatives, key=lambda e: (mismatch(e), read_edge(e.edge)))
            records.append(
                dict(
                    topology=name,
                    n=pos.n,
                    pos_edge=pos.edge,
                    neg_edge=neg.edge,
                    degree_matched=mismatch(neg) == 0,
                    bypass=int(neg.bypass),
                )
            )
    return pd.DataFrame(records)
