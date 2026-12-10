"""Batched Monte Carlo search for prototype projection (equations 7-11)."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math

import networkx as nx
import torch
from torch_geometric.data import Batch, Data

from Configures import mcts_args
from models.prototype_math import similarity, squared_distances


@dataclass
class Action:
    nodes: tuple
    visits: int = 0
    total: float = 0.0

    def priority(self, reward, total_visits, exploration):
        mean = self.total / self.visits if self.visits else 0.0
        return mean + exploration * reward * math.sqrt(total_visits) / (1 + self.visits)


class GraphSearch:
    def __init__(self, graph):
        self.graph = graph
        self.root = tuple(range(graph.num_nodes))
        self.topology = nx.Graph()
        self.topology.add_nodes_from(self.root)
        self.topology.add_edges_from(graph.edge_index.T.tolist())
        # before: rejected disconnected molecules before prototype projection.
        if not self.root:
            raise ValueError("MCTS requires a nonempty input graph")
        self.component_roots = [
            tuple(sorted(component)) for component in nx.connected_components(self.topology)
        ]  # after: search from each connected component
        # Cache per input graph. The cache is released after its graph block.
        self.children = lru_cache(maxsize=None)(self._children)

    def _children(self, nodes):
        subgraph = self.topology.subgraph(nodes)
        order = sorted(subgraph.degree, key=lambda pair: (pair[1], pair[0]))
        if mcts_args.high2low:
            order = sorted(order, key=lambda pair: -pair[1])
        candidates = []
        for node, _ in order[:mcts_args.expand_atoms]:
            remaining = subgraph.subgraph(set(nodes) - {node})
            components = nx.connected_components(remaining)
            largest = min(components, key=lambda part: (-len(part), min(part)))
            child = tuple(sorted(largest))
            if child not in candidates:
                candidates.append(child)
        return candidates

    def induced(self, nodes):
        if nodes == self.root:
            return Data(x=self.graph.x, edge_index=self.graph.edge_index)
        keep = torch.tensor(nodes, dtype=torch.long)
        return Data(x=self.graph.x, edge_index=self.graph.edge_index).subgraph(keep)


def search_tree(graph, root, rollout_count, exploration):
    """Request scores in groups so different trees can share encoder passes."""
    scores = {root: (yield [root])[0]}
    actions = {}
    for _ in range(rollout_count):
        current = root
        path = []
        while len(current) > mcts_args.min_atoms:
            if current not in actions:
                children = graph.children(current)
                missing = [child for child in children if child not in scores]
                if missing:
                    scores.update(zip(missing, (yield missing)))
                actions[current] = [Action(child) for child in children]
            choices = actions[current]
            total = sum(action.visits for action in choices)
            choice = max(choices, key=lambda a: (a.priority(scores[a.nodes], total, exploration), scores[a.nodes]))
            path.append(choice)
            current = choice.nodes
        reward = scores[current]
        for action in path:
            action.visits += 1
            action.total += reward
    return max(scores, key=lambda nodes: (scores[nodes], -len(nodes)))


@torch.no_grad()
def search_block(model, prototypes, graphs, prototype_ids):
    """Search every eligible graph and prototype in this block, caching shared subgraphs."""
    trees = [GraphSearch(graph) for graph in graphs]
    pending = []
    cache = {}
    for graph_no, ids in enumerate(prototype_ids):
        for prototype_id in ids:
            # before: started one search for the entire molecule.
            tree = trees[graph_no]
            for root in tree.component_roots:
                job = search_tree(tree, root, mcts_args.rollout, mcts_args.c_puct)
                pending.append((graph_no, prototype_id, job, next(job)))  # after
    while pending:
        requested = dict.fromkeys((g, nodes) for g, _, _, requests in pending for nodes in requests
                                  if (g, nodes) not in cache)
        keys = list(requested)
        for start in range(0, len(keys), 256):
            part = keys[start:start + 256]
            batch = Batch.from_data_list([trees[g].induced(nodes) for g, nodes in part])
            embeddings = model(batch)[3]
            scores = similarity(squared_distances(embeddings, prototypes))
            embeddings = embeddings.cpu()
            cache.update((key, (values, embedding)) for key, values, embedding
                         in zip(part, scores.cpu().tolist(), embeddings.unbind()))
        next_pending = []
        for graph_no, pid, job, requests in pending:
            try:
                values = [cache[graph_no, nodes][0][pid] for nodes in requests]
                more = job.send(values)
                next_pending.append((graph_no, pid, job, more))
            except StopIteration as finished:
                nodes = finished.value
                values, embedding = cache[graph_no, nodes]
                yield graph_no, pid, nodes, values[pid], embedding
        pending = next_pending


@torch.no_grad()
def project_prototypes(training_set, model):
    """Eq. (7) searches training graphs of the matching class using a frozen encoder."""
    model.eval()
    vectors = model.model.prototype_vectors
    reference = vectors.detach().clone()
    class_ids = model.model.prototype_class_identity.argmax(dim=1).cpu().tolist()
    by_class = defaultdict(list)
    for pid, label in enumerate(class_ids):
        by_class[label].append(pid)
    best = {}
    for start in range(0, len(training_set), 24):
        graphs = [training_set[i] for i in range(start, min(start + 24, len(training_set)))]
        ids = [by_class[int(graph.y)] for graph in graphs]
        for graph_no, pid, nodes, score, embedding in search_block(model, reference, graphs, ids):
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite MCTS reward")
            if pid not in best or score > best[pid][0]:
                row_id = int(training_set.indices[start + graph_no])
                best[pid] = (score, embedding.clone(), row_id, nodes)
        if start and start % 4800 == 0:
            print(f"Projection searched {start}/{len(training_set)} training graphs", flush=True)
    if len(best) != len(vectors):
        raise ValueError("A prototype has no training graph of its class")
    vectors.copy_(torch.stack([best[i][1] for i in range(len(vectors))]).to(vectors))
    return [{"prototype": i, "class": class_ids[i], "graph_id": best[i][2],
             "nodes": list(best[i][3]), "similarity": best[i][0]} for i in range(len(vectors))]


@torch.no_grad()
def mcts(data, gnnNet, prototype):
    """Single-graph interface retained for the project's explanation scripts."""
    # before: returned the first result from the single search tree.
    candidates = search_block(gnnNet, prototype.reshape(1, -1), [data], [[0]])
    _, _, nodes, score, embedding = max(
        candidates, key=lambda candidate: (candidate[3], -len(candidate[2]))
    )  # after: select the highest-scoring connected result
    return list(nodes), score, embedding.reshape(1, -1).to(prototype)
