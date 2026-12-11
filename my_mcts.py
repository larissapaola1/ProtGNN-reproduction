"""Batched Monte Carlo search for prototype projection (equations 7-11)."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import math
from itertools import chain

import networkx as nx
import numpy as np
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
        if not self.root or not nx.is_connected(self.topology):
            raise ValueError("MCTS requires a nonempty connected input graph")
        self.neighbors = [set(self.topology[node]) for node in self.root]
        # Cache per input graph. The cache is released after its graph block.
        self.children = lru_cache(maxsize=None)(self._children)

    def _children(self, nodes):
        active = set(nodes)
        direction = -1 if mcts_args.high2low else 1
        def rank(node):
            adjacent = self.neighbors[node]
            degree = len(adjacent & active) + (node in adjacent)
            return direction * degree, node
        order = sorted(nodes, key=rank)
        candidates = []
        for node in order[:mcts_args.expand_atoms]:
            remaining = active - {node}
            largest = ()
            while remaining:
                first = remaining.pop()
                stack = [first]
                component = [first]
                while stack:
                    new = remaining & self.neighbors[stack.pop()]
                    remaining.difference_update(new)
                    stack.extend(new)
                    component.extend(new)
                if len(component) > len(largest) or (
                    len(component) == len(largest) and min(component) < largest[0]
                ):
                    largest = tuple(sorted(component))
            child = largest
            if child not in candidates:
                candidates.append(child)
        return candidates

    def induced(self, nodes):
        if nodes == self.root:
            return Data(x=self.graph.x, edge_index=self.graph.edge_index)
        keep = torch.tensor(nodes, dtype=torch.long)
        return Data(x=self.graph.x, edge_index=self.graph.edge_index).subgraph(keep)


class ProjectionBatches:
    """Pack independent induced subgraphs together, retaining node and edge order."""

    def __init__(self, graphs, device):
        sizes = [g.num_nodes for g in graphs]
        self.offsets = np.cumsum([0, *sizes[:-1]], dtype=np.int64)
        self.max_nodes = max(sizes)
        self.features = torch.cat([g.x for g in graphs]).to(device)
        # Padding refers to a sentinel node which is never selected.
        self.edges = np.full((len(graphs), 2, max(g.num_edges for g in graphs)),
                             self.max_nodes, dtype=np.int64)
        for i, graph in enumerate(graphs):
            self.edges[i, :, :graph.num_edges] = graph.edge_index.detach().cpu().numpy()

    def batch(self, requests):
        graph_ids, nodes = zip(*requests)
        graph_ids = np.asarray(graph_ids, dtype=np.int64)
        sizes = np.fromiter(map(len, nodes), dtype=np.int64, count=len(nodes))
        ptr = np.empty(len(nodes) + 1, dtype=np.int64)
        ptr[0] = 0
        np.cumsum(sizes, out=ptr[1:])
        rows = np.arange(len(nodes), dtype=np.int64)
        owner = np.repeat(rows, sizes)
        selected = np.fromiter(chain.from_iterable(nodes), dtype=np.int64, count=int(ptr[-1]))
        source_nodes = self.offsets[graph_ids[owner]] + selected
        local = np.full((len(nodes), self.max_nodes + 1), -1, dtype=np.int64)
        local[owner, selected] = np.arange(len(selected))
        relabeled = local[rows[:, None, None], self.edges[graph_ids]]
        keep = (relabeled[:, 0] >= 0) & (relabeled[:, 1] >= 0)
        edge_index = np.ascontiguousarray(relabeled.transpose(1, 0, 2)[:, keep])
        device = self.features.device
        indices = torch.from_numpy(source_nodes).to(device)
        return Batch(x=self.features.index_select(0, indices),
                     edge_index=torch.from_numpy(edge_index).to(device),
                     batch=torch.from_numpy(owner).to(device), ptr=torch.from_numpy(ptr).to(device))


def search_tree(graph, rollout_count, exploration):
    """Request scores in groups so different trees can share encoder passes."""
    root = graph.root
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
    # Keep the sparse PyG path for graphs whose padded index arrays would be large.
    compact = max(g.num_nodes + 2 * g.num_edges for g in graphs) <= 2048
    packed = ProjectionBatches(graphs, prototypes.device) if compact else None
    pending = []
    cache = {}
    for graph_no, ids in enumerate(prototype_ids):
        for prototype_id in ids:
            job = search_tree(trees[graph_no], mcts_args.rollout, mcts_args.c_puct)
            pending.append((graph_no, prototype_id, job, next(job)))
    while pending:
        requested = dict.fromkeys((g, nodes) for g, _, _, requests in pending for nodes in requests
                                  if (g, nodes) not in cache)
        keys = list(requested)
        for start in range(0, len(keys), 256):
            part = keys[start:start + 256]
            batch = (packed.batch(part) if packed is not None
                     else Batch.from_data_list([trees[g].induced(nodes) for g, nodes in part]))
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
    def evaluate_block(graphs):
        ids = [by_class[int(graph.y)] for graph in graphs]
        return list(search_block(model, reference, graphs, ids))

    # Keep the original encoder batch shapes and tie-breaking order. Prepare two
    # independent searches at once while one of them is waiting for the GPU.
    workers = 2 if vectors.is_cuda else 1
    block_size = 24
    window = workers * block_size
    best = {}
    with (ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        for first in range(0, len(training_set), window):
            starts = range(first, min(first + window, len(training_set)), block_size)
            blocks = [[training_set[i] for i in range(s, min(s + block_size, len(training_set)))]
                      for s in starts]
            outputs = pool.map(evaluate_block, blocks) if pool else map(evaluate_block, blocks)
            for start, rows in zip(starts, outputs):
                for graph_no, pid, nodes, score, embedding in rows:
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
    _, _, nodes, score, embedding = next(search_block(gnnNet, prototype.reshape(1, -1), [data], [[0]]))
    return list(nodes), score, embedding.reshape(1, -1).to(prototype)
