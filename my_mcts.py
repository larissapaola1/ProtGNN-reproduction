"""Batched Monte Carlo search for prototype projection (equations 7-11)."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math

import networkx as nx
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import k_hop_subgraph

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
    def __init__(self, graph, target_node=None):
        self.graph = graph
        self.target_node = target_node
        self.root = tuple(range(graph.num_nodes))
        self.topology = nx.Graph()
        self.topology.add_nodes_from(self.root)
        self.topology.add_edges_from(graph.edge_index.T.tolist())
        # before: rejected disconnected molecules before prototype projection.
        if not self.root:
            raise ValueError("MCTS requires a nonempty input graph")
        self.component_roots = [
            tuple(sorted(component))
            for component in nx.connected_components(self.topology)
            if target_node is None or target_node in component
        ]  # after: node searches start from the component containing the target
        if target_node is not None:
            self.adjacency = {node: set(neighbors) for node, neighbors in self.topology.adj.items()}
        # Cache per input graph. The cache is released after its graph block.
        self.children = lru_cache(maxsize=None)(self._children)

    def _children(self, nodes):
        if self.target_node is not None:
            return self._node_children(nodes)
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

    def _node_children(self, nodes):
        # before: computed connectivity using a filtered NetworkX view for each deletion.
        retained = set(nodes)
        degrees = {node: len(self.adjacency[node] & retained) + (node in self.adjacency[node])
                   for node in nodes if node != self.target_node}
        order = sorted(
            degrees, key=lambda node: (-degrees[node] if mcts_args.high2low else degrees[node], node)
        )
        candidates = []
        for removed in order[:mcts_args.expand_atoms]:
            # after: find the same target component using cached adjacency sets.
            unvisited = retained - {removed, self.target_node}
            frontier = [self.target_node]
            while frontier and unvisited:
                neighbors = self.adjacency[frontier.pop()] & unvisited
                frontier.extend(neighbors)
                unvisited.difference_update(neighbors)
            child = tuple(sorted(retained - unvisited - {removed}))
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
def search_block(model, prototypes, graphs, prototype_ids, target_nodes=None):
    """Search a batch of graphs or target-node neighborhoods."""
    score_target_nodes = target_nodes is not None
    if target_nodes is None:
        target_nodes = [None] * len(graphs)
    trees = [GraphSearch(graph, target) for graph, target in zip(graphs, target_nodes, strict=True)]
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
            # before: scored only pooled embeddings for entire candidate graphs.
            if score_target_nodes:
                targets = [nodes.index(trees[g].target_node) for g, nodes in part]
                target_rows = batch.ptr[:-1] + torch.tensor(targets)
                node_embeddings = model(batch)[2]
                embeddings = node_embeddings[target_rows.to(node_embeddings.device)]
            else:
                embeddings = model(batch)[3]
            scores = similarity(squared_distances(embeddings, prototypes))  # after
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
def project_node_prototypes(data, model):
    """Project class prototypes onto the computation graphs of training nodes."""
    model.eval()
    vectors = model.model.prototype_vectors
    reference = vectors.detach().clone()
    prototype_classes = model.model.prototype_class_identity.argmax(dim=1).cpu().tolist()
    by_class = defaultdict(list)
    for pid, label in enumerate(prototype_classes):
        by_class[label].append(pid)

    features = data.x.cpu()
    edges = data.edge_index.cpu()
    labels = data.y.cpu()
    train_nodes = data.train_mask.cpu().nonzero(as_tuple=True)[0].tolist()
    best = {}
    for start in range(0, len(train_nodes), 24):
        centers = train_nodes[start:start + 24]
        graphs, targets, node_ids = [], [], []
        for center in centers:
            neighbors, neighborhood_edges, target, _ = k_hop_subgraph(
                center, model.model.num_gnn_layers, edges,
                relabel_nodes=True, num_nodes=data.num_nodes,
            )
            graphs.append(Data(x=features[neighbors], edge_index=neighborhood_edges))
            targets.append(target.item())
            node_ids.append(neighbors.tolist())
        ids = [by_class[labels[center].item()] for center in centers]
        for graph_no, pid, nodes, score, embedding in search_block(
            model, reference, graphs, ids, target_nodes=targets
        ):
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite node MCTS reward")
            if pid not in best or score > best[pid][0]:
                original_ids = [node_ids[graph_no][node] for node in nodes]
                best[pid] = (score, embedding.clone(), centers[graph_no], original_ids)

    if len(best) != len(vectors):
        raise ValueError("A prototype has no training node of its class")
    vectors.copy_(torch.stack([best[pid][1] for pid in range(len(vectors))]).to(vectors))
    return [
        {"prototype": pid, "class": label, "node_id": best[pid][2],
         "nodes": best[pid][3], "similarity": best[pid][0]}
        for pid, label in enumerate(prototype_classes)
    ]


@torch.no_grad()
def mcts(data, gnnNet, prototype):
    """Single-graph interface retained for the project's explanation scripts."""
    # before: returned the first result from the single search tree.
    candidates = search_block(gnnNet, prototype.reshape(1, -1), [data], [[0]])
    _, _, nodes, score, embedding = max(
        candidates, key=lambda candidate: (candidate[3], -len(candidate[2]))
    )  # after: select the highest-scoring connected result
    return list(nodes), score, embedding.reshape(1, -1).to(prototype)
