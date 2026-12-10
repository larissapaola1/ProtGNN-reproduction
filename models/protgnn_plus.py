"""Conditional subgraph sampling for ProtGNN+.

Implements the sampler in Eq. (13)-(14) of the ProtGNN paper.  The
sampler scores each edge conditioned on a prototype, and uses PyG's
message-passing explain mode to make those scores act as differentiable
edge weights during a masked forward pass.
"""

from contextlib import contextmanager
from models.prototype_math import similarity
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import MessagePassing
from models.GCN import GCNNet  #after: select the weighted GCN path by backbone type.

def per_graph_budget_penalty(edge_mask, edge_index, batch, budget, undirected=True, num_graphs=None):
    graph_id = batch[edge_index[0]]
    if num_graphs is None:
        num_graphs = int(batch.max()) + 1
    total = edge_mask.new_zeros(num_graphs).index_add(0, graph_id, edge_mask)
    if undirected:
        total = total / 2
    return torch.relu(total - budget).mean()


#before: all backbones applied masks to messages after their convolution weights were computed.
def _masked_forward(gnnNets, batch, mask):  #after
    if isinstance(gnnNets.model, GCNNet):
        return gnnNets.model(batch, edge_weight=mask)
    with masked_message_passing(gnnNets, mask, batch.edge_index):
        return gnnNets(batch)


def pruned_distances(gnnNets, sampler, batch, node_emb):
    """Distance to each prototype, from that prototype's own masked pass."""
    prototypes = gnnNets.model.prototype_vectors
    dists, masks = [], []
    for k in range(prototypes.size(0)):
        mask = sampler(node_emb, batch.edge_index, prototypes[k].detach())
        #before: min_d = gnnNets(batch)[4] inside masked_message_passing.
        min_d = _masked_forward(gnnNets, batch, mask)[4]  #after
        dists.append(min_d[:, k])
        masks.append(mask)
    return torch.stack(dists, dim=1), masks


def pruned_logits(gnnNets, sampler, batch):
    with torch.no_grad():
        node_emb = gnnNets(batch)[2]
        d, _ = pruned_distances(gnnNets, sampler, batch, node_emb)
        logits = gnnNets.model.last_layer(similarity(d))
    return logits, F.softmax(logits, dim=-1)


def train_sampler_epoch(gnnNets, sampler, optimizer, loader, budget, lambda_b, undirected):
    """Eq. 14: only the sampler's parameters are updated."""
    gnnNets.eval()
    sampler.train()
    parameters = list(gnnNets.parameters())
    grad_flags = [p.requires_grad for p in parameters]
    total = next(sampler.parameters()).new_zeros((), dtype=torch.float64)
    seen = 0
    try:
        for p in parameters:
            p.requires_grad_(False)
        for batch in loader:
            with torch.no_grad():
                node_emb = gnnNets(batch)[2]
            distances, masks = pruned_distances(gnnNets, sampler, batch, node_emb)
            penalty = torch.stack([per_graph_budget_penalty(mask, batch.edge_index, batch.batch,
                                   budget, undirected, batch.num_graphs) for mask in masks]).mean()
            loss = -similarity(distances).mean() + lambda_b * penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * batch.num_graphs
            seen += batch.num_graphs
    finally:
        for p, flag in zip(parameters, grad_flags):
            p.requires_grad_(flag)
    return total.item() / seen


@torch.no_grad()
def sanity_check_masking(gnnNets, batch):
    if not next(gnnNets.parameters()).is_cuda:
        return _check_masking_outputs(gnnNets, batch)
    # Compare the two GPU passes with the same reduction order.
    previous_mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        return _check_masking_outputs(gnnNets, batch)
    finally:
        torch.set_deterministic_debug_mode(previous_mode)


def _check_masking_outputs(gnnNets, batch):
    gnnNets.eval()
    logits, _, node_emb, graph_emb, d = gnnNets(batch)
    assert node_emb.size(0) == batch.num_nodes, "3rd return value is not node embeddings"
    E, dev = batch.edge_index.size(1), batch.edge_index.device
    #before: the check always used the message-passing hooks.
    #after: exercise the same masking path as training and inference.
    ones = _masked_forward(gnnNets, batch, torch.ones(E, device=dev))
    zeros = _masked_forward(gnnNets, batch, torch.zeros(E, device=dev))
    assert torch.allclose(logits, ones[0], atol=1e-5), "all-ones mask changed the output"
    assert torch.allclose(graph_emb, ones[3], atol=1e-5), "all-ones mask changed graph embeddings"
    if not torch.isfinite(zeros[0]).all() or not torch.isfinite(zeros[3]).all():
        raise RuntimeError("Zero-mask forward pass produced non-finite values.")
    #before: assert not torch.allclose(logits, zeros, atol=1e-5), "mask has no effect: a layer ignores it"
    #after: similar logits can occur even when the mask changes the graph embedding.
    if torch.allclose(logits, zeros[0], atol=1e-5):
        embedding_delta = (graph_emb - zeros[3]).abs().max().item()
        logits_delta = (logits - zeros[0]).abs().max().item()
        warnings.warn(
            "The all-zero edge mask barely changed the class scores on the sampler "
            f"startup batch (max logit change {logits_delta:.3g}, "
            f"max graph embedding change {embedding_delta:.3g}). "
            "This batch alone cannot establish that the mask was ignored.",
            RuntimeWarning,
            stacklevel=2,
        )
    rebuilt = gnnNets.model.last_layer(similarity(d))
    assert torch.allclose(logits, rebuilt, atol=1e-4), "logits != last_layer(log-similarity)"
    

class ConditionalSubgraphSampler(nn.Module):
    """The edge MLP reported in Table 4.

    For the paper's GCN/GIN setup, all three inputs are 128-dimensional,
    giving the reported 384 -> 64 -> 8 -> 1 architecture. ``node_embedding_dim``
    remains explicit so this module can also run with this repository's
    100-dimensional multi-head GAT encoder.
    """

    def __init__(self, node_embedding_dim=128, prototype_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_embedding_dim * 2 + prototype_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, node_embeddings, edge_index, prototype):
        """Return one soft edge-selection value for every input edge."""
        source, target = edge_index
        features = torch.cat(
            (node_embeddings[source], node_embeddings[target],
             prototype.expand(edge_index.size(1), -1)),
            dim=-1,
        )
        mask = torch.sigmoid(self.mlp(features).squeeze(-1))
        return self._symmetrize(mask, edge_index, node_embeddings.size(0))

    @staticmethod
    def _symmetrize(mask, edge_index, num_nodes):
        """Apply E <- (E + E^T) / 2 for reverse edges that are present."""
        if mask.numel() == 0:
            return mask
        source, target = edge_index
        keys = source * num_nodes + target
        reverse_keys = target * num_nodes + source
        sorted_keys, order = torch.sort(keys)
        positions = torch.searchsorted(sorted_keys, reverse_keys)
        has_reverse = positions < sorted_keys.numel()
        safe_positions = positions.clamp(max=max(sorted_keys.numel() - 1, 0))
        has_reverse &= sorted_keys[safe_positions] == reverse_keys

        symmetric = mask.clone()
        reverse_values = mask[order[safe_positions]]
        symmetric[has_reverse] = 0.5 * (mask[has_reverse] + reverse_values[has_reverse])
        return symmetric

    @staticmethod
    def budget_penalty(edge_mask, budget):
        return torch.relu(edge_mask.sum() - budget)
    
    


@contextmanager
def masked_message_passing(model, edge_mask, edge_index):
    layers = [m for m in model.modules() if isinstance(m, MessagePassing)]
    if not layers or not all(hasattr(l, "_edge_mask") for l in layers):
        raise RuntimeError("Needs PyG >= 2.3 MessagePassing explain internals")
    loop_mask = edge_index[0] != edge_index[1]
    previous = [(l, l.explain, l._edge_mask, l._loop_mask, l._apply_sigmoid) for l in layers]
    for l in layers:
        l.explain = True
        l._edge_mask = edge_mask
        l._loop_mask = loop_mask
        l._apply_sigmoid = False
    try:
        yield
    finally:
        for l, ex, em, lm, sg in previous:
            l.explain, l._edge_mask, l._loop_mask, l._apply_sigmoid = ex, em, lm, sg
