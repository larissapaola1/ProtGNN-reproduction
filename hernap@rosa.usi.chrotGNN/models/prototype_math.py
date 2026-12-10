"""Prototype similarities and regularizers from equations (2)-(6)."""

import torch
import torch.nn.functional as F


def squared_distances(embeddings, prototypes):
    return (embeddings[:, None, :] - prototypes[None, :, :]).square().sum(dim=-1)


def similarity(distance_squared, epsilon=1e-4):
    # Algebraically identical to log((d + 1) / (d + epsilon)).
    return torch.log1p((1 - epsilon) / (distance_squared + epsilon))


def initialize_node_prototypes(model, embedding_dim, num_classes, prototypes_per_class):
    # before: only the GCN node classifier initialized class-specific prototypes.
    model.num_prototypes = num_classes * prototypes_per_class
    model.prototype_shape = (model.num_prototypes, embedding_dim)
    model.prototype_vectors = torch.nn.Parameter(torch.rand(model.prototype_shape))
    model.last_layer = torch.nn.Linear(model.num_prototypes, num_classes, bias=False)
    labels = torch.arange(num_classes).repeat_interleave(prototypes_per_class)
    identity = F.one_hot(labels, num_classes).to(model.prototype_vectors.dtype)
    model.register_buffer("prototype_class_identity", identity, persistent=False)
    with torch.no_grad():
        model.last_layer.weight.copy_(identity.T)  # after: initialize same-class connections to one


def prototype_costs(distances, labels, prototype_vectors, identity):
    same_class = identity[:, labels].T.bool()
    cluster = distances.masked_fill(~same_class, torch.inf).min(dim=1).values.mean()
    separation = -distances.masked_fill(same_class, torch.inf).min(dim=1).values.mean()

    classes = identity.size(1)
    unit_vectors = F.normalize(prototype_vectors.reshape(classes, -1, prototype_vectors.size(1)), dim=-1)
    cosine = unit_vectors @ unit_vectors.transpose(1, 2)
    diagonal = torch.eye(cosine.size(1), device=cosine.device, dtype=torch.bool)
    diversity = (cosine - 0.3).relu().masked_fill(diagonal, 0).sum()
    return cluster, separation, diversity
