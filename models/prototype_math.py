"""Prototype similarities and regularizers from equations (2)-(6)."""

import torch
import torch.nn.functional as F


def squared_distances(embeddings, prototypes):
    return (embeddings[:, None, :] - prototypes[None, :, :]).square().sum(dim=-1)


def similarity(distance_squared, epsilon=1e-4):
    # Algebraically identical to log((d + 1) / (d + epsilon)).
    return torch.log1p((1 - epsilon) / (distance_squared + epsilon))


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
