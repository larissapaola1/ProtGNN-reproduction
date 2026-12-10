from models.prototype_math import (
    initialize_node_prototypes,
    similarity as prototype_similarity,
    squared_distances,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import GATConv
from torch_geometric.nn.glob import global_mean_pool, global_add_pool, global_max_pool


def get_readout_layers(readout):
    readout_func_dict = {
        "mean": global_mean_pool,
        "sum": global_add_pool,
        "max": global_max_pool
    }
    readout_func_dict = {k.lower(): v for k, v in readout_func_dict.items()}
    ret_readout = []
    for k, v in readout_func_dict.items():
        if k in readout.lower():
            ret_readout.append(v)
    return ret_readout


# GAT
class GATNet(nn.Module):
    def __init__(self, input_dim, output_dim, model_args):
        super(GATNet, self).__init__()
        self.latent_dim = model_args.latent_dim
        self.mlp_hidden = model_args.mlp_hidden
        self.emb_normlize = model_args.emb_normlize
        self.device = model_args.device
        self.num_gnn_layers = model_args.num_gat_layer
        self.num_mlp_layers = len(self.mlp_hidden) + 1
        # before: all GAT variants used the configured 10 heads of width 10.
        use_protgnn_plus = model_args.enable_prot and getattr(model_args, "enable_prot_plus", False)
        gat_heads = 8 if use_protgnn_plus else model_args.gat_heads
        gat_hidden = 16 if use_protgnn_plus else model_args.gat_hidden
        gat_concat = use_protgnn_plus or model_args.gat_concate
        self.dense_dim = gat_hidden * gat_heads  # after: 128 for ProtGNN+
        self.readout_layers = get_readout_layers(model_args.readout)

        self.gnn_layers = nn.ModuleList()
        self.gnn_layers.append(GATConv(input_dim, gat_hidden, heads=gat_heads,
                                       dropout=model_args.gat_dropout, concat=gat_concat))
        for i in range(1, self.num_gnn_layers):
            self.gnn_layers.append(GATConv(self.dense_dim, gat_hidden, heads=gat_heads,
                                           dropout=model_args.gat_dropout, concat=gat_concat))
        self.gnn_non_linear = nn.ReLU()

        self.mlps = nn.ModuleList()
        if self.num_mlp_layers > 1:
            self.mlps.append(nn.Linear(self.dense_dim * len(self.readout_layers),
                                       model_args.mlp_hidden[0]))
            for i in range(1, self.num_mlp_layers-1):
                self.mlps.append(nn.Linear(self.mlp_hidden[i-1], self.mlp_hidden[1]))
            self.mlps.append(nn.Linear(self.mlp_hidden[-1], output_dim))
        else:
            self.mlps.append(nn.Linear(self.dense_dim * len(self.readout_layers),
                                       output_dim))
        self.dropout = nn.Dropout(model_args.dropout)
        self.Softmax = nn.Softmax(dim=-1)
        self.mlp_non_linear = nn.ELU()

        # prototype layers
        self.enable_prot = model_args.enable_prot
        self.epsilon = 1e-4
        # before: all graph-classification prototypes were 100-dimensional.
        prototype_dim = self.dense_dim if use_protgnn_plus else 100
        self.prototype_shape = (output_dim * model_args.num_prototypes_per_class, prototype_dim)  # after
        self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape),
                                              requires_grad=True)
        self.num_prototypes = self.prototype_shape[0]
        self.last_layer = nn.Linear(self.num_prototypes, output_dim,
                                    bias=False)  # do not use bias
        assert (self.num_prototypes % output_dim == 0)
        # a onehot indication matrix for each prototype's class identity
        self.register_buffer(
            "prototype_class_identity",
            torch.zeros(self.num_prototypes, output_dim),
            persistent=False,
        )
        for j in range(self.num_prototypes):
            self.prototype_class_identity[j, j // model_args.num_prototypes_per_class] = 1
        # initialize the last layer
        self.set_last_layer_incorrect_connection(incorrect_strength=0.0)

    def set_last_layer_incorrect_connection(self, incorrect_strength):
        '''
        the incorrect strength will be actual strength if -0.5 then input -0.5
        '''
        positive_one_weights_locations = torch.t(self.prototype_class_identity)
        negative_one_weights_locations = 1 - positive_one_weights_locations

        correct_class_connection = 1
        incorrect_class_connection = incorrect_strength
        self.last_layer.weight.data.copy_(
            correct_class_connection * positive_one_weights_locations
            + incorrect_class_connection * negative_one_weights_locations)

    def prototype_distances(self, x):
        distance = squared_distances(x, self.prototype_vectors)
        similarity = prototype_similarity(distance, self.epsilon)
        return similarity, distance

    def prototype_subgraph_distances(self, x, prototype):
        distance = torch.norm(x - prototype, p=2, dim=1, keepdim=True) ** 2
        similarity = prototype_similarity(distance, self.epsilon)
        return similarity, distance

    def forward(self, data, protgnn_plus=False, similarity=None):
        if protgnn_plus:
            logits = self.last_layer(similarity)
            probs = self.Softmax(logits)
            return logits, probs, None, None, None

        x, edge_index, batch = data.x, data.edge_index, data.batch
        for i in range(self.num_gnn_layers):
            x = self.gnn_layers[i](x, edge_index)
            if self.emb_normlize:
                x = F.normalize(x, p=2, dim=-1)
            x = self.gnn_non_linear(x)

        node_emb = x
        pooled = []
        for readout in self.readout_layers:
            pooled.append(readout(x, batch))
        x = torch.cat(pooled, dim=-1)
        graph_emb = x

        if self.enable_prot:
            prototype_activations, min_distances = self.prototype_distances(x)
            logits = self.last_layer(prototype_activations)
            probs = self.Softmax(logits)
            return logits, probs, node_emb, graph_emb, min_distances
        else:
            for i in range(self.num_mlp_layers - 1):
                x = self.mlps[i](x)
                x = self.mlp_non_linear(x)
                x = self.dropout(x)

            logits = self.mlps[-1](x)
            probs = self.Softmax(logits)
            return logits, probs, node_emb, graph_emb, []


# GAT node classification
class GATNet_NC(nn.Module):
    def __init__(self, input_dim, output_dim, model_args):
        super(GATNet_NC, self).__init__()
        self.latent_dim = model_args.latent_dim
        self.mlp_hidden = model_args.mlp_hidden
        self.emb_normlize = model_args.emb_normlize
        self.device = model_args.device
        self.num_gnn_layers = model_args.num_gat_layer
        self.num_mlp_layers = len(self.mlp_hidden) + 1
        # before: always assumed the attention heads were concatenated.
        heads_width = model_args.gat_heads if model_args.gat_concate else 1
        self.dense_dim = model_args.gat_hidden * heads_width  # after
        self.readout_layers = get_readout_layers(model_args.readout)

        self.gnn_layers = nn.ModuleList()
        self.gnn_layers.append(GATConv(input_dim, model_args.gat_hidden, heads=model_args.gat_heads,
                                       dropout=model_args.gat_dropout, concat=model_args.gat_concate))
        for i in range(1, self.num_gnn_layers):
            self.gnn_layers.append(GATConv(self.dense_dim, model_args.gat_hidden, heads=model_args.gat_heads,
                                           dropout=model_args.gat_dropout, concat=model_args.gat_concate))
        # before: every node prediction used a linear classifier.
        self.enable_prot = model_args.enable_prot
        if self.enable_prot:
            initialize_node_prototypes(
                self, self.dense_dim, output_dim, model_args.num_prototypes_per_class
            )  # after: use class-specific prototype vectors for ProtGNN
        else:
            self.gnn_layers.append(nn.Linear(self.dense_dim, output_dim))
        self.gnn_non_linear = nn.ReLU()
        self.Softmax = nn.Softmax(dim=-1)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for i in range(self.num_gnn_layers):
            x = self.gnn_layers[i](x, edge_index)
            if self.emb_normlize:
                x = F.normalize(x, p=2, dim=-1)
            x = self.gnn_non_linear(x)

        emb = x
        # before: computed logits directly from the node embedding.
        if self.enable_prot:
            distances = squared_distances(emb, self.prototype_vectors)
            logits = self.last_layer(prototype_similarity(distances))
            return logits, self.Softmax(logits), emb, distances  # after
        logits = self.gnn_layers[-1](x)
        probs = self.Softmax(logits)
        return logits, probs, emb


if __name__ == "__main__":
    from Configures import model_args
    model = GATNet(7, 2, model_args)
    pass