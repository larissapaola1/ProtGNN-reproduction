import os
import random
import time
import math
import sys
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
import shutil
import numpy as np
import torch.nn as nn
from torch.optim import Adam
from torch_geometric.data import Data, Batch
from torch_geometric.nn import MessagePassing
from models import GnnNets, GnnNets_NC
from load_dataset import get_dataset, get_dataloader
from Configures import data_args, train_args, model_args
from my_mcts import mcts, project_node_prototypes, project_prototypes
from models.prototype_math import prototype_costs, similarity as stable_similarity
from tqdm import tqdm
from models.protgnn_plus import (ConditionalSubgraphSampler, train_sampler_epoch, ##change: add protgnn+
                                pruned_logits, sanity_check_masking)              ##change: add protgnn+

def warm_only(model):
    for p in model.model.gnn_layers.parameters():
        p.requires_grad = True
    model.model.prototype_vectors.requires_grad = True
    for p in model.model.last_layer.parameters():
        p.requires_grad = False


def joint(model):
    for p in model.model.gnn_layers.parameters():
        p.requires_grad = True
    model.model.prototype_vectors.requires_grad = True
    for p in model.model.last_layer.parameters():
        p.requires_grad = True


def append_record(info):
    f = open('./log/hyper_search', 'a')
    f.write(info)
    f.write('\n')
    f.close()


def concrete_sample(log_alpha, beta=1.0, training=True):
    r""" Sample from the instantiation of concrete distribution when training
    \epsilon \sim  U(0,1), \hat{e}_{ij} = \sigma (\frac{\log \epsilon-\log (1-\epsilon)+\omega_{i j}}{\tau})
    """
    if training:
        random_noise = torch.rand(log_alpha.shape)
        random_noise = torch.log(random_noise) - torch.log(1.0 - random_noise)
        gate_inputs = (random_noise.to(log_alpha.device) + log_alpha) / beta
        gate_inputs = gate_inputs.sigmoid()
    else:
        gate_inputs = log_alpha.sigmoid()

    return gate_inputs


def edge_mask(inputs, training=None):
    x, embed, edge_index, prot, tmp = inputs
    nodesize = embed.shape[0]
    feature_dim = embed.shape[1]
    f1 = embed.unsqueeze(1).repeat(1, nodesize, 1).reshape(-1, feature_dim)
    f2 = embed.unsqueeze(0).repeat(nodesize, 1, 1).reshape(-1, feature_dim)
    f3 = prot.unsqueeze(0).repeat(nodesize*nodesize, 1)
    # using the node embedding to calculate the edge weight
    f12self = torch.cat([f1, f2, f3], dim=-1)
    h = f12self.to(model_args.device)
    for elayer in elayers:
        h = elayer(h)
    values = h.reshape(-1)
    values = concrete_sample(values, beta=tmp, training=training)
    mask_sigmoid = values.reshape(nodesize, nodesize)

    sym_mask = (mask_sigmoid + mask_sigmoid.transpose(0, 1)) / 2
    edge_mask = sym_mask[edge_index[0], edge_index[1]]

    return edge_mask


def clear_masks(model):
    """ clear the edge weights to None """
    for module in model.modules():
        if isinstance(module, MessagePassing):
            module.__explain__ = False
            module.__edge_mask__ = None


def set_masks(model, edgemask):
    for module in model.modules():
        if isinstance(module, MessagePassing):
            module.__explain__ = True
            module.__edge_mask__ = edgemask


def prototype_subgraph_similarity(x, prototype):
    distance = torch.norm(x - prototype, p=2, dim=1, keepdim=True) ** 2
    similarity = stable_similarity(distance)
    return distance, similarity


elayers = nn.ModuleList()
elayers.append(nn.Sequential(nn.Linear(128 * 3, 64), nn.ReLU()))
elayers.append(nn.Sequential(nn.Linear(64, 8), nn.ReLU()))
elayers.append(nn.Linear(8, 1))
elayers.to(model_args.device)


def train_graph_epoch(model, loader, optimizer, clst, sep):
    model.train()
    totals = torch.zeros(3, dtype=torch.float64, device=model.device)
    seen = 0
    for batch in loader:
        logits, _, _, _, distances = model(batch)
        loss = F.cross_entropy(logits, batch.y)
        diversity = loss.new_zeros(())
        if model_args.enable_prot:
            cluster, separation, diversity = prototype_costs(
                distances, batch.y, model.model.prototype_vectors, model.model.prototype_class_identity)
            loss = loss + clst * cluster + sep * separation + 0.01 * diversity
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        n = batch.y.numel()
        totals += torch.stack((loss.detach() * n, diversity.detach() * n, (logits.argmax(1) == batch.y).sum()))
        seen += n
    loss, diversity, acc = (totals / seen).tolist()
    if not all(math.isfinite(x) for x in (loss, diversity, acc)):
        raise FloatingPointError("Nonfinite training statistic")
    return loss, diversity, acc


@torch.no_grad()
def graph_scores(model, loader, sampler=None):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=model.device)
    seen = 0
    for batch in loader:
        if sampler is None:
            logits = model(batch)[0]
        else:
            logits, _ = pruned_logits(model, sampler, batch)
        loss = F.cross_entropy(logits, batch.y, reduction="sum")
        predicted = logits.argmax(1)
        ties = (logits == logits.max(dim=1, keepdim=True).values).sum(dim=1).gt(1).sum()
        totals += torch.stack((loss, predicted.eq(batch.y).sum(), ties))
        seen += batch.y.numel()
    loss, correct, ties = totals.tolist()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    return {"loss": loss / seen, "acc": correct / seen, "correct": int(correct),
            "tied_logits": int(ties), "graphs": seen}


def train_GC(clst, sep, recovery=None, run_id=None, segment_start=None, elapsed_before=0.0, *, development=None):
    """Fit and select on validation. An explicit development set leaves testing to the caller."""
    from experiment_recovery import atomic_save, cpu_weights, restore_rng, rng_state, write_json
    folder = Path(train_args.save_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if development is None:
        dataset = get_dataset(data_args.dataset_dir, data_args.dataset_name, task=data_args.task)
        loaders = get_dataloader(dataset, train_args.batch_size, data_split_ratio=data_args.data_split_ratio,
                                 seed=data_args.seed)
    else:
        dataset, loaders, model = development
        if set(loaders) != {"train", "eval"} or any(loader.dataset.dataset is not dataset for loader in loaders.values()):
            raise ValueError("Explicit development loaders must index the shared training and validation data")
    split_ids = {role: np.asarray(loader.dataset.indices, dtype=np.int64) for role, loader in loaders.items()}
    if not np.array_equal(np.sort(np.concatenate(list(split_ids.values()))), np.arange(len(dataset))):
        raise ValueError("The split must partition the dataset exactly once")
    np.savez_compressed(folder / "split_indices.npz", **split_ids)
    print(f"Loaded {len(dataset)} graphs. Split sizes: { {k: len(v) for k,v in split_ids.items()} }", flush=True)
    if development is None:
        model = GnnNets(dataset.num_node_features, int(dataset.num_classes), model_args)
    model.to_device()
    history = []
    optimizer = Adam(model.parameters(), lr=train_args.learning_rate, weight_decay=train_args.weight_decay)
    plus = model_args.enable_prot and model_args.enable_prot_plus
    if plus and train_args.max_epochs <= train_args.sampling_epochs:
        raise ValueError("ProtGNN+ needs epochs after the sampler warm-up")
    sampler = sampler_opt = None
    if plus:
        dim = model.model.prototype_vectors.size(1)
        sampler = ConditionalSubgraphSampler(dim, dim).to(model.device)
        sampler_opt = torch.optim.SGD(sampler.parameters(), lr=train_args.sampler_lr)
    best = None
    stale = 0
    completed = 0
    if recovery:
        model.load_state_dict(recovery["net"])
        optimizer.load_state_dict(recovery["optimizer"])
        if plus:
            sampler.load_state_dict(recovery["sampler"])
            sampler_opt.load_state_dict(recovery["sampler_optimizer"])
        best, stale, completed = recovery["best"], recovery["stale"], recovery["epoch"]
        restore_rng(recovery["rng"])
    segment_start = segment_start if segment_start is not None else time.perf_counter()
    for epoch in range(completed + 1, train_args.max_epochs + 1):
        if train_args.early_stopping is not None and best is not None and stale >= train_args.early_stopping:
            break
        loss, diversity, acc = train_graph_epoch(model, loaders["train"], optimizer, clst, sep)
        if model_args.enable_prot and epoch > train_args.proj_epochs and epoch % train_args.projection_period == 0:
            projected = project_prototypes(loaders["train"].dataset, model)
            write_json(folder / f"projection_{epoch}.json", projected)
        active = plus and epoch > train_args.sampling_epochs
        if active:
            if epoch == train_args.sampling_epochs + 1:
                # A fixed training batch checks masking without advancing the shuffled loader.
                check = Batch.from_data_list([loaders["train"].dataset[i] for i in range(train_args.batch_size)])
                sanity_check_masking(model, check)
            sampler_loss = train_sampler_epoch(model, sampler, sampler_opt, loaders["train"],
                                               model_args.budget, model_args.lambda_b, model_args.budget_undirected)
            if not math.isfinite(sampler_loss):
                raise FloatingPointError("Nonfinite sampler loss")
            print(f"Sampler Epoch:{epoch} | Loss: {sampler_loss:.9g}")
        val = graph_scores(model, loaders["eval"], sampler if active else None)
        print(f"Train Epoch:{epoch} | Loss: {loss:.8g} | Div: {diversity:.5g} | Acc: {acc:.6f}")
        print(f"Eval Epoch: {epoch} | Loss: {val['loss']:.8g} | Acc: {val['acc']:.6f} | Ties: {val['tied_logits']}", flush=True)
        if development is not None:
            history.append(dict(epoch=epoch, train_objective=loss, diversity=diversity, train_acc=acc,
                                val_ce=val["loss"], val_acc=val["acc"]))
        eligible = not plus or active
        if eligible and (best is None or val["acc"] > best["acc"]):
            best = {"epoch": epoch, "acc": val["acc"], "net": cpu_weights(model),
                    "sampler": cpu_weights(sampler) if active else None}
            stale = 0
            atomic_save(folder / f"{model_args.model_name}_best.pth", best)
        elif eligible:
            stale += 1
        weights = {"epoch": epoch, "acc": val["acc"], "net": model.state_dict(),
                   "sampler": sampler.state_dict() if plus else None}
        if epoch == 1 or epoch % train_args.save_epoch == 0:
            atomic_save(folder / f"{model_args.model_name}_latest.pth", weights)
        sys.stdout.flush()
        atomic_save(folder / "recovery.pth", {
            **weights, "run_id": run_id, "optimizer": optimizer.state_dict(),
            "sampler_optimizer": sampler_opt.state_dict() if plus else None, "rng": rng_state(),
            "best": best, "stale": stale, "log_offset": (folder / "train.log").stat().st_size,
            "elapsed_seconds": elapsed_before + time.perf_counter() - segment_start})
        completed = epoch
        if (folder / "PAUSE_AFTER_EPOCH").exists():
            raise SystemExit("Paused at a completed checkpoint")
    if best is None:
        raise RuntimeError("No validation checkpoint from the target phase")
    atomic_save(folder / f"{model_args.model_name}_best.pth", best)
    model.load_state_dict(best["net"])
    if plus:
        sampler.load_state_dict(best["sampler"])
    if development is not None:
        return {"best_epoch": best["epoch"], "validation_acc": best["acc"], "history": history}
    test = graph_scores(model, loaders["test"], sampler if plus else None)
    print(f"Best validation epoch: {best['epoch']}, test: {test['correct']}/{test['graphs']} = {test['acc']:.6f}")
    return {"test_acc": test["acc"], "test_loss": test["loss"], "test": test, "best_epoch": best["epoch"],
            "validation_acc": best["acc"], "completed_epochs": completed}



def evaluate_GC(eval_dataloader, gnnNets, criterion, sampler=None):         #addition for protgnn+
    acc = []
    loss_list = []
    gnnNets.eval()
    with torch.no_grad():
        for batch in eval_dataloader:
            if sampler is None: #addition for protgnn+                      #addition for protgnn+
                logits, probs, _, _, _ = gnnNets(batch)                     #addition for protgnn+
            else:                                                           #addition for protgnn+
                logits, probs = pruned_logits(gnnNets, sampler, batch)      #addition for protgnn+
            loss = criterion(logits, batch.y)

            ## record
            _, prediction = torch.max(logits, -1)
            loss_list.append(loss.item())
            acc.append(prediction.eq(batch.y).cpu().numpy())

        eval_state = {'loss': np.average(loss_list),
                      'acc': np.concatenate(acc, axis=0).mean()}

    return eval_state


def test_GC(test_dataloader, gnnNets, criterion, sampler=None):             ##update: change for protgnn+
    acc = []
    loss_list = []
    pred_probs = []
    predictions = []
    gnnNets.eval()
    with torch.no_grad():
        for batch in test_dataloader:
            if sampler is None:                                             ##update: change for protgnn+
                logits, probs, _, _, _ = gnnNets(batch)                     ##update: change for protgnn+
            else:                                                           ##update: change for protgnn+
                logits, probs = pruned_logits(gnnNets, sampler, batch)      ##update: change for protgnn+
            loss = criterion(logits, batch.y)

            # record
            _, prediction = torch.max(logits, -1)
            loss_list.append(loss.item())
            acc.append(prediction.eq(batch.y).cpu().numpy())
            predictions.append(prediction)
            pred_probs.append(probs)

    test_state = {'loss': np.average(loss_list),
                  'acc': np.average(np.concatenate(acc, axis=0).mean())}

    pred_probs = torch.cat(pred_probs, dim=0).cpu().detach().numpy()
    predictions = torch.cat(predictions, dim=0).cpu().detach().numpy()
    return test_state, pred_probs, predictions


def predict_GC(test_dataloader, gnnNets):
    """
    return: pred_probs --  np.array : the probability of the graph class
            predictions -- np.array : the prediction class for each graph
    """
    pred_probs = []
    predictions = []
    gnnNets.eval()
    with torch.no_grad():
        for batch in test_dataloader:
            logits, probs, _, _, _ = gnnNets(batch)

            ## record
            _, prediction = torch.max(logits, -1)
            predictions.append(prediction)
            pred_probs.append(probs)

    pred_probs = torch.cat(pred_probs, dim=0).cpu().detach().numpy()
    predictions = torch.cat(predictions, dim=0).cpu().detach().numpy()
    return pred_probs, predictions


# train for node classification task
def train_NC():
    from experiment_recovery import write_json

    #before: entered node training with an incomplete ProtGNN+ sampler path.
    #after: reject the unsupported variant before writing checkpoints.
    if model_args.enable_prot and model_args.enable_prot_plus:
        raise NotImplementedError("ProtGNN+ sampling is implemented for graph classification only.")
    print('start loading data====================')
    dataset = get_dataset(data_args.dataset_dir, data_args.dataset_name)
    input_dim = dataset.num_node_features
    output_dim = int(dataset.num_classes)

    avg_nodes = 0.0
    avg_edge_index = 0.0
    for i in range(len(dataset)):
        avg_nodes += dataset[i].x.shape[0]
        avg_edge_index += dataset[i].edge_index.shape[1]
    avg_nodes /= len(dataset)
    avg_edge_index /= len(dataset)
    print(f"graphs {len(dataset)}, avg_nodes{avg_nodes :.4f}, avg_edge_index_{avg_edge_index/2 :.4f}")

    # save path for model
    #before: ckpt_dir = f"./checkpoint/{data_args.dataset_name}/"
    ckpt_dir = getattr(train_args, "save_dir", os.path.join("checkpoint", data_args.dataset_name))  #after
    os.makedirs(ckpt_dir, exist_ok=True)

    # before: reused the node masks supplied with BA-Shapes for every seed.
    data = dataset[0]
    num_train = int(data_args.data_split_ratio[0] * data.num_nodes)
    num_eval = int(data_args.data_split_ratio[1] * data.num_nodes)
    generator = torch.Generator().manual_seed(data_args.seed)
    train_ids, eval_ids, test_ids = torch.randperm(data.num_nodes, generator=generator).split(
        [num_train, num_eval, data.num_nodes - num_train - num_eval]
    )
    for name, ids in (("train_mask", train_ids), ("val_mask", eval_ids), ("test_mask", test_ids)):
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[ids] = True
        data[name] = mask  # after: use an independent, reproducible node split for each seed
    np.savez_compressed(
        Path(ckpt_dir) / "split_indices.npz",
        train=train_ids.numpy(), eval=eval_ids.numpy(), test=test_ids.numpy(),
    )
    print(f"Node split sizes: train={len(train_ids)}, eval={len(eval_ids)}, test={len(test_ids)}")

    gnnNets_NC = GnnNets_NC(input_dim, output_dim, model_args)
    gnnNets_NC.to_device()
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(gnnNets_NC.parameters(), lr=train_args.learning_rate, weight_decay=train_args.weight_decay)
    #before: dim = gnnNets.model.prototype_vectors.size(1)  (unused node sampler setup)
    #after: node training uses only its existing GNN and optimizer.

    best_val_loss = float('inf')
    #before: best_acc = 0
    best_acc = float("-inf")  #after
    val_loss_history = []
    early_stop_count = 0
    for epoch in range(1, train_args.max_epochs + 1):
        gnnNets_NC.train()
        logits, prob, _, min_distances = gnnNets_NC(data)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])
        
        if model_args.enable_prot:
            # before: zeroed masked distances and used labels from all node splits.
            node_model = gnnNets_NC.model
            cluster_cost, separation_cost, diversity = prototype_costs(
                min_distances[data.train_mask],
                data.y[data.train_mask],
                node_model.prototype_vectors,
                node_model.prototype_class_identity,
            )  # after: exclude ineligible prototypes and use only training labels
            # before: node loss used coefficients 0.10, 0.10, and 0.001.
            loss = loss + 0.10 * cluster_cost + 0.05 * separation_cost + 0.01 * diversity  # after

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # before: evaluated the node model immediately after training.
        if model_args.enable_prot and epoch > train_args.proj_epochs and epoch % train_args.projection_period == 0:
            projected = project_node_prototypes(data, gnnNets_NC)
            write_json(Path(ckpt_dir) / f"projection_{epoch}.json", projected)  # after
        eval_info = evaluate_NC(data, gnnNets_NC, criterion)
        eval_info['epoch'] = epoch

        if eval_info['val_loss'] < best_val_loss:
            best_val_loss = eval_info['val_loss']
            val_acc = eval_info['val_acc']

        val_loss_history.append(eval_info['val_loss'])

        # only save the best model
        is_best = (eval_info['val_acc'] > best_acc)

        if eval_info['val_acc'] > best_acc:
            early_stop_count = 0
        else:
            early_stop_count += 1

        if train_args.early_stopping is not None and early_stop_count > train_args.early_stopping:
            break

        if is_best:
            best_acc = eval_info['val_acc']
        if is_best or epoch % train_args.save_epoch == 0:
            #before: save_best(ckpt_dir, epoch, gnnNets, model_args.model_name, eval_state['acc'], is_best, sampler if plus_active else None)
            save_best(ckpt_dir, epoch, gnnNets_NC, model_args.model_name, eval_info['val_acc'], is_best)  #after
            print(f'Epoch {epoch}, Train Loss: {eval_info["train_loss"]:.4f}, '
                        f'Train Accuracy: {eval_info["train_acc"]:.3f}, '
                        f'Val Loss: {eval_info["val_loss"]:.3f}, '
                        f'Val Accuracy: {eval_info["val_acc"]:.3f}')


    # report test msg
    #before: checkpoint = torch.load(os.path.join(ckpt_dir, f'{model_args.model_name}_best.pth'))
    checkpoint = torch.load(os.path.join(ckpt_dir, f'{model_args.model_name}_best.pth'), weights_only=False)  #after
    gnnNets_NC.update_state_dict(checkpoint['net'])
    eval_info = evaluate_NC(data, gnnNets_NC, criterion)
    print(f'Test Loss: {eval_info["test_loss"]:.4f}, Test Accuracy: {eval_info["test_acc"]:.3f}')
    #before: the function only printed the test metrics.
    return {"test_acc": eval_info["test_acc"], "test_loss": eval_info["test_loss"]}  #after


def evaluate_NC(data, gnnNets_NC, criterion):
    eval_state = {}
    gnnNets_NC.eval()

    with torch.no_grad():
        for key in ['train', 'val', 'test']:
            mask = data['{}_mask'.format(key)]
            logits, probs, _, _ = gnnNets_NC(data)
            loss = criterion(logits[mask], data.y[mask]).item()
            pred = logits[mask].max(1)[1]
            acc = pred.eq(data.y[mask]).sum().item() / mask.sum().item()

            ## record
            eval_state['{}_loss'.format(key)] = loss
            eval_state['{}_acc'.format(key)] = acc

    return eval_state


def save_best(ckpt_dir, epoch, gnnNets, model_name, eval_acc, is_best, sampler=None): #added sampler for protgnn+
    print('saving....')
    gnnNets.to('cpu')
    state = {
        'net': gnnNets.state_dict(),
        'epoch': epoch,
        'acc': eval_acc
    }
    if sampler is not None:                                                 #change for protgnn+
        state['sampler']= sampler.state_dict()                              #change for protgnn+
    pth_name = f"{model_name}_latest.pth"
    best_pth_name = f'{model_name}_best.pth'
    ckpt_path = os.path.join(ckpt_dir, pth_name)
    torch.save(state, ckpt_path)
    if is_best:
        shutil.copy(ckpt_path, os.path.join(ckpt_dir, best_pth_name))
    gnnNets.to(model_args.device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch implementation of ProtGNN')
    parser.add_argument('--clst', type=float, default=0.0,
                        help='cluster')
    parser.add_argument('--sep', type=float, default=0.0,
                        help='separation')
    args = parser.parse_args()
    train_GC(args.clst, args.sep)
    
