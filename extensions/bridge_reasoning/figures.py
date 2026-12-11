"""Draw the ground truth, training exemplars and measured input sensitivity separately."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from .common import ATOL, dataset_from_disk, encode, inspect_pair, load_frozen, make_model, write_table
from .graphs import (
    after_deletion,
    edge_name,
    graph6,
    joined_cycles,
    read_edge,
    regular_examples,
    roles,
    source_bridges,
)

INK, TEAL, PLUM, ORANGE, BLUE = "#465461", "#177570", "#913e82", "#c05b2a", "#2868a0"
PALE = "#dce9e7"


def draw(ax, graph, pos, colors=PALE, labels=None):
    nx.draw_networkx(
        graph,
        pos,
        ax=ax,
        labels=labels,
        node_color=colors,
        edge_color=INK,
        node_size=290,
        font_size=8,
        width=1.4,
        edgecolors="white",
        linewidths=0.6,
    )
    ax.margins(0.18)
    ax.set_axis_off()


def accent(ax, graph, pos, edges, color, width=3.5, style="solid"):
    if edges:
        nx.draw_networkx_edges(
            graph, pos, edgelist=list(edges), ax=ax, edge_color=color, width=width, style=style
        )


def atlas_picture(out, graphs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    colors = {"J": "#83baba", "M": "#dcb8d2", "S": "#e1e4e6"}
    for ax, name in zip(axes, ["A449", "A450"]):
        g = graphs[name]
        types = roles(g)
        jl, jr = sorted(v for v in g if types[v] == "J")
        (mid,) = [v for v in g if types[v] == "M"]
        pos = {jl: (-1.0, 0), jr: (1.0, 0), mid: (0, 0)}
        side_edges = [(u, v) for u, v in g.edges if types[u] == types[v] == "S"]
        for k, (u, v) in enumerate(side_edges):
            left, right = g.has_edge(u, jl), g.has_edge(v, jl)
            if left != right:
                pos[u], pos[v] = (
                    (-0.65 if left else 0.65, 1 - 2 * k),
                    (-0.65 if right else 0.65, 1 - 2 * k),
                )
            else:
                x = -2 if left else 2
                pos[u], pos[v] = (x, 0.8), (x, -0.8)
        bridges = source_bridges(g)
        draw(ax, g, pos, [colors[types[v]] for v in g], {v: f"{types[v]}{v}" for v in g})
        accent(ax, g, pos, bridges, ORANGE)
        ax.set_title(f"Atlas {name[1:]} · {len(bridges)} bridges")
    fig.suptitle(
        "Neighbour types in both graphs\nJ touches M, S, S     ·     M touches J, J     ·     S touches J, S"
    )
    fig.savefig(out / "atlas_roles.png", dpi=155)
    plt.close(fig)


def regular_picture(out):
    graphs = regular_examples()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
    half = {0: (-1.8, 0.8), 1: (-1.8, -0.8), 2: (-2.9, 0.55), 3: (-2.8, -0.55), 4: (-0.65, 0)}
    joined = {**half, **{v + 5: (-x, y) for v, (x, y) in half.items()}}
    ring = {i: np.array([np.cos(2 * np.pi * i / 5), np.sin(2 * np.pi * i / 5)]) for i in range(5)}
    prism = {**ring, **{i + 5: 0.48 * x for i, x in ring.items()}}
    for row, (graph, pos, edge, title) in enumerate(
        zip(graphs, [joined, prism], [(4, 9), (0, 5)], ["Joined K4 blocks", "Pentagonal prism"])
    ):
        cut = after_deletion(graph, edge)
        draw(axes[row, 0], graph, pos)
        accent(axes[row, 0], graph, pos, [edge], ORANGE)
        axes[row, 0].set_title(f"{title} · remove {edge_name(edge)}")
        parts = list(nx.connected_components(cut))
        colors = [("#b8dad6" if v in parts[0] else "#e8bdca") for v in cut]
        draw(axes[row, 1], cut, pos, colors)
        if len(parts) == 1:
            path = nx.shortest_path(cut, *edge)
            accent(axes[row, 1], cut, pos, list(zip(path, path[1:])), BLUE)
        axes[row, 1].set_title(
            f"After deletion · {len(parts)} component" + ("s" if len(parts) > 1 else " · blue bypass")
        )
    fig.savefig(out / "regular_components.png", dpi=150)
    plt.close(fig)


def cycle_layout(a, b):
    pos = {}
    for offset, size, center, angle in [(0, a, -1.4, 0), (a, b, 1.4, np.pi)]:
        for i in range(size):
            theta = angle + 2 * np.pi * i / size
            pos[offset + i] = (center + np.cos(theta), np.sin(theta))
    return pos


def example_inputs(row, is_swap, graphs):
    if is_swap:
        g = graphs[row.topology]
        return (
            [g, g],
            [read_edge(row.pos_edge), read_edge(row.neg_edge)],
            nx.spring_layout(g, seed=17, iterations=150),
        )
    base = joined_cycles(row.a, row.b)
    positive, negative = base.copy(), base.copy()
    positive.add_edge(*read_edge(row.chord))
    negative.add_edge(*read_edge(row.cross))
    return [positive, negative], [(0, row.a)] * 2, cycle_layout(row.a, row.b)


@torch.no_grad()
def input_effects(model, graph, target, marked, margin):
    edges = [e for e in graph.edges if set(e) != set(target)]
    cuts = [after_deletion(graph, e) for e in edges]
    batch = Batch.from_data_list([encode(g, target if marked else None) for g in cuts])
    logits = model(batch)[0]
    effects = margin - (logits[:, 1] - logits[:, 0]).numpy()
    return [
        (edge_name(e), float(effect), nx.number_connected_components(g))
        for e, effect, g in zip(edges, effects, cuts)
    ]


def make_case(out, graphs, label, row, marked, swap, contributions, perturbations, cases, *, output_dir=None):
    pair, targets, pos = example_inputs(row, swap, graphs)
    name = row.model
    if marked:
        folder = out / "query_models" / name / f"seed_{row.seed}"
        model = make_model(name, 4)
        weights = torch.load(folder / "best.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(weights["net"])
        model.eval()
    else:
        model, folder, _ = load_frozen(name, row.seed)
    _, values = inspect_pair(model, [encode(g, e if marked else None) for g, e in zip(pair, targets)])
    p = values["probabilities"][:, 1].numpy()
    np.testing.assert_allclose(p, [row.p_pos, row.p_neg], atol=ATOL, rtol=0)
    logits = values["logits"].numpy()
    margins = logits[:, 1] - logits[:, 0]
    if name == "ProtGNN":
        head = model.model.last_layer
        activations = values["similarities"].numpy()
        weights = (head.weight[1] - head.weight[0]).detach().numpy()
        units = [f"P{i}" for i in range(len(weights))]
    else:
        head = model.model.mlps[-1]
        activations = np.column_stack([values["pool"].numpy(), np.ones(2)])
        weights = np.append(
            (head.weight[1] - head.weight[0]).detach().numpy(), (head.bias[1] - head.bias[0]).item()
        )
        units = [f"h{i}" for i in range(len(weights) - 1)] + ["bias"]
    signed = activations * weights
    residual = np.abs(signed.sum(axis=1) - margins)
    np.testing.assert_allclose(signed.sum(axis=1), margins, atol=1e-5, rtol=1e-5)
    focus = int(np.abs(signed[0] - signed[1]).argmax())
    ranking = np.argsort(-np.max(np.abs(signed), axis=0))[:5][::-1]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.1), layout="constrained")
    for i, (g, target, member) in enumerate(zip(pair, targets, ["positive", "negative"])):
        cut = after_deletion(g, target)
        path = nx.shortest_path(cut, *target) if nx.has_path(cut, *target) else []
        color = ["#ecc8a8" if v in target else PALE for v in g]
        draw(axes[0, i], g, pos, color)
        accent(axes[0, i], g, pos, [target], ORANGE)
        accent(axes[0, i], g, pos, list(zip(path, path[1:])), BLUE)
        answer = "bridge" if i == 0 else "bypass"
        axes[0, i].set_title(f"Oracle · {answer} | model P = {p[i]:.3f}")
        effects = input_effects(model, g, target, marked, margins[i])
        best = max(effects, key=lambda e: abs(e[1]))
        draw(axes[1, i], g, pos, color)
        accent(axes[1, i], g, pos, [read_edge(best[0])], PLUM)
        axes[1, i].set_title(f"Input sensitivity · delete {best[0]}\nmargin effect {best[1]:+.3g}")
        for edge, effect, count in effects:
            perturbations.append(
                dict(case=label, member=member, edge=edge, margin_effect=effect, components_after=count)
            )
        for j, unit in enumerate(units):
            contributions.append(
                dict(
                    case=label,
                    member=member,
                    unit=unit,
                    weight_difference=weights[j],
                    activation=activations[i, j],
                    contribution=signed[i, j],
                    margin=margins[i],
                    sum_error=residual[i],
                )
            )
        cases.append(
            dict(
                case=label,
                seed=row.seed,
                model=name,
                pair_id=row.pair_id,
                member=member,
                topology=(row.pos_id if i == 0 else row.neg_id),
                drawn_graph6=graph6(g),
                target=edge_name(target),
                target_in_catalogue=(row.pos_edge if i == 0 else row.neg_edge),
                p_bridge=p[i],
                oracle_route=" ".join(map(str, path)),
                focus=units[focus],
            )
        )
    ax = axes[0, 2]
    heights = np.arange(len(ranking))
    ax.barh(heights + 0.18, signed[0, ranking], height=0.33, color=TEAL, label="Bridge member")
    ax.barh(heights - 0.18, signed[1, ranking], height=0.33, color=ORANGE, label="Bypass member")
    ax.set_yticks(heights, [units[i] for i in ranking])
    ax.axvline(0, color=INK, lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Largest signed contributions")
    ax.set_xlabel("Contribution to the bridge − no-bridge logit")
    exax = axes[1, 2]
    if name == "ProtGNN":
        if marked:
            item = pd.read_csv(folder / "training_exemplars.csv").set_index("prototype").loc[focus]
            g = graphs[item.topology]
            edge = read_edge(item.edge)
            loc = nx.spring_layout(g, seed=4)
            draw(exax, g, loc, ["#ecc8a8" if v in edge else PALE for v in g])
            accent(exax, g, loc, [edge], ORANGE)
            exax.set_title(
                f"Training query exemplar for P{focus}\n{item.topology}, marked edge {item.edge}"
            )
        else:
            item = json.loads((folder / "prototypes.json").read_text())[focus]
            g = graphs[f"A{item['atlas_id']}"]
            draw(
                exax,
                g,
                nx.spring_layout(g, seed=4),
                ["#8fcbbf" if v in item["nodes"] else "#e2e4e5" for v in g],
            )
            exax.set_title(
                f"Training MCTS exemplar for P{focus}\nAtlas {item['atlas_id']}, green = retrieved vertices"
            )
    else:
        exax.set_axis_off()
        exax.text(
            0.05,
            0.72,
            f"All {len(units)-1} channels and the bias\nsum to the two margins:\n\n"
            f"Bridge member    {margins[0]:+.3f}\nBypass member    {margins[1]:+.3f}",
            transform=exax.transAxes,
            va="top",
        )
    fig.suptitle(f"{label.replace('_',' ')} · seed {row.seed} · {row.pair_id}", fontsize=15)
    fig.savefig((output_dir or out) / (label + ".png"), dpi=135)
    plt.close(fig)


def run(out):
    torch.set_num_threads(1)
    graphs = dataset_from_disk(out)
    atlas_picture(out, graphs)
    regular_picture(out)
    frozen = pd.read_csv(out / "frozen_cycle_predictions.csv")
    cycles = pd.read_csv(out / "query_cycle_predictions.csv")
    swaps = pd.read_csv(out / "query_swap_predictions.csv")
    contributions, perturbations, cases = [], [], []
    panels = [
        ("frozen_GCN_success", frozen, "GCN", True, False, False),
        ("frozen_ProtGNN_failure", frozen, "ProtGNN", False, False, False),
        ("query_cycle_success", cycles, "ProtGNN", True, True, False),
        ("query_cycle_failure", cycles, "ProtGNN", False, True, False),
        ("query_swap_success", swaps, "ProtGNN", True, True, True),
        ("query_swap_failure", swaps, "ProtGNN", False, True, True),
    ]
    for label, table, name, success, marked, swap in panels:
        subset = table[(table.model == name) & (table.both_correct == success)]
        if swap:
            subset = subset.sort_values(
                ["degree_matched", "seed", "pair_id"], ascending=[False, True, True]
            )
        else:
            subset = subset[subset.n > 7].sort_values(["seed", "pair_id"])
        if subset.empty:
            continue
        make_case(
            out,
            graphs,
            label,
            next(subset.itertuples()),
            marked,
            swap,
            contributions,
            perturbations,
            cases,
        )
    write_table(pd.DataFrame(cases), out / "illustrated_cases.csv")
    write_table(pd.DataFrame(contributions), out / "margin_contributions.csv")
    write_table(pd.DataFrame(perturbations), out / "edge_perturbations.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
