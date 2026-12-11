"""Figures are drawn from measured tables and saved pixel maps."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def draw_boundaries(ax, labels, width):
    segments = []
    for y, x in zip(*np.where(labels[:, 1:] != labels[:, :-1])):
        segments.append([(x + .5, y - .5), (x + .5, y + .5)])
    for y, x in zip(*np.where(labels[1:, :] != labels[:-1, :])):
        segments.append([(x - .5, y + .5), (x + .5, y + .5)])
    ax.add_collection(LineCollection(segments, colors="#ffd458", linewidths=width))


def conversion_figure(out, *, output_dir=None):
    with np.load(out / "conversion_example.npz") as z:
        src, x, edges, labels, uid = (z[k] for k in ("image", "x", "edges", "labels", "uid"))
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0), layout="constrained")
    for ax, im, title in zip(axes[:3], [src, src, x[labels, :3]],
                             ["Original image", "Pixel boundaries", "Region means"]):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, fontsize=10)
    draw_boundaries(axes[1], labels, .65)
    pos = x[:, 3:] * 31
    ax = axes[3]
    ax.add_collection(LineCollection(pos[edges[:, edges[0] < edges[1]].T], color="#677580", lw=.75))
    ax.scatter(*pos.T, c=x[:, :3], s=34, edgecolors="#1d252e", linewidths=.4)
    ax.set(xlim=(-.5, 31.5), ylim=(31.5, -.5), aspect="equal", title=f"{len(x)} graph nodes")
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(f"Training airplane {int(uid)}  |  One image becomes one graph", fontsize=13)
    fig.savefig((output_dir or out) / "conversion.png", dpi=160)
    plt.close(fig)


def performance_figures(out, curves, matrices, seeds):
    from .data import CLASSES
    colors = {"GCN": "#216c8d", "ProtGNN": "#a13e36"}
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.1), layout="constrained")
    axes = axes.ravel()
    fields = [("train_acc", "Train accuracy"), ("val_acc", "Validation accuracy"),
              ("train_objective", "Training objective (model-specific)"),
              ("val_ce", "Validation cross-entropy")]
    epoch_label = f"Epoch ({curves.epoch.min()}–{curves.epoch.max()})"
    for ax, (field, title) in zip(axes, fields):
        for model, group in curves.groupby("model"):
            for seed, run in group.groupby("seed"):
                ax.plot(run.epoch, run[field], color=colors[model], alpha=.21, lw=1)
            avg = group.groupby("epoch")[field].mean()
            ax.plot(avg.index, avg, color=colors[model], label=model, lw=2.3)
        ax.set(xlabel=epoch_label, title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].legend(frameon=False)
    fig.suptitle("Three individual seeds and their mean (thick line)", fontsize=13)
    fig.savefig(out / "curves.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.15), layout="constrained")
    for ax, model in zip(axes, ["GCN", "ProtGNN"]):
        rows = matrices[matrices.model == model]
        table = rows.pivot_table(index="truth", columns="prediction", values="count", aggfunc="sum")
        counts = table.loc[CLASSES, CLASSES].to_numpy()
        pct = 100 * counts / counts.sum(axis=1, keepdims=True)
        heat = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel="Predicted class", ylabel="True class", title=model)
        ax.tick_params(axis="x", rotation=50, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{pct[i,j]:.0f}", ha="center", va="center", fontsize=7.6,
                        color="white" if pct[i,j] > 52 else "#192e45")
    fig.colorbar(heat, ax=axes, shrink=.72, label="Percent of predictions in this true class")
    fig.suptitle(f"Same 100 test images per class across {len(seeds)} seeds", fontsize=13)
    fig.savefig(out / "confusion.png", dpi=155)
    plt.close(fig)


def case_figures(out, cases, contributions, effects, retrieved, thumbnails):
    from matplotlib.colors import TwoSlopeNorm
    for case in cases.itertuples():
        fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.9), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1, 1.38, 1]})
        src = thumbnails[f"image_{case.uid}"]
        lab = thumbnails[f"map_{case.uid}"]
        axes[0].imshow(src, interpolation="nearest")
        axes[0].set_title(f"Test image {case.image_id}\nTrue class: {case.truth}", fontsize=10)
        v = effects[effects.case == case.case].sort_values("node").margin_drop.to_numpy()
        scale = max(abs(v).max(), .00001)
        h = axes[1].imshow(v[lab], cmap="RdBu_r", interpolation="nearest",
                           norm=TwoSlopeNorm(vcenter=0, vmin=-scale, vmax=scale))
        axes[1].set_title("Same test image\nMask one region at a time", fontsize=10)
        fig.colorbar(h, ax=axes[1], location="bottom", shrink=.95, aspect=22,
                     label="Drop in fixed logit margin")
        terms = contributions[contributions.case == case.case].copy()
        order = terms.contribution.abs().nlargest(6).index
        top = terms.loc[order].sort_values("contribution")
        ax = axes[2]
        ax.barh(range(len(top)), top.contribution, color=np.where(top.contribution >= 0,"#286b70","#b4553a"))
        ax.set_yticks(range(len(top)), [f"P{r.prototype} · {r.assigned_class}" for r in top.itertuples()])
        ax.axvline(0, color="#303a40", lw=.75)
        ax.set(xlabel="Signed logit contribution", title="Six largest terms by magnitude")
        ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        best = next(r for r in retrieved if r["case"] == case.case and r["selected"])
        uid = best["uid"]
        train_image, train_lab = (thumbnails[f"{k}_{uid}"] for k in ["image", "map"])
        mask = np.isin(train_lab, best["nodes"])
        marked = (train_image * .50).astype(np.uint8)
        marked[mask] = train_image[mask]
        axes[3].imshow(marked, interpolation="nearest")
        draw_boundaries(axes[3], mask, 1.25)
        axes[3].set_title(f"Retrieved training {best['assigned_class']} {best['image_id']}\n"
                          f"P{best['prototype']} · {len(best['nodes'])}/{best['nodes_total']} regions",
                          fontsize=10)
        for ax in [axes[0], axes[1], axes[3]]:
            ax.set_axis_off()
        fig.suptitle(f"ProtGNN chose {case.winner} ({case.p_winner:.1%}) over {case.runner} "
                     f"({case.p_runner:.1%})  |  Plain GCN chose {case.gcn}", fontsize=13)
        fig.savefig(out / f"case_{case.case}.png", dpi=160)
        plt.close(fig)


def prepared_figure(out, *, output_dir=None):
    with np.load(out / "prepared_first_graph.npz") as z:
        rgb, pos, edges = z["rgb"], z["pos"], z["arcs"].T
    fig, ax = plt.subplots(figsize=(4.6, 4.1), layout="constrained")
    ax.add_collection(LineCollection(pos[edges][:, :, ::-1], colors="#8b9398", lw=.36, alpha=.32))
    ax.scatter(pos[:, 1], pos[:, 0], c=rgb, s=24, linewidths=.38, edgecolors="#36424b")
    arcs = set(map(tuple, edges.tolist()))
    a, b = next((a, b) for a, b in edges if (b, a) not in arcs)
    ax.annotate("", xy=pos[b, ::-1], xytext=pos[a, ::-1],
                arrowprops=dict(arrowstyle="-|>", color="#bc3831", lw=1.6, mutation_scale=12))
    ax.set(xlim=(-.03, 1), ylim=(1, -.03), aspect="equal", xlabel="Stored coordinate 1",
           ylabel="Stored coordinate 0")
    ax.set_title("Prepared training graph 0 · frog\nRed arrow has no reverse arc", fontsize=12)
    fig.savefig((output_dir or out) / "prepared_graph.png", dpi=155)
    plt.close(fig)
