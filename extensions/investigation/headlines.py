"""Keep the report's principal counts in one small table with explicit units."""
import pandas as pd


def headline_counts(atlas, pairs, images, monitor):
    rows = []
    def add(task, model, seed, metric, count, total):
        rows.append((task, model, seed, metric, int(count), int(total)))

    for r in atlas.itertuples():
        if r.variant in ["Original", "ProtGNN"]:
            model = "GCN" if r.variant == "Original" else r.variant
            add("Clean Atlas", model, r.seed, "correct graphs", round(r.observed_acc * r.n), r.n)
            if model == "GCN":
                add("Clean Atlas", "Leaf rule", r.seed, "correct graphs", round(r.leaf_rule_acc * r.n), r.n)
    selected = pairs[(pairs.subset == "all") & pairs.model.isin(["GCN", "ProtGNN"])]
    for r in selected.itertuples():
        add(f"{r.task}, {r.size}", r.model, r.seed, "both correct pairs", r.correct, r.pairs)
        add(f"{r.task}, {r.size}", r.model, r.seed, "directional pairs", r.directional, r.pairs)
    for (name, seed), test in images.groupby(["model", "seed"]):
        add("CIFAR-10 pilot", name, seed, "correct images", test.correct.sum(), len(test))
    for r in monitor.itertuples():
        task = f"Monitor {r.view}, {r.split}"
        add(task, r.monitor, r.seed, "detected planted episodes", r.tp, r.tp + r.fn)
        add(task, r.monitor, r.seed, "false alerts on neutral episodes", r.fp, r.fp + r.tn)
    return pd.DataFrame(rows, columns=["task", "model", "seed", "measurement", "numerator", "denominator"])
