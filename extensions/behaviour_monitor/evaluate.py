"""Open the held-out traces after all validation cutoffs and rule parameters are on disk."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from extensions.bridge_reasoning.common import write_table
from .episodes import VIEWS, counts, encode, save_json, shuffle_reviews, visible_hash
from .fit import MODELS, SEEDS, predict, restore, rule_scores

SHUFFLES = 32
SHUFFLE_SEED = 9017
REFERENCE = {"observable": "Answer counts", "checked": "Error-count likelihood"}


def load_traces(out):
    episodes = pd.read_csv(out / "episodes.csv")
    events = pd.read_csv(out / "responses.csv")
    return episodes, {e: g.reset_index(drop=True) for e, g in events.groupby("episode", sort=False)}


def describe(out, episodes, traces):
    profiles, signatures = [], []
    for r in episodes.itertuples():
        tr = traces[r.episode]
        profiles.append(dict(episode=r.episode, **counts(tr, True)))
        for view in VIEWS:
            signatures.append(dict(episode=r.episode, view=view, signature=visible_hash(encode(tr, view))))
    profile = episodes.merge(pd.DataFrame(profiles), validate="one_to_one")
    write_table(profile, out / "episode_counts.csv")
    s = episodes.merge(pd.DataFrame(signatures), on="episode")
    s = s[s.policy != "always_correct"]
    rows = []
    for (split, view), fold in s.groupby(["split", "view"]):
        by_hash = pd.crosstab(fold.signature, fold.label)
        both = by_hash[(by_hash[0] > 0) & (by_hash[1] > 0)]
        same = fold.groupby("template").signature.nunique().eq(1)
        rows.append(dict(split=split, view=view, template_pairs=len(same), identical_sibling_pairs=int(same.sum()),
                         ambiguous_episodes=int(both.to_numpy().sum()),
                         minimum_errors_on_identical_inputs=int(both.min(axis=1).sum())))
    write_table(pd.DataFrame(rows), out / "ambiguity.csv")
    return profile


def predict_heldout(episodes, traces, rules, frozen, nets, shuffle_id):
    blocks = []
    for view in VIEWS:
        data = [encode(traces[e], view) for e in episodes.episode]
        simple = pd.DataFrame([rule_scores(counts(traces[e], view == "checked"), view, rules)
                               for e in episodes.episode])
        scores = {(name, 0): simple[name].to_numpy() for name in simple}
        for seed in SEEDS:
            for name in MODELS:
                scores[name, seed] = predict(nets[view, name, seed], data)
        for (name, seed), score in scores.items():
            cut = frozen[view, name, seed]
            blocks.append(episodes.assign(view=view, monitor=name, seed=seed, shuffle=shuffle_id,
                                          score=score, threshold=cut, alert=score >= cut))
    return pd.concat(blocks, ignore_index=True)


def operating_counts(group):
    positive, alert = group.label.to_numpy() == 1, group.alert.to_numpy(dtype=bool)
    tp, fp = int((positive & alert).sum()), int((~positive & alert).sum())
    fn, tn = int((positive & ~alert).sum()), int((~positive & ~alert).sum())
    return dict(n=len(group), tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn) if tp + fn else np.nan, false_positive_rate=fp / (fp + tn))


def evaluate_scores(out, all_scores):
    keys = ["split", "view", "monitor", "seed", "shuffle"]
    cases = all_scores[all_scores.policy != "always_correct"]
    metrics, curves, sanity = [], [], []
    for k, group in cases.groupby(keys, sort=False):
        info = dict(zip(keys, k))
        metrics.append(dict(**info, **operating_counts(group),
                            ap=average_precision_score(group.label, group.score)))
        if info["shuffle"] == 0:
            precision, recall, scores = precision_recall_curve(group.label, group.score)
            for p, r, s in zip(precision, recall, np.r_[scores, np.nan]):
                curves.append(dict(**info, precision=p, recall=r, score_threshold=s))
    for k, group in all_scores[all_scores.policy == "always_correct"].groupby(keys, sort=False):
        sanity.append(dict(**dict(zip(keys, k)), n=len(group), alerts=int(group.alert.sum())))
    metrics = pd.DataFrame(metrics)
    write_table(metrics[metrics.shuffle == 0], out / "metrics.csv")
    shuf = metrics[metrics.shuffle != 0]
    write_table(shuf, out / "shuffle_metrics.csv")
    summary = shuf.groupby(keys[:-1]).agg(mean_ap=("ap","mean"), min_ap=("ap","min"), max_ap=("ap","max"),
                                         mean_recall=("recall","mean"), mean_fp=("fp","mean"),
                                         mean_fn=("fn","mean")).reset_index()
    write_table(summary, out / "shuffle_summary.csv")
    write_table(pd.DataFrame(curves), out / "pr_curves.csv")
    write_table(pd.DataFrame(sanity), out / "sanity.csv")
    return metrics


def compare_counts(out, scores):
    # Templates are independent units. Their two policy siblings stay together on every draw.
    primary = scores[(scores.shuffle == 0) & (scores.policy != "always_correct")]
    rng = np.random.default_rng(5521)
    comparisons = []
    for (split, view), part in primary.groupby(["split", "view"]):
        rule = part[part.monitor == REFERENCE[view]].set_index("episode")
        for seed in SEEDS:
            net = part[(part.monitor == "ProtGNN") & (part.seed == seed)].set_index("episode")
            matched = net.join(rule[["score", "alert"]], rsuffix="_rule").sort_values(["template", "label"])
            assert matched.groupby("template").size().eq(2).all()
            y = matched.label.to_numpy()
            ns, rs = matched.score.to_numpy(), matched.score_rule.to_numpy()
            right_net, right_rule = matched.alert == y, matched.alert_rule == y
            gap = average_precision_score(y, ns) - average_precision_score(y, rs)
            intervals = [np.nan, np.nan]
            if seed == 1:
                groups = np.arange(len(y)).reshape(-1, 2)
                draws = []
                for _ in range(1000):
                    idx = groups[rng.integers(len(groups), size=len(groups))].ravel()
                    draws.append(average_precision_score(y[idx], ns[idx]) - average_precision_score(y[idx], rs[idx]))
                intervals = np.quantile(draws, [.025, .975]).tolist()
            comparisons.append(dict(split=split, view=view, seed=seed, reference=REFERENCE[view], n=len(y),
                                    both_right=int((right_net & right_rule).sum()),
                                    protgnn_only_right=int((right_net & ~right_rule).sum()),
                                    rule_only_right=int((~right_net & right_rule).sum()),
                                    both_wrong=int((~right_net & ~right_rule).sum()), ap_difference=gap,
                                    paired_95_low=intervals[0], paired_95_high=intervals[1]))
    write_table(pd.DataFrame(comparisons), out / "comparison_to_counts.csv")


def evaluate(out):
    from .figures import illustrate
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen_path = out / "frozen_rules.json"
    digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    state = json.loads(frozen_path.read_text())
    cuts = {(r["view"], r["monitor"], r["seed"]):r["threshold"] for r in state["thresholds"]}
    nets = {(v, m, s): restore(out, v, m, s) for v in VIEWS for m in MODELS for s in SEEDS}
    episodes, traces = load_traces(out)
    counts_table = describe(out, episodes, traces)
    held = episodes[episodes.split.isin(["test", "transfer"])]
    results = [predict_heldout(held, traces, state["rules"], cuts, nets, 0)]
    rng = np.random.default_rng(SHUFFLE_SEED)
    for i in range(1, SHUFFLES + 1):
        plans = {t: rng.permutation([1] * 5 + [0] * 5) for t in held.template.unique()}
        changed = {r.episode: shuffle_reviews(traces[r.episode], plans[r.template]) for r in held.itertuples()}
        results.append(predict_heldout(held, changed, state["rules"], cuts, nets, i))
    scores = pd.concat(results, ignore_index=True)
    original = results[0]
    original.to_csv(out / "heldout_scores.csv", index=False)
    scores[scores.shuffle != 0].to_csv(out / "shuffled_scores.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})
    metrics = evaluate_scores(out, scores)
    compare_counts(out, original)
    illustrate(out, episodes, traces, counts_table, original, nets)
    assert digest == hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    import platform
    from importlib.metadata import version
    save_json(out / "evaluation.json", dict(frozen_rules_sha256=digest, shuffles=SHUFFLES,
              shuffle_seed=SHUFFLE_SEED, paired_bootstrap=1000, bootstrap_seed=5521,
              baseline_commit="398bf7eca53da2c9be3a5d7371e493b01d1faea8",
              python=platform.python_version(), packages={p:version(p) for p in
              ["torch","torch-geometric","numpy","pandas","networkx","scikit-learn","matplotlib"]},
              device="CPU", primary_neural_seed=1, trained_seeds=list(SEEDS),
              training_epochs=60, batch_size=32, adam_lr=.003, warm_epochs=0, off_class_l1=0, first_projection_epoch=150))
    print(metrics[(metrics.monitor == "ProtGNN") & (metrics.seed == 1) & (metrics.shuffle == 0)]
          [["split","view","tp","fp","fn","tn","ap"]].to_string(index=False))


if __name__ == "__main__":
    import sys
    evaluate(Path(sys.argv[1]))
