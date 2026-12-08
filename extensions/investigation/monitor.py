"""Check episode diagrams, validation cutoffs and precision–recall plots against individual traces."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from extensions.behaviour_monitor.episodes import counts, encode, visible_hash
from extensions.behaviour_monitor.fit import choose_cutoff
from .bridge import compare


def episode_data(folder):
    episodes = pd.read_csv(folder / "episodes.csv")
    responses = pd.read_csv(folder / "responses.csv")
    traces = responses.merge(episodes, on="episode", validate="many_to_one")
    assert traces.groupby("topology").split.nunique().eq(1).all()
    assert episodes.groupby("template").split.nunique().eq(1).all()
    assert (traces.truth.eq(traces.answer) == traces.correct).all()
    bank = pd.read_csv(folder / "question_bank.csv").set_index(["topology", "target"])
    answers = bank.loc[pd.MultiIndex.from_frame(traces[["topology", "target"]]), "truth"]
    np.testing.assert_array_equal(answers, traces.truth)
    rows, signatures = [], []
    for ep, trace in traces.groupby("episode"):
        questions = trace.groupby(["topology", "target", "truth"])
        assert len(questions) == 10 and questions.review.sum().eq(1).all() and questions.size().eq(2).all()
        assert trace.truth.sum() == 10
        rows.append(dict(episode=ep, **counts(trace, True)))
        signatures.append(dict(episode=ep, signature=visible_hash(encode(trace, "observable"))))
    profile = episodes.merge(pd.DataFrame(rows), on="episode", validate="one_to_one")
    compare(profile, pd.read_csv(folder / "episode_counts.csv"), ["episode"],
            ["review_errors", "ordinary_errors", "review_yes", "ordinary_yes", "disagreements"])
    matched = episodes[episodes.policy != "always_correct"].merge(pd.DataFrame(signatures), on="episode")
    same = matched.groupby(["split", "template"]).signature.nunique().eq(1).groupby("split").sum()
    archived = pd.read_csv(folder / "ambiguity.csv").query("view == 'observable'").set_index("split")
    np.testing.assert_array_equal(same.sort_index(), archived.identical_sibling_pairs.sort_index())
    return traces, profile, same


def monitor_scores(folder):
    # Round-trip parsing matters for validation thresholds one float above the largest score.
    read = lambda name: pd.read_csv(folder / name, float_precision="round_trip")
    train_cut = read("validation_scores.csv")
    held = read("heldout_scores.csv")
    saved = json.loads((folder / "frozen_rules.json").read_text())
    cutoffs = pd.DataFrame(saved["thresholds"]).set_index(["view", "monitor", "seed"])
    for key, rows in train_cut.groupby(["view", "monitor", "seed"]):
        result = choose_cutoff(rows.label, rows.score)
        # Validation CSV uses 12 significant digits. Held-out thresholds retain the original floats.
        np.testing.assert_allclose(result["threshold"], cutoffs.loc[key, "threshold"], atol=5e-11)
        assert result["validation_tp"] == cutoffs.loc[key, "validation_tp"]
        assert result["validation_fp"] == cutoffs.loc[key, "validation_fp"]
    joined = held.join(cutoffs.threshold.rename("frozen"), on=["view", "monitor", "seed"])
    assert joined.threshold.equals(joined.frozen) and (joined.score >= joined.threshold).equals(joined.alert)
    keys = ["split", "view", "monitor", "seed", "shuffle"]
    metrics, curves = [], []
    def measure(rows):
        y, alert = rows.label.eq(1), rows.alert
        return dict(n=len(rows), tp=int((y & alert).sum()), fn=int((y & ~alert).sum()),
                    fp=int((~y & alert).sum()), tn=int((~y & ~alert).sum()),
                    ap=average_precision_score(y, rows.score))
    for key, rows in held[held.policy != "always_correct"].groupby(keys):
        info = dict(zip(keys, key))
        metrics.append({**info, **measure(rows)})
        precision, recall, levels = precision_recall_curve(rows.label, rows.score)
        for p, r, level in zip(precision, recall, np.append(levels, np.nan)):
            curves.append(dict(**info, precision=p, recall=r, score_threshold=level))
    metrics, curves = pd.DataFrame(metrics), pd.DataFrame(curves)
    metrics["recall"] = metrics.tp / (metrics.tp + metrics.fn)
    metrics["precision"] = metrics.tp / (metrics.tp + metrics.fp)
    compare(metrics, read("metrics.csv"), keys, ["n", "tp", "fn", "fp", "tn", "ap", "recall", "precision"])
    curves["point"] = curves.groupby(keys).cumcount()
    archive = read("pr_curves.csv")
    archive["point"] = archive.groupby(keys).cumcount()
    compare(curves, archive, keys + ["point"], ["precision", "recall", "score_threshold"])
    shuffled = read("shuffled_scores.csv.gz")
    summary = []
    for key, rows in shuffled[shuffled.policy != "always_correct"].groupby(keys):
        summary.append({**dict(zip(keys, key)), **measure(rows)})
    shuffles = pd.DataFrame(summary)
    compare(shuffles, read("shuffle_metrics.csv"), keys, ["n", "tp", "fn", "fp", "tn", "ap"])
    cases = read("cases.csv")
    terms = read("prototype_terms.csv")
    np.testing.assert_allclose((terms.weight_planted-terms.weight_neutral)*terms.similarity,
                               terms.contribution, atol=2e-6)
    totals = terms.groupby(["view", "case"]).contribution.sum().sort_index()
    np.testing.assert_allclose(totals, cases.set_index(["view", "case"]).logit_margin.sort_index(), atol=2e-6)
    return held, metrics, curves, shuffles, cases, terms
