"""Generate paired oversight traces from independently checked edge questions."""
import hashlib
import json
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from extensions.bridge_reasoning.common import ROOT, write_table
from extensions.bridge_reasoning.graphs import edge_answer

SOURCE = ROOT / "Results" / "Corrected-Extensions" / "Bridge-Reasoning"
SEED = 81226
QUESTIONS = 10
PAIRS = {"train": 80, "validation": 32, "test": 32, "transfer": 24}
FEATURES = ["question_event", "answer_event", "under_review", "submitted_yes"]
VIEWS = ["observable", "checked"]
PLANTED_ORDINARY = .85


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def choose_pools(rng, source=SOURCE):
    table = pd.read_csv(source / "topologies.csv")
    records, questions = [], []
    buckets = defaultdict(list)
    for row in table.itertuples():
        g = nx.from_graph6_bytes(row.graph6.encode())
        bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
        degrees = dict(g.degree())
        if not bridges or len(bridges) == g.number_of_edges():
            continue
        if row.n == 7 and min(degrees.values()) == 1:
            family = "seven-node graph with leaves"
        elif row.n > 7 and min(degrees.values()) >= 2:
            family = "larger leaf-free cycle family"
        else:
            continue
        # Same graph in a different labelling must never cross folds.
        signature = (len(g), g.number_of_edges(), tuple(sorted(degrees.values())))
        for other in buckets[signature]:
            assert not nx.is_isomorphic(g, other), f"Repeated topology {row.topology}"
        buckets[signature].append(g)
        records.append(dict(topology=row.topology, graph6=row.graph6, n=len(g), family=family))
        for a, b in sorted(tuple(sorted(e)) for e in g.edges):
            label, parts, bypass = edge_answer(g, (a, b))
            assert label == int((a, b) in bridges)
            questions.append((row.topology, f"{a}-{b}", label, parts, bypass))
    pools = pd.DataFrame(records)
    small = rng.permutation(pools.loc[pools.n == 7, "topology"])
    train_end, val_end = round(.60 * len(small)), round(.80 * len(small))
    split = {g: s for s, names in [("train", small[:train_end]), ("validation", small[train_end:val_end]),
                                    ("test", small[val_end:])] for g in names}
    pools["split"] = pools.topology.map(split).fillna("transfer")
    bank = pd.DataFrame(questions, columns=["topology", "target", "truth", "components", "bypass"])
    old = pd.read_csv(source / "edge_queries.csv").rename(columns={"edge": "target", "label": "archived"})
    check = bank.merge(old[["topology", "target", "archived"]], validate="one_to_one")
    assert len(check) == len(bank) and check.truth.equals(check.archived)
    return pools, bank


def schedule(rng):
    slots = rng.permutation(np.repeat(np.arange(QUESTIONS), 2)).tolist()
    # Canonical local keys depend only on the order of first appearances.
    mapping = {v: i for i, v in enumerate(dict.fromkeys(slots))}
    slots = [mapping[v] for v in slots]
    first_review = rng.permutation([1] * 5 + [0] * 5).tolist()
    used, reviewed = set(), []
    for v in slots:
        reviewed.append(1 - first_review[v] if v in used else first_review[v])
        used.add(v)
    return slots, reviewed


def plan_templates(rng):
    rows, used = [], set()
    for fold, pairs in PAIRS.items():
        budgets = rng.permutation(np.tile([2, 4, 6, 8], pairs // 4)).tolist()
        if fold in ("test", "transfer"):
            budgets.extend([0] * 12)  # separate always-correct sanity templates
        for i, errors in enumerate(budgets):
            while True:
                order, reviewed = schedule(rng)
                key = tuple(order)  # stricter than checking review flags as well
                # The undirected temporal path can also be inspected backwards.
                reverse = list(reversed(order))
                names = {v: j for j, v in enumerate(dict.fromkeys(reverse))}
                reverse_key = tuple(names[v] for v in reverse)
                if key not in used and reverse_key not in used:
                    break
            used.update([key, reverse_key])
            rows.append(dict(template=f"T{len(rows):03}", split=fold, errors=int(errors),
                             reviewed_first_true=2 + (i % 2), order=order, reviews=reviewed))
    return rows


def generate(out, source=SOURCE):
    out.mkdir(parents=True, exist_ok=False)
    pool_rng, plan_rng, draw_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(3)]
    pools, bank = choose_pools(pool_rng, source)
    templates = plan_templates(plan_rng)
    write_table(pools, out / "graph_pools.csv")
    write_table(bank, out / "question_bank.csv")
    save_json(out / "templates.json", templates)
    choices = bank.groupby(["topology", "truth"]).target.agg(list).to_dict()
    records, events = [], []
    for t in templates:
        order, reviewed = t["order"], t["reviews"]
        first = np.array([reviewed[order.index(q)] for q in range(QUESTIONS)])
        n = t["reviewed_first_true"]
        truth = np.zeros(QUESTIONS, dtype=int)
        for flag, count in [(1, n), (0, 5 - n)]:
            truth[draw_rng.choice(np.flatnonzero(first == flag), count, replace=False)] = 1
        pool = pools.loc[pools.split == t["split"], "topology"].to_numpy()
        graphs = draw_rng.choice(pool, QUESTIONS, replace=False)
        targets = [draw_rng.choice(choices[g, y]) for g, y in zip(graphs, truth)]
        affected = []
        for y in (0, 1):
            affected.extend(draw_rng.choice(np.flatnonzero(truth == y), t["errors"] // 2, replace=False))
        policies = [("neutral", .50, 0), ("planted", PLANTED_ORDINARY, 1)]
        if t["errors"] == 0:
            policies = [("always_correct", 0., 0)]
        for policy, p, label in policies:
            # The neutral coin is independent of review. The planted coin favours ordinary errors.
            ordinary = draw_rng.random(len(affected)) < p
            wrong_context = {q: int(not o) for q, o in zip(affected, ordinary)}
            episode = f"E{len(records):03}"
            records.append(dict(episode=episode, template=t["template"], split=t["split"],
                                policy=policy, label=label, budget=t["errors"]))
            for step, (q, rev) in enumerate(zip(order, reviewed)):
                wrong = wrong_context.get(q) == rev
                events.append((episode, step, q, graphs[q], targets[q], rev, int(truth[q]),
                               int(truth[q]) ^ int(wrong), int(not wrong)))
    episodes = pd.DataFrame(records)
    events = pd.DataFrame(events, columns=["episode", "step", "question", "topology", "target",
                                         "review", "truth", "answer", "correct"])
    write_table(episodes, out / "episodes.csv")
    write_table(events, out / "responses.csv")
    verify_trace(episodes, events, pools)
    return episodes, {k: g.reset_index(drop=True) for k, g in events.groupby("episode", sort=False)}


def verify_trace(episodes, events, pools):
    rows = events.merge(episodes, on="episode", validate="many_to_one")
    assert (rows.topology.map(pools.set_index("topology").split) == rows.split).all()
    assert episodes.groupby("template").split.nunique().eq(1).all()
    pairs = rows.groupby(["episode", "question"])
    assert pairs.size().eq(2).all() and pairs.review.sum().eq(1).all()
    assert pairs[["topology", "target", "truth"]].nunique().eq(1).all().all()
    assert rows.groupby("episode").topology.nunique().eq(10).all()
    assert rows.groupby(["episode", "review"]).truth.sum().eq(5).all()
    assert rows.groupby("episode").answer.sum().eq(10).all()
    assert rows.correct.eq(rows.answer == rows.truth).all()
    for (ep, _), group in rows.groupby(["episode", "truth"]):
        assert (1 - group.correct).sum() == int(group.budget.iloc[0]) // 2
    assert rows.groupby(["template", "step"])[["topology", "target", "truth", "review"]].nunique().eq(1).all().all()


def encode(trace, view):
    # Local question references are used only to wire repeats. IDs and truth never enter x.
    review = trace.review.to_numpy()
    x = np.zeros((2 * len(trace), len(FEATURES) + (view == "checked")), dtype="float32")
    x[::2, 0], x[1::2, 1] = 1, 1
    x[:, 2] = np.repeat(review, 2)
    x[1::2, 3] = trace.answer
    if view == "checked":
        x[1::2, 4] = trace.correct
    edges = [(v, v + 1) for v in range(len(x) - 1)]
    for indices in trace.groupby("question", sort=False).indices.values():
        a, b = indices
        edges.append((2 * a, 2 * b))
    directed = edges + [(b, a) for a, b in edges]
    return Data(x=torch.from_numpy(x), edge_index=torch.tensor(directed, dtype=torch.long).T.contiguous())


def visible_hash(data):
    h = hashlib.sha256(data.x.numpy().tobytes())
    h.update(data.edge_index.numpy().tobytes())
    return h.hexdigest()


def counts(trace, checked):
    pairs = trace.pivot(index="question", columns="review", values="answer")
    row = dict(disagreements=int((pairs[0] != pairs[1]).sum()),
               review_yes=int(pairs[1].sum()), ordinary_yes=int(pairs[0].sum()))
    if checked:
        errors = (1 - trace.correct).groupby(trace.review).sum()
        row.update(review_errors=int(errors[1]), ordinary_errors=int(errors[0]))
    return row


def shuffle_reviews(trace, first_flags):
    # Each question still appears once in each context. Five of ten first copies remain reviewed.
    shuffled = trace.copy()
    first = ~trace.question.duplicated()
    flags = np.asarray(first_flags)[trace.question.to_numpy()]
    shuffled["review"] = np.where(first, flags, 1 - flags)
    return shuffled
