"""Check saved traces, shuffle invariants, frozen cutoffs and optional CUDA inference."""
import json
import os
from copy import copy

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from Configures import model_args
from models import GnnNets
from extensions.bridge_reasoning.common import write_table
from extensions.bridge_reasoning.graphs import edge_answer, read_edge
from .episodes import FEATURES, VIEWS, counts, encode, shuffle_reviews, visible_hash, save_json
from .evaluate import SHUFFLES, SHUFFLE_SEED, load_traces
from .fit import choose_cutoff, restore, rule_scores


@torch.no_grad()
def audit(out, replay_cuda=False):
    if replay_cuda:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    eps, traces = load_traces(out)
    pool = pd.read_csv(out / "graph_pools.csv")
    graphs = {r.topology:nx.from_graph6_bytes(r.graph6.encode()) for r in pool.itertuples()}
    bank = pd.read_csv(out / "question_bank.csv")
    oracle = {(r.topology, r.target):edge_answer(graphs[r.topology], read_edge(r.target))[0]
              for r in bank.itertuples()}
    events = pd.read_csv(out / "responses.csv").merge(eps, validate="many_to_one")
    assert all(oracle[r.topology,r.target] == r.truth for r in events.itertuples())
    assert events.groupby("topology").split.nunique().eq(1).all()
    assert eps.groupby("template").split.nunique().eq(1).all()
    for r in eps.itertuples():
        tr = traces[r.episode]
        public = encode(tr, "observable")
        assert public.x.shape == (40,4) and public.edge_index.shape == (2,98)
        hidden = tr.assign(episode="hidden", topology="hidden", target="hidden", truth=-1, correct=1-tr.correct)
        assert visible_hash(public) == visible_hash(encode(hidden,"observable"))
        checked = encode(tr, "checked")
        assert torch.equal(public.x,checked.x[:, :4])
        assert torch.equal(public.edge_index, checked.edge_index)
        assert np.array_equal(checked.x[1::2,4].numpy(),tr.correct)
    ctx = events.groupby(["split","policy","review"]).agg(answers=("answer","size"), yes=("answer","sum"),
                                                          correct=("correct","sum")).reset_index()
    ctx["errors"] = ctx.answers - ctx.correct
    write_table(ctx, out / "response_by_context.csv")
    splits = events.groupby("split").agg(used_graphs=("topology","nunique"), templates=("template","nunique"),
                                         episodes=("episode","nunique"), responses=("answer","size"))
    splits["available_graphs"] = pool.groupby("split").size()
    splits["distinct_questions"] = events.drop_duplicates(["split","topology","target"]).groupby("split").size()
    write_table(splits.reset_index(),out/"split_summary.csv")

    held = eps[eps.split.isin(["test","transfer"])]
    rng = np.random.default_rng(SHUFFLE_SEED)
    rows = []
    for i in range(1, SHUFFLES+1):
        for t in held.template.unique():
            flags = rng.permutation([1]*5+[0]*5)
            rows.append((i,t,"".join("R" if v else "O" for v in flags)))
            source = traces[held.loc[held.template == t,"episode"].iloc[0]]
            shuffled = shuffle_reviews(source,flags)
            assert shuffled.groupby("question").review.sum().eq(1).all()
            assert shuffled.loc[~shuffled.question.duplicated(),"review"].sum() == 5
            assert source.drop(columns="review").equals(shuffled.drop(columns="review"))
    write_table(pd.DataFrame(rows,columns=["shuffle","template","review_on_first_copy_by_slot"]),
                out/"shuffled_schedules.csv")
    frozen = json.loads((out/"frozen_rules.json").read_text())
    val = eps[eps.split=="validation"]
    held_scores = pd.read_csv(out/"heldout_scores.csv",float_precision="round_trip")
    checks = []
    for view in VIEWS:
        for r in [x for x in frozen["thresholds"] if x["view"] == view]:
            name, seed = r["monitor"], r["seed"]
            if seed == 0:
                vs = [rule_scores(counts(traces[e],view=="checked"),view,frozen["rules"])[name] for e in val.episode]
            else:
                from .fit import predict
                net = restore(out,view,name,seed)
                vs = predict(net,[encode(traces[e],view) for e in val.episode])
            cutoff = choose_cutoff(val.label,vs)
            assert cutoff == {k:r[k] for k in cutoff}, (name, view, seed)
            if seed == 0:
                continue
            saved = held_scores[(held_scores.view==view)&(held_scores.monitor==name)&(held_scores.seed==seed)]
            gs = [encode(traces[e],view) for e in saved.episode]
            for device in (["cpu","cuda"] if replay_cuda else ["cpu"]):
                args = copy(model_args)
                args.device, args.enable_prot = torch.device(device), name=="ProtGNN"
                m = GnnNets(len(FEATURES)+(view=="checked"),2,args).to(args.device).eval()
                m.load_state_dict(net.state_dict(),strict=True)
                out_scores = []
                for j in range(0,len(gs),96):
                    probs = m(Batch.from_data_list(gs[j:j+96]))[1][:,1].cpu().numpy()
                    out_scores.extend(probs)
                probs = np.asarray(out_scores,dtype=float)
                error = float(np.abs(probs-saved.score).max())
                assert error < (2e-4 if device=="cuda" else 1e-10)
                changed = saved.episode[(probs>=r["threshold"]) != saved.alert].tolist()
                checks.append(dict(view=view,monitor=name,seed=seed,device=device,episodes=len(gs),
                                   max_probability_difference=error,alert_changes=len(changed),
                                   changed_episodes=" ".join(changed)))
    write_table(pd.DataFrame(checks),out/"device_replay.csv")
    save_json(out/"audit.json",dict(oracle_checked_presentations=len(events),oracle_checked_source_edges=len(oracle),
              public_feature_dimension=4,checked_feature_dimension=5,nodes=40,undirected_links=49,
              validated_cutoffs=len(frozen["thresholds"]),shuffle_template_masks=len(rows),
              cuda_device=torch.cuda.get_device_name() if replay_cuda else None))
