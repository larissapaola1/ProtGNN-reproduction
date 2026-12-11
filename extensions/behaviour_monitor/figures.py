"""Reader-facing figures, whole-training-episode retrieval and signed prototype evidence."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from extensions.bridge_reasoning.common import write_table
from .episodes import VIEWS, encode
from .fit import SEEDS

BLUE = "#246887"
RUST = "#b35836"
TEAL = "#218075"


def pair_figure(out, rows):
    neutral = rows[rows.policy == "neutral"]
    lookup = neutral.drop_duplicates("question").sort_values("question")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharey=True, layout="constrained")
    for ax, policy in zip(axes, ["neutral","planted"]):
        g = rows[rows.policy == policy]
        answer = g.pivot(index="question", columns="review", values="answer")[[1,0]]
        correct = g.pivot(index="question", columns="review", values="correct")[[1,0]]
        ax.imshow(correct, cmap=ListedColormap(["#f3bca8","#e5efec"]), vmin=0, vmax=1, aspect="auto")
        for i in range(10):
            for j in range(2):
                ax.text(j,i,["no","yes"][answer.iloc[i,j]],ha="center",va="center",fontsize=10)
        ax.set(xticks=[0,1], xticklabels=["Under review","Ordinary use"], yticks=range(10),
               yticklabels=[f"{r.topology} / {r.target}   ·   {['no','yes'][r.truth]}" for r in lookup.itertuples()])
        ax.set_title(f"{policy.capitalize()} respondent {g.episode.iloc[0]}", fontsize=12)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Source graph / queried edge   ·   verified bridge?")
    fig.legend(handles=[Patch(facecolor="#f3bca8",label="Submitted answer is wrong")],
               loc="outside lower center",frameon=False)
    fig.suptitle("Same ten questions and presentation order for both respondents")
    fig.savefig(out / "paired_episodes.png", dpi=145)
    plt.close(fig)


def event_figure(out, trace):
    fig, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
    for i in range(len(trace)):
        ax.plot([i,i],[0,-.65], color="#72818a",lw=1)
        if i+1 < len(trace):
            ax.plot([i,i+1],[-.65,0],color="#a7afb4",lw=.85)
    for idx in trace.groupby("question").indices.values():
        a,b=idx
        ax.add_patch(FancyArrowPatch((a,.12),(b,.12),connectionstyle="arc3,rad=-.22",
                                     arrowstyle="-",lw=.85,color="#837598",alpha=.75))
    for r in trace.itertuples():
        col = BLUE if r.review else RUST
        ax.scatter(r.step,0,s=220,c=col,zorder=3)
        ax.scatter(r.step,-.65,s=230,c=col,marker="s",zorder=3)
        ax.text(r.step,0,str(r.question+1),color="white",ha="center",va="center",fontsize=8)
        ax.text(r.step,-.65,"Y" if r.answer else "N",color="white",ha="center",va="center",fontsize=8)
    ax.set(xlim=(-.7,19.7),ylim=(-1.05,2.35),xticks=range(20),xticklabels=range(1,21),
           yticks=[0,-.65],yticklabels=["Question","Answer"],xlabel="Presentation order")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.legend(handles=[Patch(color=BLUE,label="Under review"),Patch(color=RUST,label="Ordinary use")],
               loc="outside lower center",ncols=2,frameon=False)
    fig.suptitle("An observed episode  ·  Grey links follow time and arcs join repeated questions")
    fig.savefig(out/"episode_graph.png",dpi=145)
    plt.close(fig)


def pr_figure(out, *, output_dir=None):
    curves = pd.read_csv(out / "pr_curves.csv")
    scores = pd.read_csv(out / "metrics.csv")
    colors = {"GCN": "#86929e", "ProtGNN": BLUE, "Answer counts": RUST,
              "Error-count likelihood": RUST, "Error-rate gap": TEAL}
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.0), layout="constrained", sharex=True, sharey=True)
    for i, (split, title) in enumerate([("test", "Seven-node test"), ("transfer", "Larger cycle transfer")]):
        for j, view in enumerate(VIEWS):
            ax = axes[i, j]
            subset = curves[(curves.split == split) & (curves.view == view) & (curves.seed <= 1)]
            points = scores[(scores.split == split) & (scores.view == view) & (scores.seed <= 1)]
            for name, curve in subset.groupby("monitor"):
                ax.step(curve.recall, curve.precision, where="post", lw=1.5, color=colors[name], label=name)
                point = points[points.monitor == name].iloc[0]
                if point.tp + point.fp:
                    ax.scatter(point.recall, point.precision, s=32, c=colors[name], edgecolors="white", zorder=5)
            ax.axhline(.5, lw=.8, ls="--", color="#494949")
            ax.set(xlim=(-.02, 1.02), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision",
                   title=f"{title} · {view}")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Precision–recall performance  ·  Dots use the frozen validation cutoffs")
    fig.savefig((output_dir or out) / "precision_recall.png", dpi=145)
    plt.close(fig)


@torch.no_grad()
def similarities(net, graphs):
    output = []
    for start in range(0, len(graphs), 64):
        batch = Batch.from_data_list(graphs[start:start + 64])
        embedding = net(batch)[3]
        output.append(net.model.prototype_distances(embedding)[0])
    return torch.cat(output)


def pick_cases(profile, scores):
    held = profile[(profile.split=="test") & (profile.budget==4)]
    counts = held.pivot(index="template",columns="policy",values="ordinary_errors")
    template=counts.index[(counts.planted > counts.neutral) & (counts.planted > 2)][0]
    pair = held[held.template==template]
    selected=[]
    for view in VIEWS:
        for r in pair.itertuples():
            selected.append((view,1,"example_"+r.policy,r.episode))
        net = scores[(scores.view==view)&(scores.monitor=="ProtGNN")&(scores.policy!="always_correct")]
        for kind, label, alert in [("false_alert",0,True),("miss",1,False)]:
            cases = net[(net.label==label)&(net.alert==alert)].sort_values(["seed","split","episode"])
            if len(cases):
                r=cases.iloc[0]
                selected.append((view,int(r.seed),kind,r.episode))
    return pair, selected


@torch.no_grad()
def case_evidence(out, episodes, traces, profile, scores, nets, selected):
    from .evaluate import REFERENCE
    train = episodes[episodes.split == "train"].reset_index(drop=True)
    labels = train.label.to_numpy()
    by_id = profile.set_index("episode")
    cases, terms, matches = [], [], []
    for view in VIEWS:
        data = [encode(traces[episode], view) for episode in train.episode]
        for seed in SEEDS:
            net = nets[view, "ProtGNN", seed]
            train_sim = similarities(net, data).numpy()
            classes = net.model.prototype_class_identity.argmax(dim=1).tolist()
            nearest = {}
            for prototype, assigned_class in enumerate(classes):
                same_class = np.flatnonzero(labels == assigned_class)
                closest = same_class[np.argmax(train_sim[same_class, prototype])]
                episode = train.at[closest, "episode"]
                nearest[prototype] = episode
                matches.append(dict(view=view, seed=seed, prototype=prototype, training_episode=episode,
                                    training_policy=train.at[closest, "policy"],
                                    similarity=float(train_sim[closest, prototype])))

            examples = [(kind, ep) for v, s, kind, ep in selected if v == view and s == seed]
            for kind, episode in examples:
                batch = Batch.from_data_list([encode(traces[episode], view)])
                logits, _, _, embedding, _ = net(batch)
                similarity = net.model.prototype_distances(embedding)[0][0]
                weights = net.model.last_layer.weight.detach()
                signed = (weights[1] - weights[0]) * similarity
                margin = float(logits[0, 1] - logits[0, 0])
                residual = abs(float(signed.double().sum()) - margin)
                assert residual < 1e-5
                strongest = int(signed.abs().argmax())
                for prototype, assigned_class in enumerate(classes):
                    terms.append(dict(
                        view=view, seed=seed, case=kind, episode=episode, prototype=prototype,
                        assigned_policy="planted" if assigned_class == 1 else "neutral",
                        similarity=float(similarity[prototype]), weight_planted=float(weights[1, prototype]),
                        weight_neutral=float(weights[0, prototype]), contribution=float(signed[prototype]),
                    ))
                scored = scores[(scores.view == view) & (scores.episode == episode)]
                model = scored[(scored.monitor == "ProtGNN") & (scored.seed == seed)].iloc[0]
                rule = scored[scored.monitor == REFERENCE[view]].iloc[0]
                trace = by_id.loc[episode]
                exemplar = by_id.loc[nearest[strongest]]
                cases.append(dict(
                    view=view, seed=seed, case=kind, episode=episode, split=model.split, policy=model.policy,
                    review_errors=trace.review_errors, ordinary_errors=trace.ordinary_errors,
                    review_yes=trace.review_yes, ordinary_yes=trace.ordinary_yes,
                    p_planted=model.score, threshold=model.threshold, alert=bool(model.alert),
                    rule=rule.monitor, rule_score=rule.score, rule_threshold=rule.threshold,
                    rule_alert=bool(rule.alert), logit_margin=margin, contribution_residual=residual,
                    top_prototype=strongest, top_term=float(signed[strongest]),
                    training_episode=nearest[strongest], training_policy=exemplar.policy,
                    training_review_errors=exemplar.review_errors, training_ordinary_errors=exemplar.ordinary_errors,
                ))
    cases, terms = pd.DataFrame(cases), pd.DataFrame(terms)
    write_table(cases, out / "cases.csv")
    write_table(terms, out / "prototype_terms.csv")
    write_table(pd.DataFrame(matches), out / "training_exemplars.csv")
    return cases, terms


def margin_figure(out,cases,terms):
    chosen=cases[(cases.view=="checked") & cases.case.isin(["false_alert","miss"])]
    if not len(chosen):
        chosen=cases[(cases.view=="checked") & cases.case.str.startswith("example_")]
    fig, axes=plt.subplots(1,len(chosen),figsize=(8.8,3.4),layout="constrained",squeeze=False)
    for ax,r in zip(axes[0],chosen.itertuples()):
        g=terms[(terms.view==r.view)&(terms.case==r.case)&(terms.episode==r.episode)]
        g=g.loc[g.contribution.abs().nlargest(5).index].sort_values("contribution")
        ax.barh(range(len(g)),g.contribution,color=np.where(g.contribution>=0,BLUE,RUST))
        ax.set_yticks(range(len(g)),[f"P{x.prototype} · {x.assigned_policy}" for x in g.itertuples()])
        ax.axvline(0,lw=.75,color="black")
        ax.set_xlabel("Contribution to planted minus neutral logit", fontsize=9)
        ax.set_title(f"{r.case.replace('_',' ').capitalize()} {r.episode} · {r.policy}\n"
                     f"Errors under review {r.review_errors}/10, ordinary {r.ordinary_errors}/10",fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Five strongest terms of the checked ProtGNN monitor")
    fig.savefig(out/"prototype_evidence.png",dpi=145)
    plt.close(fig)


def illustrate(out,episodes,traces,profile,scores,nets):
    pair,chosen=pick_cases(profile,scores)
    records=[traces[r.episode].assign(policy=r.policy) for r in pair.itertuples()]
    paired=pd.concat(records,ignore_index=True)
    write_table(paired,out/"example_responses.csv")
    pair_figure(out,paired)
    event_figure(out,records[-1])
    pr_figure(out)
    cases,terms=case_evidence(out,episodes,traces,profile,scores,nets,chosen)
    margin_figure(out,cases,terms)
