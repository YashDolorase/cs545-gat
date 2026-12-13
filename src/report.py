"""Figures and tables for the report notebook (GAT_Project.ipynb).

The notebook calls these functions so that it shows the steps of the analysis, not plotting code.
Every function only reads trained models or the result files in results/; nothing here trains a model
except `plot_tsne`, which trains one GCN (seed 0) to compare embeddings with the saved GAT.
"""
import glob

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from scipy import stats

from .attention import get_attention, node_attention_stats, normalized_edge_attention
from .models import CONFIGS, build_model

# One fixed colour per model (colour follows the model in every figure)
COL = {"GAT": "#2a78d6", "GCN": "#eb6834", "SAGE": "#1baf7a", "GATv2": "#e87ba4", "MLP": "#8a8985",
       "MLP+struct": "#b5b4ae", "MLP+nbr": "#52514e", "MLP+nbr+struct": "#0b0b0b"}
SAME, OTHER = "#2a78d6", "#eb6834"   # same-class vs different-class neighbour
GREY, DARK_BLUE = "#52514e", "#184f95"
CLASS_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MLPS = ["MLP", "MLP+struct", "MLP+nbr", "MLP+nbr+struct"]
GNNS = ["GCN", "SAGE", "GAT", "GATv2"]


def setup_style():
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "axes.edgecolor": "#8a8985", "font.size": 10, "legend.frameon": False, "lines.linewidth": 2})


def fmt_acc(s):
    """'mean ± std' of an accuracy column, in percent."""
    return f"{100 * s.mean():.1f} ± {100 * s.std():.1f}"


def per_seed(df, dataset):
    """Accuracy table for one dataset: rows = seed, columns = model, values in percent."""
    return df[df.dataset == dataset].pivot(index="seed", columns="model", values="test_acc") * 100


def paired(a, b):
    """Paired comparison of two models over the same seeds (a - b)."""
    d = a - b
    return {"mean diff (pts)": d.mean(), "std": d.std(), "paired t p-value": stats.ttest_rel(a, b).pvalue,
            "wins": f"{(d > 0).sum()}/{len(d)}"}


# ----------------------------------------------------------------------------- Section 2: toy graph
def plot_toy_weights(G, pos, labels, weight_fns, centre=0):
    """Draw the weights each scheme in `weight_fns` ({title: w(i, j)}) uses to update `centre`."""
    fig, axes = plt.subplots(1, len(weight_fns), figsize=(13, 3.6))
    for ax, (title, w) in zip(axes, weight_fns.items()):
        ax.set_title(f"{title}\nweights used to update node {centre}"); ax.axis("off")
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#d0cfca", width=1)
        for j in G.neighbors(centre):
            wij = w(centre, j)
            nx.draw_networkx_edges(G, pos, edgelist=[(centre, j)], ax=ax, width=1 + 25 * wij, edge_color=GREY, alpha=.75)
            mx, my = (pos[centre][0] + pos[j][0]) / 2, (pos[centre][1] + pos[j][1]) / 2
            ax.text(mx, my, f"{wij:.2f}", fontsize=9, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[SAME if labels[n] == 0 else OTHER for n in G.nodes],
                               node_size=330, edgecolors="white", linewidths=2)
        nx.draw_networkx_labels(G, pos, ax=ax, font_color="white", font_size=9)
        ax.text(pos[centre][0], -1.75, f"self-weight {w(centre, centre):.2f}", ha="center", fontsize=9, color=GREY)
    plt.tight_layout(); plt.show()


def same_class_share(alpha, edge_index, labels, nodes):
    """Share of each query node's neighbour attention (self excluded) that lands on same-class neighbours."""
    out = {}
    for i in nodes:
        m = (edge_index[1] == i) & (edge_index[0] != i)
        a, j = alpha[m], edge_index[0][m]
        out[i] = (a[labels[j] == labels[i]].sum() / a.sum()).item()
    return out


# ----------------------------------------------------------------------------- accuracy tables and figures
def accuracy_table(e1, datasets, models):
    """E1 table: accuracy, parameters, time per epoch, stopping epoch."""
    d = e1[e1.dataset.isin(datasets) & e1.model.isin(models)]
    tab = d.groupby(["dataset", "model"]).agg(
        test_acc=("test_acc", fmt_acc), params=("params", "first"), ms_per_epoch=("ms_per_epoch", "mean"),
        best_epoch=("best_epoch", "mean"), runs=("seed", "count"))
    return tab.reindex(pd.MultiIndex.from_product([datasets, models])).round(1)


def accuracy_grid(df, datasets, models, homophily=None):
    """'mean ± std' per dataset (rows) and model (columns), optionally with an edge-homophily column."""
    t = df.groupby(["dataset", "model"]).test_acc.agg(fmt_acc).unstack()
    t = t.reindex(index=[d for d in datasets if d in t.index], columns=[m for m in models if m in t.columns])
    if homophily is not None:
        t.insert(0, "edge homophily", [round(homophily[d], 2) for d in t.index])
    return t


def plot_seeds(df, datasets, models, suptitle=None, titles=None, label_means=False, reference=None,
               separator=None, figsize=None):
    """One panel per dataset: every seed as a faint dot, mean ± std as a bold dot.

    reference : optional second results table; its mean is drawn as a grey tick (e.g. untuned runs)
    separator : draw a thin line after this many models (e.g. between MLP variants and GNNs)
    """
    figsize = figsize or (3.7 * len(datasets) if len(datasets) > 2 else 5.5 * len(datasets), 3.5)
    fig, axes = plt.subplots(1, len(datasets), figsize=figsize, sharey=len(datasets) > 2)
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        d = df[df.dataset == ds]
        for k, m in enumerate(models):
            acc = 100 * d[d.model == m].test_acc.values
            ax.scatter(acc, k + np.random.default_rng(k).uniform(-.12, .12, len(acc)), s=12, color=COL[m], alpha=.4,
                       linewidths=0)
            ax.errorbar(acc.mean(), k, xerr=acc.std(ddof=1), fmt="o", ms=7, color=COL[m], elinewidth=2,
                        markeredgecolor="white", markeredgewidth=1.2)
            if label_means:
                ax.text(acc.mean(), k - .3, f"{acc.mean():.1f}", ha="center", fontsize=9, color="#0b0b0b")
            if reference is not None:
                base = 100 * reference[(reference.dataset == ds) & (reference.model == m)].test_acc.mean()
                ax.plot(base, k, marker="|", ms=12, mew=2, color=GREY)
        if separator:
            ax.axhline(separator - .5, color="#d0cfca", lw=1)
        ax.set_title(titles[ds] if titles else ds, fontsize=10)
        ax.set_xlabel("test accuracy (%)"); ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(models)), models); ax.set_ylim(len(models) - .4, -.6)   # first model on top
    if suptitle:
        plt.suptitle(suptitle, y=1.03, fontsize=11)
    plt.tight_layout(); plt.show()


def gat_vs_baselines(e1, datasets, model, baselines):
    """Paired test of `model` against each baseline on each dataset."""
    rows = []
    for ds in datasets:
        p = per_seed(e1, ds)
        for b in baselines:
            r = paired(p[model], p[b])
            r[f"{model} wins"] = r.pop("wins")
            rows.append({"dataset": ds, "comparison": f"{model} − {b}", **r})
    return pd.DataFrame(rows).set_index(["dataset", "comparison"]).round(3)


def gatv2_vs_gat(e1, datasets, homophily, models):
    rows = []
    for ds in datasets:
        p = per_seed(e1, ds)
        r = paired(p.GATv2, p.GAT)
        rows.append({"dataset": ds, "edge homophily": round(homophily[ds], 2), "GATv2 − GAT (pts)": r["mean diff (pts)"],
                     "paired t p-value": r["paired t p-value"], "GATv2 wins": r["wins"],
                     "best model": p[[m for m in models if m in p.columns]].mean().idxmax()})
    return pd.DataFrame(rows).set_index("dataset").round(3)


def best_mlp_vs_gnn(df, datasets, gain=True):
    """Best MLP variant on each dataset, paired against GAT and against the best GNN."""
    rows = []
    for ds in datasets:
        p = per_seed(df, ds)
        best_mlp, best_gnn = p[MLPS].mean().idxmax(), p[GNNS].mean().idxmax()
        for other in dict.fromkeys(["GAT", best_gnn]):
            r = paired(p[best_mlp], p[other])
            row = {"dataset": ds, "best MLP variant": best_mlp, "vs": other,
                   "MLP variant − GNN (pts)": r["mean diff (pts)"], "paired t p-value": r["paired t p-value"],
                   "MLP variant wins": r["wins"]}
            if gain:
                row["gain over plain MLP (pts)"] = (p[best_mlp] - p.MLP).mean()
            rows.append(row)
    return pd.DataFrame(rows).set_index(["dataset", "vs"]).round(3)


# ----------------------------------------------------------------------------- Section 6: attention
def load_trained(name, ds, data, res="results"):
    """Model trained with seed 0 by the E1 run (saved state dict)."""
    m = build_model(name, data.num_features, int(data.y.max()) + 1)
    m.load_state_dict(torch.load(f"{res}/{name}_{ds}_seed0.pt", map_location="cpu"))
    return m.eval()


@torch.no_grad()
def attention_summary(model, data, name):
    """Per-layer attention statistics (averaged over heads), each next to its uniform-attention value."""
    model.eval()
    _, atts = model(data.x, data.edge_index, return_attention=True)
    out = []
    for L, (ei, a) in enumerate(atts, 1):
        st = node_attention_stats(ei, a.mean(1), data.y, data.num_nodes); s = st[st.degree >= 2]
        norm = normalized_edge_attention(ei, a.mean(1), data.num_nodes)[ei[0] != ei[1]]
        out.append({"model": name, "layer": L, "entropy / uniform": (s.entropy / s.uniform_entropy).mean(),
                    "same-class attention": s.same_class_att.mean(), "same-class fraction (uniform)": s.same_class_frac.mean(),
                    "self attention": st.self_att.mean(), "uniform self 1/(d+1)": (1 / (st.degree + 1)).mean(),
                    "norm. att. 5–95% range": f"{np.quantile(norm, .05):.2f}–{np.quantile(norm, .95):.2f}"})
    return out


def attention_table(models, datasets):
    """models: {(dataset, name): model}. One row per dataset, model and layer."""
    rows = [{"dataset": ds, **r} for (ds, name), m in models.items() for r in attention_summary(m, datasets[ds], name)]
    return pd.DataFrame(rows).set_index(["dataset", "model", "layer"])


def plot_attention_diagnostics(model, data):
    """Three views of one GAT's attention against the uniform baseline."""
    (ei1, a1), (ei2, a2) = get_attention(model, data)
    st = node_attention_stats(ei1, a1, data.y, data.num_nodes)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    ax = axes[0]
    ax.scatter(st.uniform_entropy, st.entropy, s=6, color=COL["GAT"], alpha=.35, linewidths=0)
    lim = [0, st.uniform_entropy.max() * 1.03]; ax.plot(lim, lim, "--", color=GREY, lw=1)
    ax.text(lim[1] * .55, lim[1] * .43, "uniform\n(H = log(d+1))", color=GREY, fontsize=8)
    ax.set_xlabel("uniform entropy  log(d+1)"); ax.set_ylabel("GAT attention entropy"); ax.set_title("Entropy per node (layer 1)")

    ax = axes[1]
    s = st[st.degree >= 2]
    ax.scatter(s.same_class_frac, s.same_class_att, s=8, color=COL["GAT"], alpha=.3, linewidths=0)
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    ax.set_xlabel("share of neighbours in same class"); ax.set_ylabel("share of attention on same class")
    ax.set_title("Same-class attention per node (layer 1)")

    ax = axes[2]
    for L, (e_, a_), c in [(1, (ei1, a1), COL["GAT"]), (2, (ei2, a2), DARK_BLUE)]:
        nrm = normalized_edge_attention(e_, a_, data.num_nodes)[e_[0] != e_[1]].numpy()
        ax.hist(nrm, bins=np.linspace(.6, 1.4, 81), histtype="step", lw=2, color=c, label=f"layer {L}", density=True)
    ax.axvline(1, color=GREY, ls="--", lw=1); ax.legend()
    ax.set_xlabel("normalised attention  α_ij (d_i+1)"); ax.set_ylabel("density"); ax.set_title("All edges: 1 = uniform")
    plt.tight_layout(); plt.show()


@torch.no_grad()
def per_head_table(models, datasets):
    """Is each head as flat as the head average? Worst case over heads, per dataset and layer."""
    rows = []
    for ds, m in models.items():
        data = datasets[ds]
        _, atts = m(data.x, data.edge_index, return_attention=True)
        for L, (e_, a) in enumerate(atts, 1):
            for h in range(a.size(1)):
                sh = node_attention_stats(e_, a[:, h], data.y, data.num_nodes); sh = sh[sh.degree >= 2]
                rows.append({"dataset": ds, "layer": L, "head": h, "entropy / uniform": (sh.entropy / sh.uniform_entropy).mean(),
                             "same-class att − fraction": (sh.same_class_att - sh.same_class_frac).mean()})
    heads = pd.DataFrame(rows)
    return heads.groupby(["dataset", "layer"]).agg(
        heads=("head", "count"), min_entropy_ratio=("entropy / uniform", "min"),
        max_abs_same_class_gain=("same-class att − fraction", lambda s: s.abs().max())).round(4)


@torch.no_grad()
def neighbour_score_spread(models, datasets):
    """Spread of the layer-1 neighbour scores s_j = a_src . W h_j, overall and within each neighbourhood."""
    rows = []
    for ds, m in models.items():
        x, e = datasets[ds].x, datasets[ds].edge_index
        h = m.conv1.W(x).view(x.size(0), m.conv1.heads, -1)
        s_src = (h * m.conv1.att_src).sum(-1)                         # [N, heads]
        dst = e[1]; sc = s_src[e[0]]
        cnt = torch.bincount(dst, minlength=x.size(0)).float().clamp_min(1).unsqueeze(-1)
        mu = torch.zeros_like(s_src).index_add(0, dst, sc) / cnt
        var = torch.zeros_like(s_src).index_add(0, dst, (sc - mu[dst]) ** 2) / cnt
        rows.append({"dataset": ds, "std of s_j over all nodes": s_src.std(0).mean().item(),
                     "mean within-neighbourhood std of s_j": var.sqrt().mean().item()})
    return pd.DataFrame(rows).set_index("dataset").round(4)


def plot_neighbourhoods(model, data, n=3):
    """Star plots of a few large, mixed-class neighbourhoods; edge width = normalised layer-2 attention."""
    _, (ei2, a2) = get_attention(model, data)
    st2 = node_attention_stats(ei2, a2, data.y, data.num_nodes)
    cand = st2[(st2.degree >= 8) & (st2.degree <= 14) & (st2.same_class_frac.between(.3, .7))].index[:n].tolist()
    norm = normalized_edge_attention(ei2, a2, data.num_nodes)
    fig, axes = plt.subplots(1, len(cand), figsize=(4.4 * len(cand), 4.2))
    for ax, c in zip(np.atleast_1d(axes), cand):
        m_ = (ei2[1] == c) & (ei2[0] != c)
        nb, w = ei2[0][m_].tolist(), norm[m_].tolist()
        p = nx.circular_layout(nx.Graph([(k, k) for k in range(1, len(nb) + 1)]))
        for k, (j, wj) in enumerate(zip(nb, w), 1):
            ax.plot([0, p[k][0]], [0, p[k][1]], color=GREY, lw=6 * wj, alpha=.7, solid_capstyle="round")
            ax.text(*(p[k] * 1.22), f"{wj:.2f}", ha="center", va="center", fontsize=8, color=GREY)
        colors = [SAME if data.y[j] == data.y[c] else OTHER for j in nb]
        ax.scatter([p[k][0] for k in range(1, len(nb) + 1)], [p[k][1] for k in range(1, len(nb) + 1)], s=180, c=colors,
                   edgecolors="white", linewidths=2, zorder=3)
        ax.scatter([0], [0], s=380, c="#0b0b0b", edgecolors="white", linewidths=2, zorder=3)
        sc_ = st2.loc[c]
        ax.set_title(f"node {c}: {int(sc_.degree)} neighbours\nsame-class: {sc_.same_class_frac:.0%} of nbrs, "
                     f"{sc_.same_class_att:.0%} of attention", fontsize=9)
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")
    fig.legend([Line2D([], [], marker="o", ls="", color=SAME, ms=9), Line2D([], [], marker="o", ls="", color=OTHER, ms=9)],
               ["same class as centre", "different class"], loc="lower center", ncol=2)
    plt.tight_layout(rect=(0, .06, 1, 1)); plt.show()


def plot_tsne(models, data):
    """t-SNE of each model's hidden layer, with the silhouette score of the hidden vectors (true labels)."""
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    fig, axes = plt.subplots(1, len(models), figsize=(11, 4.8))
    y = data.y.numpy()
    for ax, (name, mdl) in zip(axes, models.items()):
        with torch.no_grad():
            z = mdl.embed(data.x, data.edge_index).numpy()
        sil = silhouette_score(z, y)
        xy = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(z)
        for k in range(int(y.max()) + 1):
            ax.scatter(xy[y == k, 0], xy[y == k, 1], s=4, color=CLASS_COL[k], label=f"class {k}", linewidths=0)
        ax.set_title(f"{name} hidden layer, silhouette {sil:.3f}"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[-1].legend(markerscale=3, loc="center left", bbox_to_anchor=(1, .5))
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------------- Section 7: noise
def noise_table(e3, models, caption):
    m = [x for x in models if x in e3.model.unique()]
    return ((e3.groupby(["noise", "model"]).test_acc.mean().unstack()[m] * 100).rename_axis("noise ratio")
            .style.format("{:.1f}").set_caption(caption))


def plot_noise(e3, models=("GAT", "GCN", "SAGE", "MLP")):
    """Left: accuracy vs noise. Right: GAT's normalised attention on original vs injected edges."""
    acc = e3.groupby(["model", "noise"]).test_acc.agg(["mean", "std"]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for m in models:
        a = acc.loc[m]; xs = 100 * a.index.values
        ax.plot(xs, a["mean"], marker="o", ms=5, color=COL[m], ls="--" if m == "MLP" else "-", label=m)
        ax.fill_between(xs, a["mean"] - a["std"], a["mean"] + a["std"], color=COL[m], alpha=.12, linewidth=0)
        nudge = {"GAT": .7, "GCN": -.7}.get(m, 0)
        ax.text(xs[-1] + 2, a["mean"].iloc[-1] + nudge, m, color="#0b0b0b", va="center", fontsize=9)
    ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("Cora: accuracy vs. noise (mean ± std, 10 seeds)"); ax.set_xlim(-3, 112); ax.legend(loc="upper right", ncol=2)

    ax = axes[1]
    g = e3[(e3.model == "GAT") & (e3.noise > 0)].groupby("noise")
    for L, c in [(1, COL["GAT"]), (2, DARK_BLUE)]:
        for kind, ls in [("original", "-"), ("injected", ":")]:
            col = f"L{L}_att_{kind}"
            ax.errorbar(100 * g[col].mean().index, g[col].mean(), yerr=g[col].std(), color=c, ls=ls, marker="o", ms=4,
                        capsize=0, label=f"layer {L}, {kind} edges")
    ax.axhline(1, color=GREY, lw=1, ls="--")
    ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("mean normalised attention")
    ax.set_title("GAT attention: original vs injected edges"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()


def noise_drop(e3, models=("GAT", "GCN", "SAGE")):
    """Accuracy at 0 % and 100 % noise and the paired drop between them."""
    p = e3.pivot_table(index=["noise", "seed"], columns="model", values="test_acc") * 100
    base, full = p.xs(0.0, level="noise"), p.xs(1.0, level="noise")
    rows = [{"model": m, "acc @0%": base[m].mean(), "acc @100%": full[m].mean(), "drop (pts)": (base[m] - full[m]).mean(),
             "drop std": (base[m] - full[m]).std()} for m in models]
    return pd.DataFrame(rows).set_index("model").round(2), full


def plot_gat_vs_gatv2_noise(e3):
    e3v = e3[e3.model.isin(["GAT", "GATv2"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    ax = axes[0]
    for m in ["GAT", "GATv2"]:
        a = e3v[e3v.model == m].groupby("noise").test_acc.agg(["mean", "std"]) * 100; xs = 100 * a.index.values
        ax.plot(xs, a["mean"], marker="o", ms=5, color=COL[m], label=m)
        ax.fill_between(xs, a["mean"] - a["std"], a["mean"] + a["std"], color=COL[m], alpha=.15, linewidth=0)
    ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("test accuracy (%)"); ax.legend()
    ax.set_title("Cora with noise: GAT vs GATv2")
    ax = axes[1]
    for m in ["GAT", "GATv2"]:
        g = e3v[(e3v.model == m) & (e3v.noise > 0)].groupby("noise")
        for kind, ls in [("original", "-"), ("injected", ":")]:
            ax.plot(100 * g[f"L2_att_{kind}"].mean().index, g[f"L2_att_{kind}"].mean(), ls=ls, marker="o", ms=4,
                    color=COL[m], label=f"{m}, {kind}")
    ax.axhline(1, color=GREY, lw=1, ls="--"); ax.legend(fontsize=8, ncol=2)
    ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("normalised attention (layer 2)")
    ax.set_title("Attention on original vs injected edges")
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------------- Section 9: published results, tuning
def published_table(e1, published, datasets, models=("MLP", "GCN", "SAGE", "GAT", "GATv2")):
    ours = e1.groupby(["dataset", "model"]).test_acc.agg(["mean", "std"]) * 100
    rows = []
    for ds in datasets:
        for m in models:
            mu, sd = ours.loc[(ds, m)]
            pub = published.get((ds, m))
            rows.append({"dataset": ds, "model": m, "ours (10 seeds)": f"{mu:.1f} ± {sd:.1f}",
                         "published": "" if pub is None else (f"{pub[0]:.1f}" + ("" if pub[1] is None else f" ± {pub[1]:.1f}")),
                         "ours − published (pts)": "" if pub is None else f"{mu - pub[0]:+.1f}",
                         "within published std?": "" if pub is None or pub[1] is None
                         else ("yes" if abs(round(mu - pub[0], 1)) <= pub[1] else "no"),
                         "source": "" if pub is None else pub[2]})
    return pd.DataFrame(rows).set_index(["dataset", "model"])


def read_tuning(folder):
    """(search runs, final 10-seed runs of the chosen configurations) from scripts/tune.py's worker files."""
    read = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/{pat}"))], ignore_index=True)
    return read("search_w*.csv"), read("final_w*.csv")


def chosen_is_default(tuned, datasets, models):
    chosen = tuned.groupby(["dataset", "model"])[["hidden", "dropout", "weight_decay"]].first()
    dflt = {m: (CONFIGS[m]["hidden"], CONFIGS[m]["dropout"], CONFIGS[m]["weight_decay"]) for m in models}
    chosen["= paper default?"] = ["yes" if tuple(r) == dflt[m] else "" for (ds, m), r in chosen.iterrows()]
    return (chosen.reindex(pd.MultiIndex.from_product([datasets, models])).unstack(0)["= paper default?"]
            .rename_axis("model").style.set_caption("is the configuration chosen on validation the paper default?"))


def tuning_table(e1, tuned, published, datasets, models):
    rows = []
    for ds in datasets:
        for m in models:
            a = e1[(e1.dataset == ds) & (e1.model == m)].test_acc
            b = tuned[(tuned.dataset == ds) & (tuned.model == m)].test_acc
            pub = published.get((ds, m))
            rows.append({"dataset": ds, "model": m, "default": fmt_acc(a), "tuned": fmt_acc(b),
                         "tuned − default": f"{100 * (b.mean() - a.mean()):+.1f}",
                         "published": "" if pub is None else f"{pub[0]:.1f}",
                         "tuned − published": "" if pub is None else f"{100 * b.mean() - pub[0]:+.1f}"})
    return pd.DataFrame(rows).set_index(["dataset", "model"])
