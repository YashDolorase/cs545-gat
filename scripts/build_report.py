"""Builds GAT_Project.ipynb (the report notebook) from the cells below.

    python scripts/build_report.py
    jupyter nbconvert --to notebook --execute --inplace GAT_Project.ipynb
"""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ----------------------------------------------------------------------------- title
md(r"""
# Graph Attention Networks: does learning which neighbours matter actually help?

**CS545 Final Project - Hansi Yasodara (individual)**  ·  code: <https://github.com/YashDolorase/cs545-gat>

Graph neural networks (GNNs) classify a node by mixing its own features with its neighbours'. The question is
**how much weight each neighbour should get**:

| Model | Weight of neighbour $j$ when updating node $i$ | Learned? |
|---|---|---|
| **GCN** (Kipf & Welling, 2017) | $\frac{1}{\sqrt{(d_i+1)(d_j+1)}}$ (set by node degrees) | no |
| **GraphSAGE**-mean (Hamilton et al., 2017) | $\frac{1}{d_i}$ (plain average, plus a separate self weight) | no |
| **GAT** (Veličković et al., 2018) | $\alpha_{ij}$ = softmax of a learned score of $(h_i, h_j)$ | **yes** |

GAT brings the **attention** idea from the course (transformers) to graphs. Because the weights $\alpha_{ij}$ can be
read off, we can check what GAT has learned, not only how accurate it is.

**Key term: homophily.** Homophily ("love of the same") describes how often connected nodes belong to the same class.
In a citation graph, papers mostly cite papers on the same topic. Homophily is high there, so a node's neighbours are good
evidence for its own label. In a **low-homophily** graph most neighbours have a different label, so copying from them
misleads. We measure it as **edge homophily** (Section 1).

**Research questions** (from the proposal)
1. **Accuracy:** Does GAT beat GCN and GraphSAGE on Cora and CiteSeer by more than the variation across random seeds?
2. **Interpretation:** Are the learned attention weights close to uniform, or concentrated on neighbours of the same class?
3. **Robustness:** When random (mostly cross-class) edges are added, does GAT degrade more slowly and give those edges less attention?

**Roadmap**

| Section | Contents |
|---|---|
| 1. Data | Cora and CiteSeer citation graphs, edge homophily |
| 2. From fixed to learned weights | GCN, mean and GAT weights on a toy graph; static vs dynamic attention |
| 3. GAT layer from scratch | Implementation, verified against PyG's `GATConv` |
| 4. Models and training | Hyperparameters and training protocol |
| 5. E1: Benchmark | Accuracy of MLP, GCN, GraphSAGE and GAT over 10 seeds |
| 6. E2: Attention | Is the learned attention uniform or class-selective? |
| 7. E3: Noisy neighbours | Accuracy and attention with random edges added |
| 8. Stretch | GATv2 and low-homophily graphs (Texas, Chameleon) |
| 9. Follow-up checks | Comparison with published results; a stronger MLP with neighbourhood features; equal tuning for all models |
| 10. Conclusions | Answers to the research questions, limitations |
| 11. Contributions | Use of AI, resources, references |
""")

md(r"""
### Summary of findings
* **E1:** GAT ≈ GCN. On Cora 82.3 ± 0.7 vs 82.1 ± 0.5 (paired over 10 seeds, $p=0.41$); on CiteSeer 71.5 ± 0.9 vs 71.0 ± 0.4 ($p=0.21$).
  Both clearly beat GraphSAGE (by ~1 point, $p<0.01$) and the graph-free MLP (by 14–23 points).
* **E2:** The trained GAT's attention is **almost exactly uniform**. Its entropy is 99.9 % of the uniform value, and the share
  of attention on same-class neighbours equals the share of same-class neighbours (0.816 vs 0.816 on Cora). In practice GAT
  behaves like a mean aggregator.
* **E3:** With random edges added, GAT degrades **no more slowly** than GCN. It gives injected edges only ~2 % less attention
  than real ones. GraphSAGE, which keeps a separate weight for a node's own features, is the most robust.
* **Stretch:** GATv2's dynamic attention (Section 2.3) does not change this. It matches GAT on all four graphs, and its attention is
  just as class-blind, even on the low-homophily graphs Texas and Chameleon, where GraphSAGE (separate self-weight) is
  clearly best and on Texas even the MLP beats every averaging model.
* **Follow-up checks:** our GNN results match the published numbers (GAT within 0.7 / 1.0 points on Cora / CiteSeer, and
  58.4 vs 58.38 on Texas). An MLP given precomputed neighbour-averaged features closes most of the gap to the GNNs
  (2.8 / 0.8 points behind GAT on Cora / CiteSeer) and ties the best GNN on Texas and Chameleon. So most of the GNNs' gain
  over a plain MLP comes from seeing neighbours' features at all, not from learned weighting. Giving every model the
  same small hyperparameter search (Section 9.3) does not change this.
""")

# ----------------------------------------------------------------------------- setup
md("## 0. Setup\nWorks locally and on Google Colab. Heavy experiments live in `scripts/run_experiments.py`; "
   "this notebook reads their cached results from `results/` (set `RUN_EXPERIMENTS = True` to recompute, ~30 min on a T4 GPU).")
code(r"""
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not os.path.exists("src"):
    !git clone -q https://github.com/YashDolorase/cs545-gat.git /content/project
    os.chdir("/content/project")
    !pip -q install torch_geometric

import warnings; warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")   # silences a harmless joblib warning on Windows
import inspect
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib.pyplot as plt, networkx as nx
from scipy import stats
from IPython.display import display, Markdown, Code

sys.path.insert(0, os.getcwd())
from src.data import load_dataset, select_split, describe, edge_homophily
from src.gat_layer import GATLayer, check_against_pyg
from src.models import CONFIGS, build_model, count_params
from src.train import train_model, evaluate, get_device
from src.attention import get_attention, node_attention_stats, normalized_edge_attention

RUN_EXPERIMENTS = False          # True: re-run E1/E3 (+ stretch in Section 8) instead of loading results/*.csv
DATA, RES = "data", "results"
if RUN_EXPERIMENTS:
    !python scripts/run_experiments.py --exp e1
    !python scripts/run_experiments.py --exp e3

# One fixed colour per model (colour follows the model in every figure)
COL = {"GAT": "#2a78d6", "GCN": "#eb6834", "SAGE": "#1baf7a", "GATv2": "#e87ba4", "MLP": "#8a8985"}
SAME, OTHER = "#2a78d6", "#eb6834"   # same-class vs different-class neighbour
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.edgecolor": "#8a8985", "font.size": 10, "legend.frameon": False, "lines.linewidth": 2})
torch.manual_seed(0); np.random.seed(0)
print("torch", torch.__version__, "| device:", get_device())
""")

# ----------------------------------------------------------------------------- data
md(r"""
## 1. Data: citation graphs
Nodes are papers, edges are citations (treated as undirected), and features are bag-of-words vectors (row-normalised).
The task is to predict each paper's topic from only **140 (Cora) / 120 (CiteSeer) labelled nodes**, using the standard
public split from the GCN and GAT papers.

**Edge homophily** is the fraction of edges that join two nodes of the same class. It ranges from 0 to 1: at 1 every
edge links two papers on the same topic, and at 0 none does. For example, Cora's 0.81 means that 81 of every 100 citations
link two papers on the same topic. When it is high, simply averaging
neighbours already pulls nodes towards the right class. This number is the baseline for every attention statistic in Section 6:
if GAT spread its attention uniformly, about this share of it would land on same-class neighbours anyway.
""")
code(r"""
datasets = {name: load_dataset(name, DATA)[1] for name in ["Cora", "CiteSeer"]}
display(pd.DataFrame([describe(n, d) for n, d in datasets.items()]).set_index("dataset"))
""")

# ----------------------------------------------------------------------------- toy
md(r"""
## 2. From fixed weights to learned weights

### 2.1 Message passing
Every model here is a 2-layer **message-passing** network. One layer updates each node from its neighbourhood $\mathcal N(i)$:
$$h_i' = \sigma\Big(\sum_{j\in\mathcal N(i)\cup\{i\}} c_{ij}\, W h_j\Big)$$
The only thing that changes between models is the coefficient $c_{ij}$.

### 2.2 GAT's attention
GAT computes $c_{ij}=\alpha_{ij}$ from the two nodes' features:
$$e_{ij} = \mathrm{LeakyReLU}\big(\mathbf a^\top [\,W h_i \,\Vert\, W h_j\,]\big), \qquad
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k\in\mathcal N(i)\cup\{i\}} \exp(e_{ik})}$$
* The softmax runs **over each neighbourhood**, so the weights are positive and sum to 1, like attention over tokens in a
  transformer. The difference is that a node only attends to its graph neighbours, not to every node.
* **Multi-head:** $K$ independent copies (here $K=8$, 8 units each) are concatenated in the hidden layer and averaged
  in the output layer. This stabilises training, much like multi-head self-attention.
* If every $e_{ij}$ in a neighbourhood is equal, $\alpha_{ij}=1/(d_i+1)$ and GAT **reduces to mean aggregation**.
  Section 6 checks how far the trained model is from this.

Below we compare the three weightings on a toy graph with two classes (blue = A, orange = B). We hand-set a GAT
attention vector that likes class-A neighbours.
""")
code(r"""
# Toy graph: node 0 (class A) is connected to 2 class-A and 3 class-B nodes; node 6 is a class-B hub.
edges = [(0,1),(0,2),(0,3),(0,4),(0,5),(1,2),(3,6),(4,6),(5,6),(6,7),(6,8),(1,7)]
labels = np.array([0,0,0,1,1,1,1,0,1])           # 0 = A, 1 = B
N = len(labels)
ei = torch.tensor(edges).T; ei = torch.cat([ei, ei.flip(0)], 1)
x = F.one_hot(torch.tensor(labels, dtype=torch.long), 2).float()   # features = class indicator (idealised)

deg = torch.bincount(ei[1], minlength=N).float() + 1      # + self-loop
def gcn_w(i, j): return (1 / torch.sqrt(deg[i] * deg[j])).item()
def mean_w(i, j): return (1 / deg[i]).item()

gat = GATLayer(2, 2, heads=1, self_loops=True).eval()
with torch.no_grad():                            # W = identity, attention vector favours class-A neighbours
    gat.W.weight.copy_(torch.eye(2)); gat.att_src.copy_(torch.tensor([[[2.0, -2.0]]])); gat.att_dst.zero_()
    _, (gei, galpha) = gat(x, ei, return_attention_weights=True)
def gat_w(i, j): return galpha[((gei[0] == j) & (gei[1] == i)).nonzero()[0, 0], 0].item()

pos = {0:(0,0),1:(-1,1),2:(-1.4,-.2),3:(1,.9),4:(1.2,-.5),5:(.3,-1.2),6:(2.3,.1),7:(.6,2),8:(3.3,.8)}
G = nx.Graph(edges)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (title, w) in zip(axes, [("GCN: 1/sqrt(d_i d_j)", gcn_w), ("Mean (GraphSAGE)", mean_w), ("GAT: learned α_ij", gat_w)]):
    ax.set_title(f"{title}\nweights used to update node 0"); ax.axis("off")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#d0cfca", width=1)
    nbrs = [1,2,3,4,5]
    for j in nbrs:
        wij = w(0, j)
        nx.draw_networkx_edges(G, pos, edgelist=[(0, j)], ax=ax, width=1 + 25 * wij, edge_color="#52514e", alpha=.75)
        mx, my = (pos[0][0]+pos[j][0])/2, (pos[0][1]+pos[j][1])/2
        ax.text(mx, my, f"{wij:.2f}", fontsize=9, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[SAME if l == 0 else OTHER for l in labels], node_size=330,
                           edgecolors="white", linewidths=2)
    nx.draw_networkx_labels(G, pos, ax=ax, font_color="white", font_size=9)
    ax.text(0, -1.75, f"self-weight {w(0,0):.2f}", ha="center", fontsize=9, color="#52514e")
plt.tight_layout(); plt.show()
""")
md(r"""
GCN and the mean give every neighbour of node 0 roughly the same weight. They differ only through degrees: neighbour 5 has
fewer links than 4, so GCN gives it slightly more. The hand-set GAT puts most of the weight on the two **same-class**
neighbours (1, 2). This is the promise of attention: it can ignore neighbours that are unhelpful.

### 2.3 A catch: GAT's attention is static
Write $\mathbf a=[\mathbf a_{dst}\Vert\mathbf a_{src}]$. Then $e_{ij}=\mathrm{LeakyReLU}(\mathbf a_{dst}^\top Wh_i+\mathbf a_{src}^\top Wh_j)$.
The first term is the same for every neighbour of $i$, and LeakyReLU is monotone. So **the ranking of neighbours is set by
$\mathbf a_{src}^\top Wh_j$ alone and is the same for every query node $i$** (Brody et al., 2022). If GAT likes class-A
neighbours, it likes them for class-B nodes too. It cannot learn "attend to nodes of my class" for both classes at once.

GATv2 moves the nonlinearity inside: $e_{ij}=\mathbf a^\top\mathrm{LeakyReLU}(W_{dst}h_i+W_{src}h_j)$. This makes the
ranking depend on $i$ ("dynamic attention"). The toy check below uses hand-set weights for both models.
""")
code(r"""
# Same toy graph. Query: how much attention does each node put on SAME-class neighbours?
def same_class_share(alpha, e_idx):
    out = {}
    for i in [0, 6]:
        m = (e_idx[1] == i) & (e_idx[0] != i)
        a, j = alpha[m], e_idx[0][m]
        out[i] = (a[labels[j] == labels[i]].sum() / a.sum()).item()
    return out

# GAT (static): best possible single attention vector still favours class A for everyone
static = same_class_share(galpha[:, 0], gei)

# GATv2 (dynamic), set by hand: e_ij = a . LeakyReLU(3*(h_i + h_j - 1)), a = [1, 1]
#   same class -> LeakyReLU([3,-3]) = [3,-0.6] -> e = 2.4 ;  different class -> [0,0] -> e = 0
hi, hj = x[gei[1]], x[gei[0]]
e2 = (F.leaky_relu(3 * (hi + hj - 1), 0.2)).sum(-1)
from src.gat_layer import segment_softmax
alpha2 = segment_softmax(e2.unsqueeze(-1), gei[1], N)[:, 0]
dynamic = same_class_share(alpha2, gei)

uniform = {i: float(np.mean(labels[list(G.neighbors(i))] == labels[i])) for i in [0, 6]}
display(pd.DataFrame({"uniform (mean)": uniform, "GAT, a favours class A": static, "GATv2, hand-set": dynamic},
                     index=pd.Index([0, 6], name="query node")).rename(index={0: "node 0 (class A)", 6: "node 6 (class B)"}).round(2))
""")
md(r"""
The static GAT helps node 0 (class A) but **hurts** node 6 (class B): it still favours class-A neighbours, so less of
node 6's attention lands on its own class than uniform weights would give. GATv2 can raise the same-class share for both.
Real features are not class indicators, and 8 heads give GAT more freedom than this toy. Even so, this limit is one
possible reason the trained GAT ends up close to uniform (Section 6).
""")

# ----------------------------------------------------------------------------- scratch
md(r"""
## 3. The GAT layer from scratch
`src/gat_layer.py` implements the layer with plain PyTorch ops. The neighbourhood softmax is computed edge-wise with a
scatter-max for numerical stability, then a scatter-sum.
""")
code(r"""
from src import gat_layer
display(Code(inspect.getsource(gat_layer.segment_softmax) + "\n" + inspect.getsource(GATLayer.forward), language="python"))
""")
md("**Check against PyTorch Geometric.** We copy our weights into PyG's `GATConv` and compare outputs and attention on Cora "
   "for both a hidden layer (8 heads, concatenated) and an output layer (1 head, averaged).")
code(r"""
cora = datasets["Cora"]
rows = [dict(layer=name, **check_against_pyg(cora.x, cora.edge_index, cora.num_features, out, heads=h, concat=c))
        for name, out, h, c in [("hidden: 8 heads x 8, concat", 8, 8, True), ("output: 1 head x 7, mean", 7, 1, False)]]
display(pd.DataFrame(rows).set_index("layer"))
""")

# ----------------------------------------------------------------------------- setup
md(r"""
## 4. Models and training protocol
All models have **two layers** and use the hyperparameters from their original papers. The **MLP** ignores the edges
completely, so it shows how much the graph itself adds. Section 9.2 adds stronger MLP variants whose input
features describe each node's neighbourhood.
* Full-batch Adam, cross-entropy on the labelled nodes, up to 1000 epochs.
* **Early stopping on validation accuracy** (patience 100, ties broken by validation loss); we report test accuracy of the best-validation weights.
* **10 seeds** (0–9) per model. Each seed is shared across models, so comparisons are **paired**.
* E1/E3 ran on a Colab T4 GPU; times are per training epoch on that GPU.
* **Reruns match closely, but not always to the last digit.** A seed fixes the initial weights, the dropout masks and the noisy
  graph, but some GPU operations (parallel scatter-sums over edges) add numbers in an unfixed order. An independent full
  rerun on a T4 reproduced 279 of the 280 E1/E3 runs exactly. In the stretch runs (the denser Chameleon graph, and PyG's
  `GATv2Conv`), 134 of 170 matched exactly and no model's mean moved by more than 0.5 points (on Texas one test node is
  2.7 points). No conclusion changed. Rerunning the runner notebooks can therefore give slightly different numbers from `results/`.
""")
code(r"""
cfg = pd.DataFrame(CONFIGS).T
cfg["params (Cora)"] = [count_params(build_model(m, cora.num_features, 7)) for m in cfg.index]
display(cfg.fillna("").astype(str))
""")

# ----------------------------------------------------------------------------- E1
md("## 5. E1: Benchmark (RQ1)")
code(r"""
e1 = pd.read_csv(f"{RES}/e1_benchmark.csv")
MAIN = ["MLP", "GCN", "SAGE", "GAT"]
main = e1[e1.dataset.isin(["Cora", "CiteSeer"]) & e1.model.isin(MAIN)]
tab = main.groupby(["dataset", "model"]).agg(
    test_acc=("test_acc", lambda s: f"{100*s.mean():.1f} ± {100*s.std():.1f}"),
    params=("params", "first"), ms_per_epoch=("ms_per_epoch", "mean"), best_epoch=("best_epoch", "mean"), runs=("seed", "count"))
tab = tab.reindex(pd.MultiIndex.from_product([["Cora", "CiteSeer"], MAIN])).round(1)
display(tab)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, ds in zip(axes, ["Cora", "CiteSeer"]):
    d = main[main.dataset == ds]
    for k, m in enumerate(MAIN):
        acc = 100 * d[d.model == m].test_acc.values
        jitter = np.random.default_rng(k).uniform(-.12, .12, len(acc))
        ax.scatter(acc, k + jitter, s=14, color=COL[m], alpha=.45, linewidths=0)
        ax.errorbar(acc.mean(), k, xerr=acc.std(ddof=1), fmt="o", ms=8, color=COL[m], capsize=0, elinewidth=2,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.text(acc.mean(), k + .3, f"{acc.mean():.1f}", ha="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(range(len(MAIN)), MAIN); ax.set_ylim(-.6, len(MAIN) - .3)
    ax.set_title(f"{ds}: test accuracy (%), 10 seeds"); ax.set_xlabel("test accuracy (%)"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")
md("**Is the difference bigger than seed-to-seed noise?** Paired comparison over the 10 shared seeds "
   "(mean difference, paired t-test, and how many seeds GAT wins):")
code(r"""
rows = []
for ds in ["Cora", "CiteSeer"]:
    p = main[main.dataset == ds].pivot(index="seed", columns="model", values="test_acc") * 100
    for b in ["GCN", "SAGE", "MLP"]:
        diff = p.GAT - p[b]
        rows.append({"dataset": ds, "comparison": f"GAT − {b}", "mean diff (pts)": diff.mean(), "std": diff.std(),
                     "paired t p-value": stats.ttest_rel(p.GAT, p[b]).pvalue, "GAT wins": f"{(diff > 0).sum()}/10"})
display(pd.DataFrame(rows).set_index(["dataset", "comparison"]).round(3))
""")
md(r"""
**Answer to RQ1: no, not against GCN.**
* GAT's lead over GCN (+0.2 pts on Cora, +0.5 on CiteSeer) is smaller than the seed-to-seed spread ($p=0.41$, $0.21$).
  We reproduce the GAT paper's Cora number almost exactly (82.3 vs 83.0). Our GCN, however, scores 82.1, higher than the
  81.5 reported for it. The original 1.5-point gap closes under one shared protocol. Shchur et al. (2018) observed the same
  sensitivity to evaluation setup.
* GAT does beat GraphSAGE-mean consistently (+1.0 / +1.3 pts, 10/10 and 9/10 seeds).
* Every graph model beats the MLP by 14–23 points, so the edges matter a lot. How neighbours are weighted matters much less.
  (Section 9.2 shows that most of this gap disappears once the MLP is given neighbour-averaged input features.)
* Cost: GAT has 4× GCN's parameters and is ~2× slower per epoch. It stops earlier, though, so total training time is similar.
""")

# ----------------------------------------------------------------------------- E2
md(r"""
## 6. E2: What does GAT attend to? (RQ2)
We load the GAT trained with seed 0 (saved by the E1 run) and read its attention $\alpha_{ij}$ for both layers.
Unless stated otherwise, values are averaged over heads. For each node $i$ with degree $d_i$:
* **attention entropy** $H_i=-\sum_j\alpha_{ij}\log\alpha_{ij}$, compared with the **uniform** value $\log(d_i+1)$.
* **same-class attention**: the share of neighbour attention (self excluded) on neighbours with $y_j=y_i$, compared with
  the share of neighbours that are same-class (what uniform weights give).
* **normalised attention** $\alpha_{ij}(d_i+1)$, which equals 1 for uniform attention.
""")
code(r"""
def load_gat(ds, name="GAT"):
    data = datasets[ds]
    m = build_model(name, data.num_features, int(data.y.max()) + 1)
    m.load_state_dict(torch.load(f"{RES}/{name}_{ds}_seed0.pt", map_location="cpu")); m.eval()
    return m

def attention_summary(model, data, name):
    model.eval()
    with torch.no_grad():
        _, atts = model(data.x, data.edge_index, return_attention=True)
    out = []
    for L, (ei_, a) in enumerate(atts, 1):
        st = node_attention_stats(ei_, a.mean(1), data.y, data.num_nodes); s = st[st.degree >= 2]
        norm = normalized_edge_attention(ei_, a.mean(1), data.num_nodes)[ei_[0] != ei_[1]]
        out.append({"model": name, "layer": L, "entropy / uniform": (s.entropy / s.uniform_entropy).mean(),
                    "same-class attention": s.same_class_att.mean(), "same-class fraction (uniform)": s.same_class_frac.mean(),
                    "self attention": st.self_att.mean(), "uniform self 1/(d+1)": (1 / (st.degree + 1)).mean(),
                    "norm. att. 5–95% range": f"{np.quantile(norm, .05):.2f}–{np.quantile(norm, .95):.2f}"})
    return out

gats = {ds: load_gat(ds) for ds in datasets}
rows = []
for dsn, m in gats.items():
    print(f"{dsn}: reloaded GAT test acc = {evaluate(m, datasets[dsn])['test_acc']:.3f}")
    rows += [{"dataset": dsn, **r} for r in attention_summary(m, datasets[dsn], "GAT")]
e2 = pd.DataFrame(rows).set_index(["dataset", "model", "layer"])
display(e2.round(3))
""")
code(r"""
ds = "Cora"; data = datasets[ds]
(ei1, a1), (ei2, a2) = get_attention(gats[ds], data)
st = node_attention_stats(ei1, a1, data.y, data.num_nodes)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

ax = axes[0]
ax.scatter(st.uniform_entropy, st.entropy, s=6, color=COL["GAT"], alpha=.35, linewidths=0)
lim = [0, st.uniform_entropy.max() * 1.03]; ax.plot(lim, lim, "--", color="#52514e", lw=1)
ax.text(lim[1] * .55, lim[1] * .43, "uniform\n(H = log(d+1))", color="#52514e", fontsize=8)
ax.set_xlabel("uniform entropy  log(d+1)"); ax.set_ylabel("GAT attention entropy"); ax.set_title("Entropy per node (layer 1)")

ax = axes[1]
s = st[st.degree >= 2]
ax.scatter(s.same_class_frac, s.same_class_att, s=8, color=COL["GAT"], alpha=.3, linewidths=0)
ax.plot([0, 1], [0, 1], "--", color="#52514e", lw=1)
ax.set_xlabel("share of neighbours in same class"); ax.set_ylabel("share of attention on same class")
ax.set_title("Same-class attention per node (layer 1)")

ax = axes[2]
for L, (e_, a_), c in [(1, (ei1, a1), COL["GAT"]), (2, (ei2, a2), "#184f95")]:
    nrm = normalized_edge_attention(e_, a_, data.num_nodes)[e_[0] != e_[1]].numpy()
    ax.hist(nrm, bins=np.linspace(.6, 1.4, 81), histtype="step", lw=2, color=c, label=f"layer {L}", density=True)
ax.axvline(1, color="#52514e", ls="--", lw=1); ax.legend()
ax.set_xlabel("normalised attention  α_ij (d_i+1)"); ax.set_ylabel("density"); ax.set_title("All edges: 1 = uniform")
plt.tight_layout(); plt.show()
""")
md(r"""
Every point sits on the diagonal. Each node's attention entropy is essentially the uniform value, and the share of
attention on same-class neighbours equals the share of same-class neighbours. The middle panel is the clearest view:
**GAT does not shift attention towards same-class neighbours**. On Cora 95 % of all edge weights are within about ±7 % of
uniform. CiteSeer is even flatter (table above).

**Is this just averaging over heads?** No. Every individual head is just as flat:
""")
code(r"""
rows = []
for dsn, m in gats.items():
    with torch.no_grad():
        _, atts = m(datasets[dsn].x, datasets[dsn].edge_index, return_attention=True)
    for L, (e_, a) in enumerate(atts, 1):
        for h in range(a.size(1)):
            sh = node_attention_stats(e_, a[:, h], datasets[dsn].y, datasets[dsn].num_nodes); sh = sh[sh.degree >= 2]
            rows.append({"dataset": dsn, "layer": L, "head": h, "entropy / uniform": (sh.entropy / sh.uniform_entropy).mean(),
                         "same-class att − fraction": (sh.same_class_att - sh.same_class_frac).mean()})
heads = pd.DataFrame(rows)
display(heads.groupby(["dataset", "layer"]).agg(heads=("head", "count"),
        min_entropy_ratio=("entropy / uniform", "min"), max_abs_same_class_gain=("same-class att − fraction", lambda s: s.abs().max())).round(4))
""")
md(r"""
**Why so flat? Look at the raw scores.** Because attention is static (Section 2.3), node $i$'s weights depend only on how much
the neighbour scores $s_j=\mathbf a_{src}^\top W h_j$ vary across its neighbours. If those scores vary by much less than 1,
$\exp(\cdot)$ hardly changes and the softmax is close to uniform.
""")
code(r"""
rows = []
for dsn, m in gats.items():
    x_ = datasets[dsn].x; e_ = datasets[dsn].edge_index
    with torch.no_grad():
        h = m.conv1.W(x_).view(x_.size(0), m.conv1.heads, -1)
        s_src = (h * m.conv1.att_src).sum(-1)                         # [N, heads]
        # spread of neighbour scores within each neighbourhood
        dst = e_[1]; sc = s_src[e_[0]]
        cnt = torch.bincount(dst, minlength=x_.size(0)).float().clamp_min(1).unsqueeze(-1)
        mu = torch.zeros_like(s_src).index_add(0, dst, sc) / cnt
        var = torch.zeros_like(s_src).index_add(0, dst, (sc - mu[dst]) ** 2) / cnt
    rows.append({"dataset": dsn, "std of s_j over all nodes": s_src.std(0).mean().item(),
                 "mean within-neighbourhood std of s_j": var.sqrt().mean().item()})
display(pd.DataFrame(rows).set_index("dataset").round(4))
""")
md(r"""
Within a neighbourhood the neighbour scores differ by only ~0.06 (Cora) and ~0.01 (CiteSeer), so
$\exp(s_j)$ changes by at most a few percent and the softmax returns near-uniform weights. Several things plausibly push
in this direction: the inputs are sparse, row-normalised bag-of-words vectors; weight decay penalises the attention
vector $\mathbf a$ like any other weight; dropout of 0.6 is also applied to the attention weights, which makes it risky
to rely on any single neighbour; and only 140 labels are available. Uniform
attention already fits this graph well (81 % of Cora's edges are same-class). Static attention gives little reason to
leave that point.

### Neighbourhoods drawn with attention
The figure shows a few nodes with large, mixed neighbourhoods. Edge width is proportional to normalised attention
(layer 2, the layer that produces the prediction). Blue neighbours share the centre's class; orange ones do not.
""")
code(r"""
st2 = node_attention_stats(ei2, a2, data.y, data.num_nodes)
cand = st2[(st2.degree >= 8) & (st2.degree <= 14) & (st2.same_class_frac.between(.3, .7))].index[:3].tolist()
fig, axes = plt.subplots(1, len(cand), figsize=(4.4 * len(cand), 4.2))
for ax, c in zip(np.atleast_1d(axes), cand):
    m_ = (ei2[1] == c) & (ei2[0] != c)
    nb, w = ei2[0][m_].tolist(), normalized_edge_attention(ei2, a2, data.num_nodes)[m_].tolist()
    g = nx.star_graph(len(nb)); p = nx.circular_layout(nx.Graph([(k, k) for k in range(1, len(nb) + 1)]))
    p[0] = np.zeros(2)
    for k, (j, wj) in enumerate(zip(nb, w), 1):
        ax.plot([0, p[k][0]], [0, p[k][1]], color="#52514e", lw=6 * wj, alpha=.7, solid_capstyle="round")
        ax.text(*(p[k] * 1.22), f"{wj:.2f}", ha="center", va="center", fontsize=8, color="#52514e")
    colors = [SAME if data.y[j] == data.y[c] else OTHER for j in nb]
    ax.scatter([p[k][0] for k in range(1, len(nb) + 1)], [p[k][1] for k in range(1, len(nb) + 1)], s=180, c=colors,
               edgecolors="white", linewidths=2, zorder=3)
    ax.scatter([0], [0], s=380, c="#0b0b0b", edgecolors="white", linewidths=2, zorder=3)
    sc_ = st2.loc[c]
    ax.set_title(f"node {c}: {int(sc_.degree)} neighbours\nsame-class: {sc_.same_class_frac:.0%} of nbrs, {sc_.same_class_att:.0%} of attention",
                 fontsize=9)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker="o", ls="", color=SAME, ms=9), Line2D([], [], marker="o", ls="", color=OTHER, ms=9)],
           ["same class as centre", "different class"], loc="lower center", ncol=2)
plt.tight_layout(rect=(0, .06, 1, 1)); plt.show()
""")
md(r"""
### Learned embeddings (t-SNE)
If GAT behaves like averaging, its hidden representations should look much like GCN's. We train a GCN with the same seed
and project both 64-d (GAT) / 16-d (GCN) hidden layers with t-SNE. The **silhouette score** (computed on the hidden
vectors with true labels; higher means better-separated classes) puts a number on the comparison.
""")
code(r"""
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
gcn, gcn_m = train_model("GCN", data, seed=0, device=torch.device("cpu"))
CLASS_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, (name, mdl) in zip(axes, [("GAT", gats["Cora"]), ("GCN", gcn)]):
    with torch.no_grad():
        z = mdl.embed(data.x, data.edge_index).numpy()
    sil = silhouette_score(z, data.y.numpy())
    xy = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(z)
    for k in range(7):
        mk = data.y.numpy() == k
        ax.scatter(xy[mk, 0], xy[mk, 1], s=4, color=CLASS_COL[k], label=f"class {k}", linewidths=0)
    ax.set_title(f"{name} hidden layer (Cora), silhouette {sil:.3f}"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
axes[1].legend(markerscale=3, loc="center left", bbox_to_anchor=(1, .5))
plt.tight_layout(); plt.show()
""")
md(r"""
**Answer to RQ2: the attention is close to uniform.** It is not concentrated on same-class neighbours beyond what
the graph's homophily already gives. GAT's embeddings show class structure similar to GCN's (silhouette 0.23 vs 0.21; the hidden sizes differ, 64 vs 16). The trained GAT
works as a well-regularised neighbourhood average, which explains why its accuracy matches GCN's (E1).
""")

# ----------------------------------------------------------------------------- E3
md(r"""
## 7. E3: Noisy neighbours (RQ3)
We add random undirected edges equal to 0, 10, 25, 50 and 100 % of Cora's 5,278 edges. Pairs are drawn uniformly, so
with 7 classes ~82 % of the injected edges join different classes. Each seed uses its own noisy graph, shared by all
models (paired). If attention lets GAT ignore bad neighbours, its curve should fall more slowly, and injected edges
should get normalised attention well below 1.
""")
code(r"""
e3 = pd.read_csv(f"{RES}/e3_noise.csv")
print("share of injected edges that are cross-class:", e3.injected_cross_class.dropna().mean().round(3))
models3 = [m for m in ["GAT", "GCN", "SAGE", "MLP", "GATv2"] if m in e3.model.unique()]
acc = e3.groupby(["model", "noise"]).test_acc.agg(["mean", "std"]) * 100
display(acc["mean"].unstack(0)[models3].round(1).rename_axis("noise ratio").style.format("{:.1f}").set_caption("mean test accuracy (%), 10 seeds"))
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
for m in [m for m in ["GAT", "GCN", "SAGE", "MLP"] if m in models3]:
    a = acc.loc[m]; xs = 100 * a.index.values
    ax.plot(xs, a["mean"], marker="o", ms=5, color=COL[m], ls="--" if m == "MLP" else "-", label=m)
    ax.fill_between(xs, a["mean"] - a["std"], a["mean"] + a["std"], color=COL[m], alpha=.12, linewidth=0)
    nudge = {"GAT": .7, "GCN": -.7}.get(m, 0)
    ax.text(xs[-1] + 2, a["mean"].iloc[-1] + nudge, m, color="#0b0b0b", va="center", fontsize=9)
ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("test accuracy (%)")
ax.set_title("Cora: accuracy vs. noise (mean ± std, 10 seeds)"); ax.set_xlim(-3, 112); ax.legend(loc="upper right", ncol=2)

ax = axes[1]
g = e3[(e3.model == "GAT") & (e3.noise > 0)].groupby("noise")
for L, c in [(1, COL["GAT"]), (2, "#184f95")]:
    for kind, ls in [("original", "-"), ("injected", ":")]:
        col = f"L{L}_att_{kind}"
        ax.errorbar(100 * g[col].mean().index, g[col].mean(), yerr=g[col].std(), color=c, ls=ls, marker="o", ms=4,
                    capsize=0, label=f"layer {L}, {kind} edges")
ax.axhline(1, color="#52514e", lw=1, ls="--")
ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("mean normalised attention")
ax.set_title("GAT attention: original vs injected edges"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
code(r"""
rows = []
p = e3.pivot_table(index=["noise", "seed"], columns="model", values="test_acc") * 100
base = p.xs(0.0, level="noise")
for m in ["GAT", "GCN", "SAGE"]:
    drop = (base[m] - p.xs(1.0, level="noise")[m])
    rows.append({"model": m, "acc @0%": base[m].mean(), "acc @100%": p.xs(1.0, level="noise")[m].mean(), "drop (pts)": drop.mean(), "drop std": drop.std()})
display(pd.DataFrame(rows).set_index("model").round(2))
d = p.xs(1.0, level="noise")
print(f"at 100% noise: GAT − GCN = {(d.GAT - d.GCN).mean():+.2f} pts (p={stats.ttest_rel(d.GAT, d.GCN).pvalue:.3f}); "
      f"SAGE − GAT = {(d.SAGE - d.GAT).mean():+.2f} pts (p={stats.ttest_rel(d.SAGE, d.GAT).pvalue:.4f})")
""")
md(r"""
**Answer to RQ3: no.**
* GAT loses ~13 points going from 0 % to 100 % noise, about the same as GCN. GraphSAGE degrades least and is ~2.6 points
  ahead of GAT at 100 % noise. GraphSAGE has a **separate weight for the node's own features** ($W_1h_i+W_2\,\mathrm{mean}_j h_j$),
  so it can learn to trust itself more as neighbourhoods get noisier. GAT and GCN only ever mix self and neighbours with
  one shared $W$.
* GAT does notice the injected edges, but only faintly. In layer 2 they receive ~0.98× the uniform weight vs ~1.01× for
  real edges, and layer 1 hardly separates them at all. A 2–3 % difference in weight cannot cancel neighbourhoods where up
  to half the edges are noise.
* All graph models stay above the MLP (59 %) even at 100 % noise, because the original edges still carry signal.
""")

# ----------------------------------------------------------------------------- stretch
md(r"""
## 8. Stretch: GATv2 and low-homophily graphs
Two follow-ups to the finding that attention ≈ averaging:
1. **GATv2** (dynamic attention, Section 2.3) on Cora/CiteSeer and on the noisy graphs. Does a more expressive scorer lead to
   attention that is less uniform, and to better accuracy or robustness?
2. **Low-homophily graphs:** Texas (WebKB, 183 nodes, homophily ≈ 0.1) and Chameleon (Wikipedia, 2,277 nodes,
   homophily ≈ 0.23). Here most neighbours have a different class (on Texas, a student's page links mostly to course and faculty pages,
   not to other students' pages), so uniform averaging should hurt, which gives
   attention a reason to be selective. These use the 10 standard Geom-GCN splits (split k for seed k).

""")
code(r"""
STRETCH_DS = ["Texas", "Chameleon"]
if RUN_EXPERIMENTS:
    !python scripts/run_experiments.py --exp e1 --models GATv2 --datasets Cora CiteSeer
    !python scripts/run_experiments.py --exp e3 --models GATv2
    !python scripts/run_experiments.py --exp e1 --models MLP GCN SAGE GAT GATv2 --datasets Texas Chameleon
e1 = pd.read_csv(f"{RES}/e1_benchmark.csv")
hom = {ds: edge_homophily(load_dataset(ds, DATA)[1].edge_index, load_dataset(ds, DATA)[1].y) for ds in ["Cora", "CiteSeer"] + STRETCH_DS}
order = ["MLP", "GCN", "SAGE", "GAT", "GATv2"]
t = e1.groupby(["dataset", "model"]).test_acc.agg(lambda s: f"{100*s.mean():.1f} ± {100*s.std():.1f}").unstack()
t = t.reindex(index=[d for d in ["Cora", "CiteSeer"] + STRETCH_DS if d in t.index], columns=[m for m in order if m in t.columns])
t.insert(0, "edge homophily", [round(hom[d], 2) for d in t.index])
display(t)
""")

md(r"""
**GATv2 vs GAT** (paired over the same 10 seeds / splits):
""")
code(r"""
rows = []
for dsn in t.index:
    p = e1[e1.dataset == dsn].pivot(index="seed", columns="model", values="test_acc") * 100
    d = p.GATv2 - p.GAT
    rows.append({"dataset": dsn, "edge homophily": round(hom[dsn], 2), "GATv2 − GAT (pts)": d.mean(),
                 "paired t p-value": stats.ttest_rel(p.GATv2, p.GAT).pvalue, "GATv2 wins": f"{(d > 0).sum()}/10",
                 "best model": p[[m for m in order if m in p.columns]].mean().idxmax()})
display(pd.DataFrame(rows).set_index("dataset").round(3))
""")
code(r"""
order_ds = sorted(t.index, key=lambda d: -hom[d])
fig, axes = plt.subplots(1, len(order_ds), figsize=(14, 3.3), sharey=True)
for ax, dsn in zip(axes, order_ds):
    d = e1[e1.dataset == dsn]
    for k, m in enumerate(order):
        acc = 100 * d[d.model == m].test_acc.values
        ax.scatter(acc, k + np.random.default_rng(k).uniform(-.12, .12, len(acc)), s=10, color=COL[m], alpha=.4, linewidths=0)
        ax.errorbar(acc.mean(), k, xerr=acc.std(ddof=1), fmt="o", ms=7, color=COL[m], elinewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2)
    ax.set_title(f"{dsn}  (homophily {hom[dsn]:.2f})", fontsize=10); ax.set_xlabel("test accuracy (%)"); ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(order)), order); axes[0].set_ylim(-.6, len(order) - .4)
plt.suptitle("From high to low homophily: 10 seeds/splits per model", y=1.03, fontsize=11)
plt.tight_layout(); plt.show()
""")
md(r"""
**Does attention become selective when it is needed?** We repeat the E2 analysis for GAT and GATv2 (seed 0) on all four
graphs. On Texas and Chameleon most neighbours belong to a different class, so a model that could tell them apart
should shift attention towards the few same-class neighbours.
""")
code(r"""
rows = []
for dsn in order_ds:
    dd = datasets[dsn] if dsn in datasets else select_split(load_dataset(dsn, DATA)[1], 0)
    for name in ["GAT", "GATv2"]:
        mdl = build_model(name, dd.num_features, int(dd.y.max()) + 1)
        mdl.load_state_dict(torch.load(f"{RES}/{name}_{dsn}_seed0.pt", map_location="cpu"))
        rows += [{"dataset": dsn, **r} for r in attention_summary(mdl, dd, name)]
att_all = pd.DataFrame(rows).set_index(["dataset", "model", "layer"])
display(att_all[["entropy / uniform", "same-class attention", "same-class fraction (uniform)", "norm. att. 5–95% range"]].round(3))
""")
code(r"""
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
ax.axhline(1, color="#52514e", lw=1, ls="--"); ax.legend(fontsize=8, ncol=2)
ax.set_xlabel("injected random edges (% of original)"); ax.set_ylabel("normalised attention (layer 2)")
ax.set_title("Attention on original vs injected edges")
plt.tight_layout(); plt.show()
""")
md(r"""
**What the stretch experiments show**
* **GATv2 ≈ GAT everywhere.** The difference is +0.05 to +0.8 points on all four graphs, with no case significant
  ($p>0.26$). On noisy Cora GATv2 is no more robust (67.2 % vs 69.0 % at 100 % noise). It gives injected edges about
  the same ~2 % discount in layer 2 as GAT.
* **Attention stays class-blind, even where it should not.** On Texas only 6.5 % of neighbours share the node's class.
  A selective model would raise that share, but GAT and GATv2 put 6.2–6.5 % of their attention there, which is the
  uniform value. On Chameleon the weights spread out more (5–95 % range up to 0.45–1.45 × uniform), but the spread is
  not aligned with class (same-class attention 0.25 vs fraction 0.25). The extra expressiveness of dynamic attention
  is available, but training does not use it to find same-class neighbours.
* **On heterophilous graphs, separating self from neighbours matters most.** On Texas the graph-free MLP (80.3 %)
  beats GCN, GAT and GATv2 (58–62 %) by about 20 points: mixing in mostly wrong-class neighbours hurts. GraphSAGE
  (84.3 %) keeps a separate weight for the node's own features and is the best model. On Chameleon GraphSAGE is also
  best (61.9 % vs 57–58 % for the attention models).

This supports the explanation from E2/E3. In these settings the bottleneck is not which neighbours to weight. It is
**how much to trust the neighbourhood at all**, and attention as used in GAT/GATv2 does not learn to answer that from the
few labels available.
""")

# ----------------------------------------------------------------------------- follow-up
md(r"""
## 9. Follow-up checks: published benchmarks, a stronger MLP baseline, and tuning
After the progress update, the instructor asked two questions about these results:
1. **Do we reproduce published results** on these well-studied datasets?
2. **Is the MLP a strong enough baseline?** Our MLP from Section 4 sees only a node's own bag-of-words vector. Does it
   do better when it is given good features that describe the node's local neighbourhood?

### 9.1 Comparison with published results
We compare our mean test accuracy (10 seeds) with the numbers printed in the original papers:
* **Cora and CiteSeer** (public split, 20 labels per class): the GCN paper (Kipf & Welling, 2017, Table 2) and the GAT paper
  (Veličković et al., 2018, Table 2, which also lists an MLP).
* **Texas and Chameleon** (the 10 Geom-GCN splits, 48/32/20 %): Zhu et al. (2020, "H2GCN", Table 5) ran MLP, GCN, GAT and
  GraphSAGE on exactly these splits.

The GraphSAGE paper has no results on the Planetoid public split, and the GATv2 paper does not report Cora or CiteSeer
on it either, so those cells are empty.
""")
code(r"""
# (mean, std or None, source) exactly as printed in each paper
PUBLISHED = {
    ("Cora", "MLP"): (55.1, None, "GAT paper, Table 2"),     ("CiteSeer", "MLP"): (46.5, None, "GAT paper, Table 2"),
    ("Cora", "GCN"): (81.5, None, "GCN paper, Table 2"),     ("CiteSeer", "GCN"): (70.3, None, "GCN paper, Table 2"),
    ("Cora", "GAT"): (83.0, 0.7, "GAT paper, Table 2"),      ("CiteSeer", "GAT"): (72.5, 0.7, "GAT paper, Table 2"),
    ("Texas", "MLP"): (81.89, 4.78, "H2GCN, Table 5"),       ("Chameleon", "MLP"): (46.36, 2.52, "H2GCN, Table 5"),
    ("Texas", "GCN"): (59.46, 5.25, "H2GCN, Table 5"),       ("Chameleon", "GCN"): (59.82, 2.58, "H2GCN, Table 5"),
    ("Texas", "SAGE"): (82.43, 6.14, "H2GCN, Table 5"),      ("Chameleon", "SAGE"): (58.73, 1.68, "H2GCN, Table 5"),
    ("Texas", "GAT"): (58.38, 4.45, "H2GCN, Table 5"),       ("Chameleon", "GAT"): (54.69, 1.95, "H2GCN, Table 5"),
}
ALL_DS = ["Cora", "CiteSeer", "Texas", "Chameleon"]
e1 = pd.read_csv(f"{RES}/e1_benchmark.csv")
ours = e1.groupby(["dataset", "model"]).test_acc.agg(["mean", "std"]) * 100
rows = []
for ds in ALL_DS:
    for m in ["MLP", "GCN", "SAGE", "GAT", "GATv2"]:
        mu, sd = ours.loc[(ds, m)]
        pub = PUBLISHED.get((ds, m))
        rows.append({"dataset": ds, "model": m, "ours (10 seeds)": f"{mu:.1f} ± {sd:.1f}",
                     "published": "" if pub is None else (f"{pub[0]:.1f}" + ("" if pub[1] is None else f" ± {pub[1]:.1f}")),
                     "ours − published (pts)": "" if pub is None else f"{mu - pub[0]:+.1f}",
                     "within published std?": "" if pub is None or pub[1] is None else ("yes" if abs(round(mu - pub[0], 1)) <= pub[1] else "no"),
                     "source": "" if pub is None else pub[2]})
display(pd.DataFrame(rows).set_index(["dataset", "model"]))
""")
md(r"""
**Do we reproduce the published numbers? Yes for the GNNs, within about 1 point on the citation graphs.**
* **Cora / CiteSeer.** GAT is 0.7 points below the GAT paper on Cora (inside its reported ± 0.7) and 1.0 point below on
  CiteSeer (just outside it). GCN is 0.6 / 0.7 points above the GCN paper. Our protocol (early stopping on validation
  accuracy, 10 seeds, one shared training loop) is close to, but not identical with, each paper's own setup, and the
  published Cora/CiteSeer numbers carry no std (GCN) or a std of 0.7 (GAT), so gaps of this size are expected.
  Under one shared protocol the 1.5-point GAT advantage reported in the papers shrinks to 0.2 / 0.5 points (Section 5).
* **Our MLP is much stronger than the published MLP** (+3.9 on Cora, +10.8 on CiteSeer). The papers do not describe how
  their MLP was trained. Ours uses dropout, weight decay and early stopping on the validation set, which matters a lot with
  only 120 to 140 labels. So the published MLP row makes graph models look better than they are, which is exactly the
  instructor's second question (Section 9.2).
* **Texas / Chameleon.** GAT on Texas matches H2GCN almost exactly (58.4 vs 58.38), and all four Texas results are well
  inside the published std (Texas has only 37 test nodes per split, so the std is about 5 points). On Chameleon the MLP
  matches, but GCN is 4.3 points lower and GraphSAGE and GAT are 3.2 and 2.7 points higher than published. H2GCN tuned
  hyperparameters per dataset, while we reuse the citation-graph settings, and these differences change no ranking that
  matters here: GraphSAGE is still the best GNN and the MLP still loses to all GNNs on Chameleon but beats GCN and GAT on Texas.
  Section 9.3 tunes every model and revisits these gaps.
""")

md(r"""
### 9.2 A stronger MLP: hand-made neighbourhood features
The MLP never sees the edges, but we can describe each node's neighbourhood in its **input features**. The features
below are computed once, before training, and use no labels. The network, hyperparameters and training protocol are
exactly those of the plain MLP (Section 4); only the input changes. The code is in `src/features.py`.

| Model | Input to the MLP |
|---|---|
| **MLP** | the node's own features $x_i$ |
| **MLP+struct** | $x_i$ plus 5 structural numbers: log degree, PageRank, clustering coefficient, mean neighbour degree, k-core number |
| **MLP+nbr** | $[\,x_i \,\Vert\, \bar x^{(1)}_i \,\Vert\, \bar x^{(2)}_i\,]$: own features, average features of the 1-hop neighbours, and the 2-step average |
| **MLP+nbr+struct** | both of the above |

Here $\bar x^{(1)} = D^{-1}A\,x$ is the mean over a node's neighbours (self excluded) and $\bar x^{(2)} = D^{-1}A\,\bar x^{(1)}$.
The **clustering coefficient** is the fraction of a node's neighbour pairs that are linked to each other. The **k-core number**
says how deep the node sits inside the densely connected centre of the graph.

The neighbour averages are what a GNN layer computes, but done once in advance and with no learned weights (the idea
behind SGC, Wu et al. 2019, and SIGN, Frasca et al. 2020). Because $x_i$ stays in its own block, the first linear layer
gives a node's own features and its neighbours' features **separate weights**, as GraphSAGE does.
These runs are cheap, so they ran on a laptop CPU. Their times per epoch are not comparable with the GPU runs.
""")
code(r"""
if RUN_EXPERIMENTS:
    !python scripts/run_experiments.py --exp e1 --models MLP+struct MLP+nbr MLP+nbr+struct --datasets Cora CiteSeer Texas Chameleon
    !python scripts/run_experiments.py --exp e3 --models MLP+nbr MLP+nbr+struct
    e1 = pd.read_csv(f"{RES}/e1_benchmark.csv")
MLPS = ["MLP", "MLP+struct", "MLP+nbr", "MLP+nbr+struct"]
GNNS = ["GCN", "SAGE", "GAT", "GATv2"]
t9 = e1.groupby(["dataset", "model"]).test_acc.agg(lambda s: f"{100*s.mean():.1f} ± {100*s.std():.1f}").unstack(0)
display(t9.reindex(index=MLPS + GNNS, columns=ALL_DS).rename_axis("model").style.set_caption("test accuracy (%), 10 seeds / splits"))
""")
code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
show = MLPS + GNNS
MCOL = {"MLP": "#8a8985", "MLP+struct": "#b5b4ae", "MLP+nbr": "#52514e", "MLP+nbr+struct": "#0b0b0b", **COL}
for ax, ds in zip(axes, ALL_DS):
    d = e1[e1.dataset == ds]
    for k, m in enumerate(show):
        acc = 100 * d[d.model == m].test_acc.values
        ax.scatter(acc, k + np.random.default_rng(k).uniform(-.12, .12, len(acc)), s=10, color=MCOL[m], alpha=.4, linewidths=0)
        ax.errorbar(acc.mean(), k, xerr=acc.std(ddof=1), fmt="o", ms=7, color=MCOL[m], elinewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2)
    ax.axhline(len(MLPS) - .5, color="#d0cfca", lw=1)
    ax.set_title(ds, fontsize=10); ax.set_xlabel("test accuracy (%)"); ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(show)), show); axes[0].set_ylim(len(show) - .4, -.6)
plt.suptitle("MLP variants (top) vs GNNs (bottom): 10 seeds / splits per model", y=1.03, fontsize=11)
plt.tight_layout(); plt.show()
""")
md("**Paired comparison** of the best MLP variant with GAT and with the best GNN on each dataset (same 10 seeds / splits):")
code(r"""
rows = []
for ds in ALL_DS:
    p = e1[e1.dataset == ds].pivot(index="seed", columns="model", values="test_acc") * 100
    best_mlp, best_gnn = p[MLPS].mean().idxmax(), p[GNNS].mean().idxmax()
    for other in dict.fromkeys(["GAT", best_gnn]):
        d = p[best_mlp] - p[other]
        rows.append({"dataset": ds, "best MLP variant": best_mlp, "vs": other, "MLP variant − GNN (pts)": d.mean(),
                     "paired t p-value": stats.ttest_rel(p[best_mlp], p[other]).pvalue, "MLP variant wins": f"{(d > 0).sum()}/10",
                     "gain over plain MLP (pts)": (p[best_mlp] - p.MLP).mean()})
display(pd.DataFrame(rows).set_index(["dataset", "vs"]).round(3))
""")
md("**Noisy edges.** The neighbour features are built from the graph, so they also contain the injected edges of E3. "
   "How does the stronger MLP degrade compared with the GNNs (Cora, 10 seeds)?")
code(r"""
e3 = pd.read_csv(f"{RES}/e3_noise.csv")
m3 = [m for m in ["MLP", "MLP+nbr", "MLP+nbr+struct", "GCN", "SAGE", "GAT"] if m in e3.model.unique()]
display((e3.groupby(["noise", "model"]).test_acc.mean().unstack()[m3] * 100).rename_axis("noise ratio")
        .style.format("{:.1f}").set_caption("mean test accuracy (%), Cora"))
""")
md(r"""
**Is the MLP a strong enough baseline? The plain one was not.**
* **Structural features alone barely help** (within about 1 point on Cora, CiteSeer and Chameleon; +2.4 on Texas).
  Degree, PageRank and clustering say where a node sits in the graph, but not what its neighbours are about.
* **Neighbour-averaged features close most of the gap.** MLP+nbr jumps from 59.0 to 79.5 % on Cora and from 57.3 to
  70.7 % on CiteSeer. The gap to GAT drops from 23 / 14 points to **2.8 / 0.8 points**. On Cora GAT still wins on every seed
  ($p<0.001$), but on CiteSeer the difference is not significant ($p=0.06$), and MLP+nbr is level with GCN (70.7 vs 71.0).
  Adding the structural features on top slightly hurts here (more inputs to fit from 120 to 140 labels).
* **On the low-homophily graphs the stronger MLP is as good as the best GNN.** MLP+nbr+struct scores 83.8 % on Texas and
  62.4 % on Chameleon. It beats GAT by 25.4 and 5.0 points (10/10 splits each) and ties GraphSAGE ($p=0.76$ and $0.42$).
  Like GraphSAGE, it keeps a node's own features separate from its neighbours' averages, which is what these graphs need.
* **Noisy edges:** MLP+nbr degrades less than GAT (−10.4 vs −13.3 points from 0 to 100 % noise) and is level with it
  at 100 % noise (69.1 vs 69.0), still behind GraphSAGE (71.6).

**What this changes.** The "graph models beat the MLP by 14 to 23 points" result from Section 5 mostly measures whether a
model sees the neighbours' features at all, not how cleverly it weights them. A fixed, precomputed neighbour average fed to
an MLP recovers about 85 to 95 % of that gap on the citation graphs and all of it on Texas and Chameleon. Learned
message passing adds about 1 to 3 points on top of that on Cora and CiteSeer, and learned attention adds nothing measurable
over GCN. This agrees with the main finding of Sections 6 to 8: GAT's attention ends up close to plain averaging.
""")

md(r"""
### 9.3 Closing the two gaps: an equal tuning budget for every model
Two caveats remain from Sections 9.1 and 9.2: the stronger MLPs reuse the plain MLP's hyperparameters, and on Chameleon
H2GCN tuned every model while we did not. So we give **every model the same small search** on every dataset
(`scripts/tune.py`):
* 8 configurations per model: 2 widths × 2 dropout rates × 2 weight decays. The paper default is always one of the
  8, and the learning rate stays at the paper value.

| Model | width | dropout | weight decay |
|---|---|---|---|
| MLP variants, GraphSAGE | 64 or 256 | 0.5 or 0.8 | 5e-4 or 5e-3 |
| GCN | 16 or 64 | 0.5 or 0.8 | 5e-4 or 5e-3 |
| GAT, GATv2 | 8 heads × 8 or × 16 | 0.6 or 0.4 | 5e-4 or 5e-3 |

* **Selection uses validation accuracy only**, averaged over seeds (splits) 0 to 2. The chosen configuration is then
  re-run on all 10 seeds and reported on the test set, so the test set never influences the choice.
* All tuned runs ran on the same laptop CPU (768 search runs + 320 final runs).

Our Texas and Chameleon graphs are the same data H2GCN used: PyG's Geom-GCN version has 183 / 2,277 nodes and
287 / 31,396 undirected edges in our copy, against 295 / 31,421 edges listed in H2GCN's Table 5, a difference of under 3 %.
""")
code(r"""
TUNE = f"{RES}/tuning"
if RUN_EXPERIMENTS:   # 4 parallel workers per phase; about 2 hours on a 16-core laptop CPU
    for phase in ["search", "final"]:
        !for w in 0 1 2 3; do python scripts/tune.py --phase {phase} --worker $w --workers 4 & done; wait
read_dir = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(__import__("glob").glob(f"{TUNE}/{pat}"))], ignore_index=True)
search, tuned = read_dir("search_w*.csv"), read_dir("final_w*.csv")
TUNE_MODELS = MLPS + GNNS
chosen = tuned.groupby(["dataset", "model"])[["hidden", "dropout", "weight_decay"]].first()
dflt = {m: (CONFIGS[m]["hidden"], CONFIGS[m]["dropout"], CONFIGS[m]["weight_decay"]) for m in TUNE_MODELS}
chosen["= paper default?"] = ["yes" if tuple(r) == dflt[m] else "" for (ds, m), r in chosen.iterrows()]
print(f"{len(search)} search runs, {len(tuned)} final runs")
display(chosen.reindex(pd.MultiIndex.from_product([ALL_DS, TUNE_MODELS])).unstack(0)["= paper default?"]
        .rename_axis("model").style.set_caption("is the configuration chosen on validation the paper default?"))
""")
code(r"""
def fmt(s): return f"{100*s.mean():.1f} ± {100*s.std():.1f}"
rows = []
for ds in ALL_DS:
    for m in TUNE_MODELS:
        a = e1[(e1.dataset == ds) & (e1.model == m)].test_acc
        b = tuned[(tuned.dataset == ds) & (tuned.model == m)].test_acc
        pub = PUBLISHED.get((ds, m))
        rows.append({"dataset": ds, "model": m, "default": fmt(a), "tuned": fmt(b), "tuned − default": f"{100*(b.mean()-a.mean()):+.1f}",
                     "published": "" if pub is None else f"{pub[0]:.1f}",
                     "tuned − published": "" if pub is None else f"{100*b.mean()-pub[0]:+.1f}"})
display(pd.DataFrame(rows).set_index(["dataset", "model"]))
""")
code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, ds in zip(axes, ALL_DS):
    d = tuned[tuned.dataset == ds]
    for k, m in enumerate(TUNE_MODELS):
        acc = 100 * d[d.model == m].test_acc.values
        ax.scatter(acc, k + np.random.default_rng(k).uniform(-.12, .12, len(acc)), s=10, color=MCOL[m], alpha=.4, linewidths=0)
        ax.errorbar(acc.mean(), k, xerr=acc.std(ddof=1), fmt="o", ms=7, color=MCOL[m], elinewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2)
        base = 100 * e1[(e1.dataset == ds) & (e1.model == m)].test_acc.mean()
        ax.plot(base, k, marker="|", ms=12, mew=2, color="#52514e")   # untuned mean for reference
    ax.axhline(len(MLPS) - .5, color="#d0cfca", lw=1)
    ax.set_title(ds, fontsize=10); ax.set_xlabel("test accuracy (%)"); ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(TUNE_MODELS)), TUNE_MODELS); axes[0].set_ylim(len(TUNE_MODELS) - .4, -.6)
plt.suptitle("After equal tuning: 10 seeds / splits per model (grey tick = untuned mean)", y=1.03, fontsize=11)
plt.tight_layout(); plt.show()
""")
code(r"""
rows = []
for ds in ALL_DS:
    p = tuned[tuned.dataset == ds].pivot(index="seed", columns="model", values="test_acc") * 100
    best_mlp, best_gnn = p[MLPS].mean().idxmax(), p[GNNS].mean().idxmax()
    for other in dict.fromkeys(["GAT", best_gnn]):
        d = p[best_mlp] - p[other]
        rows.append({"dataset": ds, "best MLP variant": best_mlp, "vs": other, "MLP variant − GNN (pts)": d.mean(),
                     "paired t p-value": stats.ttest_rel(p[best_mlp], p[other]).pvalue, "MLP variant wins": f"{(d > 0).sum()}/10"})
display(pd.DataFrame(rows).set_index(["dataset", "vs"]).round(3).style.set_caption("after tuning, paired over 10 seeds / splits"))
""")
md(r"""
**What tuning changes, and what it does not**
* **The paper defaults were picked in only 7 of 32 cases, but tuning moves accuracy little.** Most means change by
  under 2 points. The largest gains are for GAT and GATv2 on Chameleon (+2.5 / +3.2 with lower dropout and wider heads) and
  for the plain MLP on CiteSeer (+3.6 with stronger weight decay). A few means drop, mostly by under 1 point, but by 3.8 for
  MLP+nbr+struct on Texas. Choosing on 3 seeds is noisy,
  especially on Texas (59 validation nodes per split), and the untuned numbers come from the GPU runs.
* **The published-results gaps shrink.** After tuning, GCN on Chameleon is 2.5 points below H2GCN (inside its ± 2.6, was
  4.3), and GAT and GraphSAGE are above it (59.9 and 62.0 vs 54.7 and 58.7). On Cora/CiteSeer GAT stays within 0.5 / 1.1
  points of its paper.
* **The stronger-MLP result holds after tuning.** On Cora the best MLP variant is still behind GAT (−1.9 pts, $p=0.001$),
  but on CiteSeer it ties both GAT (+0.1, $p=0.82$) and GCN (−0.5, $p=0.32$). On Texas it ties GraphSAGE (+0.3, $p=0.84$)
  and beats GAT by 26 points, and on Chameleon it ties GraphSAGE (+0.4, $p=0.61$) and beats GAT by 2.5 points (8/10 splits, $p=0.02$).
* **GAT vs GCN after tuning.** Still no gain on the citation graphs (Cora −0.4, $p=0.53$; on CiteSeer GCN is 0.6 points
  better, $p=0.04$). On Chameleon tuned GAT now beats tuned GCN by 2.6 points ($p<0.001$), the only setting in this project
  where attention clearly beats fixed GCN weights. It still trails GraphSAGE and the MLP variants there, which keep a node's
  own features separate.

The conclusions of Sections 5 to 9.2 therefore do not depend on the choice of hyperparameters.
""")

# ----------------------------------------------------------------------------- conclusions
md(r"""
## 10. Conclusions
| Question | Answer |
|---|---|
| **RQ1** Does GAT beat GCN / GraphSAGE by more than seed noise? | Not GCN (+0.2 / +0.5 pts, $p>0.2$). Yes GraphSAGE-mean (+1.0 / +1.3 pts, $p<0.01$). |
| **RQ2** Is attention uniform or same-class focused? | **Uniform.** Entropy ≈ 99.9 % of uniform; same-class attention = same-class fraction, in every head. |
| **RQ3** Does GAT resist noisy edges? | **No.** It degrades like GCN, and injected edges get only ~2 % less attention. GraphSAGE's separate self-weight helps more. |
| **Stretch** GATv2 / low homophily | GATv2 ≈ GAT (no significant difference on 4 graphs); attention stays class-blind even on Texas/Chameleon, where GraphSAGE wins. |
| **Follow-up** Published results / MLP baseline | GNN results match the papers (within about 1 point on Cora/CiteSeer). An MLP with neighbour-averaged features is within 0.8 to 2.8 points of GAT on Cora/CiteSeer and ties the best GNN on Texas/Chameleon. The same holds after giving every model an equal tuning budget (Section 9.3). |

**Takeaways**
* On homophilous citation graphs, which neighbours to trust is not the bottleneck. Averaging is already a good rule,
  and a regularised GAT learns to (nearly) average.
* GAT's attention is **static**: it ranks neighbours the same way for every query node (Section 2.3). Making it dynamic (GATv2)
  did not help here, so the limit in practice is what training learns from few labels, not only expressiveness.
* Attention weights are only worth interpreting when they **differ from the uniform baseline**. Always plot them against
  $1/(d_i+1)$ and against the homophily level, never on their own.
* Architecture details beyond attention, like a separate self-connection, mattered more for robustness than attention did.
* A baseline is only fair if it gets the same information. A plain MLP overstates what message passing adds; an MLP with
  simple neighbour-averaged features is the more honest reference point.

**Limitations**
* Only the standard public splits. Sections 5 to 8 use one hyperparameter setting per model (taken from the papers);
  Section 9.3 repeats the comparison with a small equal search for every model.
* E2 analyses one trained model per dataset (seed 0). E3's attention numbers average over all 10 seeds.
* GPU runs are not bit-for-bit deterministic (see Section 4), so a rerun can move individual results slightly; means changed by ≤ 0.5 points.
* Random-edge noise is one kind of corruption. Adversarial or feature noise could behave differently.
* The hyperparameter search of Section 9.3 is small (8 settings per model, chosen on 3 seeds). A larger search could
  move individual numbers by a point or two, but it changed none of the conclusions here.
""")

# ----------------------------------------------------------------------------- contributions
md(r"""
## 11. Contributions, use of AI, and resources
**Team contributions.** Individual project: Hansi Yasodara did the background reading, experiment design, code,
experiments, analysis and the write-up.

**How AI was used.** I used Claude Code (Anthropic) as a coding assistant to help scaffold the code (`src/`, `scripts/`,
tests), debug the experiment pipeline, and draft parts of this notebook's text and figures. All design decisions follow
my proposal. I reviewed, ran and checked the code. The from-scratch GAT layer is verified numerically against PyG's
`GATConv` (Section 3), and every number in the text comes from the result files in `results/`.

**Resources and existing code.**
* PyTorch and **PyTorch Geometric** (Fey & Lenssen, 2019): datasets, `GCNConv`, `SAGEConv`, `GATv2Conv`, and `GATConv`
  (used only as a reference for checking our layer).
* Hyperparameters from the GCN and GAT papers. Google Colab (T4 GPU) for all experiments.

**References**
1. P. Veličković et al. "Graph Attention Networks." ICLR 2018. arXiv:1710.10903
2. T. Kipf & M. Welling. "Semi-Supervised Classification with Graph Convolutional Networks." ICLR 2017. arXiv:1609.02907
3. W. Hamilton, R. Ying & J. Leskovec. "Inductive Representation Learning on Large Graphs." NeurIPS 2017. arXiv:1706.02216
4. S. Brody, U. Alon & E. Yahav. "How Attentive are Graph Attention Networks?" ICLR 2022. arXiv:2105.14491
5. M. Fey & J. E. Lenssen. "Fast Graph Representation Learning with PyTorch Geometric." 2019. arXiv:1903.02428
6. O. Shchur et al. "Pitfalls of Graph Neural Network Evaluation." 2018. arXiv:1811.05868
7. H. Pei et al. "Geom-GCN: Geometric Graph Convolutional Networks." ICLR 2020. arXiv:2002.05287 (Texas / Chameleon splits)
8. J. Zhu et al. "Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs." NeurIPS 2020. arXiv:2006.11468 (published Texas / Chameleon baselines, Section 9.1)
9. F. Wu et al. "Simplifying Graph Convolutional Networks." ICML 2019. arXiv:1902.07153
10. F. Frasca et al. "SIGN: Scalable Inception Graph Neural Networks." 2020. arXiv:2004.11198
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, os.path.join(ROOT, "GAT_Project.ipynb"))
print("wrote GAT_Project.ipynb with", len(cells), "cells")
