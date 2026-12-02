"""Hand-made node features that describe each node's local graph neighbourhood.

They let a plain MLP (which never sees the edges) use graph information, so it becomes a
stronger baseline for the GNNs. The features are computed once, before training, and use no labels.

* "struct": structural descriptors of the node's position in the graph:
  log(1 + degree), PageRank, local clustering coefficient, mean neighbour degree, k-core number.
  Each column is standardised to mean 0 and std 1.
* "nbr": the average bag-of-words vector of the 1-hop neighbours and of the 2-hop neighbours
  (A_mean X and A_mean^2 X, self excluded). The node's own features stay in a separate block, so
  the MLP can learn how much to trust its neighbours (like GraphSAGE's separate self weight).
"""
import networkx as nx
import numpy as np
import torch
from torch_geometric.utils import to_undirected

KINDS = {"MLP": (), "MLP+struct": ("struct",), "MLP+nbr": ("nbr",), "MLP+nbr+struct": ("nbr", "struct")}


def mean_neighbour(x, edge_index, num_nodes):
    """Average of x over each node's neighbours (no self-loop). Isolated nodes get zeros."""
    src, dst = edge_index
    out = torch.zeros(num_nodes, x.size(1), dtype=x.dtype)
    out.index_add_(0, dst, x[src])
    deg = torch.bincount(dst, minlength=num_nodes).clamp(min=1).unsqueeze(1).to(x.dtype)
    return out / deg


def structural_features(edge_index, num_nodes):
    """[num_nodes, 5] standardised structural descriptors."""
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_index.t().tolist())
    G.remove_edges_from(nx.selfloop_edges(G))
    deg = np.array([G.degree(i) for i in range(num_nodes)], dtype=float)
    pr, cc = nx.pagerank(G), nx.clustering(G)
    nbr_deg, core = nx.average_neighbor_degree(G), nx.core_number(G)
    cols = [np.log1p(deg),
            np.array([pr[i] for i in range(num_nodes)]),
            np.array([cc[i] for i in range(num_nodes)]),
            np.log1p([nbr_deg[i] for i in range(num_nodes)]),
            np.array([core[i] for i in range(num_nodes)], dtype=float)]
    f = np.stack(cols, 1)
    f = (f - f.mean(0)) / (f.std(0) + 1e-8)
    return torch.tensor(f, dtype=torch.float)


def augment(data, model_name):
    """Return a copy of `data` whose x is extended with the feature blocks for `model_name`.

    `model_name` is one of KINDS. The edges are kept, but the MLP never uses them; they are only
    read here, once, to build the features.
    """
    kinds = KINDS[model_name]
    if not kinds:
        return data
    data = data.clone()
    ei = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    ei = ei[:, ei[0] != ei[1]]
    blocks = [data.x]
    if "nbr" in kinds:
        h1 = mean_neighbour(data.x, ei, data.num_nodes)
        blocks += [h1, mean_neighbour(h1, ei, data.num_nodes)]
    if "struct" in kinds:
        blocks.append(structural_features(ei, data.num_nodes))
    data.x = torch.cat(blocks, 1)
    return data
