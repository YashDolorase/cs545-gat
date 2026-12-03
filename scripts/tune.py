"""Small, equal hyperparameter search for every model on every dataset (report Section 9.3).

Each model gets the same budget: 8 configurations (2 values each for width, dropout and weight decay;
the paper default is always one of them). Learning rate stays at the paper value.

    phase 1 (search): every config x seeds 0-2, scored by mean VALIDATION accuracy
    phase 2 (final):  the best config per (dataset, model), re-run on seeds 0-9 and reported on TEST

Test accuracy is never used to choose. Work is split over several processes, each writing its own file:

    python scripts/tune.py --phase search --worker 0 --workers 4    (start workers 0..3 in parallel)
    python scripts/tune.py --phase final  --worker 0 --workers 4    (after all search workers finish)
"""
import argparse
import glob
import itertools
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_dataset, select_split  # noqa: E402
from src.models import CONFIGS  # noqa: E402
from src.train import train_model  # noqa: E402

DATASETS = ["Cora", "CiteSeer", "Texas", "Chameleon"]
MODELS = ["MLP", "MLP+struct", "MLP+nbr", "MLP+nbr+struct", "GCN", "SAGE", "GAT", "GATv2"]
SEARCH_SEEDS, FINAL_SEEDS = range(3), range(10)


def grid(model):
    """Paper default plus one alternative for width, dropout and weight decay -> 8 configs."""
    d = CONFIGS[model]
    hidden = [d["hidden"], 16 if model.startswith("GAT") else 4 * d["hidden"]]  # GAT: 8 heads x 8 or x 16
    dropout = [d["dropout"], 0.4 if model.startswith("GAT") else 0.8]
    wd = [d["weight_decay"], 5e-3]
    return [dict(hidden=h, dropout=p, weight_decay=w) for h, p, w in itertools.product(hidden, dropout, wd)]


def jobs(phase, best=None):
    out = []
    for ds in DATASETS:
        for m in MODELS:
            if phase == "search":
                out += [(ds, m, c, s) for c in grid(m) for s in SEARCH_SEEDS]
            else:
                out += [(ds, m, best[(ds, m)], s) for s in FINAL_SEEDS]
    return out


def read_all(pattern):
    files = glob.glob(pattern)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def select_best(out_dir):
    """Best config per (dataset, model) by mean validation accuracy over the search seeds."""
    s = read_all(os.path.join(out_dir, "search_w*.csv"))
    n_needed = len(SEARCH_SEEDS) * 8
    counts = s.groupby(["dataset", "model"]).size()
    assert (counts == n_needed).all() and len(counts) == len(DATASETS) * len(MODELS), "search phase incomplete"
    g = s.groupby(["dataset", "model", "hidden", "dropout", "weight_decay"]).val_acc.mean().reset_index()
    g = g.sort_values("val_acc", ascending=False).drop_duplicates(["dataset", "model"])
    return {(r.dataset, r.model): dict(hidden=int(r.hidden), dropout=float(r.dropout), weight_decay=float(r.weight_decay))
            for r in g.itertuples()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["search", "final"], required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/tuning")
    ap.add_argument("--data_root", default="data")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.phase}_w{a.worker}.csv")
    best = select_best(a.out) if a.phase == "final" else None
    todo = jobs(a.phase, best)[a.worker::a.workers]
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path)
        done = set(map(tuple, prev[["dataset", "model", "hidden", "dropout", "weight_decay", "seed"]].astype(str).values))
    data = {ds: load_dataset(ds, a.data_root)[1] for ds in DATASETS}
    t0 = time.time()
    for i, (ds, m, cfg, seed) in enumerate(todo):
        key = tuple(map(str, (ds, m, cfg["hidden"], cfg["dropout"], cfg["weight_decay"], seed)))
        if key in done:
            continue
        _, r = train_model(m, select_split(data[ds], seed), seed=seed, overrides=cfg, device=torch.device("cpu"))
        row = pd.DataFrame([{"dataset": ds, **cfg, **r}])
        row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        print(f"[{a.phase} w{a.worker}] {i + 1}/{len(todo)} {ds} {m} {cfg} seed {seed}: "
              f"val {r['val_acc']:.3f} test {r['test_acc']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
