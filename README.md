# Graph Attention Networks: when does learned neighbour weighting help?

CS545 (Fall 2026) individual project — Hansi Yasodara.

We explain Graph Attention Networks (GAT; Veličković et al., 2018), implement the GAT layer from scratch
(verified against PyG's `GATConv`), and compare it with an MLP, GCN and GraphSAGE on Cora and CiteSeer.

| Experiment | Question |
|---|---|
| **E1 Benchmark** | Does GAT beat GCN / GraphSAGE by more than the spread over 10 random seeds? |
| **E2 Attention** | Are learned attention weights close to uniform, or concentrated on same-class neighbours? |
| **E3 Noisy neighbours** | With 0–100% extra random edges, does GAT degrade more slowly and attend less to injected edges? |
| Stretch | GATv2; low-homophily graphs (Texas, Chameleon) |
| Follow-up | Comparison with published results; stronger MLP baselines with neighbourhood features |

## Layout
```
GAT_Project.ipynb                    report notebook (the deliverable)
COLAB_RUN_ORDER/                     run on Colab in order: 1 main experiments, 2 stretch, 3 report
COLAB_RUN_ORDER/Output/              the same notebooks as executed on Colab, with outputs
notebooks/                           earlier runner notebooks (superseded by COLAB_RUN_ORDER/)
src/gat_layer.py    GAT layer from scratch + equivalence check with GATConv
src/models.py       MLP, GCN, GraphSAGE, GAT, GATv2 (paper hyperparameters)
src/features.py     neighbourhood features for the stronger MLP baselines (MLP+struct, MLP+nbr, MLP+nbr+struct)
src/train.py        training loop, early stopping on validation accuracy
src/noise.py        random edge injection (E3)
src/attention.py    attention entropy, same-class share, injected-vs-original attention
src/report.py       figures and tables used by the report notebook (keeps the notebook's code short)
scripts/run_experiments.py   E1 / E3 sweeps -> results/*.csv
scripts/tune.py              equal hyperparameter search for all models -> results/tuning/
tests/test_sanity.py
results/            CSVs + one trained GAT per dataset (small)
```

## Reproduce
Upload the notebooks in `COLAB_RUN_ORDER/` to Colab and run them in order (1 and 2 need a T4 GPU runtime; 3 runs on CPU).
GPU reruns can differ slightly from `results/` (means moved by at most 0.5 points; see report Section 4). Or locally:
```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/run_experiments.py --exp e1      # ~10 min on a T4
python scripts/run_experiments.py --exp e3
# follow-up (Section 9), runs on a CPU in ~30 min
python scripts/run_experiments.py --exp e1 --models MLP+struct MLP+nbr MLP+nbr+struct --datasets Cora CiteSeer Texas Chameleon
python scripts/run_experiments.py --exp e3 --models MLP+nbr MLP+nbr+struct
# equal hyperparameter search for every model (Section 9.3); run workers 0..3 in parallel, ~6.5 h on a laptop CPU
python scripts/tune.py --phase search --worker 0 --workers 4
python scripts/tune.py --phase final  --worker 0 --workers 4
```
