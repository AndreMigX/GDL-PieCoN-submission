"""Phase 1: tune (Hyperopt TPE) and evaluate PieCoN, MLP, GCN and GPR-GNN with the same protocol.

A "cell" is a (model, dataset/variant, split protocol) triple. For each cell the script does two things:
  1. It runs N TPE trials with the search spaces of Table 4 of the paper. The objective is the mean
     validation accuracy over the first 3 splits (seeds 0-2).
  2. It retrains with the best hyperparameters on 10 splits (seeds 0-9) and writes the "final" records.
The test set never enters the selection: the trial records only store validation accuracy.

Everything goes through utils.train_model of the official repo (2000 epochs, test accuracy taken at
the epoch of best validation accuracy), so all models use the same trainer.
From run_piecon.py it reuses the official repo import, build_filters and parse_seeds.
The official repo is not modified.

Choices that are not in the paper and must be declared:
  - nlayer (Table 4) applies to MLP and GCN. For PieCoN and GPR-GNN the depth is fixed (power=10 / K=10),
    as in the official configs.
  - MLP, GCN and GPR-GNN use the default PyTorch initialization. init_params (std 0.01) is kept only
    for PieCoN, as in the official repo.
  - GPR-GNN is our own implementation from the description of Chien et al. (2021) (PPR alpha=0.1, K=10),
    not their code.
  - With num_limits 1 or 2 in PieCoN, get_constant_filters zeroes the limits and no band is left
    (the model becomes an MLP with propagation).
  - With num_limits = 0 (which is in Table 4), argsort(...)[-0:] selects ALL indices, so there is one
    interval per eigenvalue (N intervals, 2N filters). We verified 890/2223/2277/5201 intervals on
    chameleon_filt/squirrel_filt/chameleon/squirrel. This is allowed but expensive.
  - "Infeasible" trials: if the upper bound on the filter memory exceeds the TOTAL GPU memory (12 GiB),
    the trial is not run. It is recorded with status "infeasible" and Hyperopt treats it as STATUS_FAIL,
    so TPE ignores it. The rule is deterministic and does not depend on the current GPU load.
    It only triggers for num_limits=0 on the original squirrel (estimate ~38 GiB) and must be stated
    in the report.

Robustness:
  - Resume: trials already in the .trials.jsonl file are REPLAYED (same hyperparameters, same loss, so
    TPE proposes the same sequence) instead of being recomputed. Final seeds already in the .final.jsonl
    file with the same hyperparameters are not rerun. --fresh starts from scratch.
  - CUDA out-of-memory at runtime (contention between processes): no partial record is written and the
    script exits with code 75. Rerunning the cell resumes it.
"""
import os, sys, json, time, argparse, contextlib, io
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchmetrics
from hyperopt import fmin, tpe, hp as H, Trials, STATUS_OK, STATUS_FAIL
from torch_sparse import SparseTensor
from torch_geometric.nn import GCNConv

import run_piecon as R            # official repo import + build_filters/parse_seeds (chdir into work/)
U, EigenvalueSegment = R.U, R.EigenvalueSegment
CWD0 = R.CWD0

SPACE = dict(                                            # Table 4 of the paper
    lr=[0.0005, 0.001, 0.005, 0.01, 0.05],
    weight_decay=[0.0, 5e-5, 1e-4, 5e-4, 1e-3],
    feat_dropout=[round(0.1 * i, 1) for i in range(10)],
    nlayer=[1, 2, 3, 4, 5],
    hidden_dim=[16, 32, 64],
    average_length=list(range(5, 101, 5)),               # "window size"
    num_limits=list(range(0, 21)),
)
GPU_GIB = 12.0            # total memory of the GPU used for the experiments (12282 MiB)
BYTES_PER_ENTRY = 10      # measured on the *_30_0.pt caches: 9.3 to 9.9 bytes per entry of the upper bound (see below)


def filter_gib_upper(num_limits, n_nodes, nnz):
    """Upper bound on the memory of the constant filters: each interval has 2 matrices (positive and negative part) with at most nnz entries each.
    Intervals: N if num_limits=0 (argsort[-0:] takes everything), otherwise at most num_limits-1 (construct_const_filters.py)."""
    n_int = n_nodes if num_limits == 0 else max(num_limits - 1, 0)
    return n_int * 2 * nnz * BYTES_PER_ENTRY / 2**30


USED = dict(piecon=["lr", "weight_decay", "feat_dropout", "hidden_dim", "average_length", "num_limits"],
            mlp=["lr", "weight_decay", "feat_dropout", "hidden_dim", "nlayer"],
            gcn=["lr", "weight_decay", "feat_dropout", "hidden_dim", "nlayer"],
            gprgnn=["lr", "weight_decay", "feat_dropout", "hidden_dim"])


class MLP(nn.Module):
    def __init__(self, nin, nh, nout, nlayer, p):
        super().__init__()
        dims = [nin] + [nh] * (nlayer - 1) + [nout]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])); self.p = p
    def forward(self, x):
        for i, l in enumerate(self.lins):
            x = l(F.dropout(x, self.p, self.training))
            if i < len(self.lins) - 1: x = F.relu(x)
        return x


class GCN(nn.Module):
    def __init__(self, nin, nh, nout, nlayer, p, edge_index):
        super().__init__()
        dims = [nin] + [nh] * (nlayer - 1) + [nout]
        self.convs = nn.ModuleList(GCNConv(a, b, cached=True) for a, b in zip(dims[:-1], dims[1:])); self.p = p; self.ei = edge_index
    def forward(self, x):
        for i, c in enumerate(self.convs):
            x = c(F.dropout(x, self.p, self.training), self.ei)
            if i < len(self.convs) - 1: x = F.relu(x)
        return x


class GPRGNN(nn.Module):
    """2-layer MLP followed by K propagation steps with learned weights gamma_k, initialized with PPR (Chien et al. 2021)."""
    def __init__(self, nin, nh, nout, p, norm_adj, K=10, alpha=0.1):
        super().__init__()
        self.l1, self.l2, self.p, self.A, self.K = nn.Linear(nin, nh), nn.Linear(nh, nout), p, norm_adj, K
        g = alpha * (1 - alpha) ** np.arange(K + 1); g[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32))
    def forward(self, x):
        x = F.relu(self.l1(F.dropout(x, self.p, self.training)))
        h = self.l2(F.dropout(x, self.p, self.training))
        out = self.gamma[0] * h
        for k in range(1, self.K + 1):
            h = self.A @ h; out = out + self.gamma[k] * h
        return out


def sym_norm_with_selfloops(adj):                          # \hat A = D^-1/2 (A+I) D^-1/2 (same as gcn_norm in GPR-GNN)
    a = ((adj + adj.T) > 0).float(); a = a + torch.eye(a.size(0), device=a.device) * (1 - torch.diag(a)).clamp(min=0)
    d = a.sum(1).pow(-0.5)
    return SparseTensor.from_dense(d.unsqueeze(-1) * a * d).coalesce()


class Data:
    def __init__(self, path, tag, protocol, masks, dev):
        e, u, x, y, adj = torch.load(path)
        self.e, self.u = e.to(dev), u.to(dev); self.x, self.y, self.adj = x.to(dev), y.to(dev), adj.to(dev)
        self.tag, self.protocol, self.dev = tag, protocol, dev
        self.nclass = int(self.y.max()) + 1
        self.norm_adj = SparseTensor.from_dense(U.normalize_adjacency(self.adj)).coalesce().to(dev)   # \tilde A for PieCoN
        self.masks = None
        if protocol == "platonov":
            d = np.load(masks); self.masks = (d["train_masks"], d["val_masks"], d["test_masks"])
            assert self.masks[0].shape[1] == self.y.numel()
        self._ei = self._gpr = None
    def split(self, seed):
        """Same order of operations as run_piecon.py and the official piecon.py: seed_everything first, then the split."""
        U.seed_everything(seed)
        if self.protocol == "piecon":
            tr, va, te = map(torch.LongTensor, U.get_split(self.y, self.nclass))
        else:
            sp = seed % self.masks[0].shape[0]
            tr, va, te = (torch.from_numpy(np.nonzero(m[sp])[0]).long() for m in self.masks)
        return tr.to(self.dev), va.to(self.dev), te.to(self.dev)
    @property
    def edge_index(self):
        if self._ei is None:
            self._ei = ((self.adj + self.adj.T) > 0).nonzero().t().contiguous()
        return self._ei
    @property
    def gpr_adj(self):
        if self._gpr is None: self._gpr = sym_norm_with_selfloops(self.adj).to(self.dev)
        return self._gpr


def make_net(model, d, p, cache):
    nf = d.x.size(1)
    if model == "piecon":
        key = (p["average_length"], p["num_limits"])
        if key not in cache:                                       # build the filters only once per (avg, num_limits) pair
            cache.clear(); cache[key] = R.build_filters(d.e, d.u, d.adj, dict(average_length=key[0], num_limits=key[1]), d.tag)[0]
        net = EigenvalueSegment(d.nclass, nf, p["hidden_dim"], p["feat_dropout"], power=10, const_filters=cache[key], norm_adj=d.norm_adj)
        net.apply(U.init_params); return net
    if model == "mlp": return MLP(nf, p["hidden_dim"], d.nclass, p["nlayer"], p["feat_dropout"])
    if model == "gcn": return GCN(nf, p["hidden_dim"], d.nclass, p["nlayer"], p["feat_dropout"], d.edge_index)
    if model == "gprgnn": return GPRGNN(nf, p["hidden_dim"], d.nclass, p["feat_dropout"], d.gpr_adj)
    raise ValueError(model)


def run_one(model, d, p, seed, cache, epochs=2000):
    tr, va, te = d.split(seed)
    net = make_net(model, d, p, cache).to(d.dev)
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    ev = torchmetrics.Accuracy(task="multiclass", num_classes=d.nclass)
    with contextlib.redirect_stdout(io.StringIO()):
        bv, bt, _, et = U.train_model(net, opt, ev, epochs, tr, va, te, d.y, [d.x])
    return float(bv), float(bt), float(et), [int(tr.numel()), int(va.numel()), int(te.numel())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(USED))
    ap.add_argument("--data", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--protocol", required=True, choices=["piecon", "platonov"]); ap.add_argument("--masks", default=None)
    ap.add_argument("--cell", required=True, help="unique name of the cell, e.g. piecon__chameleon__plat")
    ap.add_argument("--trials", type=int, default=50); ap.add_argument("--tune-seeds", default="0-2"); ap.add_argument("--final-seeds", default="0-9")
    ap.add_argument("--epochs", type=int, default=2000); ap.add_argument("--out", default=os.path.join(R.ROOT, "results", "phase1"))
    ap.add_argument("--fresh", action="store_true", help="ignore and reset the logs of the cell (default: resume)")
    a = ap.parse_args()
    a.data = os.path.join(CWD0, a.data); a.out = os.path.join(CWD0, a.out)
    a.masks = os.path.join(CWD0, a.masks) if a.masks else None
    os.makedirs(a.out, exist_ok=True)
    torch.autograd.set_detect_anomaly(False)
    done = os.path.join(a.out, a.cell + ".done")
    if os.path.exists(done): print("already done:", a.cell); return
    dev = torch.device("cuda"); d = Data(a.data, a.tag, a.protocol, a.masks, dev)
    tune_seeds, final_seeds = R.parse_seeds(a.tune_seeds), R.parse_seeds(a.final_seeds)
    cache, tlog, t_start = {}, os.path.join(a.out, a.cell + ".trials.jsonl"), time.time()
    ffile = os.path.join(a.out, a.cell + ".final.jsonl")
    if a.fresh:
        open(tlog, "w").close(); open(ffile, "w").close()
    prev = [json.loads(l) for l in open(tlog) if l.strip()] if os.path.exists(tlog) else []
    if prev: print(f"[{a.cell}] resuming: {len(prev)} trials already in the log, replaying them", flush=True)
    space = {k: H.choice(k, SPACE[k]) for k in USED[a.model]}
    ctr = [0]
    n_nodes, nnz = int(d.y.numel()), int(torch.sum(d.adj > 0))   # nnz as computed in run_piecon.build_filters

    def objective(p):
        i = ctr[0]
        if i < len(prev):                                          # resume: same hyperparameters and same loss as in the log
            r = prev[i]
            assert r["trial"] == i and r["hp"] == p, f"inconsistent resume at trial {i}: log {r['hp']} vs TPE {p}"
            ctr[0] += 1
            if r.get("status", "ok") != "ok": return dict(status=STATUS_FAIL)
            return dict(loss=-r["val_mean"], status=STATUS_OK)
        if a.model == "piecon":
            gib = filter_gib_upper(p["num_limits"], n_nodes, nnz)
            if gib > GPU_GIB:
                rec = dict(cell=a.cell, trial=i, hp=p, status="infeasible", est_filters_gib=round(gib, 1), gpu_gib=GPU_GIB)
                ctr[0] += 1; open(tlog, "a").write(json.dumps(rec) + "\n")
                print(f"[{a.cell}] trial {i} INFEASIBLE filters ~{gib:.1f} GiB > {GPU_GIB} GiB {p}", flush=True)
                return dict(status=STATUS_FAIL)
        t0 = time.time(); vals, ets = [], []
        for s in tune_seeds:
            bv, _bt, et, _ = run_one(a.model, d, p, s, cache, a.epochs); vals.append(bv); ets.append(et)
        rec = dict(cell=a.cell, trial=i, hp=p, status="ok", val_mean=float(np.mean(vals)), val=vals, epoch_time=float(np.mean(ets)), wall_s=round(time.time() - t0, 1))
        ctr[0] += 1
        open(tlog, "a").write(json.dumps(rec) + "\n")
        print(f"[{a.cell}] trial {rec['trial']} val={rec['val_mean']:.4f} {p} ({rec['wall_s']}s)", flush=True)
        return dict(loss=-float(np.mean(vals)), status=STATUS_OK)

    trials = Trials()
    best = fmin(objective, space, algo=tpe.suggest, max_evals=a.trials, trials=trials, rstate=np.random.default_rng(0), show_progressbar=False)
    # fmin returns the INDICES of hp.choice, so rebuild the values from the best trial (same criterion: highest val, first one on ties)
    recs = [json.loads(l) for l in open(tlog) if l.strip()]
    assert len(recs) == a.trials, f"{len(recs)} records in the log, expected {a.trials}"
    ok = [i for i, r in enumerate(recs) if r.get("status", "ok") == "ok"]
    bi = max(ok, key=lambda i: (recs[i]["val_mean"], -i)); bp = recs[bi]["hp"]
    for k, v in best.items(): assert SPACE[k][int(v)] == bp[k], f"hyperopt index for {k} is inconsistent with the best trial"
    final, old = [], {}
    if os.path.exists(ffile):                                      # resume the final seeds already done with the same hyperparameters
        for l in open(ffile):
            if l.strip():
                r = json.loads(l)
                if r["hp"] == bp and r["n_trials"] == a.trials: old[r["seed"]] = r
    for s in final_seeds:
        if s in old:
            final.append(old[s]); print(f"[{a.cell}] FINAL seed={s} already done (resumed)", flush=True); continue
        bv, bt, et, sz = run_one(a.model, d, bp, s, cache, a.epochs)
        r = dict(cell=a.cell, model=a.model, tag=a.tag, protocol=a.protocol, seed=s, split=sz, val=bv, test=bt, epoch_time=et, hp=bp,
                 best_trial=bi, n_trials=a.trials, repo_commit=R.repo_commit())
        final.append(r); open(ffile, "a").write(json.dumps(r) + "\n")
        print(f"[{a.cell}] FINAL seed={s} val={bv:.4f} test={bt:.4f}", flush=True)
    t = np.array([r["test"] for r in final]) * 100
    print(f"[{a.cell}] FINAL mean test {t.mean():.2f} sd {t.std(ddof=1):.2f} | cell time {time.time()-t_start:.0f}s", flush=True)
    open(done, "w").write(json.dumps(dict(best_hp=bp, mean_test=float(t.mean()), wall_s=round(time.time() - t_start))))


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:                                        # OOM from contention: exit with 75 so the launcher retries (with resume)
        if "out of memory" in str(ex).lower():
            print(f"OOM: {ex}\nexit 75: rerunning the cell resumes from the trials already written", flush=True); sys.exit(75)
        raise
