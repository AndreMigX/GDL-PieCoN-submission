"""Phase 3: causal experiment on twin-node leakage, plus a GCN without self-loops.

Twin nodes are nodes that share the same non-empty adjacency row. The adjacency matrix is
symmetric, so incoming and outgoing edges coincide.

--train-filter selects which training nodes are removed:
  none:  the training set is unchanged. This is only needed for gcn_nsl; for the other models
         the reference is Phase 2.
  twins: remove the training nodes that have a twin in the test set. The test set is unchanged.
  rand:  size-matched control. Remove the same number of training nodes, drawn at random from
         those that are not twins of any test node. It uses its own numpy RNG, so the torch
         RNG is not touched.

--model gcn_nsl is a GCN with the Phase 1 GCN hyperparameters but without self-loops
(add_self_loops=False). Twin nodes have the same neighbourhood and are not adjacent to each
other, so they receive identical representations.

Hyperparameters are taken from Phase 1 (no new HPO). Splits are the Platonov masks, seeds 0-9.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchmetrics
from torch_geometric.nn import GCNConv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import benchmark as B
R, U = B.R, B.U
from train_with_preds import train_keep_preds  # same loop as Phase 2 (a copy of utils.train_model)


class GCNnoSL(nn.Module):
    def __init__(self, nin, nh, nout, nlayer, p, edge_index):
        super().__init__()
        dims = [nin] + [nh] * (nlayer - 1) + [nout]
        self.convs = nn.ModuleList(GCNConv(a, b, cached=True, add_self_loops=False) for a, b in zip(dims[:-1], dims[1:]))
        self.p = p; self.ei = edge_index
    def forward(self, x):
        for i, c in enumerate(self.convs):
            x = c(F.dropout(x, self.p, self.training), self.ei)
            if i < len(self.convs) - 1: x = F.relu(x)
        return x


def twin_groups(adj):
    """Return a group id per node (-1 for isolated nodes) and a mask of nodes that have a twin."""
    A = adj.detach().cpu().numpy() > 0
    n = A.shape[0]; gid = np.full(n, -1); keys = {}
    for i in range(n):
        nz = np.flatnonzero(A[i])
        if len(nz): gid[i] = keys.setdefault(nz.tobytes(), len(keys))
    size = np.zeros(n, int); ok = gid >= 0
    size[ok] = np.bincount(gid[ok])[gid[ok]]
    return gid, size > 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["piecon", "gcn", "gprgnn", "mlp", "gcn_nsl"])
    ap.add_argument("--dataset", required=True, choices=["chameleon", "squirrel"])
    ap.add_argument("--train-filter", default="twins", choices=["none", "twins", "rand"])
    ap.add_argument("--seeds", default="0-9"); ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase3"))
    a = ap.parse_args()
    torch.autograd.set_detect_anomaly(False)
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    hpm = "gcn" if a.model == "gcn_nsl" else a.model
    cell = f"{hpm}__{a.dataset}__orig__platonov"
    hp = json.load(open(os.path.join(ROOT, "results", "phase1", cell + ".done")))["best_hp"]
    dev = torch.device("cuda")
    d = B.Data(os.path.join(ROOT, "data", "processed", a.dataset + ".pt"), f"{a.dataset}_orig_platonov", "platonov",
               os.path.join(ROOT, "data", "raw", a.dataset + ".npz"), dev)
    gid, dup = twin_groups(d.adj)
    cf = None
    if a.model == "piecon":
        cf, _ = R.build_filters(d.e, d.u, d.adj, dict(average_length=hp["average_length"], num_limits=hp["num_limits"]), d.tag)
    run_name = f"{a.model}__{a.dataset}__tf-{a.train_filter}"
    jl = os.path.join(a.out, run_name + ".jsonl")
    done = {json.loads(l)["seed"] for l in open(jl) if l.strip()} if os.path.exists(jl) else set()
    for s in R.parse_seeds(a.seeds):
        if s in done: print(f"[{run_name}] seed {s} already done", flush=True); continue
        t0 = time.time()
        tr, va, te = d.split(s)
        trn, ten = tr.cpu().numpy(), te.cpu().numpy()
        g_test = set(gid[ten[dup[ten]]].tolist()); g_train = set(gid[trn[dup[trn]]].tolist())
        twin_tr = np.array([i for i in trn if dup[i] and gid[i] in g_test], dtype=int)
        leak = np.array([dup[i] and gid[i] in g_train for i in ten])           # test nodes with a twin in the ORIGINAL train set
        if a.train_filter == "twins":
            rm = twin_tr
        elif a.train_filter == "rand":
            pool = np.setdiff1d(trn, twin_tr)
            rm = np.random.default_rng(10_000 + s).choice(pool, len(twin_tr), replace=False)
        else:
            rm = np.zeros(0, int)
        trk = np.setdiff1d(trn, rm)
        g_trk = set(gid[trk[dup[trk]]].tolist())
        leak_after = int(sum(dup[i] and gid[i] in g_trk for i in ten))
        tr = torch.from_numpy(trk).long().to(dev)
        if a.model == "piecon":
            net = B.EigenvalueSegment(d.nclass, d.x.size(1), hp["hidden_dim"], hp["feat_dropout"], power=10,
                                      const_filters=cf, norm_adj=d.norm_adj)
            net.apply(U.init_params)
        elif a.model == "gcn_nsl":
            net = GCNnoSL(d.x.size(1), hp["hidden_dim"], d.nclass, hp["nlayer"], hp["feat_dropout"], d.edge_index)
        else:
            net = B.make_net(a.model, d, hp, {})
        net = net.to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        ev = torchmetrics.Accuracy(task="multiclass", num_classes=d.nclass)
        bv, bt, bep, pred, _w, et = train_keep_preds(net, opt, ev, a.epochs, tr, va, te, d.y, d.x)
        np.savez(os.path.join(a.out, "preds", f"{run_name}__s{s}.npz"), test_idx=ten, pred=pred, y=d.y[te].cpu().numpy(),
                 leak=leak, train_idx=trk, removed_idx=rm)
        c = pred == d.y[te].cpu().numpy()
        rec = dict(run=run_name, model=a.model, dataset=a.dataset, train_filter=a.train_filter, seed=s, val=bv, test=bt,
                   best_epoch=bep, n_train=int(len(trk)), n_removed=int(len(rm)), n_leak=int(leak.sum()), leak_after=leak_after,
                   acc_leak=float(c[leak].mean()), acc_noleak=float(c[~leak].mean()), epoch_time=et,
                   wall_s=round(time.time() - t0, 1), hp=hp)
        open(jl, "a").write(json.dumps(rec) + "\n")
        print(f"[{run_name}] seed={s} test={bt:.4f} leak={rec['acc_leak']:.3f}({rec['n_leak']}) noleak={rec['acc_noleak']:.3f} "
              f"rm={len(rm)} leak_after={leak_after} wall={rec['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
