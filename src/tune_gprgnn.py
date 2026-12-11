"""Phase 3: retune GPR-GNN on the original graphs (Platonov split) with the search space of Chien et al. 2021.

Reason: in Phase 1, GPR-GNN on the original Squirrel scored 44.68 +- 4.94 with unstable seeds
(seeds 2 and 6 at about 36%), with lr=0.05 and hidden=16.
This version differs from benchmark.GPRGNN and follows the official GPR-GNN code:
  - dprate: dropout applied before the propagation (a key hyperparameter in the original code).
  - alpha (the PPR initialisation) is searched in {0.1, 0.2, 0.5, 0.9}.
  - Weight decay is NOT applied to the gamma coefficients (in the original code prop1 has weight_decay=0).
The training loop is the same as in Phase 2 (train_keep_preds, a copy of utils.train_model), with the
same splits and 2000 epochs.
HPO uses TPE (hyperopt) with --trials trials on seeds 0-2. The best configuration is then run on
seeds 0-9. Predictions are saved for the per-group analysis.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchmetrics
from hyperopt import fmin, tpe, hp as H, Trials, STATUS_OK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import benchmark as B
R = B.R
from train_with_preds import train_keep_preds

SPACE = dict(lr=[0.002, 0.005, 0.01, 0.05], weight_decay=[0.0, 5e-4], feat_dropout=[0.1, 0.3, 0.5, 0.7],
             dprate=[0.0, 0.3, 0.5, 0.7], alpha=[0.1, 0.2, 0.5, 0.9], hidden_dim=[64])


class GPRGNNv2(nn.Module):
    def __init__(self, nin, nh, nout, p, dprate, norm_adj, K=10, alpha=0.1):
        super().__init__()
        self.l1, self.l2, self.p, self.dp, self.A, self.K = nn.Linear(nin, nh), nn.Linear(nh, nout), p, dprate, norm_adj, K
        g = alpha * (1 - alpha) ** np.arange(K + 1); g[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32))
    def forward(self, x):
        x = F.relu(self.l1(F.dropout(x, self.p, self.training)))
        h = self.l2(F.dropout(x, self.p, self.training))
        h = F.dropout(h, self.dp, self.training)
        out = self.gamma[0] * h
        for k in range(1, self.K + 1):
            h = self.A @ h; out = out + self.gamma[k] * h
        return out


def run(d, p, s, epochs, dev):
    tr, va, te = d.split(s)
    net = GPRGNNv2(d.x.size(1), p["hidden_dim"], d.nclass, p["feat_dropout"], p["dprate"], d.gpr_adj, alpha=p["alpha"]).to(dev)
    base = [q for n, q in net.named_parameters() if n != "gamma"]
    opt = torch.optim.Adam([dict(params=base, weight_decay=p["weight_decay"]), dict(params=[net.gamma], weight_decay=0.0)], lr=p["lr"])
    ev = torchmetrics.Accuracy(task="multiclass", num_classes=d.nclass)
    bv, bt, bep, pred, _w, et = train_keep_preds(net, opt, ev, epochs, tr, va, te, d.y, d.x)
    return bv, bt, bep, pred, te.cpu().numpy(), et


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["chameleon", "squirrel"])
    ap.add_argument("--trials", type=int, default=40); ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase3"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    dev = torch.device("cuda")
    d = B.Data(os.path.join(ROOT, "data", "processed", a.dataset + ".pt"), f"{a.dataset}_orig_platonov", "platonov",
               os.path.join(ROOT, "data", "raw", a.dataset + ".npz"), dev)
    cell = f"gprgnn2__{a.dataset}"
    tlog, ffile = os.path.join(a.out, cell + ".trials.jsonl"), os.path.join(a.out, cell + ".final.jsonl")
    prev = [json.loads(l) for l in open(tlog) if l.strip()] if os.path.exists(tlog) else []
    ctr = [0]

    def objective(p):
        i = ctr[0]; ctr[0] += 1
        if i < len(prev):
            assert prev[i]["hp"] == p, f"inconsistent resume at trial {i}"
            return dict(loss=-prev[i]["val_mean"], status=STATUS_OK)
        t0 = time.time(); vals = [run(d, p, s, a.epochs, dev)[0] for s in (0, 1, 2)]
        rec = dict(cell=cell, trial=i, hp=p, val_mean=float(np.mean(vals)), val=vals, wall_s=round(time.time() - t0, 1))
        open(tlog, "a").write(json.dumps(rec) + "\n")
        print(f"[{cell}] trial {i} val={rec['val_mean']:.4f} {p} ({rec['wall_s']}s)", flush=True)
        return dict(loss=-rec["val_mean"], status=STATUS_OK)

    space = {k: H.choice(k, v) for k, v in SPACE.items()}
    fmin(objective, space, algo=tpe.suggest, max_evals=a.trials, trials=Trials(), rstate=np.random.default_rng(0), show_progressbar=False)
    recs = [json.loads(l) for l in open(tlog) if l.strip()]
    bi = max(range(len(recs)), key=lambda i: (recs[i]["val_mean"], -i)); bp = recs[bi]["hp"]
    print(f"[{cell}] best trial {bi} val={recs[bi]['val_mean']:.4f} {bp}", flush=True)
    done = {json.loads(l)["seed"] for l in open(ffile) if l.strip()} if os.path.exists(ffile) else set()
    for s in range(10):
        if s in done: continue
        bv, bt, bep, pred, ten, et = run(d, bp, s, a.epochs, dev)
        np.savez(os.path.join(a.out, "preds", f"{cell}__s{s}.npz"), test_idx=ten, pred=pred, y=d.y[ten].cpu().numpy())
        r = dict(cell=cell, seed=s, val=bv, test=bt, best_epoch=bep, epoch_time=et, hp=bp, best_trial=bi, n_trials=a.trials)
        open(ffile, "a").write(json.dumps(r) + "\n")
        print(f"[{cell}] FINAL seed={s} val={bv:.4f} test={bt:.4f} ep={bep}", flush=True)
    t = np.array([json.loads(l)["test"] for l in open(ffile) if l.strip()]) * 100
    print(f"[{cell}] FINAL mean test {t.mean():.2f} sd {t.std(ddof=1):.2f}", flush=True)


if __name__ == "__main__":
    main()
