"""Phase 3: the retuned GPR-GNN (gprgnn2) under the twins / rand training filters.

This addresses the limitation that the retuned GPR-GNN was only evaluated on the original graph.
It uses the best hyperparameters found by the retuning (read from
results/phase3/gprgnn2__<ds>.final.jsonl, no new HPO), the same node removal as twin_removal.py
(twins: training nodes with a twin in the test set; rand: the same number of randomly chosen
nodes, rng 10_000+seed), the same splits and 2000 epochs.
The output has the same format as twin_removal.py: results/phase3/gprgnn2__<ds>__tf-<f>.jsonl and preds/.
"""
import os, sys, json, time, argparse
import numpy as np, torch, torchmetrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import twin_removal as C          # twin_groups, B, R, train_keep_preds (same training loop)
import tune_gprgnn as G           # GPRGNNv2 (same architecture as in the retuning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["chameleon", "squirrel"])
    ap.add_argument("--train-filter", required=True, choices=["none", "twins", "rand"])
    ap.add_argument("--seeds", default="0-9"); ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase3"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    fin = [json.loads(l) for l in open(os.path.join(ROOT, "results", "phase3", f"gprgnn2__{a.dataset}.final.jsonl")) if l.strip()]
    hps = {json.dumps(r["hp"], sort_keys=True) for r in fin}
    assert len(hps) == 1, "hyperparameters in final.jsonl are not unique"
    hp = fin[0]["hp"]; ref = {r["seed"]: r["test"] for r in fin}
    dev = torch.device("cuda")
    d = C.B.Data(os.path.join(ROOT, "data", "processed", a.dataset + ".pt"), f"{a.dataset}_orig_platonov", "platonov",
                 os.path.join(ROOT, "data", "raw", a.dataset + ".npz"), dev)
    gid, dup = C.twin_groups(d.adj)
    run_name = f"gprgnn2__{a.dataset}__tf-{a.train_filter}"
    jl = os.path.join(a.out, run_name + ".jsonl")
    done = {json.loads(l)["seed"] for l in open(jl) if l.strip()} if os.path.exists(jl) else set()
    for s in C.R.parse_seeds(a.seeds):
        if s in done: print(f"[{run_name}] seed {s} already done", flush=True); continue
        t0 = time.time()
        tr, va, te = d.split(s)
        trn, ten = tr.cpu().numpy(), te.cpu().numpy()
        g_test = set(gid[ten[dup[ten]]].tolist()); g_train = set(gid[trn[dup[trn]]].tolist())
        twin_tr = np.array([i for i in trn if dup[i] and gid[i] in g_test], dtype=int)
        leak = np.array([dup[i] and gid[i] in g_train for i in ten])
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
        net = G.GPRGNNv2(d.x.size(1), hp["hidden_dim"], d.nclass, hp["feat_dropout"], hp["dprate"], d.gpr_adj, alpha=hp["alpha"]).to(dev)
        base = [q for n, q in net.named_parameters() if n != "gamma"]
        opt = torch.optim.Adam([dict(params=base, weight_decay=hp["weight_decay"]), dict(params=[net.gamma], weight_decay=0.0)], lr=hp["lr"])
        ev = torchmetrics.Accuracy(task="multiclass", num_classes=d.nclass)
        bv, bt, bep, pred, _w, et = C.train_keep_preds(net, opt, ev, a.epochs, tr, va, te, d.y, d.x)
        np.savez(os.path.join(a.out, "preds", f"{run_name}__s{s}.npz"), test_idx=ten, pred=pred, y=d.y[te].cpu().numpy(),
                 leak=leak, train_idx=trk, removed_idx=rm)
        c = pred == d.y[te].cpu().numpy()
        rec = dict(run=run_name, model="gprgnn2", dataset=a.dataset, train_filter=a.train_filter, seed=s, val=bv, test=bt,
                   best_epoch=bep, n_train=int(len(trk)), n_removed=int(len(rm)), n_leak=int(leak.sum()), leak_after=leak_after,
                   acc_leak=float(c[leak].mean()), acc_noleak=float(c[~leak].mean()), epoch_time=et,
                   wall_s=round(time.time() - t0, 1), hp=hp)
        open(jl, "a").write(json.dumps(rec) + "\n")
        print(f"[{run_name}] seed={s} test={bt:.4f} (orig {ref.get(s, float('nan')):.4f}) leak={rec['acc_leak']:.3f}({rec['n_leak']}) "
              f"noleak={rec['acc_noleak']:.3f} rm={len(rm)} leak_after={leak_after} wall={rec['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
