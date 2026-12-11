"""Phase 2: final runs with per-node test predictions, plus the PieCoN band ablation.

Reuses benchmark (Data, and make_net for the baselines) and run_piecon (build_filters, zero_bands).
The official repo is not modified. Hyperparameters are the best ones found in Phase 1, read from the
.done files, so there is no new tuning. Splits are the Platonov masks, seeds 0 to 9.

The training loop is a line-by-line copy of train_model in official-repo/utils.py. The order of
operations is the same, so the random number generator is consumed in the same way. It adds only two
things: at the epoch with the best validation accuracy it stores the test predictions and, for PieCoN,
a copy of the Combination weights. The original train_model returns a reference to the live
state_dict instead, which would keep changing after that epoch.
Fidelity check: with no band dropped, the test accuracy per seed must match the Phase 1 .final.jsonl file.

--drop options:
  none     keep all bands
  zero     drop the band that contains lambda=0
  w1,w2,w3 controls: drop one of the 3 widest non-zero bands at a time
  matched  drop the widest non-zero bands until their total width matches the band of the zero eigenvalue
  all      no constant filters at all, a polynomial-only reference
"""
import os, sys, json, time, copy, argparse
import numpy as np, torch, torch.nn.functional as F, torchmetrics

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
import benchmark as B          # also imports run_piecon, which changes the working directory to work/
R, U = B.R, B.U


def control_bands(e, intervals, k=3):
    _, zidx = R.zero_bands(e, intervals)
    w = [(b - a, i) for i, (a, b) in enumerate(intervals) if i not in zidx]
    return [i for _, i in sorted(w, reverse=True)[:k]], zidx


def train_keep_preds(net, opt, ev, epochs, tr, va, te, y, x):
    """Same as utils.train_model (early_stop=False), but also keeps the test predictions and the
    Combination weights from the epoch with the best validation accuracy."""
    best_val, best_test, best_ep, best_pred, best_w, times = -1, None, -1, None, None, []
    for idx in range(epochs):
        t1 = time.time()
        net.train(); opt.zero_grad()
        logits = net(x)
        loss = F.cross_entropy(logits[tr], y[tr]); loss.backward(); opt.step()
        net.eval()
        logits = net(x)
        _vl = F.cross_entropy(logits[va], y[va]).item()
        _ta = ev(logits[tr].cpu(), y[tr].cpu()).item()
        va_acc = ev(logits[va].cpu(), y[va].cpu()).item()
        te_acc = ev(logits[te].cpu(), y[te].cpu()).item()
        if va_acc > best_val:
            best_val, best_test, best_ep = va_acc, te_acc, idx
            best_pred = logits[te].argmax(1).detach().cpu().numpy().astype(np.int16)
            if hasattr(net, "comb"): best_w = net.comb.comb_weight.detach().cpu().numpy().copy()
        times.append(time.time() - t1)
    return best_val, best_test, best_ep, best_pred, best_w, float(np.mean(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["piecon", "gcn", "gprgnn", "mlp"])
    ap.add_argument("--dataset", required=True, choices=["chameleon", "squirrel"])
    ap.add_argument("--drop", default="none", help="none | zero | w1 | w2 | w3")
    ap.add_argument("--seeds", default="0-9"); ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase2"))
    a = ap.parse_args()
    assert a.model == "piecon" or a.drop == "none"
    torch.autograd.set_detect_anomaly(False)
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    cell = f"{a.model}__{a.dataset}__orig__platonov"
    hp = json.load(open(os.path.join(ROOT, "results", "phase1", cell + ".done")))["best_hp"]
    ref = {}
    for l in open(os.path.join(ROOT, "results", "phase1", cell + ".final.jsonl")):
        if l.strip(): r = json.loads(l); ref[r["seed"]] = r["test"]
    dev = torch.device("cuda")
    d = B.Data(os.path.join(ROOT, "data", "processed", a.dataset + ".pt"), f"{a.dataset}_orig_platonov", "platonov",
               os.path.join(ROOT, "data", "raw", a.dataset + ".npz"), dev)
    drop, info = [], {}
    if a.model == "piecon":
        cf, intervals = R.build_filters(d.e, d.u, d.adj, dict(average_length=hp["average_length"], num_limits=hp["num_limits"]), d.tag)
        ctrl, zidx = control_bands(d.e, intervals)
        if a.drop == "zero":
            assert len(zidx) == 1, zidx; drop = zidx
        elif a.drop.startswith("w"):
            drop = [ctrl[int(a.drop[1:]) - 1]]
        elif a.drop == "matched":
            # Control matched on the amount removed: add non-zero bands from the widest down until their
            # total width reaches the width of the zero band. The rule is deterministic and removes at
            # least as many eigenvalues as the zero band does.
            zw = sum(intervals[i][1] - intervals[i][0] for i in zidx)
            for wd, i in sorted([(b - x, i) for i, (x, b) in enumerate(intervals) if i not in zidx], reverse=True):
                if sum(intervals[j][1] - intervals[j][0] for j in drop) >= zw: break
                drop.append(i)
        elif a.drop == "all":
            drop = list(range(len(intervals)))   # reference: no constant filters, only the polynomial part remains
        else:
            raise SystemExit(f"unknown --drop: {a.drop}")
        kept = [i for i in range(len(intervals)) if i not in drop]
        cf_used = [m for i in kept for m in (cf[2 * i], cf[2 * i + 1])]
        info = dict(intervals=intervals, zero_band_idx=zidx, control_bands=ctrl, kept=kept,
                    dropped_width=[intervals[i][1] - intervals[i][0] for i in drop])
    run_name = f"{a.model}__{a.dataset}__drop-{a.drop}"
    jl = os.path.join(a.out, run_name + ".jsonl")
    done = set()
    if os.path.exists(jl):
        done = {json.loads(l)["seed"] for l in open(jl) if l.strip()}
    for s in R.parse_seeds(a.seeds):
        if s in done: print(f"[{run_name}] seed {s} already done", flush=True); continue
        t0 = time.time()
        tr, va, te = d.split(s)
        if a.model == "piecon":
            net = B.EigenvalueSegment(d.nclass, d.x.size(1), hp["hidden_dim"], hp["feat_dropout"], power=10,
                                      const_filters=cf_used, norm_adj=d.norm_adj)
            net.apply(U.init_params)
        else:
            net = B.make_net(a.model, d, hp, {})
        net = net.to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        ev = torchmetrics.Accuracy(task="multiclass", num_classes=d.nclass)
        bv, bt, bep, pred, w, et = train_keep_preds(net, opt, ev, a.epochs, tr, va, te, d.y, d.x)
        np.savez(os.path.join(a.out, "preds", f"{run_name}__s{s}.npz"), test_idx=te.cpu().numpy(), pred=pred,
                 y=d.y[te].cpu().numpy(), comb_weight=w if w is not None else np.zeros(0), kept=np.array(info.get("kept", [])))
        rec = dict(run=run_name, model=a.model, dataset=a.dataset, drop=a.drop, drop_idx=drop, seed=s, val=bv, test=bt,
                   best_epoch=bep, epoch_time=et, wall_s=round(time.time() - t0, 1), hp=hp,
                   fase1_test=ref.get(s), diff_vs_fase1=None if s not in ref else bt - ref[s], **info)
        open(jl, "a").write(json.dumps(rec) + "\n")
        print(f"[{run_name}] seed={s} test={bt:.4f} (phase1 {ref.get(s, float('nan')):.4f}) ep*={bep} "
              f"t/ep={et*1000:.1f}ms wall={rec['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
