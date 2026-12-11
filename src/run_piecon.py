"""Runner for the PieCoN extension experiments.

It imports EigenvalueSegment, get_constant_filters, train_model, get_split and the
other helpers from the official repo (read-only). It reproduces the order of operations
of official-repo/piecon.py::main_worker, because the split depends on the seed
(get_split consumes the CPU RNG after seed_everything).

Additions with respect to piecon.py (the official repo is not modified):
  --data / --tag      : the .pt file to use (official repo or data/processed) and a label
                        used as cache key for the const_filters
  --protocol platonov : use the 10 fixed masks of the Platonov et al. .npz file instead of
                        get_split (random 60/20/20)
  --drop-bands        : remove bands (2 matrices each, positive and negative part) from the
                        const_filters list. 'zero' removes the band that contains lambda=0;
                        otherwise pass comma-separated band indices
  --anomaly on|off    : models.py turns on set_detect_anomaly(True) when imported; here it is
                        set again after the import
  --list-bands        : print intervals, widths and the zero band, then exit
  --save-weights      : save the final weights of Combination. train_model returns a reference
                        to the live state_dict, so these are the weights at the end of
                        training, not at the best epoch
The const_filters/ cache is written to work/, not to the official repo.
"""
import os, sys, io, ast, json, time, argparse, subprocess, contextlib
import numpy as np, torch, yaml, torchmetrics
from torch_sparse import SparseTensor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "official-repo")
WORK = os.path.join(ROOT, "work")
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, REPO)
from models import EigenvalueSegment                       # noqa: E402  (official repo)
import utils as U                                          # noqa: E402
import construct_const_filters as CF                       # noqa: E402
CWD0 = os.getcwd()   # launch directory: relative input paths must be resolved against it before the chdir
os.chdir(WORK)   # get_constant_filters reads and writes const_filters/ relative to the cwd


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def repo_commit():
    try:
        c = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
        d = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"], text=True).strip()
        return c + ("+dirty" if d else "")
    except Exception as ex:
        return f"unknown({ex})"


def build_filters(e, u, adj, hp, tag):
    """Call the official function and read the 'Intervals' list from its stdout (no code is copied)."""
    num_nonzeros = torch.sum(adj > 0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cf = CF.get_constant_filters(e, u, num_nonzeros, hp["average_length"], hp["num_limits"], tag)
    out = buf.getvalue()
    intervals = []
    for line in out.splitlines():
        if line.startswith("Intervals:"):
            intervals = ast.literal_eval(line.split(":", 1)[1].strip())
    assert len(cf) == 2 * len(intervals), f"const_filters {len(cf)} != 2*{len(intervals)} intervals"
    return cf, intervals


def zero_bands(e, intervals):
    seg = ((e >= -CF.eps) & (e <= CF.eps)).nonzero().flatten()
    if len(seg) == 0:
        return None, []
    z0, z1 = int(seg[0]), int(seg[-1])
    idx = [i for i, (a, b) in enumerate(intervals) if a <= z1 and b > z0]
    return (z0, z1), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="key in configs/piecon_config.yaml (chameleon/squirrel)")
    ap.add_argument("--data", required=True, help="path of the .pt file [e,u,x,y,adj]")
    ap.add_argument("--tag", required=True, help="unique label of the data (const_filters cache key)")
    ap.add_argument("--protocol", choices=["piecon", "platonov"], default="piecon")
    ap.add_argument("--masks", default=None, help="Platonov et al. .npz file with train/val/test_masks")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--drop-bands", default="")
    ap.add_argument("--anomaly", choices=["on", "off"], default="on")
    ap.add_argument("--hp", nargs="*", default=[], help="override key=value (lr, epoch, weight_decay, hidden_dim, feat_dropout, num_limits, average_length, power)")
    ap.add_argument("--exp", default="adhoc")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs.jsonl"))
    ap.add_argument("--list-bands", action="store_true")
    ap.add_argument("--save-weights", action="store_true")
    a = ap.parse_args()
    a.data, a.out = (os.path.join(CWD0, p) for p in (a.data, a.out))   # joining with an absolute path returns the absolute path
    a.masks = os.path.join(CWD0, a.masks) if a.masks else None

    torch.autograd.set_detect_anomaly(a.anomaly == "on")
    hp = yaml.load(open(os.path.join(REPO, "configs", "piecon_config.yaml")), Loader=yaml.SafeLoader)[a.dataset]
    for kv in a.hp:
        k, v = kv.split("=")
        hp[k] = type(hp[k])(v)
    device = torch.device("cuda")

    e, u, x, y, adj = torch.load(a.data)
    e, u, x, y, adj = e.to(device), u.to(device), x.to(device), y.to(device), adj.to(device)
    if len(y.size()) > 1:
        y = torch.argmax(y, dim=1) if y.size(1) > 1 else y.view(-1)
    nclass = hp["nclass"]
    assert int(y.max()) + 1 <= nclass, "labels exceed nclass"
    norm_adj = SparseTensor.from_dense(U.normalize_adjacency(adj)).coalesce().to(device)

    const_filters, intervals = build_filters(e, u, adj, hp, a.tag)
    zr, zidx = zero_bands(e, intervals)
    widths = [b - aa for aa, b in intervals]
    if a.list_bands:
        print(json.dumps(dict(tag=a.tag, n=int(e.numel()), hp={k: hp[k] for k in ("average_length", "num_limits")},
                              intervals=intervals, widths=widths, zero_eig_range=zr, zero_band_idx=zidx)))
        return

    drop = []
    if a.drop_bands == "zero":
        if len(zidx) != 1:
            sys.exit(f"ERROR: band 0 is not unique or not defined (zero_range={zr}, bands={zidx}); refusing to guess")
        drop = zidx
    elif a.drop_bands:
        drop = [int(t) for t in a.drop_bands.split(",")]
    kept = [i for i in range(len(intervals)) if i not in drop]
    cf_used = [m for i in kept for m in (const_filters[2 * i], const_filters[2 * i + 1])]
    assert len(cf_used) == 2 * (len(intervals) - len(drop))

    masks = None
    if a.protocol == "platonov":
        d = np.load(a.masks)
        masks = (d["train_masks"], d["val_masks"], d["test_masks"])
        assert masks[0].shape[1] == y.numel()

    commit = repo_commit()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for seed in parse_seeds(a.seeds):
        t0 = time.time()
        U.seed_everything(seed)
        if a.protocol == "piecon":
            train, valid, test = U.get_split(y, nclass)
            train, valid, test = map(torch.LongTensor, (train, valid, test))
        else:
            sp = seed % masks[0].shape[0]
            train, valid, test = (torch.from_numpy(np.nonzero(m[sp])[0]).long() for m in masks)
        train, valid, test = train.to(device), valid.to(device), test.to(device)
        net = EigenvalueSegment(nclass, x.size(1), hp["hidden_dim"], hp["feat_dropout"], power=hp["power"],
                                const_filters=cf_used, norm_adj=norm_adj).to(device)
        net.apply(U.init_params)
        opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        ev = torchmetrics.Accuracy(task="multiclass", num_classes=nclass)
        with contextlib.redirect_stdout(io.StringIO()):   # train_model prints every 100 epochs
            bv, bt, _, et = U.train_model(net, opt, ev, hp["epoch"], train, valid, test, y, [x])
        rec = dict(exp=a.exp, tag=a.tag, dataset=a.dataset, protocol=a.protocol, seed=seed,
                   split=[int(train.numel()), int(valid.numel()), int(test.numel())],
                   val=bv, test=bt, epoch_time=float(et), wall_s=round(time.time() - t0, 1),
                   drop_bands=drop, n_bands=len(intervals), zero_band_idx=zidx, hp={k: hp[k] for k in sorted(hp)},
                   anomaly=a.anomaly, repo_commit=commit, n_params=sum(p.numel() for p in net.parameters()))
        if a.save_weights:
            wdir = os.path.join(os.path.dirname(a.out), "weights"); os.makedirs(wdir, exist_ok=True)
            fn = f"{a.exp}__{a.tag}__drop{'-'.join(map(str, drop)) or 'none'}__s{seed}.npz"
            np.savez(os.path.join(wdir, fn), comb_weight=net.comb.comb_weight.detach().cpu().numpy(),
                     kept_bands=np.array(kept), intervals=np.array(intervals), zero_band_idx=np.array(zidx))
            rec["weights_file"] = fn
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{a.exp}] {a.tag} seed={seed} val={bv:.4f} test={bt:.4f} t/ep={et*1000:.1f}ms drop={drop}", flush=True)


if __name__ == "__main__":
    main()
