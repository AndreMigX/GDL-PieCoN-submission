"""Phase 2 analysis (read-only on the results): per-node accuracy, pi0 dose-response, band ablation.

Definitions (computed from the original data, not taken from the paper):
  removed / kept  = Platonov et al. partition (nodes removed in the filtered dataset, from the keepmap).
                    This is the PRIMARY definition of a duplicate.
  dup (SE)        = node that is structurally equivalent to at least one other node (same neighbour set,
                    symmetrised adjacency). This is the definition used by the Lemma nu(0) >= sum(m_g-1)
                    (Phase 0, spectrum_stats.equivalence_bound).
  gid             = structural equivalence class.
  leak            = SE test node with a node of the same class in the training set of that split.
  pi0_i           = sum_k u_ik^2 over the eigenvectors with |lambda| <= eps (eps from the official code),
                    i.e. the mass of the node in the null eigenspace.
Statistics: the unit is the seed (the 10 splits are paired across models). We use paired differences,
a paired t-test plus Wilcoxon, and Holm correction over each declared family of comparisons.
Output: results/phase2/analysis.json plus a readable printout.
"""
import os, sys, json, glob, itertools
import numpy as np, torch
from scipy import stats

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, os.path.join(ROOT, "official-repo"))
import construct_const_filters as CF  # used only for eps

R2 = os.path.join(ROOT, "results", "phase2")
MODELS = ["piecon", "gcn", "gprgnn", "mlp"]
PI0_EDGES = [1e-6, 0.25, 0.5]
PI0_NAMES = ["0", "lo", "mid", "hi"]
DROPS = ["none", "zero", "w1", "w2", "w3", "matched", "all"]
SEEDS = list(range(10))
OUT = {}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    if len(d) < 2: return dict(n=len(d), mean=float(d.mean()) if len(d) else None)
    t = stats.ttest_rel(a, b)
    try: w = stats.wilcoxon(a, b).pvalue
    except ValueError: w = 1.0
    se = d.std(ddof=1) / np.sqrt(len(d)); q = stats.t.ppf(0.975, len(d) - 1)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95=[float(d.mean() - q * se), float(d.mean() + q * se)],
                p_t=float(t.pvalue), p_w=float(w), pos=int((d > 0).sum()))


def node_info(ds):
    e, u, x, y, adj = torch.load(os.path.join(ROOT, "data", "processed", ds + ".pt"))
    e, u, x, y, A = e.cpu().numpy(), u.cpu().numpy(), x.cpu().numpy(), y.cpu().numpy(), (adj.cpu().numpy() > 0)
    A = A | A.T
    n = len(y)
    nz = np.abs(e) <= CF.eps
    pi0 = (u[:, nz] ** 2).sum(1)
    keys = [np.flatnonzero(A[i]).tobytes() for i in range(n)]
    grp = {}
    for i, k in enumerate(keys): grp.setdefault(k, []).append(i)
    gid = np.empty(n, int); gsize = np.empty(n, int)
    for g, (k, mem) in enumerate(grp.items()):
        gid[mem] = g; gsize[mem] = len(mem)
    big = [m for m in grp.values() if len(m) > 1]
    lab_pure = float(sum(len(m) for m in big if len(set(y[m])) == 1) / sum(map(len, big)))
    km = json.load(open(os.path.join(ROOT, "results", f"keepmap_{ds}.json")))
    removed = np.zeros(n, bool); removed[km["removed"]] = True
    dup = gsize > 1
    chk = dict(n=n, nu0=int(nz.sum()), dup_nodes=int(dup.sum()), twin_groups=int(sum(len(m) > 1 for m in grp.values())),
               redundant=int(sum(len(m) - 1 for m in grp.values())), platonov_removed=int(removed.sum()),
               se_nodes_in_label_pure_classes=lab_pure, removed_in_se=int((removed & dup).sum()),
               pi0_mean_dup=float(pi0[dup].mean()), pi0_mean_nondup=float(pi0[~dup].mean()),
               pi0_zero_frac_nondup=float((pi0[~dup] < 1e-6).mean()))
    return dict(y=y, pi0=pi0, gid=gid, dup=dup, removed=removed, chk=chk)


def load_preds(run, s):
    f = os.path.join(R2, "preds", f"{run}__s{s}.npz")
    return np.load(f) if os.path.exists(f) else None


def main():
    sys.path.insert(0, SRC)
    import benchmark as B
    for ds in ["chameleon", "squirrel"]:
        info = node_info(ds); OUT[ds] = dict(check=info["chk"])
        print(f"\n===== {ds} =====\nchecks: {json.dumps(info['chk'])}")
        d = B.Data(os.path.join(ROOT, "data", "processed", ds + ".pt"), f"{ds}_orig_platonov", "platonov",
                   os.path.join(ROOT, "data", "raw", ds + ".npz"), torch.device("cpu"))
        # ---- per-node accuracy by group, model and seed
        groups = {}
        acc = {m: {} for m in MODELS}
        for s in SEEDS:
            tr, va, te = d.split(s)
            tr = tr.cpu().numpy(); te_idx = None
            trg = set(info["gid"][tr if tr.dtype != bool else np.flatnonzero(tr)].tolist())
            for m in MODELS:
                z = load_preds(f"{m}__{ds}__drop-none", s)
                if z is None: continue
                ti = z["test_idx"]; ok = (z["pred"] == z["y"])
                assert (z["y"] == info["y"][ti]).all()
                dup = info["dup"][ti]; leak = np.array([g in trg for g in info["gid"][ti]]) & dup
                pi0 = info["pi0"][ti]
                masks = dict(all=np.ones_like(dup), dup=dup, nondup=~dup, leak=leak, dup_noleak=dup & ~leak,
                             removed=info["removed"][ti], kept=~info["removed"][ti])
                # Dose-response: non-duplicate nodes split by pi0 quartiles, which separates pi0 from
                # simply being a duplicate.
                q = np.quantile(info["pi0"][~info["dup"]], [0.25, 0.5, 0.75])
                b = np.digitize(pi0, q)
                for k in range(4): masks[f"nondup_pi0_q{k+1}"] = (~dup) & (b == k)
                # The quartiles are degenerate (79-95% of the kept nodes have pi0=0), so we also use fixed
                # thresholds on the null-space mass, PI0_EDGES: 0 | (1e-6, 0.25] | (0.25, 0.5] | > 0.5.
                # 0.5 is the guaranteed minimum for a node in a twin pair.
                kp = ~info["removed"][ti]; bk = np.digitize(pi0, PI0_EDGES, right=True)
                for k, nm in enumerate(PI0_NAMES):
                    masks[f"kept_pi0_{nm}"] = kp & (bk == k); masks[f"all_pi0_{nm}"] = bk == k
                masks["kept_pi0_pos"] = kp & (pi0 > PI0_EDGES[0]); masks["kept_pi0_zero"] = kp & (pi0 <= PI0_EDGES[0])
                for g, mk in masks.items():
                    acc[m].setdefault(g, {})[s] = float(ok[mk].mean()) if mk.sum() else np.nan
                    groups.setdefault(g, []).append(int(mk.sum()))
        res = {}
        for g in acc["piecon"]:
            row = dict(n_test_mean=float(np.mean(groups[g])))
            for m in MODELS:
                v = [acc[m].get(g, {}).get(s) for s in SEEDS]; v = [x for x in v if x is not None and not np.isnan(x)]
                row[m] = dict(mean=float(np.mean(v)) if v else None, n=len(v))
            for m in ["gcn", "mlp", "gprgnn"]:
                ss = [s for s in SEEDS if s in acc[m].get(g, {}) and s in acc["piecon"][g]]
                row[f"piecon_minus_{m}"] = paired([acc["piecon"][g][s] for s in ss], [acc[m][g][s] for s in ss])
            res[g] = row
        # Difference in differences, per seed: (PieCoN - baseline) on one group minus the same on another.
        did = {}
        for m in ["gcn", "mlp", "gprgnn"]:
            for a_, b_ in [("removed", "kept"), ("dup", "nondup"), ("leak", "nondup"), ("dup_noleak", "nondup"),
                           ("kept_pi0_pos", "kept_pi0_zero")]:
                ss = [s for s in SEEDS if all(s in acc[x].get(gg, {}) for x in ("piecon", m) for gg in (a_, b_))]
                da = [acc["piecon"][a_][s] - acc[m][a_][s] for s in ss]; db = [acc["piecon"][b_][s] - acc[m][b_][s] for s in ss]
                did[f"{m}:{a_}-vs-{b_}"] = paired(da, db)
        OUT[ds]["per_node"] = res; OUT[ds]["did"] = did
        print("group             nTest   PieCoN  GCN    GPR    MLP   | P-GCN [CI95]          p_t")
        for g, r in res.items():
            pg = r["piecon_minus_gcn"]
            f = lambda m: f"{100*r[m]['mean']:6.2f}" if r[m]["mean"] is not None else "   -  "
            ci = pg.get("ci95"); cis = f"[{100*ci[0]:+.1f},{100*ci[1]:+.1f}]" if ci else ""
            print(f"{g:17s} {r['n_test_mean']:6.1f} {f('piecon')} {f('gcn')} {f('gprgnn')} {f('mlp')} | "
                  f"{100*pg['mean'] if pg.get('mean') is not None else float('nan'):+5.2f} {cis:15s} {pg.get('p_t', float('nan')):.3g}")
        for k, v in did.items():
            if v.get("mean") is None: continue
            print(f"DiD {k:28s} {100*v['mean']:+6.2f} pp  CI95 [{100*v['ci95'][0]:+.1f},{100*v['ci95'][1]:+.1f}] p_t={v['p_t']:.3g} p_w={v['p_w']:.3g} n={v['n']}" if v["n"] > 1 else f"DiD {k} n={v['n']}")
        # ---- ablation
        abl = {}
        base = {}
        for dr in DROPS:
            f = os.path.join(R2, f"piecon__{ds}__drop-{dr}.jsonl")
            if not os.path.exists(f): continue
            rs = {json.loads(l)["seed"]: json.loads(l) for l in open(f) if l.strip()}
            abl[dr] = rs
        gcn_f = os.path.join(ROOT, "results", "phase1", f"gcn__{ds}__orig__platonov.final.jsonl")
        gcn = {json.loads(l)["seed"]: json.loads(l)["test"] for l in open(gcn_f) if l.strip()}
        rows = {}
        if "none" in abl:
            comps = [dr for dr in DROPS if dr != "none" and dr in abl]
            ps = []
            for dr in comps:
                ss = sorted(set(abl[dr]) & set(abl["none"]))
                pr = paired([abl["none"][s]["test"] for s in ss], [abl[dr][s]["test"] for s in ss])
                pr["dropped_idx"] = abl[dr][ss[0]]["drop_idx"]; pr["dropped_width"] = abl[dr][ss[0]]["dropped_width"]
                pr["acc_mean"] = float(np.mean([abl[dr][s]["test"] for s in ss]))
                ss2 = sorted(set(abl[dr]) & set(gcn))
                pr["vs_gcn"] = paired([abl[dr][s]["test"] for s in ss2], [gcn[s] for s in ss2])
                rows[dr] = pr; ps.append(pr.get("p_t", 1.0))
            for dr, ph in zip(comps, holm(ps)): rows[dr]["p_t_holm"] = ph
            # Zero vs each control: is the drop from removing the zero band larger than the drop from the control?
            for dr in [c for c in comps if c not in ("zero", "all")]:
                ss = sorted(set(abl[dr]) & set(abl["zero"]))
                rows[dr]["zero_minus_ctrl"] = paired([abl["zero"][s]["test"] for s in ss], [abl[dr][s]["test"] for s in ss])
            nn = sorted(abl["none"]); rows["none"] = dict(acc_mean=float(np.mean([abl["none"][s]["test"] for s in nn])), n=len(nn),
                                                         max_abs_diff_vs_fase1=float(max(abs(abl["none"][s]["diff_vs_fase1"]) for s in nn)))
            rows["gcn_fase1"] = dict(acc_mean=float(np.mean(list(gcn.values()))))
        # Per-node ablation: is the drop from none to zero concentrated on the duplicates?
        abl_node = {}
        for dr in [x for x in DROPS if x != "none"]:
            dd, dn = [], []
            for s in SEEDS:
                a0, a1 = load_preds(f"piecon__{ds}__drop-none", s), load_preds(f"piecon__{ds}__drop-{dr}", s)
                if a0 is None or a1 is None: continue
                ti = a0["test_idx"]; dup = info["removed"][ti]
                c0, c1 = a0["pred"] == a0["y"], a1["pred"] == a1["y"]
                dd.append(c0[dup].mean() - c1[dup].mean()); dn.append(c0[~dup].mean() - c1[~dup].mean())
            if dd: abl_node[dr] = dict(drop_on_dup=paired(dd, [0] * len(dd)), drop_on_nondup=paired(dn, [0] * len(dn)), did=paired(dd, dn))
        OUT[ds]["ablation"] = rows; OUT[ds]["ablation_per_node"] = abl_node
        print("\nPieCoN ablation (test acc, 10 seeds):")
        for dr, r in rows.items():
            if dr in ("none", "gcn_fase1"): print(f"  {dr:8s} acc={100*r['acc_mean']:.2f}  {('maxdiff_phase1=%.2e' % r['max_abs_diff_vs_fase1']) if dr=='none' else ''}"); continue
            zc = r.get("zero_minus_ctrl"); zs = f" | zero-ctrl {100*zc['mean']:+.2f} p={zc['p_t']:.3g}" if zc and zc.get("p_t") is not None else ""
            vg = r["vs_gcn"]
            print(f"  {dr:8s} acc={100*r['acc_mean']:.2f} bands={r['dropped_idx']} width={sum(r['dropped_width'])} "
                  f"drop={100*r['mean']:+.2f} CI95[{100*r['ci95'][0]:+.1f},{100*r['ci95'][1]:+.1f}] p_holm={r['p_t_holm']:.3g} "
                  f"| vs GCN {100*vg['mean']:+.2f} p={vg.get('p_t', float('nan')):.3g}{zs}" if r["n"] > 1 else f"  {dr} n={r['n']}")
        for dr, r in abl_node.items():
            if r["did"]["n"] > 1:
                print(f"  per node {dr:8s} drop on removed {100*r['drop_on_dup']['mean']:+.2f}  drop on kept {100*r['drop_on_nondup']['mean']:+.2f}  "
                      f"DiD {100*r['did']['mean']:+.2f} p_t={r['did']['p_t']:.3g}")
    json.dump(OUT, open(os.path.join(R2, "analysis.json"), "w"), indent=1, default=float)
    print("\nsaved", os.path.join(R2, "analysis.json"))


if __name__ == "__main__":
    main()
