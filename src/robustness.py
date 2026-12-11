"""Phase 3 analysis (no training): global Holm correction over the group comparisons, and robustness of the Chameleon keep map.

Holm correction: for each dataset, all inferential comparisons from Phase 2 (PieCoN minus X for
each primary group, and the difference-in-differences, DiD) form a single family, and the
p-values are corrected with Holm's method. The primary groups are: all, removed, kept, leak,
dup_noleak, nondup.

Map robustness: in Chameleon, 116 filtered nodes have non-unique features and were matched to
original nodes using the node-order constraint. Every original node that is a candidate for one
of those nodes is excluded, because its removed/kept status is uncertain, and the removed vs
kept comparison and the DiD are recomputed. Squirrel has a complete, unambiguous map, so
nothing is excluded there.
"""
import os, sys, json
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze_phase2 as FA
import benchmark as B

R2 = os.path.join(ROOT, "results", "phase2")
PRIM = ["all", "removed", "kept", "leak", "dup_noleak", "nondup"]
DIDK = ["removed-vs-kept", "leak-vs-nondup", "dup_noleak-vs-nondup", "kept_pi0_pos-vs-kept_pi0_zero"]


def ambiguous_chameleon():
    """Original Chameleon nodes that are candidates for a filtered node with non-unique features and label."""
    o, f = np.load(os.path.join(ROOT, "data", "raw", "chameleon.npz")), np.load(os.path.join(ROOT, "data", "raw", "chameleon_filtered.npz"))
    K = lambda x, y, i: x[i].tobytes() + int(y[i]).to_bytes(2, "little", signed=True)
    by = {}
    for i in range(len(o["node_features"])): by.setdefault(K(o["node_features"], o["node_labels"], i), []).append(i)
    cand = [by[K(f["node_features"], f["node_labels"], i)] for i in range(len(f["node_features"]))]
    amb = sorted({x for c in cand if len(c) > 1 for x in c})
    return np.array(amb, int), sum(len(c) > 1 for c in cand)


def main():
    an = json.load(open(os.path.join(R2, "analysis.json")))
    out = {}
    for ds in ["chameleon", "squirrel"]:
        o = out[ds] = {}
        # Holm correction over a single family of comparisons per dataset
        keys, ps = [], []
        for g in PRIM:
            for m in ["gcn", "gprgnn", "mlp"]:
                r = an[ds]["per_node"][g][f"piecon_minus_{m}"]
                if r.get("p_t") is not None: keys.append(f"P-{m}:{g}"); ps.append(r["p_t"])
        for m in ["gcn", "gprgnn", "mlp"]:
            for k in DIDK:
                r = an[ds]["did"].get(f"{m}:{k}", {})
                if r.get("p_t") is not None: keys.append(f"DiD {m}:{k}"); ps.append(r["p_t"])
        adj = FA.holm(np.array(ps))
        o["holm"] = {k: dict(p=p, p_holm=a) for k, p, a in zip(keys, ps, adj)}
        print(f"\n===== {ds}: Holm over {len(ps)} comparisons =====")
        for k, p, a in zip(keys, ps, adj):
            src = an[ds]["per_node"].get(k.split(":")[1], {}).get(f"piecon_minus_{k[2:].split(':')[0]}") if k.startswith("P-") else an[ds]["did"][k[4:]]
            print(f"  {k:42s} {100*src['mean']:+6.2f} pp  p={p:.2e}  p_holm={a:.2e}  {'*' if a < 0.05 else 'ns'}")
        # Robustness of the keep map: drop the nodes whose removed/kept status is uncertain
        info = FA.node_info(ds)
        if ds == "chameleon":
            amb, nf_amb = ambiguous_chameleon()
        else:
            amb, nf_amb = np.array([], int), 0
        cert = np.ones(len(info["y"]), bool); cert[amb] = False
        o["map"] = dict(filtered_ambiguous=int(nf_amb), orig_candidates_excluded=int(len(amb)),
                        removed_excluded=int(info["removed"][amb].sum()) if len(amb) else 0)
        print(f"  map: {nf_amb} ambiguous filtered nodes, {len(amb)} original candidates excluded ({o['map']['removed_excluded']} removed)")
        d = B.Data(os.path.join(ROOT, "data", "processed", ds + ".pt"), f"{ds}_orig_platonov", "platonov",
                   os.path.join(ROOT, "data", "raw", ds + ".npz"), torch.device("cpu"))
        acc = {m: {"removed": {}, "kept": {}} for m in FA.MODELS}; ntest = []
        for s in FA.SEEDS:
            for m in FA.MODELS:
                z = FA.load_preds(f"{m}__{ds}__drop-none", s)
                if z is None: continue
                ti = z["test_idx"]; ok = z["pred"] == z["y"]; c = cert[ti]; rm = info["removed"][ti]
                acc[m]["removed"][s] = ok[c & rm].mean(); acc[m]["kept"][s] = ok[c & ~rm].mean()
                if m == "piecon": ntest.append(((c & rm).sum(), (c & ~rm).sum(), (~c).sum()))
        o["n_test_removed_kept_excl"] = np.mean(ntest, 0).tolist()
        print(f"  mean test nodes with a certain status: removed {o['n_test_removed_kept_excl'][0]:.0f}, kept {o['n_test_removed_kept_excl'][1]:.0f}, excluded {o['n_test_removed_kept_excl'][2]:.0f}")
        for g in ["removed", "kept"]:
            print(f"  {g:8s} " + "  ".join(f"{m} {100*np.mean(list(acc[m][g].values())):.2f}" for m in FA.MODELS))
        o["robust"] = {}
        for m in ["gcn", "gprgnn", "mlp"]:
            ss = sorted(acc[m]["removed"])
            da = [acc["piecon"]["removed"][s] - acc[m]["removed"][s] for s in ss]
            db = [acc["piecon"]["kept"][s] - acc[m]["kept"][s] for s in ss]
            r = dict(P_minus_removed=FA.paired(da, [0] * len(da)), P_minus_kept=FA.paired(db, [0] * len(db)), did=FA.paired(da, db))
            o["robust"][m] = r
            orig = an[ds]["did"][f"{m}:removed-vs-kept"]
            print(f"  DiD {m}: robust {100*r['did']['mean']:+.2f} CI95[{100*r['did']['ci95'][0]:+.1f},{100*r['did']['ci95'][1]:+.1f}] "
                  f"p={r['did']['p_t']:.2e} | original {100*orig['mean']:+.2f} | P-{m} kept {100*r['P_minus_kept']['mean']:+.2f} p={r['P_minus_kept']['p_t']:.2e}")
    json.dump(out, open(os.path.join(ROOT, "results", "phase3", "robust_holm.json"), "w"), indent=1, default=float)
    print("\nsaved results/phase3/robust_holm.json")


if __name__ == "__main__":
    main()
