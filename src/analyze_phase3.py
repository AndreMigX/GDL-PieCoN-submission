"""Phase 3 analysis (read-only on the results): causal twins-vs-rand test, GCN without self-loops.

For each (model, dataset) the unit is the seed, with paired splits:
  base  = Phase 2 drop-none (same split, same hyperparameters, full training set)
  twins = training without the twin nodes of the test nodes
  rand  = training without the same number of nodes, drawn at random among the nodes that have no twin
          (a "less data" control)
Causal effect of the leakage = (twins - base) - (rand - base) = twins - rand, measured on the whole test
set, on the leak nodes and on the non-leak nodes.
Key question: does the PieCoN advantage over a baseline survive once the leakage is removed (twins)?
Holm correction: one family per dataset, with all the paired t-test p-values produced here.
It also works on partial results, using only the seeds that are available in every condition of a comparison.
Output: results/phase3/analysis.json
"""
import os, json
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = os.path.join(ROOT, "results", "phase2"); R3 = os.path.join(ROOT, "results", "phase3")
MODELS = ["piecon", "gcn", "gprgnn", "mlp"]
DSS = ["chameleon", "squirrel"]


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    if len(d) < 2: return dict(n=len(d), mean=float(d.mean()) if len(d) else None, p_t=None)
    t = stats.ttest_rel(a, b)
    try: w = stats.wilcoxon(a, b).pvalue
    except ValueError: w = 1.0
    se = d.std(ddof=1) / np.sqrt(len(d)); q = stats.t.ppf(0.975, len(d) - 1)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95=[float(d.mean() - q * se), float(d.mean() + q * se)],
                p_t=float(t.pvalue), p_w=float(w), pos=int((d > 0).sum()))


def load_preds(path):
    if not os.path.exists(path): return None
    z = np.load(path); return {k: z[k] for k in z.files}


def per_seed(model, ds, cond):
    """cond is one of base|twins|rand|nsl_none|nsl_twins. Returns {seed: dict(all, leak, noleak)}."""
    out = {}
    for s in range(10):
        if cond == "base":
            p = load_preds(os.path.join(R2, "preds", f"{model}__{ds}__drop-none__s{s}.npz"))
            ref = None
            for f in ("twins", "rand", "none"):  # take the leak mask from the Phase 3 run on the same split
                ref = load_preds(os.path.join(R3, "preds", f"{model}__{ds}__tf-{f}__s{s}.npz")) or \
                      load_preds(os.path.join(R3, "preds", f"gcn__{ds}__tf-{f}__s{s}.npz"))
                if ref is not None: break
            if p is None or ref is None: continue
            assert (ref["test_idx"] == p["test_idx"]).all(), "different splits"
            leak = ref["leak"]
        else:
            m, f = (("gcn_nsl", cond.split("_")[1]) if cond.startswith("nsl") else (model, cond))
            p = load_preds(os.path.join(R3, "preds", f"{m}__{ds}__tf-{f}__s{s}.npz"))
            if p is None: continue
            leak = p["leak"]
        c = p["pred"] == p["y"]
        out[s] = dict(all=float(c.mean()), leak=float(c[leak].mean()), noleak=float(c[~leak].mean()))
    return out


def cmp(A, B, sub):
    ks = sorted(set(A) & set(B))
    return paired([A[k][sub] for k in ks], [B[k][sub] for k in ks])


def summ(D, sub):
    v = [d[sub] for d in D.values()]
    return dict(n=len(v), mean=float(np.mean(v)) if v else None, sd=float(np.std(v, ddof=1)) if len(v) > 1 else None)


OUT = {}
for ds in DSS:
    P = {m: {c: per_seed(m, ds, c) for c in ("base", "twins", "rand")} for m in MODELS}
    P["gcn_nsl"] = {"none": per_seed("gcn", ds, "nsl_none"), "twins": per_seed("gcn", ds, "nsl_twins")}
    acc = {m: {c: {sub: summ(P[m][c], sub) for sub in ("all", "leak", "noleak")} for c in P[m]} for m in P}
    tests = {}
    for m in MODELS:
        for sub in ("all", "leak", "noleak"):
            tests[f"{m}|twins-base|{sub}"] = cmp(P[m]["twins"], P[m]["base"], sub)
            tests[f"{m}|rand-base|{sub}"] = cmp(P[m]["rand"], P[m]["base"], sub)
            tests[f"{m}|twins-rand|{sub}"] = cmp(P[m]["twins"], P[m]["rand"], sub)   # causal effect of the leakage
    for b in ("gcn", "gprgnn", "mlp"):
        for c in ("base", "twins", "rand"):
            for sub in ("all", "noleak"):
                tests[f"piecon-{b}|{c}|{sub}"] = cmp(P["piecon"][c], P[b][c], sub)
        # Does the PieCoN advantage shrink when the leakage is removed? (difference in differences between conditions)
        ks = sorted(set(P["piecon"]["twins"]) & set(P[b]["twins"]) & set(P["piecon"]["rand"]) & set(P[b]["rand"]))
        tests[f"piecon-{b}|twins_vs_rand|all"] = paired([P["piecon"]["twins"][k]["all"] - P[b]["twins"][k]["all"] for k in ks],
                                                        [P["piecon"]["rand"][k]["all"] - P[b]["rand"][k]["all"] for k in ks])
    for sub in ("all", "leak", "noleak"):
        tests[f"gcn_nsl-gcn|none|{sub}"] = cmp(P["gcn_nsl"]["none"], P["gcn"]["base"], sub)
        tests[f"gcn_nsl-gcn|twins|{sub}"] = cmp(P["gcn_nsl"]["twins"], P["gcn"]["twins"], sub)
    # Stronger baseline without self-loops: does the PieCoN margin hold against GCN without self-loops?
    for c, cn in (("base", "none"), ("twins", "twins")):
        tests[f"piecon-gcn_nsl|{c}|all"] = cmp(P["piecon"][c], P["gcn_nsl"][cn], "all")
    keys = [k for k, v in tests.items() if v.get("p_t") is not None and np.isfinite(v["p_t"])]
    for k, ph in zip(keys, holm([tests[k]["p_t"] for k in keys]) if keys else []): tests[k]["p_holm"] = ph
    OUT[ds] = dict(acc=acc, tests=tests, n_family=len(keys))
    # GPR-GNN retuned (gprgnn2) under twins/rand. It gets a SEPARATE Holm family, so the corrected p-values above do not change.
    # base = final predictions of the retuned model (same splits); the leak mask comes from the twins run of the same seed.
    G = {"base": {}, "twins": per_seed("gprgnn2", ds, "twins"), "rand": per_seed("gprgnn2", ds, "rand")}
    for s in range(10):
        p = load_preds(os.path.join(R3, "preds", f"gprgnn2__{ds}__s{s}.npz"))
        ref = load_preds(os.path.join(R3, "preds", f"gprgnn2__{ds}__tf-twins__s{s}.npz"))
        if p is None or ref is None: continue
        assert (ref["test_idx"] == p["test_idx"]).all(), "different splits"
        c = p["pred"] == p["y"]; lk = ref["leak"]
        G["base"][s] = dict(all=float(c.mean()), leak=float(c[lk].mean()), noleak=float(c[~lk].mean()))
    t2 = {}
    if G["twins"] and G["rand"] and G["base"]:
        for sub in ("all", "leak", "noleak"):
            t2[f"gprgnn2|twins-base|{sub}"] = cmp(G["twins"], G["base"], sub)
            t2[f"gprgnn2|rand-base|{sub}"] = cmp(G["rand"], G["base"], sub)
            t2[f"gprgnn2|twins-rand|{sub}"] = cmp(G["twins"], G["rand"], sub)
        for c in ("base", "twins", "rand"):
            t2[f"piecon-gprgnn2|{c}|all"] = cmp(P["piecon"][c], G[c], "all")
        ks = sorted(set(P["piecon"]["twins"]) & set(G["twins"]) & set(P["piecon"]["rand"]) & set(G["rand"]))
        t2["piecon-gprgnn2|twins_vs_rand|all"] = paired([P["piecon"]["twins"][k]["all"] - G["twins"][k]["all"] for k in ks],
                                                        [P["piecon"]["rand"][k]["all"] - G["rand"][k]["all"] for k in ks])
        k2 = [k for k, v in t2.items() if v.get("p_t") is not None and np.isfinite(v["p_t"])]
        for k, ph in zip(k2, holm([t2[k]["p_t"] for k in k2]) if k2 else []): t2[k]["p_holm"] = ph
    OUT[ds]["gpr2"] = dict(acc={c: {sub: summ(G[c], sub) for sub in ("all", "leak", "noleak")} for c in G}, tests=t2,
                           n_family=sum(1 for v in t2.values() if "p_holm" in v))

json.dump(OUT, open(os.path.join(R3, "analysis.json"), "w"), indent=1)


def f(v): return "  -  " if v is None else f"{100 * v:5.1f}"


for ds in DSS:
    print(f"\n===== {ds} (Holm family: {OUT[ds]['n_family']} tests) =====")
    print("mean acc % [n seeds]   all / leak / noleak")
    for m, cs in OUT[ds]["acc"].items():
        for c, s in cs.items():
            print(f"  {m:8s} {c:6s} [{s['all']['n']:2d}]  {f(s['all']['mean'])} / {f(s['leak']['mean'])} / {f(s['noleak']['mean'])}")
    print("tests (diff in pp, CI95, p_t, p_holm):")
    for k, v in list(OUT[ds]["tests"].items()) + list(OUT[ds]["gpr2"]["tests"].items()):
        if v.get("mean") is None: continue
        ci = v.get("ci95", [np.nan, np.nan])
        print(f"  {k:32s} n={v['n']:2d} {100 * v['mean']:+6.1f} [{100 * ci[0]:+6.1f};{100 * ci[1]:+6.1f}] "
              f"p={v.get('p_t') if v.get('p_t') is None else round(v['p_t'], 4)} holm={round(v['p_holm'], 4) if 'p_holm' in v else '-'}")
