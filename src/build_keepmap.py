"""Map the nodes of the filtered Chameleon graph of Platonov et al. back to the original graph.

Each filtered node is first matched to the original nodes that have the same
features and label. The candidates are then pruned iteratively with two
constraints, which are applied together: the mapping must be increasing (checked
to hold wherever the match is certain) and the edges between nodes whose match
is already fixed must agree in both graphs. Nodes that remain ambiguous are
resolved by brute force over their few candidates.

Output: results/keepmap_chameleon.json, written only if the mapped edges
reproduce the filtered edge list exactly.
"""
import os, json, itertools, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw"); OUT = os.path.join(ROOT, "results")
L = lambda n: np.load(os.path.join(RAW, n + ".npz"))
o, f = L("chameleon"), L("chameleon_filtered")
xo, yo, eo, xf, yf, ef = o["node_features"], o["node_labels"], o["edges"], f["node_features"], f["node_labels"], f["edges"]
no, nf = len(xo), len(xf)
K = lambda x, y, i: x[i].tobytes() + int(y[i]).to_bytes(2, "little", signed=True)
by = {}
for i in range(no): by.setdefault(K(xo, yo, i), []).append(i)
cand = [list(by[K(xf, yf, i)]) for i in range(nf)]
oo = [set() for _ in range(no)]; io = [set() for _ in range(no)]; of = [set() for _ in range(nf)]; iff = [set() for _ in range(nf)]
for a, b in eo.tolist(): oo[a].add(b); io[b].add(a)
for a, b in ef.tolist(): of[a].add(b); iff[b].add(a)
fixed = {i: c[0] for i, c in enumerate(cand) if len(c) == 1}
for it in range(100):
    ch = False
    inv = {v: k for k, v in fixed.items()}
    for i in range(nf):
        if i in fixed: continue
        l = max([fixed[j] for j in fixed if j < i], default=-1); h = min([fixed[j] for j in fixed if j > i], default=no)
        keep = []
        for x in cand[i]:
            if not (l < x < h) or x in inv: continue
            ok = all((fixed[n] in oo[x]) for n in of[i] if n in fixed) and all((fixed[n] in io[x]) for n in iff[i] if n in fixed)
            ok = ok and all((inv[n] in of[i]) for n in oo[x] if n in inv) and all((inv[n] in iff[i]) for n in io[x] if n in inv)
            if ok: keep.append(x)
        cand[i] = keep
        if len(keep) == 1: fixed[i] = keep[0]; ch = True
    if not ch: break
un = [i for i in range(nf) if i not in fixed]
print("unresolved:", len(un), [(i, cand[i]) for i in un])
if un:
    # Try every combination of the remaining candidates. If exactly one increasing,
    # injective assignment reproduces the filtered edges, the mapping is unique;
    # otherwise the ambiguous nodes are counted.
    sols = []
    free = un
    opts = [cand[i] for i in free]
    print("combinations to try:", int(np.prod([len(c) for c in opts])))
    if np.prod([len(c) for c in opts]) <= 2_000_000:
        fe = set(map(tuple, ef.tolist())); good = []
        for combo in itertools.product(*opts):
            if len(set(combo)) < len(combo): continue
            m = dict(fixed); m.update(dict(zip(free, combo)))
            seq = [m[i] for i in range(nf)]
            if any(a >= b for a, b in zip(seq, seq[1:])): continue
            pos = {x: i for i, x in enumerate(seq)}
            ind = {(pos[a], pos[b]) for a, b in eo.tolist() if a in pos and b in pos}
            if ind == fe: good.append(seq)
            if len(good) > 50: break
        print("compatible solutions (order + exact edges):", len(good))
        if good:
            diffs = [i for i in range(nf) if len({g[i] for g in good}) > 1]
            print("filtered nodes with more than one possible original:", len(diffs), diffs[:20])
            fixed = {i: good[0][i] for i in range(nf)}; AMB = diffs
else:
    AMB = []
if len(fixed) == nf:
    m = [fixed[i] for i in range(nf)]; pos = {x: i for i, x in enumerate(m)}
    ind = {(pos[a], pos[b]) for a, b in eo.tolist() if a in pos and b in pos}; fe = set(map(tuple, ef.tolist()))
    print("complete; injective", len(set(m)) == nf, "increasing", all(a < b for a, b in zip(m, m[1:])), "edges match", fe == ind, "removed", no - nf, "remaining ambiguous", len(AMB))
    if fe == ind:
        # 'ambigui_filtrati' is the key name used in the existing keepmap files.
        json.dump(dict(mapping_filt_to_orig=m, removed=sorted(set(range(no)) - set(m)), ambigui_filtrati=AMB), open(os.path.join(OUT, "keepmap_chameleon.json"), "w")); print("saved")
