"""Spectral diagnostics of the Chameleon and Squirrel graphs (Phase 0).

For every graph the script computes, in float64:
 - nu0(eps), the number of eigenvalues of the normalized adjacency matrix with
   |lambda| <= eps, for eps in {1e-7, 1e-6, 1e-5, 1e-4}. The value 1e-7 is the
   threshold used in official-repo/construct_const_filters.py (line 6).
 - the bound of the lemma, sum_g (m_g - 1), over the classes g of identical
   columns of the symmetric binary adjacency matrix. Identical columns p and q
   put e_p - e_q in the kernel of A, and since their degrees are equal the same
   vector is in the kernel of D^-1/2 A D^-1/2.
 - pi0(i) = ||U0[i,:]||^2, where U0 holds the eigenvectors with |lambda| <= 1e-7.
   As a check, sum_i pi0(i) must equal nu0 up to a tolerance of 1e-6.
 - whether nu0 is at least the bound of the lemma.

The graphs are the four graphs of Platonov et al. (no self-loops) and the
original Chameleon and Squirrel as preprocessed by the official repo, which keep
the self-loops of the raw file (read from official-repo/proc_data/*.pt).

Output: one JSON line per graph is appended to results/spectrum_stats.jsonl,
and pi0 is saved to results/pi0_<graph>.npy.
"""
import os, json
import numpy as np
import torch
from scipy.linalg import eigh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import prepare_data as pp                          # also puts official-repo on sys.path
from preprocess_data import normalize_graph        # noqa: E402  (import from the official repo)

EPS = 1e-7
OUT = os.path.join(ROOT, 'results'); os.makedirs(OUT, exist_ok=True)


# The graph labels and the key 'autovalori_in_(1e-7,1e-4)' are written to
# results/spectrum_stats.jsonl, so they keep the spelling of the existing results.
def graphs():
    for n in ['chameleon', 'chameleon_filtered', 'squirrel', 'squirrel_filtered']:
        _, _, adj, _ = pp.load_npz(n)
        yield n + ' [Platonov]', n, adj
    for n in ['chameleon', 'squirrel']:
        a = torch.load(os.path.join(pp.REPO, 'proc_data', n + '.pt'), weights_only=False)[4].numpy()
        yield n + ' [repo, con self-loop]', n + '_repo', a


def equivalence_bound(adj):
    b = (adj + adj.T) > 0
    groups = {}
    for j in range(b.shape[0]):
        groups.setdefault(b[:, j].tobytes(), []).append(j)
    sizes = np.array([len(v) for v in groups.values()])
    iso = int((~b.any(axis=0)).sum())
    return dict(bound=int((sizes - 1).sum()), n_classes=int(len(sizes)), n_classes_gt1=int((sizes > 1).sum()),
                n_nodes_in_classes_gt1=int(sizes[sizes > 1].sum()), max_class=int(sizes.max()), isolated=iso)


for label, key, adj in graphs():
    g = normalize_graph(adj)
    e, u = eigh(g)                                  # float64
    r = dict(graph=label, n=int(len(e)), edges_undirected_offdiag=int(((np.triu((adj + adj.T) > 0, 1)).sum())),
             self_loops=int(np.trace((adj + adj.T) > 0)))
    r['nu0'] = {str(t): int((np.abs(e) <= t).sum()) for t in [1e-7, 1e-6, 1e-5, 1e-4]}
    r['autovalori_in_(1e-7,1e-4)'] = [float(x) for x in e[(np.abs(e) > EPS) & (np.abs(e) < 1e-4)]]
    r['lemma'] = equivalence_bound(adj)
    mask = np.abs(e) <= EPS
    pi0 = (u[:, mask] ** 2).sum(axis=1)
    r['sum_pi0'] = float(pi0.sum()); r['sum_pi0_minus_nu0'] = float(pi0.sum() - mask.sum())
    r['pi0_min_max_mean'] = [float(pi0.min()), float(pi0.max()), float(pi0.mean())]
    r['pi0_frac_nodes_gt_1e-6'] = float((pi0 > 1e-6).mean())
    r['lemma_ok'] = bool(r['nu0']['1e-07'] >= r['lemma']['bound'])
    r['sum_pi0_ok'] = bool(abs(r['sum_pi0_minus_nu0']) < 1e-6)
    np.save(os.path.join(OUT, 'pi0_' + key + '.npy'), pi0)
    print(json.dumps(r, ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, 'spectrum_stats.jsonl'), 'a') as f:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
