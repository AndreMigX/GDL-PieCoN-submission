"""Convert the Platonov et al. .npz files into data/processed/<name>.pt with the PieCoN preprocessing.

The preprocessing functions are imported from the official repo, not copied:
eigen_decompositon and feature_normalize in official-repo/preprocess_data.py.
The output format is the same as in the official repo: [e, u, x, y, adj].

Usage:  python src/prepare_data.py chameleon squirrel chameleon_filtered squirrel_filtered
The input files are read from data/raw/<name>.npz.

With --check, the original Platonov et al. graph, processed by our pipeline, is compared with
official-repo/proc_data/<name>.pt. That file is the one produced by the official preprocess_data.py,
so it must be generated beforehand.
"""
import os, sys, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, 'official-repo')
sys.path.insert(0, REPO)
from preprocess_data import eigen_decompositon, feature_normalize  # noqa: E402  (official repo)

RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data', 'processed')


def load_npz(name):
    d = np.load(os.path.join(RAW, name + '.npz'))
    x = d['node_features']; y = d['node_labels']; E = d['edges']
    n = len(y)
    adj = np.zeros((n, n))
    adj[E[:, 0], E[:, 1]] = 1.0
    adj[E[:, 1], E[:, 0]] = 1.0          # make the adjacency symmetric, as the official repo does
    n_dir = len({(int(a), int(b)) for a, b in E})
    n_und = int(((adj + adj.T) > 0).sum() // 2)
    return x, y, adj, dict(n=n, edges_listed=int(len(E)), edges_directed_unique=n_dir,
                           edges_undirected=n_und, self_loops=int(np.trace(adj)))


def build(name):
    x, y, adj, info = load_npz(name)
    x = feature_normalize(x)
    e, u = eigen_decompositon(adj)
    e = torch.FloatTensor(e); u = torch.FloatTensor(u)
    x = torch.FloatTensor(x); y = torch.LongTensor(y)
    os.makedirs(OUT, exist_ok=True)
    torch.save([e, u, x, y, torch.tensor(adj)], os.path.join(OUT, name + '.pt'))
    info['eig0_abs<1e-6'] = int((e.abs() < 1e-6).sum())
    return info, e, x, y, torch.tensor(adj)


def check_against_repo(name):
    """The original Platonov et al. graph, run through our pipeline, should match the official repo's .pt file."""
    e2, u2, x2, y2, a2 = torch.load(os.path.join(REPO, 'proc_data', name + '.pt'))
    info, e, x, y, a = build(name)
    r = dict(name=name, **info, repo_n=int(len(y2)), repo_edges_undirected=int(((a2 + a2.T) > 0).sum() // 2))
    if len(y) == len(y2):
        r['max|e - e_repo|'] = float((e - e2).abs().max())
        r['adj_identica'] = bool(torch.equal((a > 0), (a2 > 0)))
        r['labels_identiche'] = bool(torch.equal(y, y2))
        r['feature_max_diff'] = float((x - x2).abs().max()) if x.shape == x2.shape else 'different shape'
        r['archi_diversi_(adj XOR)'] = int(((a > 0) ^ (a2 > 0)).sum() // 2)
    return r


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--check' in sys.argv:
        for n in args:
            print(json.dumps(check_against_repo(n), ensure_ascii=False), flush=True)
    else:
        for n in args:
            info = build(n)[0]
            print(n, json.dumps(info), flush=True)
