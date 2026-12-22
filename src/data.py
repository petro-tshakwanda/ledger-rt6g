"""Load, clean and structure the public traffic matrices; build topology and candidate paths."""
import hashlib, itertools
import numpy as np, networkx as nx
import config as C


def _csv(path):
    x = np.genfromtxt(path, delimiter=",")
    return x[:, ~np.isnan(x).all(0)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clean(X, phys):
    """Causal cleaning. (i) an OD volume above the physical port rate is impossible, (ii) a matrix whose
    total is below 10% of the trailing-day median is a collection failure. Both are forward-filled."""
    X = X.copy()
    bad = X > phys
    n_od = int(bad.sum())
    first_ok = np.argmax(~bad, axis=0)
    for t in range(len(X)):
        if bad[t].any():
            j = np.where(bad[t])[0]
            X[t, j] = X[t - 1, j] if t else X[first_ok[j], j]
    tot, n_row = X.sum(1), 0
    for t in range(1, len(X)):
        med = np.median(tot[max(0, t - 96):t])
        if tot[t] < 0.10 * med:
            X[t], tot[t], n_row = X[t - 1], tot[t - 1], n_row + 1
    return X, n_od, n_row


def load(net):
    f = C.CACHE / f"{net}_base.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return {k: z[k] for k in z.files}
    p = C.NET[net]
    n, X = p["n"], _csv(C.RAW / p["tm"])
    R = _csv(C.RAW / p["rm"])
    X, n_od, n_row = clean(X, p["phys"])
    # backbone links = columns never used by a node's traffic to itself; one-hop ODs give their endpoints
    diag = [i * n + i for i in range(n)]
    internal = [c for c in range(R.shape[1]) if R[diag, c].sum() == 0 and R[:, c].sum() > 0]
    ends = {}
    for s, d in itertools.permutations(range(n), 2):
        hop = [c for c in internal if R[s * n + d, c] > 0]
        if len(hop) == 1:
            ends[hop[0]] = (s, d)
    assert len(ends) == len(internal), "topology could not be recovered from the routing matrix"
    links = np.array([ends[c] for c in internal])
    out = dict(X=X, R=R[:, internal], links=links, n=np.array(n), n_od=np.array(n_od), n_row=np.array(n_row))
    np.savez_compressed(f, **out)
    return out


def to_intervals(net, S):
    """5- or 15-min samples -> peak over each 15-min control interval."""
    s = C.NET[net]["samples"]
    m = len(S) // s
    return S[:m * s].reshape(m, s, -1).max(1)


def splits(N):
    a, b, c = C.SPLIT
    t1, t2, t3 = int(a * N), int((a + b) * N), int((a + b + c) * N)
    return t1, t2, t3


def capacities(Y, t1, rho=C.RHO, mode="p95"):
    """95th-percentile planning rule on the training period only. 'uniform' = one size for all links."""
    q = np.quantile(Y[:t1], 0.95, axis=0)
    if mode == "uniform":
        return np.full(Y.shape[1], q.max() / rho)
    return np.maximum(q, 0.02 * q.max()) / rho


def candidate_paths(links, n, K=C.KPATHS, removed=()):
    """K hop-shortest loop-free paths per OD pair. Returns link-index array [OD, K, H] (-1 padded)."""
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    idx = {}
    for i, (u, v) in enumerate(links):
        if i not in removed:
            G.add_edge(int(u), int(v)); idx[(int(u), int(v))] = i
    ods, paths = [], []
    for s in range(n):
        for d in range(n):
            if s == d:
                continue
            ps = []
            if nx.has_path(G, s, d):
                for p in itertools.islice(nx.shortest_simple_paths(G, s, d), K):
                    ps.append([idx[e] for e in zip(p[:-1], p[1:])])
            ods.append((s, d)); paths.append(ps)
    H = max(len(q) for ps in paths for q in ps)
    P = -np.ones((len(ods), K, H), dtype=np.int32)
    for i, ps in enumerate(paths):
        for j, q in enumerate(ps):
            P[i, j, :len(q)] = q
    return np.array(ods), P


def disjoint_exits(links, n):
    """Mean number of link-disjoint routes from each origin to all other nodes."""
    G = nx.DiGraph([(int(u), int(v)) for u, v in links])
    return np.array([np.mean([nx.edge_connectivity(G, s, d) for d in range(n) if d != s]) for s in range(n)])


if __name__ == "__main__":
    import json
    rep = {}
    for net in C.NETS:
        b = load(net); Y = to_intervals(net, b["X"] @ b["R"])
        t1, t2, t3 = splits(len(Y))
        rep[net] = dict(nodes=int(b["n"]), links=len(b["links"]), samples=len(b["X"]), intervals=len(Y),
                        od_values_replaced=int(b["n_od"]), matrices_replaced=int(b["n_row"]),
                        cut=[t1, t2, t3],
                        sha256_tm=sha256(C.RAW / C.NET[net]["tm"]), sha256_rm=sha256(C.RAW / C.NET[net]["rm"]))
    (C.RES / "data_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))
