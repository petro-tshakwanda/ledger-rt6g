"""The harm ledger (exposure rule, price of harm, arbitration) and the feedback baselines, as compiled kernels.

All controllers see the same thing per interval and lifeline flow: the predicted risk p of its best unprotected path. They return the
exposure u (1 = sent unprotected). The outcome v (1 = that path would have failed) is revealed only through delayed, lossy reports."""
import numpy as np, numba as nb
import config as C


@nb.njit(cache=True)
def ledger(p, v, grp, w, G, alpha, B, delay, miss, price, dgrid, pmax):
    """Harm ledger. price[g, i]: highest acceptable risk at settled debt dgrid*i (all ones = greedy). Returns exposures [T,F], worst-case debt [T,G]."""
    T, F = p.shape; U = np.zeros((T, F), np.bool_); W = np.zeros((T, G)); set_ = np.zeros(G); D1 = delay + 1
    exp_ = np.zeros((T, G)); nP = price.shape[1]
    order = np.empty(F, np.int64)
    for t in range(T):
        s = t - D1                                                                   # its report has arrived by now, or never will
        if s >= 0:
            for g in range(G):
                l = 0.0
                if miss[s, g]: l = exp_[s, g]                                        # a lost report is settled at the full exposure
                else:
                    for f in range(F):
                        if grp[f] == g and U[s, f] and v[s, f]: l += w[f]
                set_[g] = max(0.0, set_[g] + l - alpha)
        order[:] = np.argsort(p[t])
        for g in range(G):
            d = set_[g]
            for r in range(max(0, t - delay), t): d = max(0.0, d + exp_[r, g] - alpha)       # pending reports count as if all had failed
            room = B + alpha - d; x = 0.0; th = price[g, min(nP - 1, int(np.ceil(set_[g] / dgrid)))]
            for i in range(F):
                f = order[i]
                if grp[f] != g or p[t, f] > min(th, pmax): continue
                if x + w[f] <= room + 1e-9: x += w[f]; U[t, f] = True
            exp_[t, g] = x; W[t, g] = max(0.0, d + x - alpha)
    return U, W


@nb.njit(cache=True)
def ledger_late(p, v, grp, w, G, alpha, B, arrive, price, dgrid, pmax):
    """The same ledger when reports arrive in any order: arrive[s, g] is the interval at whose start the report on interval s is there (at least s + 1)."""
    T, F = p.shape; U = np.zeros((T, F), np.bool_); X = np.zeros((T, G)); L = np.zeros((T, G)); S = np.zeros(G); old = np.zeros(G, np.int64); nP = price.shape[1]
    for t in range(T):
        o = np.argsort(p[t])
        for g in range(G):
            while old[g] < t and arrive[old[g], g] <= t: S[g] = max(0.0, S[g] + L[old[g], g] - alpha); old[g] += 1        # settled for good
            d = S[g]; e = S[g]
            for r in range(old[g], t):
                known = arrive[r, g] <= t; d = max(0.0, d + (L[r, g] if known else X[r, g]) - alpha); e = max(0.0, e + (L[r, g] if known else 0.0) - alpha)
            room = B + alpha - d; th = price[g, min(nP - 1, int(np.ceil(e / dgrid)))]
            for f in o:
                if grp[f] == g and p[t, f] <= min(th, pmax) and X[t, g] + w[f] <= room + 1e-9:
                    U[t, f] = True; X[t, g] += w[f]
                    if v[t, f]: L[t, g] += w[f]
    return U


@nb.njit(cache=True)
def feedback(p, v, grp, w, G, alpha, budget, delay, miss, pooled, pmax):
    """Feedback rule of adaptive conformal inference applied to routing decisions: one margin lam in [0, 1] per community (or one for all);
    a flow is exposed when its risk is at most 10^(-5 lam); lam >= 1 protects everything. budget = 1/step."""
    T, F = p.shape; U = np.zeros((T, F), np.bool_); lam = np.zeros(G); E = np.zeros((T, G)); LL = np.zeros((T, G)); gam = 1.0 / budget
    for t in range(T):
        s = t - 1 - delay
        if s >= 0:
            for g in range(G):
                l = 0.0
                if miss[s, g]: l = 1.0 if E[s, g] > 0 else 0.0
                else:
                    for f in range(F):
                        if grp[f] == g and U[s, f] and v[s, f]: l += w[f]
                LL[s, g] = l
            if pooled: lam[:] = max(0.0, lam[0] + gam * (LL[s].mean() - alpha))
            else:
                for g in range(G): lam[g] = max(0.0, lam[g] + gam * (LL[s, g] - alpha))
        for f in range(F):
            g = grp[f]
            if lam[g] < 1 and p[t, f] <= min(pmax, 10.0 ** (-5.0 * lam[g])): U[t, f] = True; E[t, g] += w[f]
    return U


@nb.njit(cache=True)
def prefix_quota(p, v, grp, w, G, alpha, delay, miss, pmax):
    """Pathwise quota: total harm since the start, counting pending reports as failures, never exceeds alpha * t (per community)."""
    T, F = p.shape; U = np.zeros((T, F), np.bool_); tot = np.zeros(G); E = np.zeros((T, G))
    for t in range(T):
        s = t - 1 - delay
        if s >= 0:
            for g in range(G):
                l = 0.0
                if miss[s, g]: l = E[s, g]
                else:
                    for f in range(F):
                        if grp[f] == g and U[s, f] and v[s, f]: l += w[f]
                tot[g] += l
        o = np.argsort(p[t])
        for g in range(G):
            d = tot[g]
            for r in range(max(0, t - delay), t): d += E[r, g]
            room = alpha * (t + 1) - d
            for f in o:
                if grp[f] == g and p[t, f] <= pmax and E[t, g] + w[f] <= room + 1e-12: U[t, f] = True; E[t, g] += w[f]
    return U


@nb.njit(cache=True)
def _vi(P, w, alpha, B, delay, n, h, sweeps):
    """Relative value iteration for the spending problem of one community. P: sampled risk vectors [S, m]; state: settled debt."""
    S, m = P.shape; V = np.zeros(n); dr = alpha / h
    for it in range(sweeps):
        Z = np.zeros(n)
        for s in range(S):
            for i in range(n):
                D = i * h; room = (B + alpha - D) / (delay + 1); x = 0.0; c = 0.0; q = 0.0; dV = 0.0; j2 = min(n - 1, int(round(i + w / h)))
                slope = V[j2] - V[i]
                for f in range(m):
                    if x + w <= room + 1e-9 and P[s, f] * slope <= w: x += w; q += P[s, f]
                    else: c += w
                Z[i] += c + q * slope
        N = np.empty(n)
        for i in range(n):                                                            # drain of alpha per interval
            k = max(0.0, i - dr); a = int(k); b = min(n - 1, a + 1); N[i] = (1 - (k - a)) * (V[a] + Z[a] / S) + (k - a) * (V[b] + Z[b] / S)
        N -= N[0]
        for i in range(1, n): N[i] = max(N[i], N[i - 1])
        if np.abs(N - V).max() < 1e-4 * max(1.0, N.max()): V = N; break
        V = N
    return V


def price_table(p, grp, w, G, alpha, B, delay=C.DELAY, h=0.02, samples=400, sweeps=4000, seed=0):
    """Highest acceptable risk at every debt level: theta(D) = w / (V(D+w) - V(D)). Learnt from risks on calibration data only;
    a wrong table costs protection, never safety."""
    rng = np.random.default_rng(seed); n = int(round(B / h)) + 2; T = np.ones((G, n))
    for g in range(G):
        f = np.where(grp == g)[0]
        if len(f) == 0: continue
        P = np.sort(p[rng.choice(len(p), min(samples, len(p)), replace=False)][:, f], 1).astype(float)
        if P.max() < 1e-9: continue
        if len(f) > 8: P = P[:, np.linspace(0, len(f) - 1, 8).round().astype(int)]
        ww = 1.0 / P.shape[1]; V = _vi(P, ww, alpha, float(B), delay, n, h, sweeps); j = np.minimum(n - 1, np.arange(n) + int(round(ww / h)))
        T[g] = np.minimum(1.0, ww / np.maximum(V[j] - V, 1e-12))
    return T, h


@nb.njit(cache=True)
def arbitrate(req, risk, grp, G, M, rule, seed, slack=0.0):
    """Share M protected slots per interval among requests req [T, F]. Denials go to ... rule 0: the least risky request among
    communities whose burden (denials so far) is within slack of the smallest one; 1: fixed order (first come, first served); 2: random; 3: lowest predicted risk. Returns denied [T, F], burden [G]."""
    np.random.seed(seed); T, F = req.shape; den = np.zeros((T, F), np.bool_); n = np.zeros(G)
    for t in range(T):
        k = int(req[t].sum()) - M[t]
        while k > 0:
            best = -1; bv = 1e18; low = 1e18
            for f in range(F):
                if req[t, f] and not den[t, f]: low = min(low, n[grp[f]])
            for f in range(F):
                if req[t, f] and not den[t, f]:
                    if rule == 0:
                        if n[grp[f]] > low + slack: continue
                        x = risk[t, f] + 1e-6 * n[grp[f]]
                    elif rule == 1: x = -float(f)
                    elif rule == 2: x = np.random.random()
                    else: x = risk[t, f]
                    if x < bv: bv = x; best = f
            den[t, best] = True; n[grp[best]] += 1; k -= 1
    return den, n


def opt_burden(req, grp, G, M):
    """Smallest possible maximum burden for a clairvoyant arbiter (maximum-flow feasibility, binary search)."""
    import networkx as nx
    need = req.sum(1) - M; ts = np.where(need > 0)[0]; tot = int(need[ts].sum())
    if tot == 0: return 0
    q = np.stack([np.bincount(grp[req[t]], minlength=G) for t in ts]); lo, hi = int(np.ceil(tot / G)), tot
    def ok(m):
        g = nx.DiGraph()
        for i, t in enumerate(ts):
            g.add_edge("s", ("t", i), capacity=int(need[t]))
            for c in np.where(q[i] > 0)[0]: g.add_edge(("t", i), ("c", int(c)), capacity=int(q[i, c]))
        for c in range(G): g.add_edge(("c", c), "z", capacity=int(m))
        return nx.maximum_flow_value(g, "s", "z") >= tot
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid): hi = mid
        else: lo = mid + 1
    return lo


def community_loss(U, v, grp, w, G):
    x = (U & v.astype(bool)) * w; return np.stack([x[:, grp == g].sum(1) for g in range(G)], 1)


@nb.njit(cache=True)
def max_excess(L, alpha):
    """Largest sum of (L - alpha) over any window of any community."""
    m = 0.0
    for g in range(L.shape[1]):
        c = 0.0
        for t in range(len(L)): c = max(0.0, c + L[t, g] - alpha); m = max(m, c)
    return m
