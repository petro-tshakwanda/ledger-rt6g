"""Compiled kernels: route choice under a safety margin, realised outcome, and the CARE controller."""
import numpy as np, numba as nb
import config as C


@nb.njit(parallel=True, fastmath=False, cache=True)
def sweep(X, S, Y, P, grp, G, lams, tau):
    """For every interval t, OD pair k and margin lam choose the path with the smallest margin-inflated bottleneck
        b_p(lam) = max_{e in p} X[t,e] + lam * S[t,e];
    if b_p > tau the flow is PROTECTED, otherwise it is unprotected and VIOLATES when max_{e in p} Y[t,e] > tau.
    Returns V, R [T, G, len(lams)]: community means of violation and protection, and mean extra hops H [len(lams)]."""
    T, K, M = len(X), P.shape[0], len(lams)
    V = np.zeros((T, G, M), np.float32); R = np.zeros((T, G, M), np.float32); H = np.zeros((T, M))
    cnt = np.zeros(G)
    for k in range(K): cnt[grp[k]] += 1
    for t in nb.prange(T):
        for m in range(M):
            lam, extra = lams[m], 0.0
            for k in range(K):
                best, bp, b0 = 1e18, -1, 0
                for p in range(P.shape[1]):
                    if P[k, p, 0] < 0: break
                    b, h = -1e18, 0
                    for h in range(P.shape[2]):
                        e = P[k, p, h]
                        if e < 0: break
                        v = X[t, e] + lam * S[t, e]
                        if v > b: b = v
                    if b < best: best, bp = b, p
                g = grp[k]
                if bp < 0 or best > tau:
                    R[t, g, m] += 1.0 / cnt[g]
                else:
                    y, n0, n1 = -1e18, 0, 0
                    for h in range(P.shape[2]):
                        if P[k, 0, h] >= 0: n0 += 1
                        e = P[k, bp, h]
                        if e >= 0:
                            n1 += 1
                            if Y[t, e] > y: y = Y[t, e]
                    extra += n1 - n0
                    if y > tau: V[t, g, m] += 1.0 / cnt[g]
            H[t, m] = extra / K
    return V, R, H


@nb.njit(cache=True)
def paths_bottleneck(A, P):
    """Bottleneck max_{e in p} A[t,e] for all t, OD pairs and candidates (inf when the candidate is missing)."""
    T, K, Q, HH = len(A), P.shape[0], P.shape[1], P.shape[2]
    B = np.full((T, K, Q), np.inf, np.float32)
    for t in range(T):
        for k in range(K):
            for p in range(Q):
                if P[k, p, 0] < 0: break
                b = -1e18
                for h in range(HH):
                    e = P[k, p, h]
                    if e < 0: break
                    if A[t, e] > b: b = A[t, e]
                B[t, k, p] = b
    return B


def lam_grid():
    """0, then log-spaced margins; the last value is Lambda, at which the controller always protects."""
    return np.concatenate([[0.0], np.geomspace(0.05, C.LAMBDA, 119)])


def force_protect(V, R):
    """At margin Lambda the rule is 'always protect' by construction."""
    V[:, :, -1] = 0.0; R[:, :, -1] = 1.0
    return V, R


@nb.njit(cache=True)
def _online(V, R, lams, lam0, gamma, alpha, delay, pooled, w, missing):
    T, G = V.shape[0], V.shape[1]; M = len(lams)
    L = np.zeros((T, G)); Q = np.zeros((T, G)); tr = np.zeros((T, G)); lam = lam0.copy()
    for t in range(T):
        s = t - 1 - delay                               # newest interval whose telemetry has arrived
        if s >= 0:
            if pooled:
                a = 0.0
                for g in range(G): a += w[g] * (1.0 if (missing[s, g] and Q[s, g] < 1.0) else L[s, g])
                x = max(0.0, lam[0] + gamma * (a - alpha))
                for g in range(G): lam[g] = x
            else:
                for g in range(G):
                    a = 1.0 if (missing[s, g] and Q[s, g] < 1.0) else L[s, g]   # missing telemetry counts as a violation
                    lam[g] = max(0.0, lam[g] + gamma * (a - alpha))
        for g in range(G):
            i = min(np.searchsorted(lams, lam[g]), M - 1)   # round the margin up to the grid
            tr[t, g] = lam[g]; L[t, g] = V[t, g, i]; Q[t, g] = R[t, g, i]
    return L, Q, tr


def care_online(V, R, lams, lam0, alpha=C.ALPHA, budget=C.BUDGET, delay=C.DELAY, pooled=False, missing=None):
    G = V.shape[1]
    miss = np.zeros(V.shape[:2], np.bool_) if missing is None else missing
    return _online(V, R, lams, np.broadcast_to(np.asarray(lam0, float), (G,)).copy(), C.LAMBDA / budget, alpha, delay,
                   pooled, np.full(G, 1.0 / G), miss)


def crc(Vcal, lams, alpha):
    """Conformal risk control with the monotone envelope sup_{lam' >= lam} loss. Vcal: [n, M]. Returns margin index."""
    env = np.maximum.accumulate(Vcal[:, ::-1], axis=1)[:, ::-1]
    n = len(Vcal); ok = (env.sum(0) + 1.0) / (n + 1) <= alpha
    return int(np.argmax(ok)) if ok.any() else len(lams) - 1


def violation_bound(alpha, T, budget, lam1=0.0, delay=C.DELAY):
    """Right-hand side of Theorem 2 divided by T."""
    return alpha + ((C.LAMBDA - lam1) * budget / C.LAMBDA + (2 * delay + 1) * (1 - alpha)) / T
