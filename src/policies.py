"""Common entry point: runs every controller on one data set and summarises the test period."""
import numpy as np
import config as C, ledger as Lg


def run(d, alpha, B=C.CEIL, delay=C.DELAY, dev=False, miss=None, which=None):
    """dev=True: prices from validation, evaluation on calibration data (used for every design decision). Otherwise prices from calibration, evaluation on test."""
    t1, t2, t3 = d["cut"]; a, s, e = (t1, t2, t3) if dev else (t2, t3, len(d["p"])); p, v, g, w, G = d["p"][a:e], d["v"][a:e], d["grp"], d["w"], d["G"]; n = s - a
    mi = np.zeros((len(p), G), bool) if miss is None else miss; one = np.ones((G, 2)); pm = 0.5; out = {}
    fb = B - (2 * delay + 1) * (1 - alpha)                                                      # step size for which the feedback rule certifies the same ceiling
    def thr():
        q = np.concatenate([[0], np.geomspace(1e-6, .5, 200)]); ok = [x for x in q if (((p[:n] <= x) & v[:n]) * w).sum(1).mean() / G <= alpha]; return max(ok)
    P = {"point": lambda: p <= pm, "tuned": lambda: p <= thr(), "fb_pool": lambda: Lg.feedback(p, v, g, w, G, alpha, C.FB, delay, mi, True, pm), "fb_comm": lambda: Lg.feedback(p, v, g, w, G, alpha, C.FB, delay, mi, False, pm),
         "fb_same": lambda: Lg.feedback(p, v, g, w, G, alpha, max(fb, 1e-9), delay, mi, False, pm), "prefix": lambda: Lg.prefix_quota(p, v, g, w, G, alpha, delay, mi, pm),
         "ledger_greedy": lambda: Lg.ledger(p, v, g, w, G, alpha, float(B), delay, mi, one, 1e9, pm)[0],
         "ledger": lambda: Lg.ledger(p, v, g, w, G, alpha, float(B), delay, mi, *Lg.price_table(p[:n], g, w, G, alpha, B, delay), pm)[0], "shortest": None, "oracle": lambda: ~d["allbad"][a:e]}
    for k in which or P:
        if k == "shortest": U = np.ones_like(v, bool); vv = d["shortest"][a:e]
        elif k == "oracle": U = P[k](); vv = np.zeros_like(v)
        else: U = P[k](); vv = v
        out[k] = (U[n:], vv[n:])
    return out


def summary(U, v, d, alpha):
    L = Lg.community_loss(U, v, d["grp"], d["w"], d["G"]); R = Lg.community_loss(~U, np.ones_like(v), d["grp"], d["w"], d["G"]); c = L.mean(0)
    return dict(viol=float(c.mean()), worst=float(c.max()), above=int((c > alpha).sum()), prot=float(R.mean()), prot_worst=float(R.mean(0).max()), excess=float(Lg.max_excess(L, alpha)), comm=c.tolist(), comm_prot=R.mean(0).tolist())
