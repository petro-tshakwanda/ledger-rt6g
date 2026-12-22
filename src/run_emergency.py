"""Region-wide emergency on RT-6G: demand times three for 24 h in the five places around a random centre, 30% of their reports lost, and a limited number of protected calls."""
import json, warnings
import numpy as np
import config as C, risk, policies as Po, ledger as Lg, net6g as W
warnings.filterwarnings("ignore")
A = C.ALPHA_ACCESS
SLACK = 16.0                                       # denied call-intervals by which a burden may exceed the smallest one (four calls for one hour)


def main():
    # region-wide emergency with scarce protected capacity
    ev = []; P, *_ = W.topology()
    for s in C.DEPLOY:
        rng = np.random.default_rng(9000 + s); N = 5952; t3 = int(sum(C.SPLIT) * N); t0 = int(rng.integers(t3 + 96, N - 160)); c = int(rng.integers(W.NS)); hit = np.argsort(((P - P[c]) ** 2).sum(1))[:5]
        raw = W.build(s, surge=(t0, t0 + 96, 3.0, hit)); d = risk.access(s, raw=raw); t2 = d["cut"][1]; mi = np.zeros((N - t2, W.NS), bool); mi[t0 - t2:t0 - t2 + 96, hit] = rng.random((96, 5)) < 0.3; off = t2; w0, w1 = t0 - d["cut"][2], t0 - d["cut"][2] + 128
        r = dict(t0=t0, hit=[int(x) for x in hit]); X = Po.run(d, A, miss=mi, which=("shortest", "point", "fb_pool", "fb_same", "ledger"))
        for k, (U, v) in X.items():
            L = Lg.community_loss(U, v, d["grp"], d["w"], d["G"])[w0:w1]; q = Lg.community_loss(~U, np.ones_like(v), d["grp"], d["w"], d["G"])[w0:w1]; r[k] = [float(L.sum(0).max() / 4), float(L[:, hit].mean()), float(q[:96, hit].mean()), float(q[:96].mean())]
        U, v = X["ledger"]; U, v = U[w0:w1], v[w0:w1]; rk = d["p"][d["cut"][2]:][w0:w1]; req = ~U; r["peak_requests"] = int(req.sum(1).max()); r["arb"] = {}
        for share in (0.1, 0.2, 0.3):
            M = np.full(len(U), int(round(share * U.shape[1]))); o = Lg.opt_burden(req, d["grp"], d["G"], M); a = dict(opt=o, denied=int(np.maximum(req.sum(1) - M, 0).sum()))
            for name, rule in (("least", 0), ("slack", 0), ("fcfs", 1), ("random", 2), ("risk", 3)):
                den, n = Lg.arbitrate(req, rk, d["grp"], d["G"], M, rule, s, SLACK if name == "slack" else 0.0); H = Lg.community_loss(den, v, d["grp"], d["w"], d["G"]).sum(0) / 4; T = H + Lg.community_loss(U, v, d["grp"], d["w"], d["G"]).sum(0) / 4; a[name] = [int(n.max()), float(H.max()), float(T.max()), float(T.mean())]
            r["arb"][str(share)] = a
        ev.append(r); print("emergency", s, {k: np.round(r[k], 3).tolist() for k in ("point", "ledger")}, {k: np.round(x, 2).tolist() if isinstance(x, list) else x for k, x in r["arb"]["0.2"].items()}, flush=True)
    (C.RES / "emergency.json").write_text(json.dumps(ev))


if __name__ == "__main__": main()
