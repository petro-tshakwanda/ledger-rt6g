"""Corollary 4: groups that the controller never saw, judged by the decisions of ledgers kept per community and per flow."""
import json, numpy as np
import config as C, ledger as Lg, policies as Po, net6g as W
from run_main import load


def group_matrix(grp, dest):
    """16 sites, 3 kinds of place, 3 services, and 3 regions that cut across the sites as residents might draw them (upper valley, east side, single-hop homes)."""
    kind = np.array([s[4] for s in W.SITES]); y = np.array([s[2] for s in W.SITES]); x = np.array([s[1] for s in W.SITES]); pop = np.array([s[3] for s in W.SITES]); m = []; names = []
    for i, s in enumerate(W.SITES): m.append(grp == i); names.append(s[0])
    for z in ("hub", "rural", "tribal"): m.append(kind[grp] == z); names.append(z)
    for j, z in enumerate(("voice", "push-to-talk", "video")): m.append(dest == j); names.append(z)
    for q, z in ((y > 50, "north"), (x > 40, "east"), (pop < 1000, "smallest places")): m.append(q[grp]); names.append(z)
    A = np.array(m, float).T; return A / A.sum(0), names


if __name__ == "__main__":
    out = []; a = C.ALPHA_ACCESS
    for s in C.DEPLOY:
        d = load("rt6g", s); t1, t2, t3 = d["cut"]; fl, _ = W.flows(); A, names = group_matrix(d["grp"], fl[:, 1].astype(int)); p, v = d["p"][t2:], d["v"][t2:]; n = t3 - t2; r = {}
        P = Po.run(d, a, which=("ledger", "fb_pool")); F = p.shape[1]; one = dict(d, grp=np.arange(F), w=np.ones(F), G=F); P["flows"] = Po.run(one, a, which=("ledger",))["ledger"]
        for k, (u, vv) in P.items():
            L = (u & vv).astype(float) @ A; r[k] = dict(prot=float((((~u) * d["w"]).sum(1) / d["G"]).mean()), rate=L.mean(0).tolist(), flow_excess=float(max(Lg.max_excess((u & vv)[:, [f]].astype(float), a) for f in range(u.shape[1]))), excess=[Lg.max_excess(L[:, [j]], a) for j in range(A.shape[1])])
        out.append(r)
    (C.RES / "groups.json").write_text(json.dumps(dict(names=names, runs=out)))
    for k in ("fb_pool", "ledger", "flows"): print(k, "excess of single flows", round(max(r[k]["flow_excess"] for r in out), 2), "prot %", round(100 * np.mean([r[k]["prot"] for r in out]), 2), "largest excess", round(max(max(r[k]["excess"]) for r in out), 2), "groups above target (mean)", np.mean([np.sum(np.array(r[k]["rate"]) > a) for r in out]))
