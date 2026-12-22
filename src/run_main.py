"""Main comparison: ten RT-6G deployments, Abilene and GEANT (three forecaster seeds each). Test period only."""
import json, sys, pickle, warnings
import numpy as np
import config as C, risk, policies as Po, ledger as Lg
warnings.filterwarnings("ignore")
ORDER = ("shortest", "point", "tuned", "fb_pool", "prefix", "fb_comm", "fb_same", "ledger_greedy", "ledger", "oracle")


def load(kind, s, regime="nominal"):
    f = C.CACHE / f"risk_{kind}_{regime}_{s}.pkl"
    if f.exists(): return pickle.loads(f.read_bytes())                       # written by this script only
    d = risk.access(s, regime) if kind == "rt6g" else risk.backbone(kind, "lgbm", s)
    d = {k: v for k, v in d.items() if k not in ("raw", "pall")}; f.write_bytes(pickle.dumps(d)); return d


def boot(x, f, B=2000, block=96, seed=1):
    """Percentile interval with one-day blocks. x: list of [T, G] arrays (deployments are resampled too when there are several)."""
    rng = np.random.default_rng(seed); out = []
    cs = [np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, 0)]) for a in x]
    for _ in range(B):
        r = []
        for j in (rng.integers(0, len(x), len(x)) if len(x) > 1 else [0]):
            T = len(x[j]); k = int(np.ceil(T / block)); s = rng.integers(0, T - block + 1, k); r.append(f((cs[j][s + block] - cs[j][s]).sum(0) / (k * block)))
        out.append(np.mean(r))
    return [float(q) for q in np.quantile(out, [.025, .975])]


if __name__ == "__main__":
    R = {}
    for kind, seeds, a in (("rt6g", C.DEPLOY, C.ALPHA_ACCESS), ("abilene", C.SEEDS, C.ALPHA), ("geant", C.SEEDS, C.ALPHA)):
        runs = {k: [] for k in ORDER}; Ls = {k: [] for k in ORDER}; Rs = {k: [] for k in ORDER}
        for s in seeds:
            d = load(kind, s)
            for k, (U, v) in Po.run(d, a, which=ORDER).items():
                runs[k].append(Po.summary(U, v, d, a)); Ls[k].append(Lg.community_loss(U, v, d["grp"], d["w"], d["G"])); Rs[k].append(Lg.community_loss(~U, np.ones_like(v), d["grp"], d["w"], d["G"]))
        if kind != "rt6g": Ls = {k: [np.mean(x, 0)] for k, x in Ls.items()}; Rs = {k: [np.mean(x, 0)] for k, x in Rs.items()}
        R[kind] = {k: dict({n: float(np.mean([x[n] for x in r])) for n in ("viol", "worst", "above", "prot", "prot_worst")}, excess=float(max(x["excess"] for x in r)), each=[{n: x[n] for n in ("viol", "worst", "above", "prot", "excess")} for x in r],
                           comm=np.mean([x["comm"] for x in r], 0).tolist(), comm_prot=np.mean([x["comm_prot"] for x in r], 0).tolist(), comm_each=[x["comm"] for x in r], prot_each=[x["comm_prot"] for x in r],
                           viol_ci=boot(Ls[k], np.mean), worst_ci=boot(Ls[k], np.max), prot_ci=boot(Rs[k], np.mean)) for k, r in runs.items()}
        R[kind]["_T"] = int(len(U)); R[kind]["_names"] = d["names"]; G = d["G"]
        R[kind]["_prot_same_minus_ledger_ci"] = boot([np.concatenate([x, y], 1) for x, y in zip(Rs["fb_same"], Rs["ledger"])], lambda z: z[:G].mean() - z[G:].mean())
        for k in ORDER:
            r = R[kind][k]; print(f"{kind:8s} {k:14s} viol {100*r['viol']:.2f} worst {100*r['worst']:.2f} {np.round(100*np.array(r['worst_ci']),2)} above {r['above']:.1f} prot {100*r['prot']:.2f} pw {100*r['prot_worst']:.1f} exc {r['excess']:.2f}", flush=True)
    (C.RES / "main.json").write_text(json.dumps(R))
