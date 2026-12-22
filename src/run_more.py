"""Everything beyond the main table: equal-certificate sweep, price of delay, lost telemetry, stress, calls, storms, packet check."""
import json, warnings, sys
import numpy as np, numba as nb
import config as C, risk, policies as Po, ledger as Lg, net6g as W
from run_main import load
warnings.filterwarnings("ignore")
A = C.ALPHA_ACCESS
SETS = (("rt6g", C.DEPLOY, A), ("geant", (0,), C.ALPHA), ("abilene", (0,), C.ALPHA))


def mean(rs): return dict({n: float(np.mean([r[n] for r in rs])) for n in ("viol", "worst", "above", "prot")}, excess=float(max(r["excess"] for r in rs)))


def sweep(kind, seeds, a, which, **kw):
    out = {k: [] for k in which}
    for s in seeds:
        d = load(kind, s)
        for k, (U, v) in Po.run(d, a, which=which, **kw).items(): out[k].append(Po.summary(U, v, d, a))
    return {k: mean(r) for k, r in out.items()}


@nb.njit(cache=True)
def _des(cap, mean_rate, sig, g, seed, bufs):
    """Packet-by-packet FIFO queue (1250-byte packets, Poisson within each 0.2 s step) against the fluid model on the same burst series."""
    np.random.seed(seed); n = len(g); S = 1e4 / cap; busy = 0.0; hist = np.zeros(2001); arr = 0; lost = 0; fh = np.zeros(2001); q = 0.0; fa = 0.0; fl = 0.0
    for i in range(n):
        a = mean_rate * np.exp(sig * g[i] - .5 * sig * sig); t = i * W_STEP; end = t + W_STEP; lam = a / 1e4
        while True:
            t += -np.log(1 - np.random.random()) / lam
            if t >= end: break
            arr += 1; w = max(0.0, busy - t)
            if w > bufs: lost += 1; continue
            busy = max(busy, t) + S; hist[min(2000, int(w * 1e4))] += 1
        x = q + (a - cap) * W_STEP; bm = cap * bufs; dr = max(0.0, x - bm); q = min(max(x, 0.0), bm); fa += a * W_STEP; fl += dr; fh[min(2000, int(q / cap * 1e4))] += a
    def p98(h):
        c = np.cumsum(h) / h.sum(); return np.searchsorted(c, .98) / 1e4
    return lost / arr, p98(hist), fl / fa, p98(fh)
W_STEP = W.STEP


def r_factor(d, loss):
    """ITU-T G.107 E-model for G.711 with packet-loss concealment; d one-way delay in s, loss as a fraction."""
    ms = d * 1e3; pp = 100 * loss; return 93.2 - 0.024 * ms - 0.11 * np.maximum(ms - 177.3, 0) - 95 * pp / (pp + 25.1)


def main():
    f = C.RES / "more.json"; part = sys.argv[1:] or ["sweeps", "calls", "bursts", "packets"]; R = json.loads(f.read_text()) if f.exists() else {}
    if "sweeps" in part: sweeps(R)
    if "calls" in part: calls(R)
    if "bursts" in part: bursts(R)
    if "packets" in part: packets(R)
    f.write_text(json.dumps(R))


def sweeps(R):
    R["ceiling"] = {k: {str(B): sweep(k, s, a, ("fb_same", "ledger_greedy", "ledger"), B=B) for B in (3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 11.0)} for k, s, a in SETS}; print("ceiling", flush=True)
    R["ceiling_low"] = {k: {str(B): sweep(k, s, a, ("ledger",), B=B) for B in (0.5, 1.0, 1.5, 2.0, 2.5)} for k, s, a in SETS}
    R["delay"] = {str(x): sweep("rt6g", C.DEPLOY, A, ("ledger",), delay=x) for x in (0, 1, 2, 3, 5, 8, 12, 16)}; print("delay", flush=True)
    out = {}
    for q in (0.0, 0.1, 0.3, 0.6):
        rs = {k: [] for k in ("ledger", "fb_same", "prefix")}
        for s in C.DEPLOY:
            d = load("rt6g", s); t2 = d["cut"][1]; mi = np.random.default_rng(s).random((len(d["p"]) - t2, d["G"])) < q
            for k, (U, v) in Po.run(d, A, miss=mi, which=tuple(rs)).items(): rs[k].append(Po.summary(U, v, d, A))
        out[str(q)] = {k: mean(r) for k, r in rs.items()}
    R["lost"] = out; R["resent"] = {}
    for q in (0.0, 0.1, 0.3, 0.6):                                                          # a lost report is sent again in every following interval until it arrives
        rs = []
        for s in C.DEPLOY:
            d = load("rt6g", s); t2, t3 = d["cut"][1:]; p, v = d["p"][t2:], d["v"][t2:]; n = t3 - t2; ar = np.arange(len(p))[:, None] + C.DELAY + np.random.default_rng(s).geometric(1 - q, (len(p), d["G"]))
            U = Lg.ledger_late(p, v, d["grp"], d["w"], d["G"], A, C.CEIL, ar, *Lg.price_table(p[:n], d["grp"], d["w"], d["G"], A, C.CEIL), 0.5); rs.append(Po.summary(U[n:], v[n:], d, A))
        R["resent"][str(q)] = mean(rs)
    print("lost", flush=True)
    R["alpha"] = {str(a): sweep("rt6g", C.DEPLOY, a, ("point", "fb_pool", "fb_same", "ledger")) for a in (0.002, 0.005, 0.01, 0.02)}
    st = {k: [] for k in ("shortest", "point", "fb_pool", "fb_comm", "fb_same", "ledger", "oracle")}
    for s in C.DEPLOY:
        d = load("rt6g", s, "stressed")
        for k, (U, v) in Po.run(d, A, which=tuple(st)).items(): st[k].append(Po.summary(U, v, d, A))
    R["stressed"] = {k: mean(r) for k, r in st.items()}; print("stressed", flush=True)


def calls(R):
    # calls: delay, loss and predicted speech quality; storms; who bears it
    pol = ("shortest", "point", "fb_pool", "fb_same", "ledger"); call = {k: dict(d=[], l=[], voice=[], bad=[]) for k in pol}; storm = {k: [] for k in pol}; kind = {k: [] for k in pol}; pfail = []; allout = []; sh = []; jain = {k: [] for k in pol}
    for s in C.DEPLOY:
        d = load("rt6g", s); raw = W.build(s); fin = np.where(np.isfinite(raw["delay"]), raw["delay"], np.nan); clean = np.nanmin(np.nanmin(fin, 0), -1); t3 = d["cut"][2]; heavy = (raw["rainmax"][t3:] > 10).sum(1) >= 3; sh.append(heavy.mean()); pfail.append(d["pf"][t3:].mean()); voice = raw["flows"][:, 1] == 0; kd_ = raw["flows"][:, 1].astype(int); PDB, PER = (np.array([x[j] for x in W.DEST])[kd_] for j in (2, 3))
        allout.append(raw["out"][t3:].all(-1).mean())
        for k, (U, v) in Po.run(d, A, which=pol).items():
            if k == "shortest": dl, ls = raw["delay"][t3:, :, 0], raw["loss"][t3:, :, 0]
            else: dl, ls = np.where(U, d["delay"][t3:], clean[None]), np.where(U, d["loss"][t3:], np.where(d["pf"][t3:], 1.0, 0.0))
            call[k]["d"].append(np.minimum(dl, 5).ravel()); call[k]["l"].append(ls.ravel()); call[k]["voice"].append((r_factor(np.minimum(dl, 5), ls)[:, voice] < 70).mean())
            call[k]["bad"].append((((dl > PDB) | (ls > PER)) * d["w"]).sum(1).mean() / d["G"]); call[k].setdefault("vw", []).append(max(((r_factor(np.minimum(dl, 5), ls) < 70)[:, voice & (d["grp"] == g)].mean() if (voice & (d["grp"] == g)).any() else 0) for g in range(d["G"])))
            L = Lg.community_loss(U, v, d["grp"], d["w"], d["G"]); storm[k].append([L[heavy].mean() if heavy.any() else np.nan, L[heavy].mean(0).max() if heavy.any() else np.nan, L[~heavy].mean()])
            kd = np.array([x[4] for x in W.SITES]); kind[k].append([L[:, kd == z].mean() for z in ("hub", "rural", "tribal")]); pr = Lg.community_loss(~U, np.ones_like(v), d["grp"], d["w"], d["G"]).mean(0); x = L.mean(0); jain[k].append([float(x.sum() ** 2 / (len(x) * (x ** 2).sum() + 1e-18)), float(pr.sum() ** 2 / (len(pr) * (pr ** 2).sum() + 1e-18))])
    R["calls"] = {k: dict(delay_ms={str(q): float(1e3 * np.quantile(np.concatenate(c["d"]), q)) for q in (.5, .99, .995, .999)}, loss={str(q): float(np.quantile(np.concatenate(c["l"]), q)) for q in (.99, .995, .999)}, poor_voice=float(np.mean(c["voice"])), poor_voice_worst=float(np.mean(c["vw"])), budget_broken=float(np.mean(c["bad"]))) for k, c in call.items()}
    R["storm"] = {k: np.nanmean(np.array(v), 0).tolist() for k, v in storm.items()}; R["storm_share"] = float(np.mean(sh)); R["kind"] = {k: np.mean(v, 0).tolist() for k, v in kind.items()}; R["jain"] = {k: np.mean(v, 0).tolist() for k, v in jain.items()}
    R["protected_failure"] = float(np.mean(pfail)); R["no_path_at_all"] = float(np.mean(allout)); print("calls", flush=True)


def bursts(R):
    # what breaks calls under the point forecast, and the same network with half of the assumed short-term burstiness
    pol = ("shortest", "point", "fb_pool", "fb_same", "ledger"); half = {k: [] for k in pol}; cause = []
    for s in C.DEPLOY:
        raw = W.build(s); fl, pa = W.flows(); t3 = int(sum(C.SPLIT) * len(raw["peak"])); on = pa >= 0; sh = np.where(on[None], raw["share"][t3:][:, np.maximum(pa, 0)], 1).min(-1); b = raw["bad"][t3:, :, :W.KT] & (pa[:, :, 0] >= 0)[None]
        cause.append([[(b & m)[:, fl[:, 1] == j].sum() for m in (sh <= 0, (sh > 0) & (sh < 1), sh >= 1)] for j in range(3)])
        d = risk.access(s, raw=W.build(s, sig0=0.125))
        for k, (U, v) in Po.run(d, A, which=pol).items(): half[k].append(Po.summary(U, v, d, A))
    R["half_bursts"] = {k: mean(r) for k, r in half.items()}; R["cause"] = np.sum(cause, 0).tolist(); print("bursts", R["cause"], {k: (round(100 * r["worst"], 2), round(100 * r["prot"], 2), round(r["excess"], 2)) for k, r in R["half_bursts"].items()}, flush=True)


def packets(R):
    # fluid queue against packet-by-packet simulation
    lib = W.burst_library(); rng = np.random.default_rng(3); rows = []
    for i in range(80):
        cap = W.MW_CAP / 4 * int(rng.integers(1, 5)); u = float(rng.uniform(.6, 1.15)); m = u * cap; o = int(rng.integers(0, len(lib) - 600)); sg = min(.4, max(.04, .25 * np.sqrt(.5e9 / m))); rows.append([u, *_des(cap, m, sg, lib[o:o + 600], i, W.BUF)])
    R["packet_check"] = rows; X = np.array(rows); print("packet check: max |loss diff|", np.abs(X[:, 1] - X[:, 3]).max(), "max |p98 diff| ms", 1e3 * np.abs(X[:, 2] - X[:, 4]).max())


if __name__ == "__main__": main()
