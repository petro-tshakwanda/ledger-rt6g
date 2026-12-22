"""Rural and tribal 6G reference network (RT-6G): design, trace-driven weather, demand and packet-level outcomes.

Measured inputs: demand, microwave fading, satellite delay and loss, 5G radio delay, 11 GHz throughput. Assumed: sites, links, dimensioning, failures."""
import numpy as np, numba as nb, networkx as nx, itertools
import config as C

# ---------------------------------------------------------------- design ----------------------------------------------------------------
# name, x km, y km, population, kind, LEO terminal. H: hub town, R: rural, T: tribal. All sites are fictional.
SITES = [("H1", 0, 0, 21000, "hub", 0), ("H2", 78, 22, 9000, "hub", 0), ("T1", 34, 26, 7000, "tribal", 0), ("R1", 14, -19, 2600, "rural", 0),
         ("R2", 62, 2, 3100, "rural", 0), ("T2", 20, 42, 2900, "tribal", 0), ("T3", 47, 44, 1900, "tribal", 0), ("T4", 9, 63, 1400, "tribal", 1),
         ("T5", 36, 67, 1100, "tribal", 1), ("R3", 38, -12, 1700, "rural", 0), ("T6", 63, 63, 1300, "tribal", 1), ("R4", 92, 45, 1200, "rural", 1),
         ("T7", -14, 33, 900, "tribal", 1), ("T8", -19, 57, 600, "tribal", 1), ("R5", 41, -33, 500, "rural", 1), ("T9", 24, 88, 400, "tribal", 1)]
# a, b, technology: mw = 11 GHz microwave hop, fiber
LINKS = [("H1", "T1", "fiber"), ("H1", "R1", "mw"), ("H1", "T7", "mw"), ("T1", "T2", "mw"), ("T1", "T3", "mw"), ("T2", "T4", "mw"), ("T3", "T5", "mw"),
         ("T3", "T6", "mw"), ("T1", "R3", "mw"), ("R1", "R3", "mw"), ("H2", "R2", "mw"), ("H2", "R4", "mw"), ("R2", "R3", "mw"), ("R2", "T3", "mw"),
         ("T7", "T8", "mw"), ("T7", "T2", "mw"), ("T4", "T5", "mw"), ("T4", "T8", "mw"), ("T6", "R4", "mw"), ("R3", "R5", "mw"), ("T5", "T9", "mw"), ("T4", "T9", "mw")]
DEST = [("PSAP voice", "H1", 0.100, 1e-2), ("Tribal EOC push-to-talk", "T1", 0.075, 1e-2), ("Hospital video", "H2", 0.150, 1e-3)]   # 5QI 1, 65, 2
GATEWAYS = ("H1", "H2")
IDX = {s[0]: i for i, s in enumerate(SITES)}; NS = len(SITES)
RATE_PP = 0.25e6                     # busy-hour demand per resident, bit/s
MW_CAP = 0.86e9                      # throughput measured by ARA at 11 GHz with a 100 MHz channel over 10.15 km
SPLIT2 = 0.25                        # share of background traffic on the second-best gateway route
if (C.RAW / "overrides.json").exists(): import json; MW_CAP = json.loads((C.RAW / "overrides.json").read_text())["MW_CAP"]
STEP, SUB = 0.2, 4500                # packet-level time step (s) and steps per 15-min interval
BUF = 0.100                          # buffer, seconds at nominal capacity
KT = 4                               # terrestrial candidate paths
# adaptive coding and modulation: (fade margin used, dB; share of nominal capacity)
ACM_MW = np.array([[0, 1], [6, 10 / 12], [12, 8 / 12], [18, 6 / 12], [24, 4 / 12], [31, 2 / 12]]); OUT_MW = 34.0
MTTR_H = 5.0                         # mean repair time of equipment and power failures, hours
# two planning regimes: (planned 95th-percentile utilisation, mean days between failures of a link)
REGIME = dict(nominal=(0.60, 60.0), stressed=(0.70, 30.0))


def itu838(f, pol):
    """ITU-R P.838-3: specific attenuation k R^a (dB/km)."""
    x = np.log10(np.asarray(f, float)); g = lambda a, b, c, m, q: sum(ai * np.exp(-((x - bi) / ci) ** 2) for ai, bi, ci in zip(a, b, c)) + m * x + q
    H = np.char.upper(np.asarray(pol).astype(str)) == "H"
    kh = 10 ** g((-5.33980, -.35351, -.23789, -.94158), (-.10008, 1.26970, .86036, .64552), (1.13098, .45400, .15354, .16817), -.18961, .71147)
    kv = 10 ** g((-3.80595, -3.44965, -.39902, .50167), (.56934, -.22911, .73042, 1.07319), (.81061, .51059, .11899, .27195), -.16398, .63297)
    ah = g((-.14318, .29591, .32177, -5.37610, 16.1721), (1.82442, .77564, .63773, -.96230, -3.29980), (-.55187, .19822, .13164, 1.47828, 3.43990), .67849, -1.95537)
    av = g((-.07771, .56727, -.20238, -48.2991, 48.5833), (2.33840, .95545, 1.14520, .791669, .791459), (-.76284, .54039, .26809, .116226, .116479), -.053739, .83433)
    return np.where(H, kh, kv), np.where(H, ah, av)


def path_reduction(L, R):
    """Effective share of a path of L km that a rain cell of intensity R covers (ITU-R P.530, classical form)."""
    return 1.0 / (1.0 + L / (35.0 * np.exp(-0.015 * np.minimum(R, 100.0))))


def rain_from_cml():
    """Rain intensity (mm/h, 1 min, 11 days) seen by 500 real commercial microwave links."""
    f = C.CACHE / "rain.npz"
    if f.exists(): z = np.load(f); return z["R"], z["xy"]
    import xarray as xr, pandas as pd
    d = xr.open_dataset(C.RAW / "cml.nc"); r, t = (d[v].isel(channel_id=0).values.astype("f4") for v in ("rsl", "tsl"))
    loss = np.where((r < -99) | (t > 100), np.nan, t - r)
    base = pd.DataFrame(loss.T).rolling(1440, center=True, min_periods=200).quantile(0.35).values.T
    A = np.nan_to_num(loss - base); A = np.where(A > 1.5, A - 1.5, 0.0)                       # 1.5 dB: quantisation and wet antenna
    fr, pol, L = d.frequency.isel(channel_id=0).values / 1e9, d.polarization.isel(channel_id=0).values, d.length.values
    k, a = itu838(fr, pol); R = np.zeros_like(A)
    for _ in range(3): R = (A / (k[:, None] * L[:, None] * path_reduction(L[:, None], R))) ** (1 / a[:, None])   # invert for the cell on the path
    R = np.minimum(R, 150.0).astype("f4")
    la, lo = (d.site_a_latitude.values + d.site_b_latitude.values) / 2, (d.site_a_longitude.values + d.site_b_longitude.values) / 2
    xy = np.stack([(lo - lo.mean()) * 111.3 * np.cos(np.radians(la.mean())), (la - la.mean()) * 111.3], 1)
    np.savez_compressed(f, R=R, xy=xy); return R, xy


def topology():
    P = np.array([[s[1], s[2]] for s in SITES], float); E = np.array([[IDX[a], IDX[b]] for a, b, _ in LINKS]); tech = np.array([t for *_, t in LINKS])
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); return P, E, tech, L


def graph(E, L, alive=None):
    G = nx.Graph(); G.add_nodes_from(range(NS))
    for i, (u, v) in enumerate(E):
        if alive is None or alive[i]: G.add_edge(int(u), int(v), i=i, w=1 + L[i] / 200)
    return G


def flows():
    """Lifeline flows (community, destination class), their equal weights within a community, and candidate paths (-1 padded).
    The last candidate is the LEO path where the community has a terminal."""
    P, E, tech, L = topology(); G = graph(E, L); fl, pa = [], []
    for g in range(NS):
        ds = [d for d in range(len(DEST)) if IDX[DEST[d][1]] != g]
        for d in ds:
            ps = [[G[a][b]["i"] for a, b in zip(p[:-1], p[1:])] for p in itertools.islice(nx.shortest_simple_paths(G, g, IDX[DEST[d][1]], weight="w"), KT)]
            fl.append((g, d, 1 / len(ds), SITES[g][5])); pa.append(ps)
    H = max(len(q) for ps in pa for q in ps); A = -np.ones((len(fl), KT, H), np.int32)
    for i, ps in enumerate(pa):
        for j, q in enumerate(ps): A[i, j, :len(q)] = q
    return np.array(fl, float), A


# ------------------------------------------------------------- one deployment -------------------------------------------------------------
def deployment(seed, regime="nominal", surge=None):
    """62 days of 15-min intervals: demand, weather, capacity and background load of every link (1-min resolution)."""
    import h5py, pandas as pd
    rng = np.random.default_rng(1000 + seed); P, E, tech, L = topology(); nL = len(E); rho, mtbf = REGIME[regime]
    X = h5py.File(C.RAW / "milan_hourly.h5")["data"][..., 4].reshape(1488, -1)                 # mobile Internet, hourly, 400 cells
    low = np.argsort(X.mean(0))[:200]; cell = rng.choice(low, NS, replace=False)               # least busy half of the cells
    h = np.arange(1488) + 0.5; q = (np.arange(1488 * 4) + 0.5) / 4; D = np.stack([np.interp(q, h, X[:, c]) for c in cell], 1)
    S = pd.read_csv(C.RAW / "milan_10min.csv"); S = S[[c for c in S if c.startswith("sq_")]].interpolate().values[:8928]
    ht = S.reshape(1488, 6, -1).mean(1); q10 = (np.arange(8928) + 0.5) / 6
    res = np.stack([S[:, j] / np.interp(q10, h, ht[:, j]) for j in range(S.shape[1])], 1); res = np.stack([np.interp((np.arange(5952) + .5) * 1.5, np.arange(8928) + .5, res[:, j]) for j in range(S.shape[1])], 1)
    for i in range(NS): D[:, i] *= np.roll(res[:, i % S.shape[1]], 96 * 7 * int(rng.integers(0, 8)))   # real within-hour variation, shifted by whole weeks
    pop = np.array([s[3] for s in SITES]); D = D / np.quantile(D, 0.95, axis=0) * pop * RATE_PP; N = len(D)
    # weather: six 11-day storm blocks, each read from the real links nearest to the network placed at a random spot of the measured region
    Rr, xy = rain_from_cml(); T1 = N * 15; rain = np.zeros((nL, T1), "f4"); mid = (P[E[:, 0]] + P[E[:, 1]]) / 2
    for b in range(0, T1, Rr.shape[1]):
        ctr = xy[rng.integers(len(xy))]; th = rng.uniform(0, 2 * np.pi); rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        q_ = (mid - mid.mean(0)) @ rot.T + ctr; near = ((xy[None] - q_[:, None]) ** 2).sum(-1); used = set()
        for l in range(nL):
            j = next(int(i) for i in np.argsort(near[l]) if int(i) not in used); used.add(j); n = min(T1 - b, Rr.shape[1]); rain[l, b:b + n] = Rr[j, :n]
    # failures of equipment and commercial power (exponential up and down times)
    down = np.zeros((nL, T1), bool)
    for l in range(nL):
        t = rng.exponential(mtbf * 1440)
        while t < T1:
            r = rng.exponential(MTTR_H * 60); down[l, int(t):int(t + r) + 1] = True; t += r + rng.exponential(mtbf * 1440)
    # planning on the training period in clear sky: carriers so that the 95th percentile of load is at most RHO
    def route(alive):
        G = graph(E, L, alive); M = np.zeros((nL, NS))
        for v in range(NS):
            c = []
            for g in GATEWAYS:
                if IDX[g] != v and nx.has_path(G, v, IDX[g]):
                    p = nx.shortest_path(G, v, IDX[g], weight="w"); c.append((nx.path_weight(G, p, "w"), p))
            if SITES[v][0] in GATEWAYS: continue
            c.sort(key=lambda z: z[0])
            for (_, p), w in zip(c, (1 - SPLIT2, SPLIT2) if len(c) == 2 else (1.0,)):
                for a, b in zip(p[:-1], p[1:]): M[G[a][b]["i"], v] += w
        return M
    M0 = route(None); B0 = D @ M0.T; t1 = int(C.SPLIT[0] * N); need = np.quantile(B0[:t1], 0.95, axis=0) / rho
    unit = MW_CAP / 4; ncar = np.maximum(np.ceil(need / unit), 1)                                   # channels come in 25 MHz steps
    nominal = np.where(tech == "fiber", 100e9, ncar * unit)
    if surge is not None: D[surge[0]:surge[1], list(surge[3])] *= surge[2]                         # after planning: nobody planned for it
    margin = np.where(L <= 15, 8.0, np.maximum(2.0, 8.0 - 20 * np.log10(np.maximum(L, 15) / 15)))                       # clear-sky fade margin above the top modulation
    k, a = itu838(np.full(nL, 11.0), np.full(nL, "V")); att = (k * L)[:, None] * path_reduction(L[:, None], rain) * rain ** a[:, None]
    use = att - margin[:, None]
    share = np.where(use <= 0, 1.0, np.where(use > OUT_MW, 0.0, _acm(use, ACM_MW, OUT_MW)))
    share[tech == "fiber"] = 1.0; share[down] = 0.0; cap = (nominal[:, None] * share).astype("f4")
    # background: community demand to the nearest gateway; rerouted for intervals in which a link is out for more than half of the time
    dead = (cap.reshape(nL, N, 15) <= 0).mean(-1).T > 0.5; load = D @ M0.T; memo = {}
    for t in np.where(dead.any(1))[0]:
        key = dead[t].tobytes()
        if key not in memo: memo[key] = route(~dead[t])
        load[t] = memo[key] @ D[t]
    return dict(D=D, load=load, cap=cap, nominal=nominal, rain=rain, down=down, L=L, E=E, tech=tech, ncar=ncar, dead=dead)


def _acm(use, tab, out):
    s = np.zeros_like(use)
    for i in range(1, len(tab)): s = np.where((use > tab[i - 1, 0]) & (use <= tab[i, 0]), tab[i, 1], s)
    return np.where((use > tab[-1, 0]) & (use <= out), tab[-1, 1], s)


def burst_library(n=1 << 21, seed=7):
    """Standard normal series at 0.2 s with correlation at 1 s, 10 s and 60 s time scales."""
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed); g = np.zeros(n)
    for tau, w in ((1.0, .3), (10.0, .35), (60.0, .35)):
        r = np.exp(-STEP / tau); g += np.sqrt(w) * lfilter([np.sqrt(1 - r * r)], [1, -r], rng.standard_normal(n))
    return (g / g.std()).astype("f4")


@nb.njit(parallel=True, cache=True, fastmath=True)
def packet_level(load, cap, nominal, prop, paths, per, pdb, extra, lib, sig0, seed, thr):
    """Fluid FIFO queue of every link at 0.2 s steps, chained along every candidate path.
    Returns 98th-percentile one-way delay and loss ratio [T, F, K], link telemetry (peak 1-min utilisation, min capacity share,
    loss) [T, L] and the outage share of every path (what a strict-priority packet still suffers)."""
    T, nL = load.shape; F, K, H = paths.shape
    D98 = np.full((T, F, K), np.inf, np.float32); LS = np.ones((T, F, K), np.float32); OU = np.ones((T, F, K), np.float32)
    pk = np.zeros((T, nL), np.float32); cs = np.zeros((T, nL), np.float32); ll = np.zeros((T, nL), np.float32)
    nlib = len(lib)
    for t in nb.prange(T):
        dl = np.zeros((nL, SUB), np.float32); lo = np.zeros((nL, SUB), np.float32); busy = np.zeros(nL, np.bool_); outm = np.zeros((nL, 15), np.bool_)
        for l in range(nL):
            m = load[t, l]; mc = 1e30
            for i in range(15):
                c = cap[l, t * 15 + i]; outm[l, i] = c <= 0
                if c < mc: mc = c
                u = m / c if c > 0 else 5.0
                pk[t, l] = max(pk[t, l], min(u, 5.0))
            cs[t, l] = mc / nominal[l]
            sig = min(0.4, max(0.04, sig0 * np.sqrt(0.5e9 / max(m, 1e6))))
            if pk[t, l] * np.exp(4 * sig) < 1.0: continue                          # cannot overflow or queue at this load
            busy[l] = True; off = (seed * 7919 + t * 104729 + l * 15485863) % (nlib - SUB); q = 0.0; bmax = nominal[l] * BUF; a_tot = 0.0; a_los = 0.0
            nstep = SUB // 15
            for i in range(15):
                c = cap[l, t * 15 + i]
                for j in range(nstep):
                    s = i * nstep + j; a = m * np.exp(sig * lib[off + s] - 0.5 * sig * sig) * STEP; x = q + a - c * STEP; drop = 0.0
                    if x > bmax: drop = x - bmax; x = bmax
                    if x < 0: x = 0.0
                    if c <= 0: drop = a; x = 0.0
                    q = x; dl[l, s] = q / c if c > 0 else 0.0; lo[l, s] = drop / a if a > 0 else (1.0 if c <= 0 else 0.0); a_tot += a; a_los += drop
            ll[t, l] = a_los / a_tot if a_tot > 0 else 0.0
        for f in range(F):
            for k in range(K):
                if paths[f, k, 0] < 0: break
                base = extra; anyb = False; om = 0
                for h in range(H):
                    e = paths[f, k, h]
                    if e < 0: break
                    base += prop[e]; anyb = anyb or busy[e]
                for i in range(15):
                    for h in range(H):
                        e = paths[f, k, h]
                        if e < 0: break
                        if outm[e, i]: om += 1; break
                OU[t, f, k] = om / 15
                if not anyb: D98[t, f, k] = base; LS[t, f, k] = 0.0; continue
                hist = np.zeros(1001); ok = 0.0; los = 0.0
                for s in range(SUB):
                    d = base; p = 1.0
                    for h in range(H):
                        e = paths[f, k, h]
                        if e < 0: break
                        if busy[e]: d += dl[e, s]; p *= 1 - lo[e, s]
                    ok += p; los += 1 - p; hist[min(1000, int(d * 1000))] += p
                LS[t, f, k] = los / SUB
                if ok <= 0: continue
                c_ = 0.0
                for b in range(1001):
                    c_ += hist[b]
                    if c_ >= 0.98 * ok: D98[t, f, k] = (b + 0.5) / 1000; break
    return D98, LS, OU, pk, cs, ll


def leo_series(seed, N):
    """Measured Starlink one-way delay (half of the worst round trip) and loss, one value per interval and terminal."""
    import pandas as pd
    rng = np.random.default_rng(5000 + seed); out = np.zeros((N, NS, 2), "f4")
    tr = []
    for s in ("osnabrueck", "enschede"):
        d = pd.read_csv(C.RAW / f"leo_{s}.csv", usecols=["timestamp_start", "ping_packet_loss", "ping_worst", "ping_avg", "ping_stddev"]); d["t"] = pd.to_datetime(d.timestamp_start)
        d["p98"] = np.minimum(d.ping_avg + 2.05 * d.ping_stddev, d.ping_worst); g = d.set_index("t").resample("15min")[["p98", "ping_packet_loss"]].mean().ffill().values; tr.append(g)          # gaps are gaps of the probe, not of the link
    for i, st in enumerate(SITES):
        if st[5]:
            g = tr[int(rng.integers(2))]; o = int(rng.integers(0, len(g) - N)) // 96 * 96; out[:, i, 0] = g[o:o + N, 0] / 2000; out[:, i, 1] = np.minimum(g[o:o + N, 1] / 100, 1)
    return out


def ran_p98():
    """98th percentile of the measured 5G downlink plus uplink packet delay (both ends of a call), seconds."""
    s = 0.0
    for d in ("dl", "ul"):
        h = np.loadtxt(C.RAW / f"ran_{d}.csv"); c = np.cumsum(h[:, 1]) / h[:, 1].sum(); s += h[np.searchsorted(c, 0.98), 0] / 1000
    return s


def build(seed, regime="nominal", surge=None, sig0=0.25):
    """Everything the controllers need for one deployment. surge = (t0, t1, factor, communities) multiplies their demand."""
    f = C.CACHE / f"rt6g_{regime}_{seed}.npz"
    if surge is None and sig0 == 0.25 and f.exists(): z = np.load(f); return {k: z[k] for k in z.files}
    d = deployment(seed, regime, surge); fl, pa = flows(); N = len(d["D"]); per = np.array([x[3] for x in DEST]); pdb = np.array([x[2] for x in DEST])
    prop = d["L"] / 3e5 + 0.0010                                                                # propagation plus 1 ms forwarding per hop
    D98, LS, OU, pk, cs, ll = packet_level(d["load"].astype("f8"), d["cap"], d["nominal"], prop, pa, per, pdb, ran_p98(), burst_library(), sig0, seed, 0.0)
    leo = leo_series(seed, N); K = KT + 1; F = len(fl); di = fl[:, 1].astype(int); g = fl[:, 0].astype(int)
    D = np.full((N, F, K), np.inf, "f4"); Lo = np.ones((N, F, K), "f4"); O = np.ones((N, F, K), "f4"); D[..., :KT], Lo[..., :KT], O[..., :KT] = D98, LS, OU
    for i in range(F):
        if fl[i, 3]: D[:, i, KT] = leo[:, g[i], 0] + ran_p98(); Lo[:, i, KT] = leo[:, g[i], 1]; O[:, i, KT] = np.where(leo[:, g[i], 1] > 0.5, 1, 0)
    bad = (D > pdb[di][None, :, None]) | (Lo > per[di][None, :, None]); out = O > per[di][None, :, None]
    r = dict(flows=fl, paths=pa, delay=D, loss=Lo, bad=bad, out=out, peak=pk, share=cs, linkloss=ll, load=d["load"], nominal=d["nominal"], L=d["L"], rainmax=d["rain"].reshape(len(d["L"]), N, 15).max(-1).T, dead=d["dead"], ncar=d["ncar"])
    if surge is None and sig0 == 0.25: np.savez_compressed(f, **r)
    return r


if __name__ == "__main__":
    for s in C.DEPLOY: build(s); print("deployment", s, "ready", flush=True)
