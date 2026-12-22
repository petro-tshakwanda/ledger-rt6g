"""Turns load and weather telemetry into the predicted risk of the best unprotected path of every lifeline flow."""
import numpy as np, lightgbm as lgb
import config as C, data, forecast as F, routing as Rt, net6g as W

LP = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, seed=0, num_threads=2, verbose=-1, deterministic=True, force_row_wise=True)


def _lag(x, k): return np.vstack([np.repeat(x[:1], k, 0), x[:-k]])


def access(seed, regime="nominal", raw=None):
    """RT-6G. Returns p, v (best path), prot_fail (even strict priority fails), delays, and the split points."""
    r = raw or W.build(seed, regime); N, nL = r["peak"].shape; t1, t2, t3 = data.splits(N); pa, fl = r["paths"], r["flows"]; g = fl[:, 0].astype(int)
    # 1) link forecaster: peak 1-min utilisation of the next interval
    y = np.clip(r["peak"], 0, 5); sh = r["share"]; mean = np.minimum(r["load"] / r["nominal"], 5)
    X = np.stack([_lag(y, k) for k in (1, 2, 3, 4)] + [_lag(mean, k) for k in (1, 95, 96, 672)] + [_lag(sh, k) for k in (1, 2, 4)] + [_lag(r["rainmax"], 1)]
                 + [np.tile(np.arange(N)[:, None] % 96, (1, nL)), np.tile(r["L"], (N, 1)), np.tile(r["nominal"] / 1e9, (N, 1))], -1).astype("f4"); nf = X.shape[-1]
    m = lgb.train(dict(objective="l2", **LP), lgb.Dataset(X[672:t1].reshape(-1, nf), y[672:t1].reshape(-1)), 200)
    xh = m.predict(X.reshape(-1, nf)).reshape(N, nL); e = np.abs(y - xh); s = np.zeros_like(e); c = np.full(nL, 0.02)
    for t in range(N): s[t] = c; c = 0.95 * c + 0.05 * e[t]
    # 2) risk model: probability that a candidate path violates its delay or loss budget in the next interval
    Q, H = pa.shape[1:]; ix = np.maximum(pa, 0); on = pa >= 0
    mx = lambda A, z: np.where(on[None], A[:, ix], z)
    f_ = [mx(xh, -9).max(-1), mx(xh + s, -9).max(-1), mx(_lag(y, 1), -9).max(-1), mx(_lag(sh, 1), 9).min(-1), mx(_lag(r["rainmax"], 1), 0).max(-1), np.tile(on.sum(-1), (N, 1, 1))]
    K = Q + 1; T = np.full((N, len(fl), K, 11), np.nan, "f4")
    for j, a in enumerate(f_): T[:, :, :Q, j] = a
    T[..., 6] = _lag(r["bad"].reshape(N, -1).astype("f4"), 1).reshape(N, len(fl), K); T[..., 7] = _lag(r["loss"].reshape(N, -1), 1).reshape(N, len(fl), K)
    T[..., 8] = np.minimum(_lag(r["delay"].reshape(N, -1), 1).reshape(N, len(fl), K), 5); T[..., 9] = fl[:, 1][None, :, None]; T[..., 10] = (np.arange(K) == Q)[None, None]
    have = np.concatenate([pa[:, :, 0] >= 0, fl[:, 3:4] > 0], 1); a = np.broadcast_to(have, (t2 - 672,) + have.shape)
    cl = lgb.train(dict(objective="binary", **LP), lgb.Dataset(T[672:t2][a], r["bad"][672:t2][a].astype("i1")), 150)
    p = np.full((N, len(fl), K), 2.0); hv = np.broadcast_to(have, p.shape); p[hv] = cl.predict(T[hv]); k = p.argmin(-1)[..., None]
    take = lambda A: np.take_along_axis(A, k, -1)[..., 0]
    # protected mode: strict priority on the path with the lowest predicted outage, i.e. the best fade margin seen last; it fails only if that path is down
    om = np.where(hv, _lag(r["out"].reshape(N, -1).astype("f4"), 1).reshape(N, len(fl), K) + 1e-3 * np.arange(K), 9); kp = om.argmin(-1)[..., None]
    pf = np.take_along_axis(r["out"], kp, -1)[..., 0]; base = np.where(np.isfinite(r["delay"]), r["delay"], np.nan)
    return dict(p=take(p), v=take(r["bad"]), pf=pf, delay=take(r["delay"]), loss=take(r["loss"]), clean=np.nanmin(np.nanmin(np.where(hv, base, np.nan), axis=0), axis=-1), grp=g, w=fl[:, 2], G=W.NS, cut=(t1, t2, t3), allbad=(r["bad"] | ~hv).all(-1),
                shortest=r["bad"][..., 0], pall=p, raw=r, names=[x[0] for x in W.SITES], mae=float(e[t3:].mean()))


def backbone(net, model="lgbm", seed=0):
    """Abilene and GEANT: violation = bottleneck utilisation of the path above TAU."""
    U, P, S = F.get(net, model, seed); b = data.load(net); n = int(b["n"]); N = len(U); t1, t2, t3 = data.splits(N); ods, pa = data.candidate_paths(b["links"], n)
    lo = t1; sl = slice(lo, None); B0, B1, By = (Rt.paths_bottleneck(A[sl], pa) for A in (P, P + S, U)); bad = By > C.TAU; ok = np.isfinite(B0); B0, B1 = np.where(ok, B0, 9), np.where(ok, B1, 9)
    h = np.broadcast_to((np.arange(lo, N) % 96)[:, None, None], B0.shape); ln = np.broadcast_to((pa >= 0).sum(-1)[None], B0.shape); X = np.stack([B0, B1, (C.TAU - B0) / np.maximum(B1 - B0, 1e-3), h, ln], -1).astype("f4")
    rng = np.random.default_rng(0); m = t2 - lo; a = ok[:m] & (rng.random((m,) + ok.shape[1:]) < min(1, 1.5e6 / ok[:m].sum()))
    cl = lgb.train(dict(objective="binary", monotone_constraints=[1, 1, -1, 0, 0], **LP), lgb.Dataset(X[:m][a], bad[:m][a].astype("i1")), 150)
    p = np.full(B0.shape, 2.0); p[ok] = cl.predict(X[ok]); k = p.argmin(-1)[..., None]; T = N - lo; g = ods[:, 0].astype(int); take = lambda A: np.take_along_axis(A, k, -1)[..., 0]
    return dict(p=take(p), v=take(bad), pf=np.zeros((T, len(ods)), bool), grp=g, w=np.full(len(ods), 1 / (n - 1)), G=n, cut=(0, t2 - lo, t3 - lo), allbad=(bad | ~ok).all(-1), shortest=bad[..., 0], names=C.NET[net]["names"])
