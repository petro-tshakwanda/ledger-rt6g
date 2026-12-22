"""Peak load of each backbone link over the next 15-min control interval, in units of link capacity: boosted trees (and persistence for comparison).
Fitted on the training period, stopped on validation; the trees predict the change from the last interval."""
import sys, time, json
import numpy as np
import config as C, data

LAGS, SEQ, D = 8, 24, C.DAY
START = 7 * D + 4                       # first interval with every lag available


def features(U):
    """Tabular features for interval i built from intervals < i. Returns [N, L, F]."""
    N, L = U.shape
    f = [np.vstack([np.full((k, L), np.nan), U[:-k]]) for k in range(1, LAGS + 1)]
    f += [np.vstack([np.full((k, L), np.nan), U[:-k]]) for k in (D - 1, D, D + 1, 7 * D)]
    st = np.stack(f[:LAGS]); f += [st.mean(0), st.std(0), st.max(0)]
    i = np.arange(N)[:, None] * np.ones((1, L))
    f += [np.sin(2 * np.pi * i / D), np.cos(2 * np.pi * i / D), np.ones((N, 1)) * np.arange(L)[None]]
    return np.stack(f, -1).astype(np.float32)


def persistence(U, t1, t2, seed):
    return np.vstack([U[:1], U[:-1]])


def lgbm_fit(U, t1, t2, seed):
    import lightgbm as lgb
    F = features(U); nf = F.shape[-1]; f = lambda a, b: (F[a:b].reshape(-1, nf), (U[a:b] - U[a - 1:b - 1]).reshape(-1))
    tr = lgb.Dataset(*f(START, t1), categorical_feature=[nf - 1])
    va = lgb.Dataset(*f(t1, t2), reference=tr)
    m = lgb.train(dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, seed=seed, num_threads=2, verbose=-1, deterministic=True,
                       force_row_wise=True), tr, 800, valid_sets=[va], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def lgbm(U, t1, t2, seed):
    m = lgbm_fit(U, t1, t2, seed); F = features(U); P = np.full_like(U, np.nan)
    P[START:] = U[START - 1:-1] + m.predict(F[START:].reshape(-1, F.shape[-1])).reshape(-1, U.shape[1]); return P


MODELS = dict(persistence=persistence, lgbm=lgbm)
STOCH = ("lgbm",)


def residual_scale(U, P, beta=0.05, floor=0.005):
    """Causal per-link scale: EWMA of past absolute errors (error of interval i-1 is the last one used for i)."""
    E = np.abs(U - P); E[~np.isfinite(E)] = 0.0
    S = np.empty_like(U); s = np.full(U.shape[1], floor)
    for i in range(len(U)):
        S[i] = np.maximum(s, floor)
        if np.isfinite(P[i]).all(): s = (1 - beta) * s + beta * E[i]
    return S


def get(net, model, seed=0):
    z = np.load(C.CACHE / f"fc_{net}_{model}_{seed}.npz"); return z["U"], z["P"], z["S"]


def main():
    acc = {}
    for net in C.NETS:
        b = data.load(net); Y = data.to_intervals(net, b["X"] @ b["R"]); N = len(Y)
        t1, t2, t3 = data.splits(N); U = Y / data.capacities(Y, t1)
        for name, fn in MODELS.items():
            for seed in (C.SEEDS if name in STOCH else (0,)):
                f = C.CACHE / f"fc_{net}_{name}_{seed}.npz"
                if not f.exists():
                    P = np.maximum(fn(U, t1, t2, seed), 0.0); np.savez_compressed(f, U=U, P=P, S=residual_scale(U, P))
                U_, P, _ = get(net, name, seed); e = U_[t3:] - P[t3:]
                acc[f"{net}|{name}|{seed}"] = dict(mae=float(np.abs(e).mean()), rmse=float((e ** 2).mean() ** .5),
                    r2=float(1 - (e ** 2).sum() / ((U_[t3:] - U_[t3:].mean(0)) ** 2).sum()))
                print(net, name, seed, {k: round(v, 4) for k, v in acc[f"{net}|{name}|{seed}"].items()}, flush=True)
    (C.RES / "forecast_accuracy.json").write_text(json.dumps(acc, indent=1))


if __name__ == "__main__":
    main()
