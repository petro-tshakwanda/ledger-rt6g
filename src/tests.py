"""Checks of the code against independent re-implementations and of Theorems 1 to 3 on hostile inputs. Run: python tests.py"""
import numpy as np, itertools
import config as C, ledger as Lg, net6g as W


def windows_max(L, a):
    c = np.concatenate([[0], np.cumsum(L - a)]); return max(0.0, float((c - np.minimum.accumulate(c)).max()))


def test_theorem1(trials=400):
    """No window exceeds alpha W + B, whatever fails and whatever is lost; and the rule is exact: a flow that it refuses for lack of headroom could have broken the bound."""
    rng = np.random.default_rng(1); near = 0; checked = 0
    for _ in range(trials):
        G, m, T = 3, int(rng.integers(1, 5)), int(rng.integers(30, 400)); F = G * m; g = np.repeat(np.arange(G), m); w = np.full(F, 1 / m); a = float(rng.choice([.002, .01, .05])); d = int(rng.integers(0, 6)); B = float(rng.uniform(.5, 9))
        p = rng.random((T, F)) * rng.choice([1e-3, 1]); v = [rng.random((T, F)) < .3, np.ones((T, F), bool), np.repeat(rng.random((T // 20 + 1, F)) < .3, 20, 0)[:T]][rng.integers(3)]; miss = rng.random((T, G)) < rng.choice([0, .3, 1])
        U, D = Lg.ledger(p, v, g, w, G, a, B, d, miss, np.ones((G, 2)), 1e9, 1.0); L = Lg.community_loss(U, v, g, w, G)
        for c in range(G):
            x = windows_max(L[:, c], a); assert x <= B + 1e-6; near = max(near, x / B)
        assert D.max() <= B + 1e-6
        # exactness, by brute force: replay the history as the controller knew it; everything unreported may have failed
        for t in rng.integers(d + 1, T, 5):
            c = int(rng.integers(G)); f = np.where(g == c)[0]; E = (U[:, f] * w[f]).sum(1); know = L[:t + 1, c].copy(); r = np.arange(t + 1); unk = (r >= t - d) | miss[:t + 1, c]; know[unk] = E[:t + 1][unk]
            assert abs(windows_max(know, a) - 0) <= B + 1e-6
            if not U[t, f].all():
                worse = know.copy(); worse[t] += w[f[0]]; assert windows_max(worse, a) > B - 1e-6; checked += 1
    print(f"Theorem 1: {trials * 3} hostile runs, worst window at {near:.3f} of the ceiling; {checked} refusals verified as necessary")


def test_theorem3(trials=60):
    rng = np.random.default_rng(2); worst = 0
    for _ in range(trials):
        G = int(rng.integers(2, 9)); m = int(rng.integers(1, 4)); F = G * m; g = np.repeat(np.arange(G), m); T = 60; q = rng.random((T, F)) < rng.random((T // 10, F)).repeat(10, 0); M = rng.integers(0, F // 2 + 1, T)
        _, n = Lg.arbitrate(q, np.zeros((T, F)), g, G, M, 0, 0); o = Lg.opt_burden(q, g, G, M)
        if o: worst = max(worst, n.max() / o); assert n.max() <= (np.ceil(np.log2(G)) + 1) * o
        k = float(rng.integers(1, 10)); _, n = Lg.arbitrate(q, rng.random((T, F)), g, G, M, 0, 0, k); assert n.max() <= np.ceil(np.log2(G)) * (o + k) + o + 1e-9
    # classical lower-bound instance: nested halves
    G = 8; rows = []; S = list(range(G)); un = np.zeros(G)
    while len(S) > 1:
        for i in range(0, len(S), 2): r = np.zeros(G, bool); r[[S[i], S[i + 1]]] = True; rows.append(r)
        q = np.array(rows); den, n = Lg.arbitrate(q, np.zeros(q.shape), np.arange(G), G, np.ones(len(q), np.int64), 0, 0); S = [x for x in S if n[x] == n.max()]
    print(f"Theorem 3: largest ratio to the clairvoyant optimum on random requests {worst:.2f}; on the halving instance {n.max() / Lg.opt_burden(q, np.arange(G), G, np.ones(len(q), np.int64)):.0f} (bound {int(np.ceil(np.log2(G))) + 1})")


def test_late_reports(trials=60):
    """Reports in random order: the ceiling holds; with a fixed delay the general kernel gives the decisions of the simple one."""
    rng = np.random.default_rng(5)
    for _ in range(trials):
        T, G, F = 400, 2, 6; g = np.repeat(np.arange(G), 3); w = np.full(F, 1 / 3); a = .01; B = float(rng.uniform(1, 6)); p = rng.random((T, F)); v = rng.random((T, F)) < .4; one = np.ones((G, 2)); s = np.arange(T)[:, None]
        U = Lg.ledger_late(p, v, g, w, G, a, B, s + rng.geometric(rng.choice([.2, .7]), (T, G)), one, 1e9, 1.0); L = Lg.community_loss(U, v, g, w, G); assert max(windows_max(L[:, c], a) for c in range(G)) <= B + 1e-6
        d = int(rng.integers(0, 4)); assert (Lg.ledger_late(p, v, g, w, G, a, B, np.repeat(s + 1 + d, G, 1), one, 1e9, 1.0) == Lg.ledger(p, v, g, w, G, a, B, d, np.zeros((T, G), bool), one, 1e9, 1.0)[0]).all()
    print("Late reports in any order: ceiling respected; agrees with the fixed-delay kernel")


def test_delay_price():
    for d, B in itertools.product((0, 1, 3, 7), (.5, 1, 4)):
        T = 4000; U, _ = Lg.ledger(np.zeros((T, 1)), np.zeros((T, 1), bool), np.zeros(1, np.int64), np.ones(1), 1, .01, B, d, np.zeros((T, 1), bool), np.ones((1, 2)), 1e9, 1.0); assert U.mean() <= min(1, B / (d + 1) + .01) + 2e-3
    print("Corollary 1 (price of delay) respected")


def test_theorem2(trials=40):
    """Exact finite-horizon dynamic program on a grid: the value of risk room, V(D + w) - V(D), never falls with the debt, so the threshold never rises."""
    rng = np.random.default_rng(7)
    for _ in range(trials):
        k = int(rng.integers(2, 9)); pay = int(rng.integers(1, k + 1)); n = int(rng.integers(3 * k, 9 * k)); w = 1.0; V = np.zeros(n); ps = rng.random(6) ** 3   # w = k grid steps, payback = pay steps, ceiling = n - 1 steps
        for _ in range(60):
            for _ in range(int(rng.integers(1, 4))):
                up = np.concatenate([V[k:], np.full(k, np.inf)]); V = np.mean([np.minimum(V + w, np.where(np.isinf(up), np.inf, (1 - p) * V + p * np.where(np.isinf(up), 0, up))) for p in ps], 0)
            V = V[np.maximum(np.arange(n) - pay, 0)]; d = V[k:] - V[:-k]; assert (np.diff(V) >= -1e-9).all() and (np.diff(d) >= -1e-9).all()
    print("Theorem 2: price of harm monotone in every exact dynamic program")


def test_rain():
    k, a = W.itu838(np.array([10., 20., 80.]), np.array(["V"] * 3)); assert np.allclose(k, [.01129, .09611, 1.1668], rtol=5e-3) and np.allclose(a, [1.2156, .9847, .7021], rtol=5e-3); print("ITU-R P.838-3 coefficients reproduced")


if __name__ == "__main__":
    test_theorem1(); test_theorem2(); test_theorem3(); test_late_reports(); test_delay_price(); test_rain(); print("all tests passed")
