"""Figures 1-6 as individual vector PDFs (PNG copies for the web), named by the IEEE rule (first five letters of the first author's surname + number)."""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import config as C, net6g as W, ledger as Lg, policies as Po
from run_main import load as risk_of

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "standard", "axes.titlelocation": "left", "lines.linewidth": 1.3})
COL = dict(point="#6E6E6E", fb_pool="#D55E00", fb_same="#8A6D00", ledger="#0072B2", ledger_greedy="#5FA8D3", prefix="#6A51A3", shortest="#B0B0B0")
LAB = dict(point="Point forecast", fb_pool="Feedback, network-wide", fb_same="Feedback, same certificate", ledger="LEDGER", prefix="Prefix quota", shortest="Shortest path")
MK = dict(point="o", fb_pool="s", fb_same="^", ledger="D", prefix="v", shortest="x")
KIND = dict(hub="#333333", rural="#8A6D00", tribal="#0072B2"); PCT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v*100:g}")
load = lambda f: json.loads((C.RES / f).read_text()); FIGS = {}


def save(fig, k): fig.savefig(C.FIG / f"tshak{k}.pdf"); fig.savefig(C.FIG / f"tshak{k}.png", dpi=200); FIGS[k] = fig


def network():
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.35), gridspec_kw=dict(width_ratios=[1.3, 1])); fig.subplots_adjust(0.075, 0.125, 0.985, 0.93, wspace=0.12); ax = axs[0]
    P, E, tech, L = W.topology()
    for (a, b), t in zip(E, tech): ax.plot(*P[[a, b]].T, color="#333333" if t == "fiber" else "#9AA3AB", lw=3 if t == "fiber" else 1.1, zorder=1, solid_capstyle="round")
    off = dict(H1=(-6, -9), H2=(6, -4), T1=(7, -8), R1=(7, -4), R2=(7, -3), T2=(7, -9), T3=(8, -3), T4=(-7, 5), T5=(3, 7), R3=(-3, 8), T6=(6, 5), R4=(6, 3), T7=(-8, 3), T8=(-7, 5), R5=(7, -3), T9=(8, 1))
    for i, s in enumerate(W.SITES):
        r = 15 + s[3] ** 0.5 * 0.9; ax.scatter(*P[i], s=r, marker=dict(hub="s", rural="o", tribal="^")[s[4]], color=KIND[s[4]], zorder=3, lw=0.8, edgecolor="white")
        if s[5]: ax.scatter(*P[i], s=r + 95, marker="o", facecolor="none", edgecolor="#D55E00", lw=0.9, ls=(0, (2, 1.6)), zorder=2)
        o = off[s[0]]; ax.annotate(s[0], P[i], xytext=o, textcoords="offset points", fontsize=7.5, ha="right" if o[0] < 0 else "left", va="center")
    ax.set_aspect("equal"); ax.set_xlim(-34, 158); ax.set_ylim(-42, 97); ax.set_xticks(range(-20, 101, 20)); ax.set_xlabel("km (east)"); ax.set_ylabel("km (north)"); ax.set_title("(a) Reference network, 16 fictional places")
    h = [plt.Line2D([], [], marker=m, ls="", ms=5, color=KIND[k], label=l) for k, m, l in (("hub", "s", "hub town, gateway"), ("tribal", "^", "tribal community"), ("rural", "o", "rural community"))]
    h += [plt.Line2D([], [], color="#333333", lw=3, label="fiber"), plt.Line2D([], [], color="#9AA3AB", lw=1.1, label="11 GHz hop"), plt.Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec="#D55E00", label="satellite terminal")]
    ax.legend(handles=h, loc="lower right", handletextpad=0.5, borderpad=0, labelspacing=0.35, bbox_to_anchor=(1.02, 0.0))
    # one stormy day in the test period of deployment 0: rain, link capacity, delay of a call
    z = np.load(C.CACHE / "rt6g_nominal_0.npz"); t3 = int(sum(C.SPLIT) * 5952); fl, pa = W.flows(); bad = z["bad"][t3:, :, 0]; best = (-1,)
    on = pa[:, 0] >= 0; ix = np.maximum(pa[:, 0], 0); up = np.where(on[None], z["share"][t3:][:, ix], 1).min(-1) > 0; wet = np.where(on[None], z["rainmax"][t3:][:, ix], 0).max(-1) > 15
    for q in range(18):                                                            # the test day with most violations by rain fading while every hop of the path is up
        c = (bad & up & wet)[96 * q:96 * (q + 1)].sum(0); j = int(c.argmax()); best = max(best, (int(c[j]), q, j))
    _, day, f = best; w = slice(t3 + 96 * day, t3 + 96 * (day + 1)); e = [x for x in pa[f, 0] if x >= 0]; l = e[int(z["share"][w][:, e].min(0).argmin())]; hrs = np.arange(96) / 4; ax = axs[1]; ax.axis("off"); ax.set_title("(b) One stormy day, deployment 0")
    nm = [W.SITES[k][0] for k in E[l]]; d = W.DEST[int(fl[f, 1])]; y = [(z["rainmax"][w][:, l], "Rain on hop\n(mm/h)", "#4B8F76", None), (100 * z["share"][w][:, l], "Hop capacity\n(% of clear sky)", "#333333", None), (np.minimum(1e3 * z["delay"][w][:, f, 0], 400), "Call delay,\np98 (ms)", "#D55E00", 1e3 * d[2])]
    for i, (v, lab, c, lim) in enumerate(y):
        a = ax.inset_axes([0.17, 0.70 - 0.335 * i, 0.83, 0.27]); a.step(hrs, v, color=c, where="post", lw=1.1); a.set_xlim(0, 24); a.set_xticks(range(0, 25, 6)); a.set_ylabel(lab, fontsize=7.5); a.margins(y=0.08); a.set_ylim(bottom=0)
        if i < 2: a.set_xticklabels([])
        else: a.set_xlabel("Hour of the day")
        if lim: a.axhline(lim, color="black", ls="--", lw=0.8); a.text(23.8, lim - 5, f"budget {lim:.0f} ms", ha="right", va="top", fontsize=7)
        if i == 2: q = np.where(z["bad"][w][:, f, 0])[0]; a.plot(hrs[q] + .125, np.full(len(q), 172), ls="", marker="v", ms=3.5, color="#B00020"); a.set_ylim(0, 195); a.text(hrs[q].max() + .8, 175, "violated", fontsize=7, va="center", color="#B00020")
        if i == 0: a.text(0.01, 1.0, f"hop {nm[0]}–{nm[1]}; call from {W.SITES[int(fl[f, 0])][0]} to {d[1]}", transform=a.transAxes, va="bottom", fontsize=7)
    print("Fig. 2(b): hop", nm, "call", W.SITES[int(fl[f, 0])][0], d[0], "day", day, "rain", best[0], "bad intervals", int(bad[96 * day:96 * (day + 1), f].sum()), "lost everything", int(np.isinf(z["delay"][w][:, f, 0]).sum())); save(fig, 2)


def controller():
    fig, ax = plt.subplots(figsize=(7.16, 2.35)); ax.set_xlim(0, 100.6); ax.set_ylim(-3.2, 33); ax.axis("off"); fig.subplots_adjust(0.005, 0.01, 0.995, 0.99); bl = COL["ledger"]
    def box(x, y, w, h, t, fc="#F3F5F7", ec="#5A6570", bold=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=ec, lw=0.9))
        if bold: ax.text(x + w / 2, y + h - 1.7, bold, ha="center", va="top", weight="bold", fontsize=8); ax.text(x + w / 2, y + (h - 3.4) / 2, t, ha="center", va="center", fontsize=7.5, linespacing=1.2)
        else: ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5, linespacing=1.2)
    def arr(a, b, c="#333333"): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=c, shrinkA=0, shrinkB=0))
    box(0.5, 16, 19, 15.5, "any model turns load\nand weather into the\nrisk $p_{f,t}$ of the best\nunprotected path", bold="Risk forecast")
    box(25, 16, 22, 15.5, "is the risk worth its\nplace in the ledger?\n$p_{f,t}\\leq\\theta(D_{g,t})$", bold="1  Spending rule", fc="#E4EFF8", ec=bl)
    box(52.5, 16, 22, 15.5, "if everything still open\nfails, does the debt\nstay below $B$?", bold="2  Exposure rule", fc="#E4EFF8", ec=bl)
    box(82, 23.5, 17.5, 8, "Unprotected path\n(harm possible)"); box(82, 12.5, 17.5, 8, "Protected mode\n(scarce slots)")
    box(52.5, 1.2, 22, 9.6, "slots short: deny the place\nwith the lowest burden", bold="3  Arbitration rule", fc="#E4EFF8", ec=bl)
    box(12, 1.2, 35, 9.6, "add reported harm, count what is open or lost\nin full, pay back $\\alpha$ per interval", bold="Harm ledger, one per community", fc="#E4EFF8", ec=bl)
    arr((19.5, 24), (25, 24)); arr((47, 24), (52.5, 24)); arr((74.5, 27.5), (82, 27.5)); arr((74.5, 18), (82, 16.8)); ax.text(78.2, 28.3, "yes", ha="center", fontsize=7.5); ax.text(78.2, 18.6, "no", ha="center", fontsize=7.5)
    arr((36, 10.8), (36, 16), bl); ax.plot([47, 49.7, 49.7], [7.5, 7.5, 18.5], color=bl, lw=1.1); arr((49.7, 18.5), (52.5, 18.5), bl)
    ax.plot([36, 36, 51.0, 51.0, 80.0], [16, 13.6, 13.6, 13.6, 13.6], lw=0); ax.plot([90, 90], [12.5, 6], color="#333333", lw=1.1); arr((90, 6), (74.5, 6)); ax.text(82.5, 6.9, "requests", ha="center", fontsize=7.5)
    arr((52.5, 3.6), (47, 3.6), bl); ax.plot([91, 91, 101.0], [31.5, 31.5, 31.5], lw=0); ax.plot([99.5, 100, 100, 29, 29], [27.5, 27.5, -1.8, -1.8, -1.0], color="#333333", lw=1.1, clip_on=False); arr((29, -1.8), (29, 1.2)); ax.text(83, -0.9, "outcomes, late or lost", ha="center", fontsize=7.5); save(fig, 1)


def who_bears():
    m = load("main.json")["rt6g"]; n = m["_names"]; o = sorted(range(16), key=lambda i: (("hub", "rural", "tribal").index(W.SITES[i][4]), -W.SITES[i][3])); fig, axs = plt.subplots(2, 1, figsize=(7.16, 3.5), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1])); fig.subplots_adjust(0.085, 0.135, 0.995, 0.90, hspace=0.14); ks = ("point", "fb_pool", "ledger")
    for j, k in enumerate(ks):
        V = np.array(m[k]["comm_each"])[:, o]; Pp = np.array(m[k]["prot_each"])[:, o]; x = np.arange(16) + (j - 1) * 0.25
        axs[0].scatter(np.repeat(x[None], len(V), 0), V, s=7, color=COL[k], alpha=0.45, marker=MK[k], lw=0); axs[0].scatter(x, V.max(0), s=17, color=COL[k], marker=MK[k], label=LAB[k], zorder=4); axs[0].hlines(np.median(V, 0), x - 0.09, x + 0.09, color="black", lw=1.2, zorder=5)
        axs[1].bar(x, Pp.mean(0), 0.23, color=COL[k], hatch=("", "////", "")[j], edgecolor="white", lw=0.4)
    a = axs[0]; a.axhline(C.ALPHA_ACCESS, color="black", ls="--", lw=0.9); a.set_yscale("symlog", linthresh=0.01, linscale=1.3); a.set_ylim(-0.0003, 0.095); a.set_yticks([0, .0025, .005, .01, .02, .05]); a.yaxis.set_major_formatter(PCT); a.minorticks_off(); a.set_ylabel("Harm (% of intervals)"); a.text(-0.5, 0.0106, "target 1%", ha="left", va="bottom", fontsize=7.5)
    axs[1].yaxis.set_major_formatter(PCT); axs[1].set_ylabel("Protected (%)"); axs[1].set_xticks(range(16), [n[i] for i in o]); axs[1].set_xlim(-0.55, 15.6)
    for a in axs:
        for q in (1.5, 6.5): a.axvline(q, color="#C9CED3", lw=0.8)
    for q, t in ((0.5, "hub towns"), (4, "rural communities"), (11, "tribal communities")): axs[1].text(q, -0.25, t, transform=axs[1].get_xaxis_transform(), ha="center", va="top", fontsize=8)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0)); save(fig, 3)


def ceiling():
    r = load("more.json")["ceiling"]; fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.15)); fig.subplots_adjust(0.065, 0.20, 0.99, 0.80, wspace=0.22)
    for a, (k, t) in zip(axs, (("rt6g", "RT-6G access network"), ("geant", "GÉANT"), ("abilene", "Abilene"))):
        x = [float(b) for b in r[k]]
        for p in ("fb_same", "ledger"): a.plot(x, [r[k][b][p]["prot"] for b in r[k]], color=COL[p], marker=MK[p], ms=3.8, label=dict(fb_same="Feedback rule tuned to the certificate", ledger="LEDGER")[p])
        a.set_yscale("log"); a.yaxis.set_major_formatter(PCT); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_yticks([.005, .01, .02, .05, .1, .2]); a.minorticks_off(); a.set_ylim(0.004, 0.25); a.set_title(t); a.set_xticks([3, 4, 6, 8, 11]); a.set_xlabel("Certified ceiling $B$ (intervals)")
    axs[0].set_ylabel("Protected (% of intervals)"); fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.02)); save(fig, 4)


def telemetry():
    r = load("more.json"); fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2)); fig.subplots_adjust(0.135, 0.21, 0.985, 0.88, wspace=0.36); d = r["delay"]; x = np.array([int(k) for k in d]); a = axs[0]; B, al = C.CEIL, C.ALPHA_ACCESS
    q = np.arange(0, 17); a.fill_between(q, 0, np.maximum(0, 1 - B / (q + 1) - al), color="#DADDE0", lw=0); a.plot(x, [d[k]["ledger"]["prot"] for k in d], color=COL["ledger"], marker=MK["ledger"], ms=3.6); a.yaxis.set_major_formatter(PCT); a.set_ylim(0, 1); a.set_xlim(0, 16.6)
    a.set_xticks([0, 4, 8, 12, 16]); a.set_xlabel("Report delay $\\delta$ (intervals)"); a.set_ylabel("Protected (% of intervals)", labelpad=2); a.set_title("(a) Delay"); a.text(15.8, 0.12, "impossible for\nany controller", ha="right", fontsize=7); a = axs[1]
    q = np.linspace(.001, .62, 300); T = 1786; a.fill_between(100 * q, 0, np.maximum(0, 1 - (al + B / T) / q), color="#DADDE0", lw=0)
    for k, m in (("lost", "ledger"), ("resent", "resent")): z = r[k]; a.plot([100 * float(i) for i in z], [(z[i]["ledger"] if k == "lost" else z[i])["prot"] for i in z], color=COL["ledger"] if k == "lost" else "#D55E00", marker="D" if k == "lost" else "s", ms=3.6)
    a.text(60, 0.80, "lost for good", ha="right", va="center", fontsize=7.5, color=COL["ledger"]); a.text(45, 0.16, "sent again", ha="right", va="center", fontsize=7.5, color="#A84A00")
    a.yaxis.set_major_formatter(PCT); a.set_ylim(0, 1); a.set_xlim(0, 62); a.set_xlabel("Reports lost (%)"); a.set_xticks([0, 10, 30, 60]); a.set_title("(b) Lost reports"); save(fig, 5)


def emergency():
    ev = load("emergency.json"); fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1.12, 1.25, 1])); fig.subplots_adjust(0.06, 0.235, 0.995, 0.80, wspace=0.27); a = axs[0]; rng = np.random.default_rng(0)
    for i, k in enumerate(("shortest", "point", "fb_pool", "fb_same", "ledger")):
        v = np.array([e[k][0] for e in ev]); a.scatter(i + rng.uniform(-.13, .13, len(v)), v, s=13, color=COL[k], alpha=0.75, marker=MK[k], lw=0.9 if MK[k] == "x" else 0); a.hlines(np.median(v), i - .27, i + .27, color="black", lw=1.6)
    lim = (C.CEIL + 128 * C.ALPHA_ACCESS) / 4; a.axhline(lim, color="black", ls="--", lw=0.9); a.text(4.45, lim * 1.04, "certified", fontsize=7.5, va="bottom", ha="right"); a.set_xticks(range(5), ["Shortest", "Point", "Feedb.\nnetw.", "Feedb.\nsame", "Ledger"], fontsize=7); a.set_ylabel("Harm, worst place (h)"); a.set_title("(a) Protection unlimited"); a.set_yscale("symlog", linthresh=2); a.set_ylim(-0.05, None)
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); a.set_yticks([0, 1, 2, 5, 10, 20]); a.minorticks_off(); a = axs[1]
    R_ = (("least", "Lowest burden", COL["ledger"], "D"), ("slack", "Lowest burden, slack 16", "#5FA8D3", "P"), ("fcfs", "Fixed order", "#8A6D00", "^"), ("random", "Random", "#6E6E6E", "o"), ("risk", "Lowest risk", "#D55E00", "s"))
    for j, sh in enumerate(("0.1", "0.2", "0.3")):
        for i, (k, l, c, m) in enumerate(R_):
            v = np.array([e["arb"][sh][k][0] / e["arb"][sh]["opt"] if e["arb"][sh]["opt"] else 1.0 for e in ev]); x = j + (i - 2) * 0.165; a.scatter(x + rng.uniform(-.04, .04, len(v)), v, s=11, color=c, marker=m, alpha=0.7, lw=0, label=l if j == 0 else None); a.hlines(np.median(v), x - .07, x + .07, color="black", lw=1.4)
    a.axhline(1, color="black", lw=0.8, ls=":"); a.set_xticks(range(3), ["10%", "20%", "30%"]); a.set_xlabel("Protected capacity (% of lifeline flows)"); a.set_ylabel("Largest burden / optimum"); a.set_ylim(0.8, None); a.set_title("(b) Protection scarce: burden"); a = axs[2]
    for i, (k, l, c, m) in enumerate(R_): v = np.array([e["arb"]["0.2"][k][2] for e in ev]); a.scatter(i + rng.uniform(-.13, .13, len(v)), v, s=13, color=c, alpha=0.75, marker=m, lw=0); a.hlines(np.median(v), i - .27, i + .27, color="black", lw=1.6)
    a.set_xticks(range(5), ["Low.\nburden", "Slack\n16", "Fixed\norder", "Ran-\ndom", "Low.\nrisk"], fontsize=7); a.set_ylabel("Harm, worst place (h)"); a.set_title("(c) Harm at 20% capacity"); a.margins(y=0.05)
    fig.legend(*axs[1].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(0.55, 1.01), columnspacing=1.2, handletextpad=0.1); save(fig, 6)


if __name__ == "__main__":
    for f in (controller, network, who_bears, ceiling, telemetry, emergency): f()
