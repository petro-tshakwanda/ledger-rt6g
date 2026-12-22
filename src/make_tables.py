"""Tables 4 to 6 and the main numbers quoted in the text, from results/*.json to results/tables.md."""
import json
import numpy as np
import config as C, net6g as W

load = lambda f: json.loads((C.RES / f).read_text())
M, X, Em, Gr = map(load, ("main.json", "more.json", "emergency.json", "groups.json"))
p = lambda v, d=2: f"{100 * v:.{d}f}"
LAB = dict(shortest="Shortest path", point="Point forecast", tuned="Tuned threshold", fb_pool="Feedback, network-wide", prefix="Prefix quota", fb_comm="Feedback, per community", fb_same="Feedback, same certificate",
           ledger_greedy="LEDGER, greedy", ledger="LEDGER", oracle="Hindsight")
CEIL = dict(fb_comm="11", fb_same="4", ledger_greedy="4", ledger="4")


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def main():
    out = ["# Tables and numbers of the paper\n\nRates are percentages of 15-min intervals.\n"]
    for k, t in (("rt6g", "RT-6G, target 1%"), ("abilene", "Abilene, target 0.5%"), ("geant", "GEANT, target 0.5%")):
        rows = [[LAB[m], CEIL.get(m, "-"), p(r["viol"]), f"{p(r['worst'])} [{p(r['worst_ci'][0], 1)}, {p(r['worst_ci'][1], 1)}]", f"{r['above']:.1f}", p(r["prot"]), f"{r['excess']:.1f}"] for m in LAB for r in [M[k][m]]]
        out.append(f"## Table 4, {t}\n\n" + table(["Method", "Certified ceiling B", "Mean harm", "Worst community [95% CI]", "Communities above target", "Protected", "Largest excess (intervals)"], rows))
    ks = ("shortest", "point", "fb_pool", "fb_same", "ledger"); c = X["calls"]
    out.append("## Table 5, calls in RT-6G\n\n" + table(["Method", "Limit broken", "Delay q0.99 (ms)", "q0.995", "q0.999", "Poor voice, mean", "Poor voice, worst"],
               [[LAB[k], p(c[k]["budget_broken"])] + [f"{c[k]["delay_ms"][q]:.0f}" if c[k]["delay_ms"][q] < 1000 else ">1000" for q in ("0.99", "0.995", "0.999")] + [p(c[k]["poor_voice"]), p(c[k]["poor_voice_worst"])] for k in ks]))
    row = lambda n, r: [n] + [f"{p(r[k]['worst'])} / {p(r[k]['prot'], 1)}" for k in ("point", "fb_pool", "fb_same", "ledger")]
    out.append("## Table 6, sensitivity in RT-6G (harm of the worst community / protected)\n\n" + table(["Setting", "Point forecast", "Feedback, network-wide", "Feedback, same certificate", "LEDGER"],
               [row(f"alpha = {100 * float(a):g}%", X["alpha"][a]) for a in X["alpha"]] + [row("Stressed network", X["stressed"]), row("Half the burstiness", X["half_bursts"])]))
    a = lambda k, j: np.array([e["arb"]["0.2"][k][j] for e in Em]); o = np.array([e["arb"]["0.2"]["opt"] for e in Em]); cause = np.array(X["cause"]).sum(0); cause = cause / cause.sum(); pk = np.array(X["packet_check"])
    q = [("Section V-B", "Largest difference in loss, fluid model against packet simulation (percentage points)", f"{100 * np.abs(pk[:, 1] - pk[:, 3]).max():.1f}"),
         ("Table 3", "98th percentile of the radio leg, uplink plus downlink (ms)", f"{1e3 * W.ran_p98():.1f}"),
         ("Section VII-A", "Causes of violations: hop down / rain fading / load peaks (%)", " / ".join(p(v, 0) for v in cause)),
         ("Section VII-B", "LEDGER, protected at B = 2 in RT-6G (%)", p(X["ceiling_low"]["rt6g"]["2.0"]["ledger"]["prot"], 1)),
         ("Section VII-C", "LEDGER, protected at a report delay of 8 intervals (%)", p(X["delay"]["8"]["ledger"]["prot"], 0)),
         ("Section VII-C", "Protected with 10% of reports lost for good / sent again (%)", f"{p(X['lost']['0.1']['ledger']['prot'], 0)} / {p(X['resent']['0.1']['prot'], 1)}"),
         ("Section VII-E", "Harm of the worst community in heavy rain: point / network-wide feedback / LEDGER (%)", " / ".join(p(X["storm"][k][1], 1) for k in ("point", "fb_pool", "ledger"))),
         ("Section VII-E", "Emergency, largest harm of one place: shortest path / point / LEDGER (h)", " / ".join(f"{max(e[k][0] for e in Em):.1f}" for k in ("shortest", "point", "ledger"))),
         ("Section VII-E", "Burden relative to the clairvoyant optimum at 20% capacity, median: lowest burden / slack 16 / fixed order / lowest risk", " / ".join(f"{np.median(a(k, 0) / np.maximum(o, 1)):.2f}" for k in ("least", "slack", "fcfs", "risk"))),
         ("Section VII-F", "One ledger per flow: protected (%) / largest excess of a flow (intervals)", f"{p(np.mean([r['flows']['prot'] for r in Gr['runs']]), 1)} / {max(r['flows']['flow_excess'] for r in Gr['runs']):.1f}")]
    out.append("## Numbers quoted in the text\n\n" + table(["Where", "What", "Value"], q)); (C.RES / "tables.md").write_text("\n".join(out)); print("results/tables.md written")


if __name__ == "__main__": main()
