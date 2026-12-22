"""Optional: put measurements of your own (for example the ARA or 6G-PATH files, which need a login or a manual download) in place of a bundled input.

  python import_measurements.py latency FILE.csv COLUMN [--unit ms|us|s] [--direction dl|ul|both] [--round-trip]
      builds the packet-delay histogram used for the radio leg (data_raw/ran_dl.csv, ran_ul.csv)
  python import_measurements.py backhaul FILE.csv COLUMN [--unit mbps|gbps]
      sets the clear-sky throughput of one 100 MHz microwave channel (median of the column) in data_raw/overrides.json

The original files are kept as *.orig. Delete cache/rt6g_* and cache/risk_rt6g_* and run run_all.sh again afterwards. Results will differ from the paper."""
import argparse, json, shutil
import numpy as np, pandas as pd
import config as C


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("what", choices=("latency", "backhaul")); a.add_argument("file"); a.add_argument("column")
    a.add_argument("--unit", default=None); a.add_argument("--direction", default="both", choices=("dl", "ul", "both")); a.add_argument("--round-trip", action="store_true"); o = a.parse_args()
    x = pd.to_numeric(pd.read_csv(o.file)[o.column], errors="coerce").dropna().values.astype(float)
    if o.what == "latency":
        x = x * {"ms": 1, "us": 1e-3, "s": 1e3}[o.unit or "ms"] / (2 if o.round_trip else 1); assert (x > 0).all() and len(x) >= 1000, "need at least 1000 positive samples for a 98th percentile"
        n, e = np.histogram(x, np.linspace(0, x.max() * 1.0001, 2001))
        for d in (("dl", "ul") if o.direction == "both" else (o.direction,)):
            f = C.RAW / f"ran_{d}.csv"; b = C.RAW / f"ran_{d}.csv.orig"
            if f.exists() and not b.exists(): shutil.copy(f, b)
            np.savetxt(f, np.c_[(e[1:] + e[:-1]) / 2, n], fmt="%.6f")
        print(f"{len(x)} samples, 98th percentile {np.quantile(x, .98):.2f} ms written for {o.direction}")
    else:
        v = float(np.median(x)) * {"mbps": 1e6, "gbps": 1e9}[o.unit or "mbps"]; (C.RAW / "overrides.json").write_text(json.dumps({"MW_CAP": v})); print(f"MW_CAP set to {v / 1e9:.3f} Gbit/s")


if __name__ == "__main__": main()
