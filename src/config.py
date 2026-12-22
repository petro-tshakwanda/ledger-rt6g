"""Single source of truth for every constant used in the experiments."""
import os, pathlib
ROOT = pathlib.Path(os.environ.get("CARE_ROOT", pathlib.Path(__file__).resolve().parents[1]))
RAW, CACHE, RES, FIG = (ROOT / d for d in ("data_raw", "cache", "results", "figures"))
for _d in (CACHE, RES, FIG):
    _d.mkdir(parents=True, exist_ok=True)

DATA_REPO = "https://github.com/Y-debug-sys/DDPM-TME.git"
DATA_COMMIT = "1ef4db93c9ef603a8fecf66328d4f9ba6a71a2e0"

NETS = ("abilene", "geant")
# samples: samples per 15-min control interval; phys: physical port limit in the unit of the file
NET = {
    "abilene": dict(tm="Dataset/Abilene/Abilene_TM.csv", rm="Dataset/Abilene/abilene_rm.csv", n=12,
                    samples=3, phys=10e9 * 300 / 8 / 100,        # unit: 100 bytes / 5 min
                    names=["ATLA-M5", "ATLA", "CHIN", "DNVR", "HSTN", "IPLS", "KSCY", "LOSA",
                           "NYCM", "SNVA", "STTL", "WASH"]),
    "geant": dict(tm="Dataset/GEANT/Geant_TM.csv", rm="Dataset/GEANT/geant_rm.csv", n=23,
                  samples=1, phys=10e6,                           # unit: kbit/s
                  names=[f"G{i+1}" for i in range(23)]),
}
DAY = 96                       # 15-min intervals per day
SPLIT = (0.40, 0.10, 0.20)     # train, validation, calibration; the remaining 30% is the test period
RHO = 0.60                     # planning utilisation: 95th percentile of training load / capacity
TAU = 0.80                     # safe-utilisation limit for a lifeline route
KPATHS = 5
ALPHA = 0.005                  # target violation rate per community (one interval in 200)
LAMBDA = 30.0                  # margin at which the controller always protects
BUDGET = 8.0                   # Lambda / gamma, i.e. the one-off violation budget (intervals)
DELAY = 1                      # telemetry delay in control intervals
SEEDS = (0, 1, 2)

DEPLOY = tuple(range(10))        # ten virtual deployments of the reference network (cells, storms, failures differ)
CEIL = 4.0                       # ceiling B of the harm ledger, in intervals (one hour)
FB = 8.0                         # inverse step size of the feedback baselines (ceiling 8 + 3(1-alpha))
ALPHA_ACCESS = 0.01              # target violation rate per community in the access network
