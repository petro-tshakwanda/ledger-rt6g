# LEDGER and RT-6G

**Who Bears the Forecast Error? Harm Ledgers for Safe and Fair AI-Driven Routing of Lifeline Traffic in Rural and Tribal 6G Networks**

Petro Mushidi Tshakwanda, Harsh Kumar, Henok B. Tsegaye, Michael Devetsikiotis

Networks that route on forecasts are judged by averages, but every forecast error lands on somebody. LEDGER keeps a *harm ledger* for each community. A lifeline call may use an unprotected path only if the community's debt stays below a fixed ceiling even when everything not yet reported turns out to have failed. This gives each community the same promise in every time window: at most a rate α of harm plus a ceiling B.

This repository contains the method, all compared methods, the RT-6G reference network, and the scripts that regenerate every table and figure of the paper.

![The LEDGER controller](docs/img/tshak1.png)

## Quick start

Linux, macOS, or Windows with WSL2. No GPU and no license needed. Allow 25 to 45 minutes on 2 CPU cores.

```bash
git clone https://github.com/petro-tshakwanda/ledger-rt6g.git
cd ledger-rt6g
curl -LsSf https://astral.sh/uv/install.sh | sh      # once; then open a new terminal in this folder
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
./fetch_data.sh                                      # 11 public files, checked by SHA-256
cd src && ./run_all.sh && cd ..
python compare_results.py                            # your numbers against the reference run
```

**[REPRODUCE.md](REPRODUCE.md) explains each step in detail**, for each operating system, with the expected output and fixes for common problems.

## Main results on RT-6G (target: 1% of intervals)

| Method | Certified ceiling | Harm of the worst community | Protected intervals |
|---|---|---|---|
| Point forecast | none | 2.86% | 0.12% |
| Feedback, network-wide | none per community | 2.37% | 0.28% |
| Feedback, same certificate | 1 h | 0.51% | 4.01% |
| **LEDGER** | **1 h** | **0.62%** | **2.18%** |

![Harm and protection of each community](docs/img/tshak3.png)

Two limits to keep in mind. For loose ceilings (about 1.5 h or more) the feedback rule needs about as little protection as LEDGER in two of the three networks. And the size of the inequality in RT-6G depends on the assumed short-term load bursts: with half of that burstiness, the point forecast also stays within the target. The promise itself does not depend on it.

## RT-6G, the reference network

![RT-6G](docs/img/tshak2.png)

Sixteen **fictional** hub, rural, and tribal places, 1 fiber span, 21 microwave hops at 11 GHz, and 8 satellite terminals. Demand, rain fading, satellite delay, and radio delay come from public measurements; sites, link lengths, planning rule, failures, and load bursts are assumed. No data of a tribal entity are used, and the network does not model any existing nation, pueblo, or county. Anyone who adds data of a tribal entity should first agree with that entity on who may see data and results.

## What is where

| Path | Content |
|---|---|
| `src/ledger.py` | exposure, spending, and arbitration rules; feedback and quota baselines |
| `src/net6g.py` | RT-6G: topology, demand, rain, modulation, failures, queues |
| `src/risk.py`, `src/forecast.py` | load forecasts and path risks (LightGBM) |
| `src/policies.py` | all compared methods |
| `src/tests.py` | theorems against hostile inputs and brute force |
| `src/run_*.py`, `src/groups.py` | experiments |
| `src/make_figures.py`, `src/make_tables.py` | figures and tables |
| `src/import_measurements.py` | puts your own delay or throughput measurements in |
| `results_reference/` | numbers of the reference run |

## Data sources

The files are downloaded at fixed commits and are not redistributed here. Their own licenses apply.

| Data | Used for | Mirror |
|---|---|---|
| Milan mobile traffic 2013, Telecom Italia (ODbL) | demand | `chuanting/STDenseNet`, `henryparfait/Time-Series-Forecasting` |
| 500 commercial microwave links | rain fading | `pycomlink/pycomlink` |
| WetLinks Starlink measurements (CC BY-SA) | satellite delay and loss | `sys-uos/WetLinks` |
| DETERMINISTIC6G 5G packet delay (CC BY-ND) | radio leg | `DETERMINISTIC6G/deterministic6g_data` |
| Abilene and GEANT traffic matrices | backbone check | `Y-debug-sys/DDPM-TME` |

## Code and data availability

The code and the reference network are available at <https://github.com/petro-tshakwanda/ledger-rt6g>. All experiments were run with Python 3.13 on a laptop with a 16-core Intel Core Ultra 9 185H processor and 32 GB of memory under Ubuntu 24.04; no GPU was used.

## Acknowledgment

The authors thank all people who maintain the public datasets used in this paper: Telecom Italia's Milan data, pycomlink, WetLinks, DETERMINISTIC6G, and the Abilene and GÉANT traffic matrices with their mirrors. They also thank the ARA team for its published measurements.

## Citation and license

See [CITATION.cff](CITATION.cff). The code is under the [MIT License](LICENSE).
