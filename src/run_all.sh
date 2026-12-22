#!/usr/bin/env bash
# Full experiment, in order. Run from the src/ folder (25 to 45 min on 2 CPU cores, no GPU).
set -euo pipefail
export PYTHONPATH=.
python data.py                                                          # clean the backbone data, recover topology
python forecast.py       2>&1 | tee ../results/log_forecast.txt         # backbone link-load forecasts
python tests.py          2>&1 | tee ../results/log_tests.txt            # code and theorems on hostile inputs
python net6g.py                                                         # ten deployments of RT-6G
python run_main.py       2>&1 | tee ../results/log_main.txt             # Table 4, Fig. 3
python run_more.py       2>&1 | tee ../results/log_more.txt             # Tables 5 and 6, Figs. 4 and 5, storms, packet check
python run_emergency.py  2>&1 | tee ../results/log_emergency.txt        # Fig. 6
python groups.py         2>&1 | tee ../results/log_groups.txt           # communities drawn later
python make_figures.py
python make_tables.py                                                   # results/tables.md: Tables 4 to 6 and the numbers quoted in the text
