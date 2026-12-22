# Reproducing the experiments from scratch

Every command is typed in a **terminal**. The heading of each step says in which folder. `ledger-rt6g/` is the folder of this repository.

| | |
|---|---|
| Computer | any 64-bit laptop or PC, 2 CPU cores, 8 GB of memory, 5 GB of free disk; no GPU |
| Time | about 5 min to set up, 25 to 45 min to run |
| Internet | needed for steps 1 to 4 only |

## Step 0. Open the right terminal

- **Linux:** any terminal. If needed: `sudo apt update && sudo apt install -y git curl libgomp1`
- **macOS:** the Terminal app. Install [Homebrew](https://brew.sh), then `brew install git libomp coreutils`
- **Windows:** open PowerShell as administrator, type `wsl --install`, restart, and open the **Ubuntu** app. Type all commands below in Ubuntu, not in PowerShell. First: `sudo apt update && sudo apt install -y git curl libgomp1`

## Step 1. Get the code (in any folder, for example your home folder)

```bash
cd ~
git clone https://github.com/petro-tshakwanda/ledger-rt6g.git
cd ledger-rt6g
```

If you have the zip archive instead: unzip it and `cd` into `ledger-rt6g`.

## Step 2. Install Python 3.13 and the packages (in `ledger-rt6g/`)

[uv](https://docs.astral.sh/uv/) installs the right Python without touching the one of your system.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close the terminal, open a new one, and go back to the folder:

```bash
cd ~/ledger-rt6g
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

The prompt now starts with `(.venv)` or `(ledger-rt6g)`. In every new terminal, repeat `cd ~/ledger-rt6g` and `source .venv/bin/activate`.

Without uv, if you already have Python 3.13: `python3.13 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`.

## Step 3. Download the public data (in `ledger-rt6g/`)

```bash
./fetch_data.sh
```

It downloads 11 files at fixed versions into `data_raw/` and checks each one. The last 11 lines must end in `OK`.

## Step 4. Check the code (in `ledger-rt6g/src/`, under 1 min)

```bash
cd src
export PYTHONPATH=.
python tests.py
```

Expected last line: `all tests passed`.

## Step 5. Run the experiments (in `ledger-rt6g/src/`)

```bash
./run_all.sh
```

Or run the scripts one by one, in this order (after `export PYTHONPATH=.`):

| # | Command | What it does | Result |
|---|---|---|---|
| 1 | `python data.py` | cleans Abilene and GEANT, recovers topology and paths | `cache/` |
| 2 | `python forecast.py` | forecasts link loads of the backbones, 3 seeds | `cache/` |
| 3 | `python tests.py` | checks theorems and code | Section VII-G |
| 4 | `python net6g.py` | builds ten RT-6G deployments: demand, rain, failures, queues | `cache/`, Fig. 2 |
| 5 | `python run_main.py` | all methods on all networks, bootstrap intervals | `results/main.json`, Table 4, Fig. 3 |
| 6 | `python run_more.py` | ceilings, late and lost reports, targets, stress, calls, storms, burstiness, packet check | `results/more.json`, Tables 5 and 6, Figs. 4 and 5 |
| 7 | `python run_emergency.py` | region-wide emergency with scarce protection | `results/emergency.json`, Fig. 6 |
| 8 | `python groups.py` | communities drawn later | `results/groups.json`, Section VII-F |
| 9 | `python make_figures.py` | figures as PDF and PNG | `figures/tshak1` to `tshak6` |
| 10 | `python make_tables.py` | tables and quoted numbers | `results/tables.md` |

To repeat only one part of number 6: `python run_more.py sweeps`, `calls`, `bursts`, or `packets`.

If a run stops, start `./run_all.sh` again. Finished forecasts and deployments are kept in `cache/`.

## Step 6. Compare with the reference run (in `ledger-rt6g/`)

```bash
cd ..
python compare_results.py
```

Expected: `11131 numbers compared, 0 differ by more than 0.001 + 2%`. On another processor or operating system boosted trees can differ slightly, so some numbers may be listed.

Look at `results/tables.md` and the files in `figures/`.

## Docker instead of steps 2 to 6 (in `ledger-rt6g/`)

This route uses the same package versions but has not been tested.

```bash
docker build -t ledger-rt6g .
docker run --rm -v "$PWD/results:/ledger/results" -v "$PWD/figures:/ledger/figures" ledger-rt6g
```

## Use your own measurements

Not used in the paper, because they need a login or a manual download:

- ARA backhaul with weather: doi [10.21227/6ncx-rs20](https://doi.org/10.21227/6ncx-rs20)
- ARA rural 5G user equipment: doi [10.21227/p2a8-f326](https://doi.org/10.21227/p2a8-f326)
- 6G-PATH: [6gpath.eu/open-datasets](https://6gpath.eu/open-datasets/), for example doi [10.5281/zenodo.16673883](https://doi.org/10.5281/zenodo.16673883)

Download a file in your browser, find the name of the column, then in `ledger-rt6g/src/`:

```bash
export PYTHONPATH=.
python import_measurements.py latency  /path/to/file.csv COLUMN --unit ms --round-trip
python import_measurements.py backhaul /path/to/file.csv COLUMN --unit mbps
rm -f ../cache/rt6g_* ../cache/risk_rt6g_*
./run_all.sh
```

The tool expects a comma-separated file with a header line. It was tested with a synthetic file only. To go back to the original inputs, delete `data_raw/` and `cache/` and repeat step 3.

To change sites, links, services, failures, or the planning rule, edit the first 40 lines of `src/net6g.py`. Constants of the method are in `src/config.py`.

## If something goes wrong

| Message | Fix |
|---|---|
| `No module named numpy` | `source .venv/bin/activate` in `ledger-rt6g/` |
| `No module named config` | `export PYTHONPATH=.` in `ledger-rt6g/src/` |
| `Permission denied` for a `.sh` file | `chmod +x fetch_data.sh src/run_all.sh` |
| `sha256sum: command not found` (macOS) | `brew install coreutils` |
| `libomp` or `libgomp` not found | macOS: `brew install libomp`; Linux or WSL: `sudo apt install libgomp1` |
| `FAILED` after the download | delete `data_raw/` and run `./fetch_data.sh` again |
| start from nothing | `rm -rf cache results figures`, then step 5 |
