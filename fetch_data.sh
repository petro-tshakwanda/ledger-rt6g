#!/usr/bin/env bash
# Download every public input at a fixed commit and verify it. Run from the kit folder (needs curl, about 1 min).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data_raw/Dataset/Abilene data_raw/Dataset/GEANT; cd data_raw
G=https://raw.githubusercontent.com
get() { echo "  $2"; curl -fsSL --retry 3 -o "$2" "$1"; }
T=$G/Y-debug-sys/DDPM-TME/1ef4db93c9ef603a8fecf66328d4f9ba6a71a2e0/Dataset                       # traffic matrices, Abilene and GEANT
get $T/Abilene/Abilene_TM.csv Dataset/Abilene/Abilene_TM.csv
get $T/Abilene/abilene_rm.csv Dataset/Abilene/abilene_rm.csv
get $T/GEANT/Geant_TM.csv Dataset/GEANT/Geant_TM.csv
get $T/GEANT/geant_rm.csv Dataset/GEANT/geant_rm.csv
get $G/pycomlink/pycomlink/e66cff9aa620bb3bfdfd652a41045995f746edae/pycomlink/io/example_data/example_cml_data.nc cml.nc
get $G/chuanting/STDenseNet/012f88fd0043f98e055aee2b56aa2f21c204f6df/data/all_data_sliced.h5 milan_hourly.h5
get $G/henryparfait/Time-Series-Forecasting/f5025b1a5d5fc1d6023d6b6cb5faa598d1b471f1/data/selected_series.csv milan_10min.csv
W=$G/sys-uos/WetLinks/3ed54f99765cf13100e9f502cc96a05d52c7247f/Preprocessed_Data                          # Starlink
get $W/analysis_data_Osnabr%C3%BCck.csv leo_osnabrueck.csv
get $W/analysis_data_Enschede.csv leo_enschede.csv
D=$G/DETERMINISTIC6G/deterministic6g_data/678b4db0d2551381e693d4c5e868ea357db32ad4/PD-Wireless-5G-2a/raw   # 5G packet delay
get $D/5G-midband-Downlink_PD-Wireless-5G-2a.csv ran_dl.csv
get $D/5G-midband-Uplink_PD-Wireless-5G-2a.csv ran_ul.csv
sha256sum -c ../data.sha256
