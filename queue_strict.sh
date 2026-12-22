#!/bin/bash
CODE="$(cd "$(dirname "$0")" && pwd)"
# strict leave-one-station-out: everything, 3 seeds, one job at a time, each tag in its own folder
cd "${AIR_DATA:-.}"
HC="hcm/The HelthyAir Dataset Outdoor Air Quality in Ho Chi Minh City, Vietnam/Air Quality Ho Chi Minh City.csv"
C=(--beijing bj/inner/PRSA_Data_20130301-20170228 --hcmc "$HC" --delhi delhi/bzhzr9b64v-1 --seoul-info seoul2/Measurement_info.csv --seoul-stations seoul2/Measurement_station_info.csv --slovenia slo --india india/sel --strict --seeds 42 43 44)
run () { d=$1; shift; [ -f $d/done ] && return; python3 -I "$CODE"/run_full.py "${C[@]}" "$@" --out $d > $d.log 2>&1 && touch $d/done; }
mkdir -p strict/main strict/sp strict/stuck
for t in HCMC HCMC_raw HCMC_noLockdown Delhi Delhi_raw Bengaluru Hyderabad Beijing Slovenia Slovenia_raw Seoul Seoul_raw; do
  cap=80000; case $t in Seoul*|Slovenia*) cap=40000;; esac
  run strict/main/$t --only $t --mlp-cap $cap; done
for t in HCMC Delhi Bengaluru Hyderabad Beijing Seoul; do
  cap=80000; [ $t = Seoul ] && cap=40000
  run strict/sp/$t --only $t --mlp-cap $cap --spatial meta/stations.csv --sp-dynamic-only; done
for t in HCMC Delhi Beijing; do for L in 12 48; do
  run strict/stuck/L${L}_$t --only $t --models Ridge LightGBM --stuck-len $L; done; done
