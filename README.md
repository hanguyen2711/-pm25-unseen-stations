# Does an Air-Quality Model Work Where It Has Never Measured?

Code and result tables for the paper *"Does an Air-Quality Model Work Where It Has Never Measured? Evaluating PM2.5 Virtual Sensors at Unseen Monitoring Stations"*.

The code compares seen-station and **strict** leave-one-station-out (unseen-station) evaluation of PM2.5 virtual sensors on seven public hourly monitoring networks (Seoul, Beijing, Delhi, Ho Chi Minh City, Slovenia, Bengaluru, Hyderabad; 82 stations). In the strict protocol the held-out station is removed from the training targets **and** from every training input: the network summaries (mean, median, min, max, s.d., count of the other stations) and any spatial input are recomputed from the remaining stations.

It also contains: leave-group-out (20 % and 50 % of the stations hidden) and leave-cluster-out designs; five no-training baselines (network mean, network median, nearest station, inverse-distance weighting, ordinary kriging); learned models (Ridge, LightGBM, MLP; three seeds) with and without spatial inputs; equivalence (TOST, ±2 % margin) and difference tests with Holm correction; a station-subsampling experiment with a mechanism analysis; a station-level mixed-effects analysis; a frozen-sensor audit; and TreeSHAP case studies.

## Demo

An interactive demo (in Vietnamese) is in `index.html` (online: https://hanguyen2711.github.io/-pm25-unseen-stations/); it opens in any browser without a server. The user hides one of the six stations in Ho Chi Minh City; ridge regression is then retrained in the browser on the other five, with the same cleaning, features and strict protocol as `run_full.py --strict`. All other figures shown, including the LightGBM curve, are precomputed results of the paper.

## Data

The raw data are not included, except the Ho Chi Minh City file used by the demo (`Air Quality Ho Chi Minh City.csv`; Rakholia et al., The HealthyAir Dataset, Mendeley Data, doi:10.17632/pk6tzrjks8.1, CC BY 4.0). Download the others from the original sources:

| Network | Source | Files used |
|---|---|---|
| Beijing (12 stations, 2013–2017) | UCI Machine Learning Repository, "Beijing Multi-Site Air Quality" (doi:10.24432/C5RK5G) | `PRSA_Data_*.csv` |
| Seoul (25 stations, 2017–2019) | Kaggle, "Air Pollution in Seoul" | `Measurement_info.csv`, `Measurement_station_info.csv` |
| Delhi (6 stations, 2018–2019) | Mendeley Data, "Delhi Multi-Site Air-Quality Data Set" (doi:10.17632/bzhzr9b64v) | `*_Hourly.csv` |
| Ho Chi Minh City (6 stations, 2021–2022) | Mendeley Data, "The HealthyAir Dataset" (doi:10.17632/pk6tzrjks8.1) | `Air Quality Ho Chi Minh City.csv` |
| Slovenia (21 stations, 2024–2025) | Mendeley Data, Vrbančič, "Air quality dataset" V2 (doi:10.17632/p86hnykz3d.2) | `E*.csv` |
| Bengaluru, Hyderabad (6 stations each, 2018–2019) | Kaggle, "Air Quality Data in India (2015–2020)" (rohanrao), CPCB data | `station_hour.csv`, `stations.csv` |

`station_metadata.csv` lists coordinates and types for Beijing, Delhi and Ho Chi Minh City with their sources, `station_metadata_india.csv` the Indian stations and `station_metadata_slovenia.csv` the Slovenian stations (Seoul coordinates come with the Seoul data). Delhi and Indian coordinates follow the CPCB CAAQMS station list; Slovenian coordinates are from Table 3 of Vrbančič et al., *Electronics* 15(11), 2470 (2026), doi:10.3390/electronics15112470.

The Indian cities were selected with rules fixed before any model was run (`india_PROTOCOL.md`, applied by `india_select.py`); the predictions recorded beforehand are in `india_predictions.csv` (write time and SHA-256 hash in `india_predictions_written_at.txt`). These predictions were made under the earlier, non-strict version of the protocol.

### Folder layout expected by the batch scripts

Set `AIR_DATA` to a data folder laid out like this (the paths are those of our runs):

```
$AIR_DATA/bj/inner/PRSA_Data_20130301-20170228/PRSA_Data_*.csv
$AIR_DATA/seoul2/Measurement_info.csv
$AIR_DATA/seoul2/Measurement_station_info.csv
$AIR_DATA/delhi/bzhzr9b64v-1/*_Hourly.csv
$AIR_DATA/hcm/The HelthyAir Dataset Outdoor Air Quality in Ho Chi Minh City, Vietnam/Air Quality Ho Chi Minh City.csv
$AIR_DATA/slo/E*.csv
$AIR_DATA/india/sel/city_Bengaluru.csv, city_Hyderabad.csv      (written by india_select.py)
$AIR_DATA/meta/stations.csv          (= station_metadata.csv)
$AIR_DATA/meta/stations_india.csv    (= station_metadata_india.csv)
$AIR_DATA/meta/stations_slovenia.csv (= station_metadata_slovenia.csv)
```

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce

Run one job at a time: two LightGBM jobs in parallel on a small machine are many times slower. The two queue scripts skip finished parts (each part writes a `done` file), so they can be restarted.

```bash
export AIR_DATA=/path/to/data
# 1. Strict LOSO for all networks and variants (3 seeds), spatial-input runs, frozen-threshold runs
bash queue_strict.sh
# 2. Leave-group-out / leave-cluster-out with kriging, and the station-subsampling experiment
bash queue_phase.sh
# 2b. Learned models with spatial information (IDW/nearest/kriging inputs, coordinates, regression kriging)
bash queue_splearn.sh      # per-station csv files in results_splearn3/
python splearn_summary.py results_splearn3 results_tost/strict_rmse_per_station.csv results_tost/tost_holm.csv results_splearn_sum3
# 3. Merge the strict main runs into one folder (all tags' per_station_full.csv and network_info_full.json),
#    then summaries, bootstrap intervals and exact rank correlations
python analyze_full.py results_strict
# 4. Baselines, tests and analyses
python baselines_all.py <beijing> <hcmc_csv> <delhi> <seoul_info> <seoul_stations> <slovenia> <india_sel> \
       station_metadata.csv station_metadata_india.csv results_base_strict
python tost_holm.py strict/main results_group2 results_tost
python group_summary.py results_group2 results_strict/summary_full.csv results_group_strict
python subsample_strict_summary.py results_sub2 strict/main results_sub_strict
python station_level.py <data paths ...> results_strict5 strict/main results_base_strict results_station_strict
python exceedance.py results_practical_strict results_strict5/per_station_full.csv strict/main Beijing=strict/main/Beijing/pred_Beijing.parquet ...
python spatial_models_compare.py results_strict strict/sp results_base_strict results_sp_strict _spdyn
python stuck_sensitivity.py results_strict strict/stuck results_stuck_strict
python shap_analysis.py "<hcmc_csv>" <delhi> results_shap_strict
# 5. Figures and LaTeX tables
python figures_full_en.py results_strict figures
python fig_groupout.py results_group_strict/group_out_summary.csv figures/fig5_groupout.png
python fig_stations_v7.py results_sub_strict/sub_strict_station.csv results_strict/summary_full.csv figures/fig4_stations.png
python make_tables.py results_strict tables "<hcmc_csv>" <delhi>
python make_tables_v7.py results_strict results_base_strict results_group2 results_sp_strict results_tost results_sub_strict tables
```

`results_strict5` is `results_strict/per_station_full.csv` without the two Indian cities (`station_level.py` and `exceedance.py` read the Indian cities from `strict/main`). `merge_full.py` merges results run in several batches.

## Result files (strict protocol)

- `summary_full.csv`, `per_station_full.csv`, `network_info_full.json`, `season_full.csv`: seen and unseen RMSE, penalty and comparison with the network mean, 95 % station-bootstrap intervals; per station, model, setting and seed; heterogeneity and values masked by cleaning
- `spearman_networks.csv`: heterogeneity vs. penalty across networks, exact permutation p-values
- `baselines_all_per_station.csv`: mean, median, nearest and IDW baselines per station
- `group_out_<network>.csv`, `group_out_summary.csv`: one station, 20 %, 50 % and spatial clusters hidden; baselines including kriging (variogram parameters per group) and learned models
- `tost_holm.csv`, `strict_rmse_per_station.csv`: equivalence and difference tests against NetworkMedian and the best baseline (33 comparisons: two references in the four networks whose best baseline is distance-based, one where it is the median), Holm-adjusted; with the pooled-ratio robustness check
- `sub_strict_runs.csv`, `sub_strict_station.csv`, `sub_strict_summary.csv`, `sub_strict_mechanism.csv`: station-subsampling experiment (10 random subsets per size) and mechanism regressions
- `station_level_data.csv`, `station_level_results.csv`: station-level mixed-effects analysis
- `splearn_per_station.csv`, `splearn_summary.csv`: learned models given the baselines' spatial information (kriging/IDW/nearest inputs, coordinates, regression kriging) against the best baseline, Ridge, LightGBM and MLP (three seeds), Holm over 63 comparisons
- `per_station_spatial_inputs.csv`, `spatial_models_compare_spdyn.csv`: earlier run with IDW and nearest-station inputs only (three seeds, also MLP)
- `exceedance.csv`: detection of days above 35 µg/m³
- `stuck_sensitivity.csv`, `stuck_counts.csv`: frozen-sensor threshold of 12/24/48 hours
- `shap_cases.csv`: TreeSHAP case studies

## Note on the protocol change

An earlier version of this repository used a leave-one-station-out protocol that removed only the held-out station's rows; its readings still entered the training stations' network summaries. All results above use the strict version. `run_full.py` keeps both (`--strict` selects the strict one).
