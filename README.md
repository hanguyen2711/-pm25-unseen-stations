# Does an Air-Quality Model Work Where It Has Never Measured?

Code and result tables for the paper *"Does an Air-Quality Model Work Where It Has Never Measured? Evaluating PM2.5 Virtual Sensors at Unseen Monitoring Stations"*.

The code compares seen-station and leave-one-station-out (unseen-station) evaluation of PM2.5 virtual sensors on four public hourly monitoring networks (Seoul, Beijing, Delhi, Ho Chi Minh City), with a network-mean baseline, station-bootstrap confidence intervals, a frozen-sensor audit and TreeSHAP case studies.

## Data

The raw data are not included. Download them from the original sources and put them in a `data/` folder next to the scripts:

| Network | Source | Files used |
|---|---|---|
| Beijing (12 stations, 2013–2017) | UCI Machine Learning Repository, "Beijing Multi-Site Air Quality" | `PRSA_Data_*.csv` |
| Seoul (25 stations, 2017–2019) | Kaggle, "Air Pollution in Seoul" | `Measurement_info.csv`, `Measurement_station_info.csv` |
| Delhi (6 stations, 2018–2019) | Mendeley Data, "Delhi Multi-Site Air-Quality Data Set" (doi:10.17632/bzhzr9b64v) | `*_Hourly.csv` |
| Ho Chi Minh City (6 stations, 2021–2022) | Mendeley Data, "The HealthyAir Dataset" (doi:10.17632/pk6tzrjks8.1) | `Air Quality Ho Chi Minh City.csv` |

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce

```bash
# 1. Experiments (all networks, 3 seeds). Seoul was run with --mlp-cap 40000, the others with the default.
python run_full.py --beijing data/beijing --hcmc "data/hcmc/Air Quality Ho Chi Minh City.csv" \
    --delhi data/delhi --seoul-info data/seoul/Measurement_info.csv \
    --seoul-stations data/seoul/Measurement_station_info.csv --out results_full --seeds 42 43 44
# 2. Summaries, bootstrap intervals and rank correlations
python analyze_full.py results_full
# 3. SHAP case studies
python shap_analysis.py "data/hcmc/Air Quality Ho Chi Minh City.csv" data/delhi results_full/shap
# 4. Figures and LaTeX tables
python figures_full_en.py results_full figures
python make_tables.py results_full tables "data/hcmc/Air Quality Ho Chi Minh City.csv" data/delhi
```

`merge_full.py` merges results that were run in several batches (`--only` lets `run_full.py` run a subset of networks).

## Results

The result tables used in the paper are in the repository root:

- `summary_full.csv`: RMSE at seen and unseen stations, unseen-station penalty and comparison with the network mean, with 95% station-bootstrap intervals
- `per_station_full.csv`: metrics per station, model, setting and seed
- `network_info_full.json`: station counts and heterogeneity of each network
- `season_full.csv`: errors by season
- `shap_cases.csv`: TreeSHAP case studies

## Files

- `pilot.py`, `pilot4.py`: data loaders and feature construction (imported by the other scripts)
- `run_full.py`: frozen-sensor masking, models (NetworkMean, Ridge, LightGBM, MLP) and seen/unseen evaluation
- `analyze_full.py`: seed averaging, bootstrap intervals, rank correlation
- `shap_analysis.py`: TreeSHAP for selected stations
- `figures_full_en.py`, `make_tables.py`: figures and tables for the paper
