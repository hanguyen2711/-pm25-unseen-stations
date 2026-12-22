# Datasets / Dữ liệu

**Paper:** *Does an Air-Quality Model Work Where It Has Never Measured? Evaluating PM2.5 Virtual Sensors at Unseen Monitoring Stations*

> **Tóm tắt (VI):** Bài dùng 7 bộ dữ liệu công khai, đo PM2.5 theo giờ tại 82 trạm ở 7 mạng quan trắc. Bấm vào tên bộ dữ liệu trong bảng dưới để mở trang tải gốc.
>
> **Summary (EN):** The paper uses 7 public hourly PM2.5 datasets (82 stations, 7 monitoring networks). Click a dataset name below to open its original download page.

## Quick links

| # | Network | Stations | Period | Dataset (click to open) | DOI |
|---|---|---|---|---|---|
| 1 | Beijing, China | 12 | 2013–2017 | [UCI: Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501) | [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G) |
| 2 | Seoul, South Korea | 25 | 2017–2019 | [Kaggle: Air Pollution in Seoul](https://www.kaggle.com/datasets/bappekim/air-pollution-in-seoul) | – |
| 3 | Delhi, India | 6 | 2018–2019 | [Mendeley: Delhi Multi-Site Air-Quality Data Set](https://data.mendeley.com/datasets/bzhzr9b64v) | [10.17632/bzhzr9b64v](https://doi.org/10.17632/bzhzr9b64v) |
| 4 | Ho Chi Minh City, Vietnam | 6 | 2021–2022 | [Mendeley: The HealthyAir Dataset](https://doi.org/10.17632/pk6tzrjks8.1) | [10.17632/pk6tzrjks8.1](https://doi.org/10.17632/pk6tzrjks8.1) |
| 5 | Slovenia | 21 | 2024–2025 | [Mendeley: Air quality dataset (Vrbančič), V2](https://data.mendeley.com/datasets/p86hnykz3d) | [10.17632/p86hnykz3d.2](https://doi.org/10.17632/p86hnykz3d.2) |
| 6–7 | Bengaluru and Hyderabad, India | 6 + 6 | 2018–2019 | [Kaggle: Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) | – |

## How to download

- **UCI (1):** open the page and click *Download*; unzip `PRSA2017_Data_20130301-20170228.zip`.
- **Mendeley (3, 4, 5):** open the page and click *Download All*. No account needed.
- **Kaggle (2, 6–7):** sign in with a free Kaggle account, then click *Download*.

## Files used from each dataset

| # | Files | What we use |
|---|---|---|
| 1 | `PRSA_Data_*.csv` (one file per station) | PM2.5 and weather (temperature, pressure, dew point, rain, wind) |
| 2 | `Measurement_info.csv`, `Measurement_station_info.csv` | PM2.5 with instrument status, station coordinates |
| 3 | `*_Hourly.csv` | PM2.5 and weather |
| 4 | `Air Quality Ho Chi Minh City.csv` | PM2.5, temperature, humidity |
| 5 | `E403.csv` … `E804.csv` (one file per station) | PM2.5 and weather |
| 6–7 | `station_hour.csv`, `stations.csv` | PM2.5 of 12 stations (6 per city) selected with rules fixed before modelling |

## Station coordinates

The datasets of Beijing, Delhi, Ho Chi Minh City, Slovenia, Bengaluru and Hyderabad do not contain coordinates; we took them from these sources:

| Network | Source of coordinates |
|---|---|
| Seoul | Included in the Seoul dataset (`Measurement_station_info.csv`) |
| Beijing | Supplement of Foreback et al., *Atmospheric Chemistry and Physics* 22, 11089–11104 (2022), [doi:10.5194/acp-22-11089-2022](https://doi.org/10.5194/acp-22-11089-2022) |
| Ho Chi Minh City | Rakholia et al., *Data in Brief* 46, 108774 (2023), [doi:10.1016/j.dib.2022.108774](https://doi.org/10.1016/j.dib.2022.108774) |
| Delhi, Bengaluru, Hyderabad | Central Pollution Control Board, [list of CAAQMS stations (PDF)](https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf) |
| Slovenia | Table 3 of Vrbančič et al., *Electronics* 15(11), 2470 (2026), [doi:10.3390/electronics15112470](https://doi.org/10.3390/electronics15112470) |

## Notes

- Licences and terms of use are those on each source page. Datasets 3, 4 and 5 are published under CC BY 4.0.
- Cleaning, train/test split and all experiments are described in the paper.
- Sources accessed in December 2026.
