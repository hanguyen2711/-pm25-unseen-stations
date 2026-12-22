# India test: protocol fixed before running any model

Written 2026-12-16, before computing any model result on these data.

## Data
Kaggle "Air Quality Data in India (2015-2020)" (rohanrao), files `station_hour.csv` and `stations.csv` (CPCB data).

## Selection rules
1. Delhi is excluded: it is already in the study through another dataset.
2. Window: 2018-01-01 00:00 to 2019-12-31 23:00 (before the 2020 COVID lockdown).
   Training period: 2018-01-01 to 2019-06-30. Test period: 2019-07-01 to 2019-12-31.
3. A station is included if PM2.5 is observed (after cleaning) in at least 60% of hours of the training period
   AND at least 60% of hours of the test period.
4. A city is included if it has at least 5 included stations.
5. Cleaning: negative PM2.5 set to missing; PM2.5 runs of an identical value for >= 24 observed hours set to
   missing (same rule as the main study).

## Models
Same as the main study: NetworkMean, Ridge, LightGBM, MLP (3 seeds; MLP cap 80,000 rows);
inputs = other stations' PM2.5 aggregates at the same hour + calendar terms; no weather (none in the data),
no spatial inputs. Seen vs. leave-one-station-out (unseen) evaluation.

## Predictions (computed from the station counts and heterogeneity only, written down before any model is run)
H1 (spread of levels): Ridge penalty predicted from a straight-line fit of Ridge penalty on CV of station means
   over the four ORIGINAL networks (Seoul, Beijing, Delhi, HCMC).
H2 (number of stations, post-hoc hypothesis from the main study): Ridge penalty predicted from a straight-line
   fit of Ridge penalty on log(number of stations) over the FIVE networks.
H3 (main result): at unseen stations no learned model is clearly better than NetworkMean
   (95% station-bootstrap interval of the mean per-station ratio does not lie entirely below 0).

Each prediction is recorded per city in predictions.csv before the models run. All selected cities are reported,
whatever the outcome.
