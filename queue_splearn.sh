#!/bin/bash
CODE="$(cd "$(dirname "$0")" && pwd)"
cd "${AIR_DATA:-.}"
for n in Delhi Bengaluru Hyderabad Beijing Slovenia Seoul; do python3 -I "$CODE"/spatial_learned.py $n results_splearn3 > results_splearn3/$n.log 2>&1; done
touch results_splearn3/ALLDONE
