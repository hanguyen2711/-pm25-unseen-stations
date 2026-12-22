#!/bin/bash
CODE="$(cd "$(dirname "$0")" && pwd)"
cd "${AIR_DATA:-.}"
while pgrep -f queue_strict.sh > /dev/null; do sleep 20; done
mkdir -p results_group2 results_sub2
for n in HCMC Delhi Bengaluru Hyderabad Slovenia Beijing Seoul; do f=results_group2/group_out_$n.csv; [ -f $f ] && continue
  python3 -I "$CODE"/group_out.py $n results_group2 10 > results_group2/$n.log 2>&1; done
python3 -I "$CODE"/subsample_strict.py Slovenia results_sub2 6,9,12,15 10 > results_sub2/Slovenia.log 2>&1
python3 -I "$CODE"/subsample_strict.py Seoul results_sub2 6,9,12,18 10 > results_sub2/Seoul.log 2>&1
python3 -I "$CODE"/subsample_strict.py Beijing results_sub2 6,9 10 > results_sub2/Beijing.log 2>&1
touch results_sub2/ALLDONE
