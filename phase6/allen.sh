#!/usr/bin/env bash
# Optional raw NWB transfer check. ML interpreter needs h5py.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
c=phase6/stress.json
d=phase6/stress-v1/data
mkdir -p "$d"
fetch_file(){
 if [[ ! -s "$d/$1" ]];then
 curl --fail --location --retry 2 --max-filesize 400000000 --max-time 120 "$2" -o "$d/$1.tmp"
 mv "$d/$1.tmp" "$d/$1"
 fi
}
fetch_file allen.json 'https://api.brain-map.org/api/v2/data/query.json?criteria=model::ApiCellTypesSpecimenDetail,rma::options%5Bnum_rows%24eq%27all%27%5D'
fetch_file allen.nwb 'https://api.brain-map.org/api/v2/well_known_file_download/664222041'
echo "53860bfe343b1d03421727b825f5910687d3be5ecb2864593299f6471aa17a96  $d/allen.nwb" | sha256sum -c -
PYTHONPATH="${H5PY_PATH:-}:$PYTHONPATH" "$ML" phase6/allen_test.py "$c" extract
"$SIM" phase6/allen_test.py "$c" sim
"$ML" phase6/allen_test.py "$c" score
