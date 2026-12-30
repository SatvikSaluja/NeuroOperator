set -eo pipefail
until [[ -f phase16/cache/choices-hh-207.csv ]];do sleep 30;done
bash phase16/one.sh nonlinear
