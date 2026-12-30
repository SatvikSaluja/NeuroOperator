set -eo pipefail
until [[ $(grep -c '"donor":' phase16/sources.json) == 64 ]];do sleep 30;done
bash phase16/one.sh mouse
