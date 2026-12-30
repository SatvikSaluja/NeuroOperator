set -eo pipefail
source env.sh
for j in $(seq 1 600);do
 timeout 180 bash phase16/network.sh pull || echo retry
 n=$(find phase16/cache -name 'hnn-*.npz'|wc -l)
 echo "$n /384"
 if [[ $n == 384 ]];then
    "$SIM" phase16/library_check.py all
    "$SIM" phase16/ceiling.py hnn
    exit
 fi
 sleep 600
done
