set -eo pipefail
mkdir -p phase16/cache
exec 9>phase16/cache/lock
flock -n 9
source env.sh
if [[ $1 != 0 ]];then SIM=env/bin/python;fi
seq "$1" $(($1+$2-1))|xargs -P"$2" -I@ "$SIM" phase16/library.py hnn @ 20 384
