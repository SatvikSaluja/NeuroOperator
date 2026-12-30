set -eo pipefail
# Release the four training cores only to these queued Phase 15 workloads.
while systemctl --user is-active --quiet train15;do sleep 30;done
for unit in policydata15 policies15 optimizer15 data15 predict15 finalize15 adapt15;do
  path=$(systemctl --user show "$unit" -p ControlGroup --value || true)
  if [[ $path == */$unit.service ]];then
    for file in /proc/[0-9]*/cgroup;do
      if grep -qsF "$path" "$file";then
        pid=${file#/proc/}; pid=${pid%/cgroup}
        taskset -apc 8-15 "$pid" || true
      fi
    done
  fi
done
