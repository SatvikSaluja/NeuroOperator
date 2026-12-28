# Save all Linux sessions before invoking this manually.
$ErrorActionPreference = 'Stop'
$before = (wsl.exe -d Ubuntu -- cat /proc/sys/kernel/random/boot_id)
if ($LASTEXITCODE -ne 0) { throw 'Cannot read current boot ID' }
wsl.exe -d Ubuntu -- sync
if ($LASTEXITCODE -ne 0) { throw 'Sync failed' }
wsl.exe --shutdown
if ($LASTEXITCODE -ne 0) { throw 'Shutdown failed' }
Start-Sleep -Seconds 10
wsl.exe -d Ubuntu -u satvik -- bash /home/satvik/Neurooperator/phase14/recover-cpu.sh
if ($LASTEXITCODE -ne 0) { throw 'Recovery failed. Inspect systemd user logs.' }
wsl.exe -d Ubuntu -- bash -c 'test $(nproc) -eq 16'
if ($LASTEXITCODE -ne 0) { Write-Warning '16 CPUs were not detected' }
Start-Sleep -Seconds 210
wsl.exe -d Ubuntu -u satvik -- bash -c 'systemctl --user is-active fit14 neuro14-search; find /home/satvik/Neurooperator/phase14/cache/fit/jobs /home/satvik/Neurooperator/phase14/cache/long -name "*.pkl" -mmin -3 | wc -l'
