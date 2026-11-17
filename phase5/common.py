"""Shared bounded-run and atomic storage utilities. Execute from the repository root."""

import fcntl
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

ROOT = Path("phase5")
STORE = ROOT / "store" / "v1"
LOG = ROOT / "logs"
MODELS = ROOT / "models"
for d in (STORE, LOG, MODELS):
    d.mkdir(parents=True, exist_ok=True)
CAP = json.loads((ROOT / "RESOURCE_BUDGET.json").read_text())


def atomic(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def log(kind, **data):
    with (LOG / "EXPERIMENT_LEDGER.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(utc=time.strftime("%FT%TZ", time.gmtime()), kind=kind, **data),
                allow_nan=False,
            )
            + "\n"
        )


@contextmanager
def lock(key):
    with (LOG / (key + ".lock")).open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(key + " already running")
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
        yield


def mains(battery, sysfs=Path("/sys/class/power_supply")):
    """psutil may miss AC1 and report an unknown state on a full WSL battery."""
    if battery is None:
        return True
    try:
        online = [
            (p / "online").read_text().strip()
            for p in sysfs.glob("*")
            if (p / "type").read_text().strip() == "Mains"
        ]
        if online:
            return "1" in online
    except OSError:
        pass
    return battery.power_plugged is True


def resources():
    b = psutil.sensors_battery()
    t = [
        s.current
        for name, sensors in psutil.sensors_temperatures().items()
        if name in ("coretemp", "k10temp", "cpu_thermal")
        for s in sensors
        if s.current is not None
    ]
    ram = psutil.virtual_memory().available / 2**30
    disk = shutil.disk_usage(ROOT).free / 2**30
    temp = max(t, default=None)
    ac = mains(b)
    workers = min(CAP["max_workers"], max(1, len(os.sched_getaffinity(0)) - 2))
    busy = psutil.cpu_percent()
    if busy > 90:
        workers = max(1, workers - 2)
    elif busy > 76:
        workers = max(1, workers - 1)
    if temp and temp > 80:
        workers = min(workers, 2)
    if (
        not ac
        and not CAP["resume_on_battery"]
        or ram < CAP["min_free_gib"]
        or disk < CAP["disk_reserve_gib"]
        or (temp and temp >= CAP["stop_temp_c"])
    ):
        workers = 0
    return {
        "workers": workers,
        "temp": temp,
        "ac": ac,
        "freeGB": round(ram, 1),
        "diskGB": round(disk, 1),
        "cpu": busy,
    }


def path(split, i, n, variant="base"):
    return STORE / split / f"{i:05d}-{n}-{variant}.npz"
