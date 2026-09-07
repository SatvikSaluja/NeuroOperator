"""One-shot, time-limited local child. No service, scheduler or relaunch loop."""

import fcntl
import os
import subprocess
import sys
import time

from common import CAP, LOG, lock


def start(key, python, script, hours):
    with (LOG / (key + ".lock")).open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            print(key, "already running, pid", f.read().strip())
            return
        fcntl.flock(f, fcntl.LOCK_UN)
        with (LOG / f"{key}.log").open("ab") as out:
            child = subprocess.Popen(
                [
                    "timeout",
                    "-k",
                    "45s",
                    str(int(hours * 3600 + 420)),
                    python,
                    "-u",
                    "phase5/" + script,
                ],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
            )
        print(key, "timeout wrapper", child.pid, flush=True)
        for _ in range(60):
            if child.poll() is not None:
                if child.returncode:
                    raise RuntimeError(key + " failed, see logs")
                return
            time.sleep(0.2)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.seek(0)
                print(key, "python pid", f.read().strip())
                return
            fcntl.flock(f, fcntl.LOCK_UN)
        raise RuntimeError("check start via logs")


if __name__ == "__main__":
    with lock("launch"):
        if sys.argv[1] in ("sim", "all"):
            start("sim", os.environ["SIM"], "simulate5.py", CAP["simulation_hours"])
        if sys.argv[1] in ("train", "all"):
            start("train", os.environ["ML"], "search.py", CAP["training_hours"])
