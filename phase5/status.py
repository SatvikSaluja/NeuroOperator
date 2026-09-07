"""No lockbox observations are read. Compact, liveness-checked queue status."""

import fcntl
import json
import time

from common import LOG, ROOT


def show():
    for key, name in [("sim", "simulation"), ("train", "training")]:
        p = LOG / (name + ".json")
        active = False
        with (LOG / (key + ".lock")).open("a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
        if not p.exists():
            print(key, "no status")
            continue
        d = json.loads(p.read_text())
        msg = " ".join(
            f"{k}={d[k]}"
            for k in (
                "pid",
                "reason",
                "done",
                "pending",
                "failed",
                "workers",
                "cpu",
                "freeGB",
                "completed",
                "name",
                "step",
                "target",
                "rel",
            )
            if k in d
        )
        print(
            key,
            "ACTIVE" if active else "INACTIVE",
            msg,
            "age",
            round(time.time() - d["updated"]),
            "s",
        )
        if active and d.get("elapsed") and d["attempted"] > 0:
            print(
                "sim/s {:.2f} remaining estimate {:.1f} min".format(
                    d["attempted"] / d["elapsed"],
                    d["pending"] * d["elapsed"] / d["attempted"] / 60,
                )
            )
    if (LOG / "BEST_MODELS.json").exists():
        for k, r in json.loads((LOG / "BEST_MODELS.json").read_text()).items():
            print(
                f"validation {k}/ms {r['name']} {r['rep']} {r['arch']} error {r['rel']:.5f}, power {r['power']:.4f}"
            )
    if (LOG / "registry.json").exists():
        print(
            "failed trials",
            [
                k
                for k, r in json.loads((LOG / "registry.json").read_text()).items()
                if r.get("failed")
            ],
        )
    if (ROOT / "STOP").exists():
        print("STOP marker present")


if __name__ == "__main__":
    show()
