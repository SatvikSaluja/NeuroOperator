"""Fill the medium-step, event-aware numerical library, with no change to reference labels."""

import time
from common import LOG, lock, log, atomic
from hybrid import generate, guard
from plan import load
from targeted import grid_choice


def main():
    plan = load()
    choice = grid_choice()["20"]
    assert choice == "deliver3"
    stop = time.monotonic() + 2350
    extra = 0
    for split, l, h in [
        ("random", 0, 2048),
        ("train", 2048, 4096),
        ("train", 4096, 8192),
    ]:
        for i in range(l, h):
            if (i - l) % 32 == 0:
                guard(stop)
                atomic(
                    LOG / "extend.json",
                    dict(total=8192, added=extra, split=split, index=i),
                )
            extra += generate(plan, split, i, 20, choice)
        log("extend", split=split, begin=l, end=h, additional=extra)
        print(split, h, extra, flush=True)
    atomic(LOG / "extend.json", dict(complete=True, total=8192, added=extra))


if __name__ == "__main__":
    with lock("aux"):
        main()
