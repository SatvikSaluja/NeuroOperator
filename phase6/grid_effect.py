from grid import make, root, sys

for i in range(120, 128):
    for n in [40, 320]:
        for v in ["swap", "Eplus", "Eminus", "Iplus", "Iminus"]:
            if (root.parent / "STOP").exists():
                raise SystemExit(1)
            make(i, n, sys.argv[1], v)
        print(i, n, flush=True)
