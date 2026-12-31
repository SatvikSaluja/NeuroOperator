from concurrent.futures import ThreadPoolExecutor
import json, subprocess
from pathlib import Path

p = Path("phase19/cache")


def get(a):
    i, v = a.split("/")
    url = f"https://api.dandiarchive.org/api/dandisets/{i}/versions/{v}/"
    for name, route in [("info", ""), ("assets", "assets/?page_size=1000")]:
        out = p / f"{i}-{name}.json"
        if not out.exists():
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "40", url + route, "-o", str(out)],
                check=True,
            )
        d = json.load(open(out))
        if name == "info":
            print(i, d.get("license"), d.get("description", "")[:145])
        else:
            print(
                i,
                len(d["results"]),
                len(set(x["path"].split("/")[0] for x in d["results"])),
                d["results"][0]["path"][:90],
                d["results"][0]["size"],
            )


list(
    ThreadPoolExecutor(3).map(
        get,
        [
            "000293/0.220708.1652",
            "001281/0.251110.1752",
            "001746/0.260825.0222",
            "001855/0.260713.1811",
            "001359/0.250401.1603",
            "000570/0.230706.1630",
            "000769/0.231221.2138",
        ],
    )
)
