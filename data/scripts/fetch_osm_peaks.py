"""Fetch OpenStreetMap natural=peak nodes for ONE bounding box (supplementary source, ODbL).

OSM data is kept SEPARATE from the GSI-derived tables (different licence: ODbL, attribution + share-alike
for derived databases). It is never merged into peaks_gsi1003.*.  The public Overpass endpoint is meant for
light use: one query, exponential backoff, results cached on disk.

Usage: python data/scripts/fetch_osm_peaks.py LAT_MIN LON_MIN LAT_MAX LON_MAX
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sources" / "osm"
OUT.mkdir(parents=True, exist_ok=True)

def main(argv):
    la0, lo0, la1, lo1 = (float(v) for v in argv)
    path = OUT / f"peaks_{la0}_{lo0}_{la1}_{lo1}.json"
    if path.exists():
        print("cached:", path); return
    q = f'[out:json][timeout:60];node["natural"="peak"]["name"]({la0},{lo0},{la1},{lo1});out body;'
    delay = 10
    for attempt in range(4):
        r = subprocess.run(["curl", "-sS", "-m", "90", "-A", "MountViewAR-research/0.1", "--data-urlencode",
                            f"data={q}", "https://overpass-api.de/api/interpreter"], capture_output=True)
        try:
            d = json.loads(r.stdout)
            d["_meta"] = {"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "license": "ODbL 1.0, © OpenStreetMap contributors", "query": q}
            path.write_text(json.dumps(d, ensure_ascii=False))
            print("saved", path, len(d.get("elements", [])), "elements"); return
        except json.JSONDecodeError:
            print(f"attempt {attempt+1} failed (server busy?); retry in {delay}s"); time.sleep(delay); delay *= 2
    sys.exit("giving up; try again later")

if __name__ == "__main__":
    main(sys.argv[1:])
