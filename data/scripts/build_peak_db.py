"""Build the peak database from GSI 1003 peaks -> data/peaks/{csv,json,sqlite} + quality report.

Run from the repo root:  python data/scripts/build_peak_db.py
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "src"))

from mountview.dem import DemSampler, TileStore                      # noqa: E402
from mountview.peaks import (GSI1003_URL, GSI1003_VERSION, check_validity, dem_check,   # noqa: E402
                             detect_homonyms, detect_near_duplicates, fetch_gsi1003_csv,
                             parse_gsi1003, write_csv, write_json, write_sqlite)

OUT = ROOT / "data" / "peaks"
OUT.mkdir(parents=True, exist_ok=True)

csv_path = fetch_gsi1003_csv(ROOT / "data" / "sources")
rows = parse_gsi1003(csv_path)
print("parsed", len(rows))

validity = check_validity(rows)
dups = detect_near_duplicates(rows, 200.0)
homs = detect_homonyms(rows)
t0 = time.time()
dem = dem_check(rows, DemSampler(TileStore(cache_dir=ROOT / "research" / ".cache" / "gsi")))
print(f"DEM check done in {time.time()-t0:.0f}s")

dup_ids = {d[k] for d in dups for k in ("a", "b")}
for r in rows:
    flags = list(validity[r["id"]])
    d = dem[r["id"]]
    flags += d["flags"]
    if r["id"] in dup_ids:
        flags.append("near_duplicate_candidate")
    r["quality_flags"] = flags
    r["dem_status"] = d["status"]
    hard = {"missing_coordinates", "outside_japan_box", "elevation_out_of_range", "missing_elevation"}
    if hard & set(flags) or d["status"] in ("mismatch", "no_dem"):
        r["confidence"] = "low"
    elif d["status"] == "warn" or "missing_kana" in flags or r["id"] in dup_ids:
        r["confidence"] = "medium"
    else:
        r["confidence"] = "high"

meta = {"source": "国土地理院 日本の主な山岳標高(1003山)", "source_url": GSI1003_URL, "data_version": GSI1003_VERSION,
        "license": "公共データ利用規約(PDL1.0)準拠・出典記載必要。加工して利用 (docs/DATA_LICENSES.md)",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "count": len(rows),
        "notes": "mountain_range/mountain_area/name_en are not provided by the source and are left null. "
                 "Source coordinates/elevations are never modified; DEM-based candidates are in dem_check.json."}
write_csv(rows, OUT / "peaks_gsi1003.csv")
write_json(rows, OUT / "peaks_gsi1003.json", meta)
write_sqlite(rows, OUT / "peaks_gsi1003.sqlite", meta)

report = {
    "meta": meta,
    "counts": {"rows": len(rows), "confidence": Counter(r["confidence"] for r in rows),
               "dem_status": Counter(d["status"] for d in dem.values()),
               "flags": Counter(f for r in rows for f in r["quality_flags"])},
    "near_duplicates": dups, "homonyms": homs,
}
(OUT / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=dict))
(OUT / "dem_check.json").write_text(json.dumps(dem, ensure_ascii=False, indent=1))
print(json.dumps(report["counts"], ensure_ascii=False, indent=1, default=dict))
print("near-duplicate pairs:", len(dups), " homonym groups:", len(homs), "(distinct places:", sum(h["distinct_places"] for h in homs), ")")
