"""CSV / JSON / SQLite (R-tree) export and spatial search for the peak table."""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import numpy as np

from ..geodesy import geodesic_inverse

_COLS = ["id", "name_ja", "name_kana", "name_en", "aliases", "group_name_ja", "peak_name_ja", "latitude",
         "longitude", "elevation_m", "elevation_type", "mountain_range", "mountain_area", "prefectures",
         "country_code", "source", "source_id", "data_version", "updated_at", "confidence", "quality_flags"]


def _flat(r):
    d = {c: r.get(c) for c in _COLS}
    for k in ("aliases", "prefectures", "quality_flags"):
        d[k] = json.dumps(d[k], ensure_ascii=False) if d[k] is not None else None
    return d


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(_flat(r))


def write_json(rows, path, meta=None):
    Path(path).write_text(json.dumps({"meta": meta or {}, "peaks": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def write_sqlite(rows, path, meta=None):
    p = Path(path)
    p.unlink(missing_ok=True)
    con = sqlite3.connect(p)
    cols = ", ".join(f"{c} TEXT" if c not in ("latitude", "longitude", "elevation_m") else f"{c} REAL" for c in _COLS if c != "id")
    con.execute(f"CREATE TABLE peaks (id TEXT PRIMARY KEY, {cols})")
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE VIRTUAL TABLE peaks_rtree USING rtree(rid, min_lat, max_lat, min_lon, max_lon)")
    for i, r in enumerate(rows, 1):
        f = _flat(r)
        con.execute(f"INSERT INTO peaks ({', '.join(f)}) VALUES ({', '.join('?' * len(f))})", list(f.values()))
        con.execute("INSERT INTO peaks_rtree VALUES (?,?,?,?,?)", (i, f["latitude"], f["latitude"], f["longitude"], f["longitude"]))
    for k, v in (meta or {}).items():
        con.execute("INSERT INTO meta VALUES (?,?)", (k, json.dumps(v, ensure_ascii=False)))
    con.execute("CREATE INDEX idx_name ON peaks(name_ja)")
    con.commit()
    con.close()


class PeakDB:
    """Read-only access to the SQLite export with R-tree spatial search."""

    def __init__(self, path):
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.con.row_factory = sqlite3.Row

    def _rows(self, sql, args=()):
        out = []
        for r in self.con.execute(sql, args):
            d = dict(r)
            for k in ("aliases", "prefectures", "quality_flags"):
                if d.get(k):
                    d[k] = json.loads(d[k])
            out.append(d)
        return out

    def search_bbox(self, lat_min, lat_max, lon_min, lon_max):
        return self._rows("""SELECT p.* FROM peaks_rtree r JOIN peaks p ON p.rowid = r.rid
                             WHERE r.min_lat >= ? AND r.max_lat <= ? AND r.min_lon >= ? AND r.max_lon <= ?""",
                          (lat_min, lat_max, lon_min, lon_max))

    def search_radius(self, lat, lon, radius_m):
        dlat = radius_m / 111_000.0
        dlon = dlat / max(np.cos(np.radians(lat)), 0.05)
        cand = self.search_bbox(lat - dlat, lat + dlat, lon - dlon, lon + dlon)
        out = []
        for c in cand:
            az, d = geodesic_inverse(lat, lon, c["latitude"], c["longitude"])
            if d <= radius_m:
                out.append({**c, "distance_m": float(d), "azimuth_deg": float(az)})
        return sorted(out, key=lambda x: x["distance_m"])

    def search_name(self, q, limit=50):
        like = f"%{q}%"
        return self._rows("SELECT * FROM peaks WHERE name_ja LIKE ? OR name_kana LIKE ? OR aliases LIKE ? LIMIT ?",
                          (like, like, like, limit))

    def count(self):
        return self.con.execute("SELECT COUNT(*) FROM peaks").fetchone()[0]
