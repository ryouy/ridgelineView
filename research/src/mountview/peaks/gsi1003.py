"""GSI 'Nihon no omona sangaku hyoko (1003 zan)' loader.

Source: https://www.gsi.go.jp/kihonjohochousa/kihonjohochousa41139.html
CSV columns (CP932): 連番,索引番号,山名＜山頂名＞,山名よみ＜山頂名よみ＞,標高値(m),種別,都道府県,緯度,経度
Fields the source does not provide (name_en, mountain_range, mountain_area) stay None.
Never guessed or filled from other sources.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import requests

GSI1003_VERSION = "20260331"
GSI1003_URL = f"https://www.gsi.go.jp/KOKUJYOHO/MOUNTAIN/1003zan{GSI1003_VERSION}.csv"
SOURCE_NAME = "GSI 日本の主な山岳標高(1003山)"
_PAREN = re.compile(r"[（(]([^）)]*)[）)]")
_ANGLE = re.compile(r"＜([^＞]*)＞")


def fetch_gsi1003_csv(cache_dir="data/sources", url=GSI1003_URL, timeout=30) -> Path:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / Path(url).name
    if not path.exists():
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "MountViewAR-research/0.1"})
            r.raise_for_status()
            content = r.content
        except requests.exceptions.SSLError:
            # Some Python/OpenSSL builds fail the TLS handshake with www.gsi.go.jp (seen with OpenSSL 4.1).
            # Fall back to curl; certificate verification stays enabled.
            import subprocess
            content = subprocess.run(["curl", "-fsSL", "--max-time", str(timeout), url],
                                     check=True, capture_output=True).stdout
        if len(content) > 5_000_000 or b"," not in content[:200]:
            raise ValueError("unexpected CSV payload")
        path.write_bytes(content)
    return path


def _split_name(raw: str):
    """'富士山＜剣ヶ峯＞' -> (name_ja(full), group, peak, aliases from （）)."""
    aliases = [a.strip() for m in _PAREN.findall(raw) for a in re.split(r"[、,，]", m) if a.strip()]
    base = _PAREN.sub("", raw).strip()
    m = _ANGLE.search(base)
    peak = m.group(1) if m else None
    group = _ANGLE.sub("", base).strip() if m else None
    return base, group, peak, aliases


def parse_gsi1003(path, version=GSI1003_VERSION) -> list[dict]:
    text = Path(path).read_bytes().decode("cp932")
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        name_raw = r["山名＜山頂名＞"].strip()
        kana_raw = r["山名よみ＜山頂名よみ＞"].strip()
        name, group, peak, aliases = _split_name(name_raw)
        def num(k, cast):
            v = (r.get(k) or "").strip()
            try:
                return cast(v)
            except ValueError:
                return None
        rows.append({
            "id": f"gsi1003-{int(r['連番']):04d}",
            "name_ja": name, "name_kana": _PAREN.sub("", kana_raw).strip() or None, "name_en": None,
            "aliases": aliases, "group_name_ja": group, "peak_name_ja": peak,
            "latitude": num("緯度", float), "longitude": num("経度", float),
            "elevation_m": num("標高値(m)", float), "elevation_type": (r.get("種別") or "").strip() or None,
            "mountain_range": None, "mountain_area": None,
            "prefectures": [p for p in (r["都道府県"] or "").split() if p],
            "country_code": "JP", "source": SOURCE_NAME, "source_id": str(int(r["連番"])),
            "source_index_no": num("索引番号", int), "data_version": version,
            "updated_at": f"{version[:4]}-{version[4:6]}-{version[6:]}",
            "confidence": None,   # set by quality checks
        })
    return rows
