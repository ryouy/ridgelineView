import json
import numpy as np
import pytest
from synthetic import SyntheticStore, cone

from mountview.dem import DemSampler
from mountview.peaks import (parse_gsi1003, check_validity, detect_near_duplicates, detect_homonyms,
                             dem_check, write_sqlite, write_csv, write_json, PeakDB)

CSV = """連番,索引番号,山名＜山頂名＞,山名よみ＜山頂名よみ＞,標高値(m),種別,都道府県,緯度,経度
1,1,磐梯山,ばんだいさん,1816,三角点,福島県,37.600975,140.072248
2,2,富士山＜剣ヶ峯＞,ふじさん＜けんがみね＞,3776,測定点,山梨県 静岡県,35.360738,138.727373
3,3,城山（しろやま）,しろやま,100,三角点,東京都,35.0,139.0
4,4,城山,しろやま,120,標高点,福島県,37.0,140.0
5,5,飛び地,とびち,9999,標高点,北海道,10.0,140.0
"""


@pytest.fixture
def rows(tmp_path):
    p = tmp_path / "t.csv"
    p.write_bytes(CSV.encode("cp932"))
    return parse_gsi1003(p)


def test_parse_fields_and_no_guessing(rows):
    r = rows[1]
    assert r["name_ja"] == "富士山＜剣ヶ峯＞" and r["group_name_ja"] == "富士山" and r["peak_name_ja"] == "剣ヶ峯"
    assert r["prefectures"] == ["山梨県", "静岡県"] and r["elevation_m"] == 3776.0
    assert r["mountain_range"] is None and r["mountain_area"] is None and r["name_en"] is None
    assert rows[2]["aliases"] == ["しろやま"] and rows[2]["name_ja"] == "城山"


def test_validity_flags(rows):
    f = check_validity(rows)
    assert "outside_japan_box" in f["gsi1003-0005"] and "elevation_out_of_range" in f["gsi1003-0005"]
    assert f["gsi1003-0001"] == []


def test_homonyms_distinct_places(rows):
    h = detect_homonyms(rows)
    assert len(h) == 1 and h[0]["name_ja"] == "城山" and h[0]["distinct_places"] is True


def test_near_duplicates():
    a = dict(id="a", name_ja="X", latitude=36.0, longitude=138.0, elevation_m=1000.0)
    b = dict(id="b", name_ja="X", latitude=36.0005, longitude=138.0, elevation_m=1002.0)
    c = dict(id="c", name_ja="Y", latitude=36.5, longitude=138.0, elevation_m=900.0)
    d = detect_near_duplicates([a, b, c], 200.0)
    assert len(d) == 1 and d[0]["same_name"] is True and 50 < d[0]["distance_m"] < 60


def test_dem_check_with_synthetic_cone():
    lat, lon = 36.0, 138.0
    store = SyntheticStore(cone(lat, lon, 1500.0, 3000.0))
    s = DemSampler(store)
    ok = dict(id="ok", latitude=lat, longitude=lon, elevation_m=1500.0)
    off = dict(id="off", latitude=lat, longitude=lon, elevation_m=1800.0)     # nominal far above DEM
    res = dem_check([ok, off], s)
    assert res["ok"]["status"] == "ok"
    assert res["off"]["status"] == "mismatch" and "nominal_higher_than_dem" in res["off"]["flags"]


def test_dem_check_no_data_is_not_zero():
    store = SyntheticStore(lambda la, lo: np.zeros(la.shape), nodata_fn=lambda la, lo: np.ones(la.shape, bool))
    res = dem_check([dict(id="x", latitude=36.0, longitude=138.0, elevation_m=100.0)], DemSampler(store))
    assert res["x"]["status"] == "no_dem" and res["x"]["dem_at_point_m"] is None


def test_exports_and_spatial_search(rows, tmp_path):
    for r in rows:
        r["quality_flags"] = []
    write_csv(rows, tmp_path / "p.csv"); write_json(rows, tmp_path / "p.json", {"v": 1})
    write_sqlite(rows, tmp_path / "p.sqlite", {"v": 1})
    assert json.loads((tmp_path / "p.json").read_text())["peaks"][0]["id"] == "gsi1003-0001"
    db = PeakDB(tmp_path / "p.sqlite")
    assert db.count() == 5
    near = db.search_radius(37.5, 140.0, 20_000)
    assert [p["name_ja"] for p in near] == ["磐梯山"] and 12_500 < near[0]["distance_m"] < 13_500
    assert db.search_name("ばんだい")[0]["name_ja"] == "磐梯山"
    assert db.search_name("剣ヶ峯")[0]["id"] == "gsi1003-0002"
    assert db.search_radius(0, 0, 1000) == []
