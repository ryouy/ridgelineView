"""Generate notebooks 01-03 from source so they stay reviewable as plain Python.

Usage (from research/):  python notebooks/_build.py [--execute]
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

SETUP = '''\
# --- environment setup (works locally and in a fresh Colab runtime) ---
import os, sys, subprocess
from pathlib import Path

REPO_URL = "https://github.com/ryouy/ridgelineView.git"

def _find_src():
    p = Path.cwd().resolve()
    for q in [p, *p.parents]:
        if (q / "research" / "src" / "mountview").exists(): return q / "research" / "src"
        if (q / "src" / "mountview").exists(): return q / "src"
    return None

if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "pyproj", "geographiclib", "plotly"], check=True)
    if _find_src() is None:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/ridgelineView"], check=True)
        os.chdir("/content/ridgelineView/research/notebooks")
SRC = _find_src()
assert SRC is not None, "mountview package not found; set REPO_URL above"
sys.path.insert(0, str(SRC))
CACHE_DIR = str(Path.cwd() / ".cache_gsi") if "google.colab" in sys.modules else str(SRC.parent / ".cache" / "gsi")
RESULTS_DIR = str(SRC.parent / "results")
print("mountview source:", SRC)
'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    n.cells = cells
    return n


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def nb01():
    return nb([
        md("""# 01. 標高データの取得 (DEM acquisition)

## 1. 実験目的
国土地理院の標高タイル (PNG) を取得し、RGB→標高を復元、タイル座標⇄緯度経度を相互変換し、複数タイルを接続して欠損を処理、2D/3Dで可視化する。
`dem_png` (z≤14, 約10m) と `dem5a_png` (z15, 約5m, 範囲限定) を比較する。

## 2. 理論・計算方法
* XYZタイル: Web Mercator, 256px, x=東, y=南。
* PNG→標高: `n = R·2¹⁶ + G·2⁸ + B`; `n<2²³: h=0.01n`, `n=2²³: 無効`, `n>2²³: h=0.01(n-2²⁴)`。
* 無効値は **NaN** とし、0 mとして扱わない。
* 出典: 国土地理院 標高タイル (https://maps.gsi.go.jp/development/demtile.html)。利用規約・出典表記は `docs/DATA_LICENSES.md` を参照。"""),
        md("## 3. ライブラリのインストール / セットアップ"),
        code(SETUP),
        md("## 4. 実験パラメータ"),
        code('''\
LAT, LON = 37.4877, 139.9299      # 会津若松 (鶴ヶ城付近)
HALF_SPAN_DEG = 0.06              # 取得範囲 (± 度)
ZOOM_10M, ZOOM_5M = 14, 15
'''),
        md("## 5. データの取得"),
        code('''\
import time, numpy as np
from mountview.dem import TileStore
from mountview.dem.mosaic import mosaic_bbox

store = TileStore(cache_dir=CACHE_DIR)
bbox = (LON - HALF_SPAN_DEG, LAT - HALF_SPAN_DEG, LON + HALF_SPAN_DEG, LAT + HALF_SPAN_DEG)
runs = {}
for name, ds, z in [("dem_png z14 (~10m)", "dem_png", ZOOM_10M), ("dem5a_png z15 (~5m)", "dem5a_png", ZOOM_5M)]:
    s0 = store.stats.bytes_downloaded; t0 = time.perf_counter()
    m = mosaic_bbox(store, ds, z, *bbox)
    runs[name] = dict(m=m, seconds=time.perf_counter() - t0, bytes=store.stats.bytes_downloaded - s0)
    print(f"{name}: tiles={len(m['tiles'])} missing_tiles={len(m['missing_tiles'])} "
          f"shape={m['elev'].shape} {runs[name]['seconds']:.2f}s {runs[name]['bytes']/1e6:.2f}MB downloaded (0 if cached)")
'''),
        md("## 6. 計算処理 — 欠損・統計"),
        code('''\
import pandas as pd
rows = []
for name, r in runs.items():
    e = r["m"]["elev"]
    rows.append(dict(dataset=name, pixels=e.size, nan_fraction=float(np.isnan(e).mean()),
                     min_m=float(np.nanmin(e)) if np.isfinite(e).any() else None,
                     max_m=float(np.nanmax(e)) if np.isfinite(e).any() else None,
                     missing_tiles=len(r["m"]["missing_tiles"]), seconds=round(r["seconds"], 2),
                     MB=round(r["bytes"]/1e6, 2)))
pd.DataFrame(rows)
'''),
        md("## 7. 結果の可視化"),
        code('''\
import matplotlib.pyplot as plt
from mountview.dem.tiles import meters_per_pixel
from mountview.rendering.plots import hillshade

fig, axes = plt.subplots(2, 2, figsize=(13, 11))
for col, (name, r) in enumerate(runs.items()):
    m = r["m"]; e = m["elev"]; z = m["zoom"]
    ext = [m["lon_nw"], m["lon_se"], m["lat_se"], m["lat_nw"]]
    im = axes[0, col].imshow(e, extent=ext, cmap="terrain"); axes[0, col].set_title(f"Elevation — {name}")
    plt.colorbar(im, ax=axes[0, col], shrink=0.7, label="m")
    mpp = meters_per_pixel(LAT, z)
    axes[1, col].imshow(hillshade(e, mpp, mpp), extent=ext, cmap="gray"); axes[1, col].set_title("Hillshade (NaN=blank)")
    axes[1, col].plot(LON, LAT, "r+", ms=14)
plt.tight_layout(); plt.show()
'''),
        code('''\
import plotly.graph_objects as go
m = runs["dem_png z14 (~10m)"]["m"]; e = m["elev"]
step = max(1, e.shape[0] // 200)
sub = e[::step, ::step]
fig = go.Figure(go.Surface(z=sub, colorscale="earth", cmin=np.nanmin(sub), cmax=np.nanmax(sub)))
fig.update_layout(title="3D terrain (dem_png z14, vertical exaggeration 1x)", height=650,
                  scene=dict(aspectmode="data", zaxis_title="m"))
fig.show()
'''),
        md("## 8. 評価 — 10m と 5m の差"),
        code('''\
# 共通の緯度経度グリッド (約7.6m間隔) 上で dem_png(z14) と dem5a_png(z15) を同じ点でサンプルして比較
from mountview.dem import DemSampler
smp = DemSampler(store)
g_lon, g_lat = np.meshgrid(np.linspace(LON - 0.04, LON + 0.04, 900), np.linspace(LAT - 0.04, LAT + 0.04, 900))
h10 = smp.sample_dataset("dem_png", 14, g_lon, g_lat)
h5 = smp.sample_dataset("dem5a_png", 15, g_lon, g_lat)
d = h5 - h10
ok = np.isfinite(d)
print(f"points with both valid: {ok.mean():.1%}   (5m NaN: {np.isnan(h5).mean():.1%}, 10m NaN: {np.isnan(h10).mean():.1%})")
print(f"5m - 10m: mean {np.nanmean(d):+.3f} m, RMSE {np.sqrt(np.nanmean(d**2)):.3f} m, P95|d| {np.nanpercentile(np.abs(d), 95):.3f} m, max|d| {np.nanmax(np.abs(d)):.2f} m")
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(d, vmin=-5, vmax=5, cmap="RdBu_r", extent=[LON-.04, LON+.04, LAT-.04, LAT+.04])
plt.colorbar(im, label="5m - 10m [m]"); ax.set_title("DEM difference (NaN = blank)"); plt.show()
'''),
        code('''\
from mountview.experiment import save_run
path, rec = save_run("01_dem_acquisition", dict(lat=LAT, lon=LON, half_span_deg=HALF_SPAN_DEG),
                     dict(fetch=store.stats.as_dict(), runs={k: dict(seconds=v["seconds"], bytes=v["bytes"]) for k, v in runs.items()}),
                     out_dir=RESULTS_DIR)
print("saved", path)
'''),
        md("""## 9. 考察
* 無効値は NaN で保持し、可視化では空白として表示される（0 m にしない）。
* `dem5a_png` は提供範囲が限定されるため、未提供タイルは `dem_png` へフォールバックする設計（`DemSampler`）。
* 5m と 10m の差の統計は上の表を参照（実行結果に依存）。

## 10. 次の課題
* DEM1A (約1m) の配信形式・利用条件の確認。
* 標高基準（ジオイド高）の扱いを 02 で検証。"""),
    ])


def nb02():
    return nb([
        md("""# 02. 測地座標変換 (Geodesy & coordinates)

## 1. 実験目的
緯度経度→ECEF→ENU、方位角・仰角・測地距離を実装し、GeographicLib/PyProjとの誤差、平面近似・球体との差、標高基準の違いを確認する。

## 2. 理論・計算方法
* WGS84楕円体 (a=6378137, 1/f=298.257223563)。
* ENU: 観測点原点, E/N/U。方位角は真北から時計回り、仰角は観測点の局所水平面から。
* 曲率沈み込み近似: Δh ≈ d²/(2R)。ECEF変換では暗黙に含まれるため**重複適用しない**。
* 注意: GSI標高は標高(ジオイド基準)。本実装は楕円体高との差(日本で約+35〜45m)を適用せず、観測点と地形に同一の基準を使うことで一次近似的に相殺する。"""),
        md("## 3. セットアップ"), code(SETUP),
        md("## 4. 実験パラメータ"),
        code('''\
OBS = (37.4877, 139.9299, 221.0)       # lat, lon, height [m]
TARGETS = {                              # 検証用の方位・距離 (観測点から測地線上に生成)
    "1km": (45.0, 1_000.0), "10km": (90.0, 10_000.0), "50km": (200.0, 50_000.0), "150km": (300.0, 150_000.0),
}
'''),
        md("## 5/6. 計算処理 — GeographicLibとの比較"),
        code('''\
import numpy as np, pandas as pd
from geographiclib.geodesic import Geodesic
from mountview.geodesy import (geodesic_direct, geodesic_inverse, geodetic_to_ecef, ecef_to_geodetic,
                               geodetic_to_enu, enu_to_az_el_range, MEAN_EARTH_RADIUS)

lat0, lon0, h0 = OBS
rows = []
for name, (az, d) in TARGETS.items():
    g = Geodesic.WGS84.Direct(lat0, lon0, az, d)               # 独立実装 (GeographicLib)
    lat2, lon2 = (float(v) for v in geodesic_direct(lat0, lon0, az, d))
    err_dir_m = float(geodesic_inverse(g["lat2"], g["lon2"], lat2, lon2)[1])
    x, y, z = geodetic_to_ecef(lat2, lon2, 500.0)
    la3, lo3, h3 = ecef_to_geodetic(x, y, z)
    e, n, u = geodetic_to_enu(lat2, lon2, 500.0, lat0, lon0, h0)
    az_enu, el_enu, rng = enu_to_az_el_range(e, n, u)
    gi = Geodesic.WGS84.Inverse(lat0, lon0, lat2, lon2)
    # 平面近似 (局所接平面で東西/南北を単純に距離換算) との差
    de = np.radians(lon2 - lon0) * 6378137 * np.cos(np.radians(lat0)); dn = np.radians(lat2 - lat0) * 6378137
    az_flat = np.degrees(np.arctan2(de, dn)) % 360
    drop = d**2 / (2 * MEAN_EARTH_RADIUS)
    rows.append(dict(case=name, direct_vs_geographiclib_m=err_dir_m,
                     ecef_roundtrip_h_err_m=float(h3 - 500.0),
                     az_enu_minus_geodesic_deg=float(((az_enu - gi["azi1"] + 180) % 360) - 180),
                     az_flat_minus_geodesic_deg=float(((az_flat - gi["azi1"] + 180) % 360) - 180),
                     el_enu_deg=float(el_enu), curvature_drop_m_d2_2R=drop,
                     el_if_no_curvature_deg=float(np.degrees(np.arctan2(500.0 - h0, d)))))
df = pd.DataFrame(rows).set_index("case"); df
'''),
        md("## 7. 結果の可視化 — 曲率の影響"),
        code('''\
import matplotlib.pyplot as plt
d = np.linspace(100, 300_000, 400)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(d/1000, d**2/(2*MEAN_EARTH_RADIUS)); ax[0].set_xlabel("distance [km]"); ax[0].set_ylabel("drop d²/2R [m]"); ax[0].grid(alpha=.3)
# 同一高さ(0m)の地点が ENU でどれだけ沈んで見えるか (ECEF) vs 近似
us = []
for dd in d:
    la, lo = geodesic_direct(0.0, 0.0, 90.0, dd)
    _, _, u = geodetic_to_enu(float(la), float(lo), 0.0, 0.0, 0.0, 0.0); us.append(-u)
ax[1].plot(d/1000, np.array(us) - d**2/(2*6378137.0)); ax[1].set_title("ECEF drop minus d^2/2R [m]: approximation error"); ax[1].set_xlabel("distance [km]"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
'''),
        md("## 8. 評価"),
        code('''\
tol = dict(direct_vs_geographiclib_m=1e-3, ecef_roundtrip_h_err_m=1e-6, az_enu_minus_geodesic_deg=0.05)
for k, t in tol.items():
    print(f"{k}: max |err| = {df[k].abs().max():.3g}  (許容 {t})  ->", "OK" if df[k].abs().max() <= t else "NG")
print("平面近似の方位誤差 (deg):", df["az_flat_minus_geodesic_deg"].round(4).to_dict())
'''),
        code('''\
from mountview.experiment import save_run
path, _ = save_run("02_geodesy_and_coordinates", dict(observer=OBS, targets=TARGETS),
                   dict(), metrics=df.to_dict(), out_dir=RESULTS_DIR); print("saved", path)
'''),
        md("""## 9. 考察
* 球体/平面近似との方位差・曲率沈み込みは距離とともに増大する（上表・グラフ）。ECEF→ENU経路では曲率が暗黙に含まれる。
* ジオイド高は未適用（既知の近似）。影響の定量化は 10 / 実写検証で行う。

## 10. 次の課題
* ジオイドモデル(GSIGEO2011)適用の要否を実測で評価。
* JGD2011とWGS84の差（数cm〜）は無視可能か確認。"""),
    ])


def nb03():
    return nb([
        md("""# 03. 360度パノラマ生成 (Panorama generation)

## 1. 実験目的
観測地点の緯度経度を指定するだけで、実DEMから全方位の山岳稜線 (方位ごとの最大仰角) を生成する。描画距離・観測高度・解像度・曲率・屈折を変更できることを確認する。

## 2. 理論・計算方法
各方位で測地線に沿って距離帯別(LOD)にDEMをサンプルし、地形点をECEF→ENUへ変換して `el = atan2(Up, √(E²+N²))` の最大値を取る (`mountview.terrain.compute_panorama`)。
* 曲率: `ecef`（楕円体を正確に扱う）/ `none`（平面）。屈折は有効地球半径近似 (`k`)。
* 欠損DEMは**無視**し、方位ごとの欠損率を出力。全欠損の方位は NaN（海方向など）。
* 制限: 点サンプリングのため、粗いLODでは細い山頂を取りこぼす可能性がある。"""),
        md("## 3. セットアップ"), code(SETUP),
        md("## 4. 実験パラメータ（ここだけ変更すれば再実行できます）"),
        code('''\
LAT, LON = 37.4877, 139.9299       # 観測地点: 会津若松 (鶴ヶ城付近)
OBSERVER_GROUND_M = None           # None -> DEMから取得
CAMERA_HEIGHT_M = 1.5              # 地面からカメラまで
MAX_DISTANCE_M = 80_000            # 最大描画距離
AZ_STEP_DEG = 0.1                  # 方位角分解能 (0.1 / 0.05 / 0.02)
ZOOM_OFFSET = 0                    # 地形解像度: -1 で1段階粗く(距離帯ごとのzoom-1), +1で細かく(<=15)
CURVATURE = "ecef"                 # "ecef" or "none"
REFRACTION_K = 0.0                 # 0 = なし, 0.13 = 標準的な屈折係数
USE_5M_NEAR = False                # 近距離帯でdem5a (z15) を試す
'''),
        md("## 5/6. データ取得と計算"),
        code('''\
import numpy as np, time
from mountview.dem import TileStore
from mountview.terrain import PanoramaParams, compute_panorama

store = TileStore(cache_dir=CACHE_DIR)
params = PanoramaParams(LAT, LON, camera_height_m=CAMERA_HEIGHT_M, observer_ground_m=OBSERVER_GROUND_M,
                        max_distance_m=MAX_DISTANCE_M, az_step_deg=AZ_STEP_DEG, zoom_offset=ZOOM_OFFSET,
                        curvature=CURVATURE, refraction_k=REFRACTION_K, use_5m_near=USE_5M_NEAR)
res = compute_panorama(params, store, progress=lambda i, n, d: print(f"  band {i}/{n} done (to {d/1000:.0f} km)"))
print("observer ground:", round(res.observer_ground_m, 1), "m; eye:", round(res.observer_height_m, 1), "m")
print("stats:", res.stats)
print(f"azimuths with NO DEM data: {res.stats['azimuths_without_data']} / {res.stats['n_azimuth']}; "
      f"mean missing sample fraction: {res.stats['mean_missing_fraction']:.2%}")
'''),
        md("## 7. 結果の可視化"),
        code('''\
import matplotlib.pyplot as plt
from mountview.rendering.plots import plot_skyline, plot_polar_skyline
fig = plt.figure(figsize=(14, 9))
ax1 = fig.add_subplot(2, 1, 1); plot_skyline(ax1, res, "360° skyline: max elevation angle per azimuth (true north = 0°, clockwise)")
ax2 = fig.add_subplot(2, 1, 2); sc = ax2.scatter(res.azimuth_deg, res.max_elev_deg, c=res.dist_at_max_m/1000, s=2, cmap="viridis_r")
ax2.set_xlim(0, 360); ax2.set_xlabel("azimuth [deg]"); ax2.set_ylabel("elevation [deg]"); plt.colorbar(sc, ax=ax2, label="distance to skyline terrain [km]")
ax2.set_title("Skyline coloured by distance (near = dark)"); ax2.grid(alpha=.3)
plt.tight_layout(); plt.show()
fig = plt.figure(figsize=(5.5, 5.5)); plot_polar_skyline(fig.add_subplot(111, projection="polar"), res); plt.show()
'''),
        code('''\
import plotly.graph_objects as go
fig = go.Figure()
fig.add_trace(go.Scattergl(x=res.azimuth_deg, y=res.max_elev_deg, mode="lines", name="skyline",
              customdata=np.c_[res.dist_at_max_m/1000, res.height_at_max_m],
              hovertemplate="az %{x:.1f}°<br>el %{y:.2f}°<br>%{customdata[0]:.1f} km, %{customdata[1]:.0f} m<extra></extra>"))
fig.update_layout(title="Interactive skyline (zoom/pan)", xaxis_title="azimuth [deg]", yaxis_title="elevation [deg]", height=450)
fig.update_xaxes(range=[0, 360], dtick=45); fig.show()
'''),
        md("### 3D / 距離別の稜線 — 距離ごとの最大仰角ビュー"),
        code('''\
# 方位ごとの「天際を作る地形までの距離」: 手前の山が奥の山を隠している箇所が分かる
fig, ax = plt.subplots(figsize=(14, 3.2))
ax.plot(res.azimuth_deg, res.dist_at_max_m/1000, lw=.7); ax.set_xlim(0, 360); ax.set_ylabel("km"); ax.set_xlabel("azimuth [deg]")
ax.set_title("Distance to the terrain forming the skyline"); ax.grid(alpha=.3); plt.show()
'''),
        md("## 8. 評価 — 曲率・屈折・解像度の比較"),
        code('''\
import pandas as pd
def run(**kw):
    p = PanoramaParams(**{**params.to_dict(), "bands": params.bands, **kw})
    return compute_panorama(p, store)
variants = {
  "ecef (default)": res,
  "flat earth": run(curvature="none"),
  "ecef + refraction k=0.13": run(refraction_k=0.13),
  "ecef, coarser (zoom-1)": run(zoom_offset=ZOOM_OFFSET - 1),
}
ref = res
rows = []
for name, r in variants.items():
    d = r.max_elev_deg - ref.max_elev_deg
    rows.append(dict(variant=name, seconds=r.stats["seconds_total"], mean_diff_deg=np.nanmean(d),
                     MAE_deg=np.nanmean(np.abs(d)), max_abs_diff_deg=np.nanmax(np.abs(d))))
pd.DataFrame(rows).set_index("variant").round(4)
'''),
        code('''\
fig, ax = plt.subplots(figsize=(14, 4))
for name, r in variants.items(): plot_skyline(ax, r, label=name)
ax.legend(); ax.set_title("Variants overlaid"); plt.show()
'''),
        code('''\
from mountview.experiment import save_run
path, rec = save_run("03_panorama_generation", params.to_dict(), res.stats,
                     metrics={r["variant"]: {k: float(v) for k, v in r.items() if k != "variant"} for r in rows},
                     out_dir=RESULTS_DIR, notes="peak summit sampling uses point samples; see docs/BENCHMARKS.md")
print("saved", path)
'''),
        md("""## 9. 考察
* 全方位の稜線・距離・欠損率が出力される。海方向など全欠損の方位は NaN。
* 曲率の有無・屈折・解像度による差は上の表を参照（実行結果に依存）。
* 実際の風景との一致は未検証（07 以降の実験で実施）。

## 10. 次の課題
* 最大標高ピラミッドによる細い山頂の取りこぼし対策 (11)。
* 山頂データベースとの突き合わせ・可視性判定 (05)。
* 実景との照合 (07)。"""),
    ])


def main():
    execute = "--execute" in sys.argv
    books = {"01_dem_acquisition.ipynb": nb01(), "02_geodesy_and_coordinates.ipynb": nb02(),
             "03_panorama_generation.ipynb": nb03()}
    for name, book in books.items():
        if execute:
            from nbclient import NotebookClient
            NotebookClient(book, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbf.write(book, HERE / name)
        print("wrote", name, "(executed)" if execute else "")


if __name__ == "__main__":
    main()
