"""Phase-2 notebooks (04, 05, 13). Kept separate from _build.py so notebooks 01-03 stay untouched.

Usage (from research/):  python notebooks/_build_phase2.py [--execute] [04 05 13]
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from _build import SETUP, code, md, nb  # noqa: E402

HERE = Path(__file__).parent

FIG_SETUP = '''\
FIG_DIR = Path(RESULTS_DIR) / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})
def savefig(name):
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
'''


FIG_SETUP_JA = FIG_SETUP + """from mountview.rendering.labeled import ensure_japanese_font
ensure_japanese_font()   # Japanese peak names in titles/labels (installs Noto CJK in Colab if needed)
"""


def nb04():
    return nb([
        md("""# 04. 地形解像度ベンチマーク

## 1. 実験目的
計算時の地形サンプリング間隔・最大描画距離・方位角分解能が、稜線の数値精度と処理負荷(時間・メモリ・データ量)に与える影響を定量化し、iPhone実装向けの距離別LOD候補を提案する。

## 2. 理論・計算方法 / 重要な区別
* **元DEMのメッシュ間隔** (GSI: DEM5A≈5m, DEM10B≈10m …), **配信タイルのピクセル間隔** (z14≈7.6m, z15≈3.8m @北緯37.5°), **計算時のサンプリング間隔** は別物。z15のピクセルが3.8mでも、元データが5mなら3.8mの情報はない。低解像度データを補間しただけの結果を高精細DEMとして扱わない。
* 参照値 = 同じDEM(GSIタイル)から、現実的な計算量で得られる最も細かい条件で計算した稜線。**参照との差は数値計算上の近似誤差**であり、実景との一致精度ではない。参照自体も10m級DEM由来のため、DEMの誤差は含まれない。
* 実験A: 一定間隔サンプリング(20km, 方位0.2°)で間隔 5〜500m を比較。参照=10m間隔(z14)。*5m は z15(dem5a)で、提供範囲外は z14 にフォールバックする*ため、「5m vs 10m」は DEM の違いの比較になる。
* 実験B: 最大距離 20〜300km を既定LOD(仕様5.4)で計算し、細かいLODの参照と比較。
* 実験C: 方位角分解能 0.2/0.1/0.05/0.02°。
* 実験D/E: 距離別の誤差から距離別LODを導出・検証。
* メモリは `tracemalloc` のピーク (このPython参照実装のNumPy配列)。iPhone実機の値ではない。時間は2回目(タイルがディスクにある状態)の値、初回は通信込みで別記録。"""),
        md("## 3. セットアップ"), code(SETUP), code(FIG_SETUP),
        md("## 4. 実験パラメータ"),
        code('''\
REGIONS = {                                   # 観測地点 (lat, lon)
    "Aizuwakamatsu": (37.4877, 139.9299),
    "Bandai (Inawashiro)": (37.4833, 140.1167),
    "Azumino": (36.3047, 137.9047),
    "Fuji (Kawaguchiko)": (35.5167, 138.7667),
}
CAMERA_HEIGHT_M = 1.5
# 実験A: 一定間隔サンプリング
A_MAXD, A_AZ = 20_000, 0.2
REF_SPACING = 10                              # 参照: 10m間隔 (z14)
SPACINGS = [5, 25, 50, 100, 250, 500]        # 10m は参照そのもの
INCLUDE_5M = True                             # z15(dem5a)を取得 (約100MB/地域)。通信量を抑えるならFalse
DIST_EDGES = [0, 1_000, 2_000, 5_000, 10_000, 20_001]
# 実験B: 最大距離
B_MAXDS, B_AZ = [20_000, 50_000, 80_000, 150_000, 300_000], 0.2
# 実験C: 方位角分解能 (最大50km)
C_AZ_STEPS, C_MAXD, C_REGIONS = [0.2, 0.1, 0.05, 0.02], 50_000, ["Aizuwakamatsu", "Fuji (Kawaguchiko)"]
# 実験E: LOD候補の検証
E_MAXDS, E_AZ = [80_000, 150_000], 0.2
ERR_THRESHOLD_DEG = 0.05                      # LOD採用基準: 距離帯ごとの95%点誤差
'''),
        md("## 5/6. 実験A — サンプリング間隔 (20km)"),
        code('''\
import time, numpy as np, pandas as pd
from mountview.benchmark import (timed_panorama, uniform_bands, skyline_errors, peak_metrics,
                                 error_by_distance, dir_size_mb, zoom_for_spacing)
from mountview.terrain import PanoramaParams

rowsA, binsA, curvesA = [], [], {}
for rname, (lat, lon) in REGIONS.items():
    mk = lambda bands, **kw: PanoramaParams(lat, lon, camera_height_m=CAMERA_HEIGHT_M, bands=bands, **kw)
    ref = timed_panorama(mk(uniform_bands(REF_SPACING, A_MAXD, lat, 14), max_distance_m=A_MAXD, az_step_deg=A_AZ), CACHE_DIR)
    curvesA[(rname, "ref")] = dict(res=ref.result)
    print(f"[{rname}] ref 10m/z14: {ref.seconds:.1f}s (cold {ref.cold_seconds:.1f}s) tiles={ref.n_tiles} {ref.tile_mb:.0f}MB")
    for s in SPACINGS:
        if s == 5 and not INCLUDE_5M: continue
        z = 15 if s == 5 else zoom_for_spacing(s, lat)
        r = timed_panorama(mk(uniform_bands(s, A_MAXD, lat, z), max_distance_m=A_MAXD, az_step_deg=A_AZ), CACHE_DIR)
        st, err = skyline_errors(ref.result, r.result); pk = peak_metrics(ref.result, r.result)
        rowsA.append(dict(region=rname, spacing_m=s, zoom=z, tile_px_m=round(float(2*np.pi*6378137*np.cos(np.radians(lat))/(256*2**z)), 1),
                          **{f"err_{k}": v for k, v in st.items() if k != "n"}, **{f"peak_{k}": v for k, v in pk.items()},
                          seconds=r.seconds, cold_seconds=r.cold_seconds, peak_mem_mb=r.peak_mem_mb, tile_mb=r.tile_mb, n_tiles=r.n_tiles))
        for b in error_by_distance(ref.result, err, DIST_EDGES): binsA.append(dict(region=rname, spacing_m=s, **b))
        curvesA[(rname, s)] = dict(res=r.result, err=err)
dfA = pd.DataFrame(rowsA); dfA.round(4)
'''),
        code('''\
print("tile cache on disk (all datasets/zooms used so far): %.0f MB" % dir_size_mb(CACHE_DIR))
dfA.groupby("spacing_m")[["err_mae", "err_rmse", "err_p95", "err_max", "peak_mean_loss", "seconds", "peak_mem_mb", "tile_mb"]].mean().round(4)
'''),
        md("## 7. 可視化 A — 稜線の重ね合わせとピーク拡大"),
        code('''\
from mountview.rendering.plots import plot_skyline
rn = "Aizuwakamatsu"; ref = curvesA[(rn, "ref")]["res"]
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
plot_skyline(axes[0], ref, f"{rn}: skyline by sampling spacing (max 20 km)", label="reference 10 m", color="k", lw=1.4)
for s in SPACINGS:
    if (rn, s) in curvesA: plot_skyline(axes[0], curvesA[(rn, s)]["res"], label=f"{s} m", alpha=.8)
axes[0].legend(ncol=4)
# 最も高い仰角のピーク周辺を拡大
i = int(np.nanargmax(ref.max_elev_deg)); a0 = ref.azimuth_deg[i]
for s in SPACINGS:
    if (rn, s) in curvesA:
        r = curvesA[(rn, s)]["res"]; m = np.abs(((r.azimuth_deg - a0 + 180) % 360) - 180) < 4
        axes[1].plot(((r.azimuth_deg[m] - a0 + 180) % 360) - 180, r.max_elev_deg[m], label=f"{s} m")
m = np.abs(((ref.azimuth_deg - a0 + 180) % 360) - 180) < 4
axes[1].plot(((ref.azimuth_deg[m] - a0 + 180) % 360) - 180, ref.max_elev_deg[m], "k", lw=2, label="reference 10 m")
axes[1].set_title(f"Zoom on the highest skyline peak (az {a0:.1f}°, elev {ref.max_elev_deg[i]:.2f}°)"); axes[1].set_xlabel("azimuth offset [deg]"); axes[1].legend(ncol=4)
plt.tight_layout(); savefig("04_A_overlay_aizu"); plt.show()
'''),
        md("### 稜線誤差のヒートマップ (方位 × 間隔、符号付き: 負 = 参照より低い)"),
        code('''\
fig, axes = plt.subplots(len(REGIONS), 1, figsize=(14, 2.6*len(REGIONS)), sharex=True)
sp = [s for s in SPACINGS if ("Aizuwakamatsu", s) in curvesA]
for ax, rname in zip(axes, REGIONS):
    M = np.vstack([curvesA[(rname, s)]["err"] for s in sp])
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5, extent=[0, 360, len(sp), 0], interpolation="nearest")
    ax.set_yticks(np.arange(len(sp))+.5); ax.set_yticklabels([f"{s} m" for s in sp]); ax.set_title(rname, loc="left", fontsize=10); ax.grid(False)
axes[-1].set_xlabel("azimuth [deg]"); fig.colorbar(im, ax=axes, label="error vs 10 m reference [deg] (clipped ±0.5)", shrink=.8)
savefig("04_A_error_heatmap"); plt.show()
'''),
        md("### 計算時間・メモリ・データ量と精度の関係"),
        code('''\
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
for ax, (xc, xl) in zip(axes, [("seconds", "compute time [s] (warm cache)"), ("peak_mem_mb", "peak memory [MB] (tracemalloc)"), ("tile_mb", "tile data needed [MB]")]):
    for rname, g in dfA.groupby("region"):
        ax.loglog(g[xc], g["err_mae"], "o-", label=rname)
        for _, r in g.iterrows(): ax.annotate(f"{int(r.spacing_m)}", (r[xc], r["err_mae"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(xl); ax.set_ylabel("MAE vs reference [deg]")
axes[0].legend(fontsize=8); plt.suptitle("Accuracy vs cost (labels = sampling spacing in m)"); plt.tight_layout(); savefig("04_A_cost_vs_accuracy"); plt.show()
'''),
        md("### 距離ごとの誤差分布 (参照稜線を作る地形までの距離で分類)"),
        code('''\
dfB0 = pd.DataFrame(binsA); dfB0["bin"] = dfB0.apply(lambda r: f"{r.d0/1000:g}-{min(r.d1, A_MAXD)/1000:g} km", axis=1)
piv = dfB0.groupby(["spacing_m", "bin"], sort=False)["p95"].max().unstack("bin")   # 地域間の最悪値
piv = piv[[f"{a/1000:g}-{min(b, A_MAXD)/1000:g} km" for a, b in zip(DIST_EDGES[:-1], DIST_EDGES[1:])]]
fig, ax = plt.subplots(figsize=(8, 4)); im = ax.imshow(np.log10(piv.values.astype(float) + 1e-4), cmap="viridis_r"); ax.grid(False)
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([f"{s} m" for s in piv.index])
for (i, j), v in np.ndenumerate(piv.values.astype(float)): ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", color="w", fontsize=8)
ax.set_title("95th-percentile error [deg], worst region, by distance to skyline terrain"); fig.colorbar(im, label="log10(deg)")
plt.tight_layout(); savefig("04_A_error_by_distance"); plt.show(); piv.round(4)
'''),
        md("## 5/6 実験B — 最大描画距離 (既定LOD vs 細かいLOD参照)"),
        code('''\
from mountview.terrain import LOD_BANDS_DEFAULT
def finer(bands):   # 参照: 間隔を半分、ズームを+1 (最大14)
    return tuple((a, b, s / 2, min(z + 1, 14)) for a, b, s, z in bands)
def coarser(bands): # 粗い候補: 間隔を2倍、ズームを-1
    return tuple((a, b, s * 2, max(z - 1, 3)) for a, b, s, z in bands)
B_EDGES = [0, 2_000, 10_000, 30_000, 80_000, 150_000, 300_001]
rowsB, binsB, curvesB = [], [], {}
for rname, (lat, lon) in REGIONS.items():
    for md_ in B_MAXDS:
        mk = lambda bands: PanoramaParams(lat, lon, camera_height_m=CAMERA_HEIGHT_M, bands=bands, max_distance_m=md_, az_step_deg=B_AZ)
        ref = timed_panorama(mk(finer(LOD_BANDS_DEFAULT)), CACHE_DIR)
        r = timed_panorama(mk(LOD_BANDS_DEFAULT), CACHE_DIR)
        st, err = skyline_errors(ref.result, r.result); pk = peak_metrics(ref.result, r.result)
        rowsB.append(dict(region=rname, max_km=md_/1000, **{f"err_{k}": v for k, v in st.items() if k != "n"}, **{f"peak_{k}": v for k, v in pk.items()},
                          seconds=r.seconds, ref_seconds=ref.seconds, cold_seconds=r.cold_seconds, peak_mem_mb=r.peak_mem_mb, tile_mb=r.tile_mb, n_tiles=r.n_tiles,
                          nan_azimuths=int(np.isnan(r.result.max_elev_deg).sum())))
        for b in error_by_distance(ref.result, err, B_EDGES): binsB.append(dict(region=rname, max_km=md_/1000, **b))
        curvesB[(rname, md_)] = (ref.result, r.result, err)
        print(f"[{rname} {md_/1000:g}km] MAE {st['mae']:.4f} P95 {st['p95']:.4f} time {r.seconds:.1f}s tiles {r.tile_mb:.0f}MB")
dfB = pd.DataFrame(rowsB); dfB.round(4)
'''),
        code('''\
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for ax, (c, l) in zip(axes, [("err_mae", "MAE [deg]"), ("seconds", "compute time [s]"), ("tile_mb", "tile data [MB]"), ("peak_mem_mb", "peak mem [MB]")]):
    for rname, g in dfB.groupby("region"): ax.plot(g["max_km"], g[c], "o-", label=rname)
    ax.set_xscale("log"); ax.set_xlabel("max distance [km]"); ax.set_ylabel(l)
    if c != "err_mae": ax.set_yscale("log")
axes[0].legend(fontsize=7); plt.suptitle("Default LOD vs distance (reference = finer LOD)"); plt.tight_layout(); savefig("04_B_distance_sweep"); plt.show()
rn = "Fuji (Kawaguchiko)"; ref_, r_, _ = curvesB[(rn, 150_000)]
fig, ax = plt.subplots(figsize=(14, 3.6)); plot_skyline(ax, ref_, label="finer-LOD reference", color="k"); plot_skyline(ax, r_, label="default LOD", alpha=.8, color="C3")
ax.legend(); ax.set_title(f"{rn}, 150 km"); savefig("04_B_overlay_fuji_150km"); plt.show()
'''),
        md("## 5/6 実験C — 方位角分解能 (最大50km)"),
        code('''\
rowsC = []; curvesC = {}
for rname in C_REGIONS:
    lat, lon = REGIONS[rname]
    runs = {}
    for a in C_AZ_STEPS:
        runs[a] = timed_panorama(PanoramaParams(lat, lon, camera_height_m=CAMERA_HEIGHT_M, max_distance_m=C_MAXD, az_step_deg=a), CACHE_DIR)
    ref = runs[min(C_AZ_STEPS)]
    for a, r in runs.items():
        st, _ = skyline_errors(ref.result, r.result); pk = peak_metrics(ref.result, r.result)
        rowsC.append(dict(region=rname, az_step_deg=a, n_azimuth=r.result.n_azimuth, **{f"err_{k}": v for k, v in st.items() if k != "n"},
                          **{f"peak_{k}": v for k, v in pk.items()}, seconds=r.seconds, peak_mem_mb=r.peak_mem_mb))
        curvesC[(rname, a)] = r.result
dfC = pd.DataFrame(rowsC); dfC.round(4)
'''),
        code('''\
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for rname, g in dfC.groupby("region"):
    axes[0].plot(g["az_step_deg"], g["err_mae"], "o-", label=rname); axes[1].plot(g["az_step_deg"], g["peak_mean_loss"], "o-", label=rname); axes[2].plot(g["az_step_deg"], g["seconds"], "o-", label=rname)
for ax, l in zip(axes, ["MAE vs 0.02° reference [deg]", "mean peak loss [deg]", "compute time [s]"]): ax.set_xscale("log"); ax.set_xlabel("azimuth step [deg]"); ax.set_ylabel(l); ax.invert_xaxis()
axes[0].legend(); plt.tight_layout(); savefig("04_C_azimuth_resolution"); plt.show()
'''),
        md("## 8. 実験D — 距離別LODの導出 (実験Aの距離別誤差から)"),
        code('''\
# 各距離帯で「全地域の95%点誤差が閾値以下になる最も粗い間隔」を採用 (閾値 ERR_THRESHOLD_DEG)
cand = sorted([s for s in dfA.spacing_m.unique()] + [REF_SPACING], reverse=True)     # 粗い順
rows = []
for (a, b), lab in zip(zip(DIST_EDGES[:-1], DIST_EDGES[1:]), piv.columns):
    chosen = None
    for s in cand:
        if s == REF_SPACING: chosen = s; break           # 参照自体 (誤差0) までは到達
        v = piv.loc[s, lab] if s in piv.index else np.nan
        if np.isfinite(v) and v <= ERR_THRESHOLD_DEG: chosen = s; break
    rows.append(dict(distance_km=lab, coarsest_spacing_m_meeting_threshold=chosen))
proposal_A = pd.DataFrame(rows); print(f"threshold: P95 <= {ERR_THRESHOLD_DEG} deg (worst region)"); proposal_A
'''),
        md("## 5/6 実験E — LOD候補の検証 (80km, 150km)"),
        code('''\
def spacing_to_band(a, b, s, lat): return (float(a), float(min(b, 1e9)), float(s), zoom_for_spacing(s, lat, 14))
def proposed_bands(lat):
    """0-20km: 実験Dで得た間隔 (同じ間隔の隣接帯は結合)。20km以降: 既定LOD (実験Eで検証)。"""
    near = []
    for i in range(len(DIST_EDGES) - 1):
        a, b, s = DIST_EDGES[i], min(DIST_EDGES[i + 1], 20_000), int(proposal_A.iloc[i, 1])
        if near and near[-1][2] == s: near[-1] = (near[-1][0], b, s)
        else: near.append((a, b, s))
    out = [spacing_to_band(a, b, s, lat) for a, b, s in near]
    out += [(max(bd[0], 20_000.0), bd[1], bd[2], bd[3]) for bd in LOD_BANDS_DEFAULT if bd[1] > 20_000]
    return tuple(out)
E_SETS = {"coarse (2x step, z-1)": lambda lat: coarser(LOD_BANDS_DEFAULT), "default (spec 5.4)": lambda lat: LOD_BANDS_DEFAULT,
          "proposed (exp. D)": proposed_bands, "fine (ref)": lambda lat: finer(LOD_BANDS_DEFAULT)}
rowsE, binsE = [], []
for rname, (lat, lon) in REGIONS.items():
    for md_ in E_MAXDS:
        runs = {n: timed_panorama(PanoramaParams(lat, lon, camera_height_m=CAMERA_HEIGHT_M, bands=f(lat), max_distance_m=md_, az_step_deg=E_AZ), CACHE_DIR) for n, f in E_SETS.items()}
        ref = runs["fine (ref)"]
        for n, r in runs.items():
            st, err = skyline_errors(ref.result, r.result); pk = peak_metrics(ref.result, r.result)
            rowsE.append(dict(region=rname, max_km=md_/1000, lod=n, **{f"err_{k}": v for k, v in st.items() if k != "n"}, peak_mean_loss=pk["mean_loss"], peak_max_loss=pk["max_loss"],
                              seconds=r.seconds, peak_mem_mb=r.peak_mem_mb, tile_mb=r.tile_mb))
            for b in error_by_distance(ref.result, err, B_EDGES): binsE.append(dict(region=rname, max_km=md_/1000, lod=n, **b))
dfE = pd.DataFrame(rowsE)
dfE.groupby(["max_km", "lod"])[["err_mae", "err_p95", "err_max", "peak_mean_loss", "seconds", "peak_mem_mb", "tile_mb"]].mean().round(4)
'''),
        code('''\
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, mk_ in zip(axes, E_MAXDS):
    g = dfE[(dfE.max_km == mk_/1000) & (dfE.lod != "fine (ref)")].groupby("lod")[["seconds", "err_p95", "tile_mb"]].mean()
    ax.scatter(g["seconds"], g["err_p95"], s=40 + g["tile_mb"], alpha=.7)
    for n, r in g.iterrows(): ax.annotate(n, (r.seconds, r.err_p95), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("compute time [s]"); ax.set_ylabel("P95 error vs fine LOD [deg]"); ax.set_title(f"max {mk_/1000:g} km (marker size = tile MB)")
plt.tight_layout(); savefig("04_E_lod_candidates"); plt.show()
'''),
        code('''\
import json
from mountview.experiment import save_run
out = Path(RESULTS_DIR)
for name, df in [("04_A_spacing", dfA), ("04_B_distance", dfB), ("04_C_azimuth", dfC), ("04_E_lod", dfE), ("04_A_distance_bins", dfB0), ("04_B_distance_bins", pd.DataFrame(binsB))]:
    df.to_csv(out / f"{name}.csv", index=False)
proposal = dict(threshold_p95_deg=ERR_THRESHOLD_DEG, near_field_table=proposal_A.to_dict("records"),
                bands_example_aizu=[list(b) for b in proposed_bands(REGIONS["Aizuwakamatsu"][0])])
path, rec = save_run("04_terrain_resolution_benchmark",
                     dict(regions=REGIONS, spacings=SPACINGS, a_max_m=A_MAXD, b_max_m=B_MAXDS, az_steps=C_AZ_STEPS, include_5m=INCLUDE_5M),
                     dict(cache_mb_total=dir_size_mb(CACHE_DIR)), metrics=dict(proposal=proposal), out_dir=RESULTS_DIR,
                     notes="errors are numerical approximation errors vs a fine-sampled reference from the same DEM; not real-scenery accuracy")
print("saved", path); print(json.dumps(proposal, indent=1, ensure_ascii=False)[:1500])
'''),
        md("""## 結果の要約 (2026-11-30 実行時点の値。再実行すると変わりうる)
参照 = 同じDEMから得た細かいサンプリングの稜線。**以下は数値計算上の近似誤差で、実景との一致精度ではない**。参照自体も点サンプリングで収束済みの「真値」ではない。

| 条件 | MAE [deg] | P95 [deg] | 山頂の過小評価(平均) [deg] | 時間 [s] | ピークメモリ [MB] | タイル量 [MB] |
|---|---|---|---|---|---|---|
| 一定間隔 25 m (20km, 4地点平均) | 0.035 | 0.12 | 0.033 | 1.5 | 334 | 3.7 |
| 50 m | 0.100 | 0.32 | 0.097 | 0.7 | 166 | 1.4 |
| 100 m | 0.27 | 0.96 | 0.24 | 0.3 | 83 | 0.6 |
| 250 m | 0.83 | 2.7 | 0.94 | 0.15 | 34 | 0.24 |
| 500 m | 1.18 | 3.7 | 1.44 | 0.09 | 18 | 0.17 |
| 5 m (dem5a z15) vs 10 m参照 | 0.060 | 0.26 | 0.025 | 21.6 | 869 | 133 |
| 既定LOD(仕様5.4) vs 細かいLOD, 〜300km | 0.011 | 0.030 | 0.012 | 0.7〜2.8 | 156〜285 | 7〜34 |
| 粗いLOD (間隔2倍, zoom-1) | 0.041 | 0.099 | 0.042 | 0.7〜0.9 | - | 8〜10 |

* 間隔を粗くすると誤差は**山頂の過小評価**として現れる(250m以上では 1〜3° 低く出る)。最大標高保持(実験11)が必要。
* 誤差は稜線を作る地形が近いほど大きい(25m間隔でも 0〜1km で P95 0.7°、10〜20km で 0.03°)。距離別LODの根拠。
* **既定LOD(§5.4の暫定値)は 80〜300km でもMAE 0.011°程度で、最大距離を伸ばしても誤差はほぼ増えない**(誤差は近距離側で決まる)。時間・タイル量は距離とともに増加(300kmで約2.8s/34MB)。
* 方位分解能: 0.2° でも 0.02° 参照に対し MAE 0.0034°。0.1° は 0.0013°。分解能より距離サンプリングの影響が大きい。
* 5m(dem5a)は 10m 参照に対し 0.06°(会津若松 0.066°, 河口湖 0.139°)ずれ、約4倍の時間・約4倍のタイルを要する。DEM自体の違い(会津若松城付近で観測点標高が約+9m)の影響が大きい。
* **実験Dで導出した「提案LOD」は既定LODより良いと言えない**(P95 0.035° vs 0.030°、時間は約1.5倍)。参照の点サンプリング位置の違いによるばらつきの範囲内で、差を主張しない。現時点の推奨は「既定LODを維持し、粗くしない」。
* メモリはPython実装(NumPy配列, チャンク2Mサンプル)の値で、iPhone実機の値ではない。

### 不具合の発見と修正
5m条件で会津若松の MAE が約57°になった。原因は観測点の地面標高を常に10m DEMから取り、地形は5m DEMを使っていたこと(観測点でDEM間に約9mの差があり、観測者が地面に埋まっていた)。地面標高を地形と同じDEMから取るよう修正し、回帰テストを追加した。

### LOD候補 (暫定・実景未検証)
0〜20km: 10m間隔(zoom14) / 2〜10km: 25m(z13)でも可 / 10〜30km: 50m(z12) / 30〜80km: 100m(z11) / 80〜150km: 250m(z10) / 150〜300km: 500m(z9)。すなわち仕様 §5.4 の暫定値を維持。粗くするなら山頂保持の対策(実験11)が先。
"""),
        md("""## 9. 考察
結果の数値は上の表・グラフを参照 (実行に依存)。確認すべき点:
* 間隔を粗くすると、誤差はピーク(山頂)の**過小評価**(負のバイアス)として現れる。平均化ではなくサンプリングが山頂を取りこぼすため、最大標高保持が必要になる可能性が高い。
* 誤差は近距離(稜線を作る地形が近い)ほど大きくなりやすく、遠距離ほど角度誤差は小さくなる。距離別LODの根拠。
* 5m(dem5a) と 10m の差は、DEMの違い(+提供範囲外のフォールバック)であり、ピクセル数ではなく元データの違い。
* メモリはこのPython実装のチャンク処理に依存する値で、iPhoneの300MB目標との直接比較はできない。

## 10. 次の課題
* 最大標高ピラミッド/適応サンプリングで山頂の取りこぼしを抑え、同じ間隔でどこまで改善するか(11)。
* 参照そのものの誤差(DEM誤差)は含まれない。実景との比較は07以降。
* 観測地点を増やし、地点単位で train/test を分けてLOD閾値を決める。"""),
    ])


def nb05():
    return nb([
        md("""# 05. 山頂の可視性判定

## 1. 実験目的
山岳データベース(GSI 1003山)と地形計算エンジンを統合し、各山頂が観測地点から見えるかを**山頂ごとの視線計算**で判定する。360度スカイラインとの単純比較だけには頼らない。

## 2. 理論・計算方法
* 観測点→山頂の測地線に沿って DEM を距離帯別LODでサンプルし、各点を観測点ENU座標へ変換(曲率はECEF経由で考慮)。
* 地形点の仰角と山頂の仰角を比較: `excess(d) = 水平距離 × tan(地形仰角 − 山頂仰角)` [m] (視線より上なら正)。
* 判定: 許容幅 `tol(d)=TOL_M·min(1, d/500m)` (DEMの鉛直誤差。観測点の高さはDEMから決めるため、観測点付近では誤差が相関しない前提で0へ絞る)。
  `max(excess−tol)>0` → **遮蔽** / `max(excess+tol)<0` → **可視** / それ以外 → **判定不能**(視線がDEM誤差の範囲で地形をかすめる)。
  欠損サンプル率が閾値超で遮蔽が証明できない場合 → **データ不足**。
* 山頂直前 `SUMMIT_GUARD_M` は自己遮蔽(山頂付近のDEM誤差・補間誤差)を避けるため判定から除外。山頂より手前の地形のみ使用。
* ここでの「可視」は**地形上の可視性**。樹木・建物・雲は考慮しない。信頼度は余裕と欠損率から作った**経験的な指標**で、確率ではない。"""),
        md("## 3. セットアップ"), code(SETUP), code(FIG_SETUP_JA),
        md("## 4. 実験パラメータ"),
        code('''\
OBSERVERS = {"Aizuwakamatsu": (37.4877, 139.9299), "Azumino": (36.3047, 137.9047)}
CAMERA_HEIGHT_M = 1.5
MAX_DISTANCE_M = 100_000
TOL_M = 10.0                 # DEMの鉛直許容誤差 [m]
SUMMIT_GUARD_M = 200.0       # 山頂直前の除外区間 [m]
REFRACTION_K = 0.0
AZ_STEP_DEG = 0.1
N_PROFILE_EXAMPLES = 2       # 断面図に出す可視/遮蔽の例の数
SENSITIVITY_TOL = [5.0, 10.0, 20.0]
'''),
        md("## 5. データ取得・山岳データベース"),
        code('''\
import numpy as np, pandas as pd
from mountview.dem import TileStore, DemSampler
from mountview.peaks import PeakDB
from mountview.pipeline import find_peak_db, labeled_panorama
DB_PATH = find_peak_db(SRC)
db = PeakDB(DB_PATH); print("peak DB:", DB_PATH.name, "rows:", db.count())
import json; print("data version:", json.loads(db.con.execute("SELECT value FROM meta WHERE key='data_version'").fetchone()[0]))
store = TileStore(cache_dir=CACHE_DIR)
'''),
        md("## 6. 計算 — 山頂ごとの視線判定"),
        code('''\
results = {}
for name, (lat, lon) in OBSERVERS.items():
    res, peaks = labeled_panorama(lat, lon, camera_height_m=CAMERA_HEIGHT_M, max_distance_m=MAX_DISTANCE_M, az_step_deg=AZ_STEP_DEG,
                                  tol_m=TOL_M, summit_guard_m=SUMMIT_GUARD_M, refraction_k=REFRACTION_K, db_path=DB_PATH, store=store, keep_profiles=True)
    results[name] = (res, peaks)
    df = pd.DataFrame([{k: v for k, v in p.items() if k not in ("profile", "occluder")} | {"occ_dist_km": (p["occluder"] or {}).get("distance_m", np.nan) / 1000,
                       "occ_height_m": (p["occluder"] or {}).get("height_m", np.nan)} for p in peaks])
    print(f"[{name}] observer ground {res.observer_ground_m:.1f} m; peaks within {MAX_DISTANCE_M/1000:g} km: {len(peaks)}  ({res.stats['seconds_total']:.1f}s panorama)")
    print(df.status.value_counts().to_dict())
summary = pd.DataFrame({n: pd.Series([p["status"] for p in ps]).value_counts() for n, (r, ps) in results.items()}).fillna(0).astype(int); summary
'''),
        code('''\
name = "Aizuwakamatsu"; ps = results[name][1]
cols = ["name_ja", "elevation_m", "distance_m", "azimuth_deg", "elevation_deg", "status", "confidence", "max_excess_m", "occluder"]
tab = pd.DataFrame(ps)[cols].sort_values("distance_m")
tab["distance_km"] = (tab.distance_m / 1000).round(1); tab["occluder_km"] = tab.occluder.map(lambda o: round(o["distance_m"] / 1000, 1) if o else None); tab["occluder_height_m"] = tab.occluder.map(lambda o: round(o["height_m"]) if o else None)
tab.drop(columns=["distance_m", "occluder"]).round(2).head(25)
'''),
        md("## 7. 可視化 — 地図上の可視山岳・不可視山岳"),
        code('''\
COL = {"visible": "#1b7f3b", "occluded": "#b0b6bc", "undetermined": "#e0a100", "data_missing": "#c0392b"}
fig, axes = plt.subplots(1, len(OBSERVERS), figsize=(7.5 * len(OBSERVERS), 7))
for ax, (name, (lat, lon)) in zip(np.atleast_1d(axes), OBSERVERS.items()):
    res, ps = results[name]
    for st, c in COL.items():
        sel = [p for p in ps if p["status"] == st]
        ax.scatter([p["longitude"] for p in sel], [p["latitude"] for p in sel], s=28 if st == "visible" else 14, c=c, label=f"{st} ({len(sel)})", zorder=3 if st == "visible" else 2)
    for p in sorted([p for p in ps if p["status"] == "visible"], key=lambda p: -p["elevation_m"])[:12]:
        ax.annotate(p["name_ja"], (p["longitude"], p["latitude"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.plot(lon, lat, "k*", ms=14, zorder=4)
    th = np.linspace(0, 2 * np.pi, 200); r_ = MAX_DISTANCE_M / 111_000
    ax.plot(lon + r_ / np.cos(np.radians(lat)) * np.cos(th), lat + r_ * np.sin(th), "k:", lw=.6)
    ax.set_aspect(1 / np.cos(np.radians(lat))); ax.set_title(f"{name}: peaks by terrain visibility"); ax.set_xlabel("lon"); ax.set_ylabel("lat"); ax.legend(fontsize=8, loc="lower left")
plt.tight_layout(); savefig("05_map_visibility"); plt.show()
'''),
        md("### 山頂までの地形断面図と視線 (観測点の水平面からの高さ、曲率を含む)"),
        code('''\
def profile_plot(ax, p, title_prefix=""):
    pr = p["profile"]
    if not pr: ax.set_visible(False); return
    h = pr["horiz_valid"] / 1000; u = pr["horiz_valid"] * np.tan(np.radians(pr["el_valid"]))
    ax.fill_between(h, u.min() - 100, u, color="#c9d1d8", lw=0); ax.plot(h, u, color="#3b4650", lw=.8)
    D = p["distance_m"] / 1000; up = D * 1000 * np.tan(np.radians(p["elevation_deg"]))
    ax.plot([0, D], [0, up], color="#d1342f", lw=1.2, label="sight line"); ax.plot([D], [up], "^", color="#d1342f")
    oc = p["occluder"]
    if oc and p["status"] in ("occluded", "undetermined"):
        k = int(np.argmin(np.abs(pr["dist"][pr["valid"]] - oc["distance_m"]))); ax.plot([h[k]], [u[k]], "o", color="#1d2730", ms=6, label=f"blocking terrain {oc['distance_m']/1000:.1f} km, {oc['height_m']:.0f} m")
    ax.set_title(f"{p['name_ja']} {p['elevation_m']:.0f} m - {p['status']} ({D:.1f} km, conf {p['confidence']:.2f})", fontsize=9); ax.set_xlabel("distance [km]"); ax.set_ylabel("height above observer's horizontal plane [m]"); ax.legend(fontsize=7)
rows = []
for name in OBSERVERS:
    ps = results[name][1]
    vis = sorted([p for p in ps if p["status"] == "visible"], key=lambda p: -p["elevation_deg"])[:N_PROFILE_EXAMPLES]
    occ = sorted([p for p in ps if p["status"] == "occluded"], key=lambda p: -p["elevation_deg"])[:N_PROFILE_EXAMPLES]
    und = [p for p in ps if p["status"] == "undetermined"][:1]
    rows += [(name, p) for p in vis + occ + und]
fig, axes = plt.subplots(len(rows) // 2 + len(rows) % 2, 2, figsize=(14, 3.6 * (len(rows) // 2 + len(rows) % 2)))
for ax, (name, p) in zip(axes.ravel(), rows): profile_plot(ax, p); ax.text(.01, .93, name, transform=ax.transAxes, fontsize=7, color="#666")
for ax in axes.ravel()[len(rows):]: ax.set_visible(False)
plt.tight_layout(); savefig("05_profiles"); plt.show()
'''),
        md("## 8. 評価 — スカイライン単純比較との整合性・感度"),
        code('''\
# 単純判定: 山頂仰角 >= その方位のスカイライン仰角 - 0.05° なら可視。 LOS判定と比較する。
rows = []
for name, (res, ps) in results.items():
    for p in ps:
        i = int(round(p["azimuth_deg"] / AZ_STEP_DEG)) % res.n_azimuth
        simple = p["elevation_deg"] >= res.max_elev_deg[i] - 0.05
        rows.append(dict(observer=name, name=p["name_ja"], status=p["status"], simple_visible=bool(simple), el=p["elevation_deg"], sky=res.max_elev_deg[i], dist_km=p["distance_m"] / 1000))
cmp = pd.DataFrame(rows)
print(pd.crosstab([cmp.observer, cmp.status], cmp.simple_visible, rownames=["LOS status", ""], colnames=["above skyline (simple)"]))
bad = cmp[(cmp.simple_visible) & (cmp.status == "occluded")]
print("\\n矛盾 (スカイライン上/以上なのにLOSで遮蔽) :", len(bad), "件"); bad
'''),
        code('''\
rows = []
sampler = DemSampler(store)
from mountview.visibility import line_of_sight
for name, (lat, lon) in OBSERVERS.items():
    res, ps = results[name]
    for tol in SENSITIVITY_TOL:
        for guard in (0.0, SUMMIT_GUARD_M, 500.0):
            st = pd.Series([line_of_sight(sampler, lat, lon, res.observer_height_m, p["latitude"], p["longitude"], p["elevation_m"], tol_m=tol, summit_guard_m=guard).status for p in ps]).value_counts()
            rows.append(dict(observer=name, tol_m=tol, guard_m=guard, **st.to_dict()))
sens = pd.DataFrame(rows).fillna(0); sens
'''),
        code('''\
piv = sens.groupby(["observer", "tol_m"])[["visible", "occluded", "undetermined", "data_missing"]].mean() if "data_missing" in sens else sens
fig, ax = plt.subplots(figsize=(8, 3.5)); s = sens[sens.guard_m == SUMMIT_GUARD_M]
for st in [c for c in ("visible", "occluded", "undetermined", "data_missing") if c in s]:
    for name, g in s.groupby("observer"): ax.plot(g.tol_m, g[st], "o-", label=f"{name}: {st}", color=COL[st], alpha=1 if name == list(OBSERVERS)[0] else .5, ls="-" if name == list(OBSERVERS)[0] else "--")
ax.set_xlabel("TOL_M [m]"); ax.set_ylabel("number of peaks"); ax.legend(fontsize=6, ncol=2); ax.set_title("Sensitivity to DEM tolerance"); savefig("05_sensitivity"); plt.show()
'''),
        md("## 7. 山名付き360度パノラマ (可視山岳のみ)"),
        code('''\
from mountview.rendering.labeled import render_panorama, ensure_japanese_font
ensure_japanese_font()
for name, (res, ps) in results.items():
    fig, placed = render_panorama(res, ps, center_az=0, fov_deg=360, title=f"{name} - visible peaks only", figsize=(22, 6.5), dpi=110)
    savefig(f"05_panorama_{name}"); plt.show(); print(len(placed), "labels placed;", sum(p["status"] == "visible" for p in ps), "visible peaks")
'''),
        code('''\
rows = []
for name, (res, ps) in results.items():
    for p in ps: rows.append({"observer": name, **{k: v for k, v in p.items() if k not in ("profile", "occluder", "aliases", "prefectures", "quality_flags")}, "occluder_dist_m": (p["occluder"] or {}).get("distance_m"), "occluder_height_m": (p["occluder"] or {}).get("height_m")})
out = pd.DataFrame(rows); out.to_csv(Path(RESULTS_DIR) / "05_peak_visibility.csv", index=False)
from mountview.experiment import save_run
path, _ = save_run("05_peak_visibility", dict(observers=OBSERVERS, max_distance_m=MAX_DISTANCE_M, tol_m=TOL_M, guard_m=SUMMIT_GUARD_M, camera_height_m=CAMERA_HEIGHT_M),
                   dict(db=str(DB_PATH.name)), metrics=dict(status_counts=summary.to_dict(), skyline_contradictions=int(len(bad))), out_dir=RESULTS_DIR,
                   notes="terrain-only visibility; trees/buildings/clouds not modelled; confidence is heuristic")
print("saved", path)
'''),
        md("""## 9. 考察
* 山頂ごとの視線計算では、手前の山に隠れた山頂が遮蔽と判定され、遮蔽地点の距離・標高が得られる。
* スカイライン上(または以上)の山頂が遮蔽と判定された矛盾件数を上で確認すること(0が期待)。
* 判定不能は、視線がDEM誤差(`TOL_M`)の範囲で地形をかすめるケース。通常表示には出さず、UIでは薄く扱う等の方針が考えられる。
* 感度表のとおり、`TOL_M`により可視/遮蔽/判定不能の境界が動く。実景での検証前なので`TOL_M`の最適値は未確定。
* 実景写真での可視性の正解は未検証(§6の評価基盤で今後実施)。

## 10. 次の課題
* 実写真での可視/不可視の正解データによる Precision/Recall 評価。
* 山岳DBの拡充(OSM等。ライセンスを分離して管理)。
* 山頂座標のDEM最高点補正候補の扱い(現状は元データを変更しない)。"""),
    ])


def nb13():
    return nb([
        md("""# 13. 山名付き360度パノラマ 統合デモ

観測地点(緯度・経度)を指定すると、DEM から地形を計算し、GSI の山岳データベースと山頂ごとの視線判定を組み合わせて**山名・標高・距離付きの360度パノラマ**を生成する。手前の山に隠れた山は通常表示から除外される。

* 描画: 淡い背景、細い稜線、距離に応じた濃淡(遠いほど淡く)、山頂位置への正確なラベル配置、重なり回避。
* 縦軸は仰角(度)。真のスケールだと平坦になるため、既定では縦横比を固定していない(`EQUAL_ANGLE=True`で等角)。
* 地形は DEM 由来。樹木・建物・雲は含まない。実景との一致精度は未検証。
* 地図からの選択: 本ノートブックは緯度経度の入力とプリセット選択に対応。地図クリックでの選択は未実装(下の地図は選択結果の確認用)。"""),
        md("## セットアップ"), code(SETUP), code(FIG_SETUP_JA),
        md("## 実験パラメータ (ここだけ変更して再実行)"),
        code('''\
#@title Parameters
PRESET = "Azumino"                # 下のプリセット名、または "custom"
PRESETS = {                       # 観測地点の例 (近似座標。自由に編集可)
    "Aizuwakamatsu": (37.4877, 139.9299), "Bandai (Inawashiro)": (37.4833, 140.1167),
    "Azumino": (36.3047, 137.9047), "Fuji (Kawaguchiko)": (35.5167, 138.7667),
}
LAT, LON = 36.3047, 137.9047      # PRESET="custom" のときに使用
OBSERVER_GROUND_M = None          # 観測地点の地面標高 [m]。None -> DEM
CAMERA_HEIGHT_M = 1.5             # 地面からの高さ [m] (展望台などでは増やす)
MAX_DISTANCE_KM = 100             # 最大描画距離
ZOOM_OFFSET = 0                   # 地形解像度: -1 粗い(速い) / 0 既定 / +1 細かい(近距離のみ有効)
AZ_STEP_DEG = 0.1                 # 方位角分解能 (0.2 / 0.1 / 0.05 / 0.02)
CENTER_AZ = 300                   # 表示方位 [deg] (北=0, 東=90)
FOV_DEG = 120                     # 画角 (水平, 度)。360 で全周
SHOW_NAMES, SHOW_ELEV, SHOW_DIST = True, True, True
SHOW_OCCLUDED = False             # True: 遮蔽された山を薄く表示
MAX_LABELS = 40
EQUAL_ANGLE = False
TOL_M, SUMMIT_GUARD_M = 10.0, 200.0
FIG_SIZE = (16, 6.5)
'''),
        md("## 計算"),
        code('''\
import numpy as np, pandas as pd
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.rendering.labeled import render_panorama, render_panorama_plotly, ensure_japanese_font
ensure_japanese_font()
if PRESET != "custom": LAT, LON = PRESETS[PRESET]
store = TileStore(cache_dir=CACHE_DIR)
res, peaks = labeled_panorama(LAT, LON, observer_ground_m=OBSERVER_GROUND_M, camera_height_m=CAMERA_HEIGHT_M, max_distance_m=MAX_DISTANCE_KM * 1000,
                              az_step_deg=AZ_STEP_DEG, zoom_offset=ZOOM_OFFSET, tol_m=TOL_M, summit_guard_m=SUMMIT_GUARD_M,
                              db_path=find_peak_db(SRC), store=store, progress=lambda i, n, d: print(f"  band {i}/{n} (to {d/1000:.0f} km)"))
cnt = pd.Series([p["status"] for p in peaks]).value_counts().to_dict()
print(f"observer ({LAT:.4f}, {LON:.4f}) ground {res.observer_ground_m:.0f} m, eye {res.observer_height_m:.0f} m; panorama {res.stats['seconds_total']:.1f}s")
print("peaks within range:", len(peaks), cnt, "| DEM-missing azimuths:", res.stats["azimuths_without_data"], "| mean missing sample fraction:", f"{res.stats['mean_missing_fraction']:.2%}")
'''),
        md("## 山名付きパノラマ (静止画)"),
        code('''\
title = f"{PRESET if PRESET != 'custom' else f'{LAT:.4f}N {LON:.4f}E'} - ground {res.observer_ground_m:.0f} m, camera +{CAMERA_HEIGHT_M:g} m, up to {MAX_DISTANCE_KM} km"
fig, placed = render_panorama(res, peaks, center_az=CENTER_AZ, fov_deg=FOV_DEG, show_names=SHOW_NAMES, show_elev=SHOW_ELEV, show_dist=SHOW_DIST,
                              show_occluded=SHOW_OCCLUDED, max_labels=MAX_LABELS, title=title, figsize=FIG_SIZE, equal_angle=EQUAL_ANGLE)
safe = (PRESET if PRESET != "custom" else f"{LAT:.3f}_{LON:.3f}").replace(" ", "_").replace("(", "").replace(")", "")
png = FIG_DIR / f"13_panorama_{safe}_az{CENTER_AZ:g}_fov{FOV_DEG:g}.png"
fig.savefig(png, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.show(); print("PNG saved:", png)
print(len(placed), "labels placed (labels that cannot be placed without overlap are dropped)")
'''),
        md("## 全周 (360°) と 遮蔽山岳の表示比較"),
        code('''\
fig, _ = render_panorama(res, peaks, center_az=0, fov_deg=360, show_elev=False, max_labels=60, title="360 degrees - visible peaks only", figsize=(24, 6.5), dpi=100)
fig.savefig(FIG_DIR / f"13_panorama_{safe}_360.png", dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.show()
fig, _ = render_panorama(res, peaks, center_az=CENTER_AZ, fov_deg=FOV_DEG, show_occluded=True, title="same view with occluded peaks (faint crosses)", figsize=FIG_SIZE)
plt.show()
'''),
        md("## インタラクティブ表示 (拡大・縮小・ホバー)"),
        code('''\
render_panorama_plotly(res, peaks, center_az=CENTER_AZ, fov_deg=FOV_DEG, max_labels=MAX_LABELS, title=title).show()
'''),
        md("## 観測地点と山岳の地図 (選択確認用)"),
        code('''\
COL = {"visible": "#1b7f3b", "occluded": "#b0b6bc", "undetermined": "#e0a100", "data_missing": "#c0392b"}
fig, ax = plt.subplots(figsize=(7, 7))
for st, c in COL.items():
    sel = [p for p in peaks if p["status"] == st]; ax.scatter([p["longitude"] for p in sel], [p["latitude"] for p in sel], s=26 if st == "visible" else 12, c=c, label=f"{st} ({len(sel)})")
ax.plot(LON, LAT, "k*", ms=14)
a0 = np.radians(90 - CENTER_AZ); 
for sgn in (-1, 1):
    a = np.radians(90 - (CENTER_AZ + sgn * FOV_DEG / 2)); r = MAX_DISTANCE_KM / 111
    ax.plot([LON, LON + r * np.cos(a) / np.cos(np.radians(LAT))], [LAT, LAT + r * np.sin(a)], "k--", lw=.7)
ax.set_aspect(1 / np.cos(np.radians(LAT))); ax.legend(fontsize=8); ax.set_title("Observer (star) and view sector"); plt.tight_layout(); savefig("13_map"); plt.show()
'''),
        md("## 一覧 (可視山岳)"),
        code('''\
vis = pd.DataFrame([p for p in peaks if p["status"] == "visible"])
cols = ["name_ja", "name_kana", "elevation_m", "distance_m", "azimuth_deg", "elevation_deg", "confidence", "prefectures"]
tab = vis.sort_values("azimuth_deg")[cols] if len(vis) else vis
tab = tab.assign(distance_km=(tab.distance_m / 1000).round(1)).drop(columns="distance_m") if len(vis) else tab
tab.to_csv(FIG_DIR.parent / f"13_visible_peaks_{safe}.csv", index=False); tab.round(2)
'''),
        md("""## 考察 / 制限
* 「可視」は DEM 上の地形可視性。雲・樹木・建物は未考慮。
* ラベルは重なり回避のため一部が省略される。`MAX_LABELS`・`FOV_DEG`を変えて調整できる。
* 山岳データは GSI 1003山のみ(山脈・山域は欠損)。1003山に含まれない山は表示されない。
* 出典: 国土地理院 標高タイル・日本の主な山岳標高(加工して作成)。"""),
    ])


BUILDERS = {"04": ("04_terrain_resolution_benchmark.ipynb", nb04), "05": ("05_peak_visibility.ipynb", nb05),
            "13": ("13_labeled_panorama_demo.ipynb", nb13)}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    execute = "--execute" in sys.argv
    for key, (fname, fn) in BUILDERS.items():
        if args and key not in args:
            continue
        book = fn()
        if execute:
            from nbclient import NotebookClient
            NotebookClient(book, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbf.write(book, HERE / fname)
        print("wrote", fname, "(executed)" if execute else "")


if __name__ == "__main__":
    main()
