"""Phase-3 notebooks (06 camera projection, 07 photo overlay, 08 skyline detection, 09 alignment, 14 demo).
Kept separate from _build.py / _build_phase2.py so earlier notebooks stay untouched.

Usage (from research/):  python notebooks/_build_phase3.py [--execute] [06 07 ...]
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from _build import SETUP, code, md, nb  # noqa: E402
from _build_phase2 import FIG_SETUP, FIG_SETUP_JA  # noqa: E402

HERE = Path(__file__).parent

# extra packages that Colab may lack (opencv/ipywidgets are normally pre-installed there)
SETUP3 = SETUP.replace('''    if _find_src() is None:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/ridgelineView"], check=True)
        os.chdir("/content/ridgelineView/research/notebooks")
''', '''    if _find_src() is None:
        import shutil
        REPO_DIR = Path(os.environ.get("MV_REPO_DIR", "/content/ridgelineView"))
        if (REPO_DIR / "research" / "src" / "mountview").exists():
            subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)        # reuse the existing clone and update it
        else:
            if REPO_DIR.exists(): shutil.rmtree(REPO_DIR)                                          # leftover of a failed clone (git exits with 128)
            r_ = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], capture_output=True, text=True)
            if r_.returncode: raise RuntimeError("git clone failed (check the network / the repository URL):\\n" + r_.stderr)
        os.chdir(REPO_DIR / "research" / "notebooks")
''') + '''\
def _ensure(mod, pip_name):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", pip_name], check=True)
if "google.colab" in sys.modules:
    _ensure("cv2", "opencv-python-headless"); _ensure("pillow_heif", "pillow-heif"); _ensure("ipywidgets", "ipywidgets")
    try:
        from google.colab import output as _co; _co.enable_custom_widget_manager()
    except Exception: pass
'''


def nb06():
    return nb([
        md("""# 06. カメラ投影モデル

## 1. 実験目的
360度の山岳パノラマ(方位・仰角)を、一般的なカメラ/iPhone と同じ**透視投影**で画像に変換する。360度パノラマの切り出しではなく、3次元方向ベクトル → カメラ座標系 → ピンホール(+任意でレンズ歪み) → 画素、の順に計算する。

## 2. 座標系・回転方向 (docs/CAMERA_MODEL.md と同一。OpenCV / Python / 将来の ARKit・Swift で混同しないこと)
| 項目 | 定義 |
|---|---|
| ワールド | ENU: x=東, y=北, z=上。方位は真北から時計回り、仰角は上が正。方向 d=(sin az·cos el, cos az·cos el, sin el) |
| カメラ | OpenCV 規約: x=画像右, y=画像下, z=前方(光軸) |
| 画素 | (u, v): u 右, v 下。**画素中心が整数座標** (OpenCV)。主点の既定=((W-1)/2, (H-1)/2)。ARKit は画像隅基準なので cx_arkit = cx + 0.5 |
| Yaw | 光軸の方位 (北から時計回り) |
| Pitch | 光軸の仰角 (上が正) |
| Roll | 光軸まわりの回転。**正のロール = カメラの右側が下がる** (画面上で世界が反時計回りに回る) |
| 回転行列 | R_cam_from_enu: x_cam = R · v_enu (行 = カメラの右/下/前方軸の ENU 表現) |

## 3. 方法
* 観測地点は ENU 原点。地形点は**方向**(方位・仰角)として投影する。曲率・屈折は地形側で計算済み(仰角に含まれる)。
* カメラの背後の点 (z ≤ 0) は投影しない。画像外の点は clip 指定で除外。
* 内部パラメータ fx, fy, cx, cy, image_width/height は個別に扱う。画角 → 焦点距離 fx=(W/2)/tan(hfov/2)。35mm換算焦点距離は画像対角を43.27mmに対応させる(`diagonal`)。長辺=36mm(`long_side`)とは4:3で約4%異なり、どちらを機種が使うかはEXIFから分からない → 推定扱い。
* レンズ歪み: 放射(k1,k2,k3)+接線(p1,p2) と 魚眼(Kannala-Brandt) を実装し、OpenCV と数値比較する。**実際の iPhone 画像が魚眼投影だと仮定しない。** 端末側で幾何補正済みの画像に歪み補正を二重にかけない(写真の既定は歪みなし)。
* 実験の確認事項: (a) OpenCV との一致 (b) 焦点距離・ロール・歪みによる見え方の変化 (c) カメラ変更時に地形を再計算しない。"""),
        md("## 4. セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## 5. 実験パラメータ (ここだけ変更して再実行)"),
        code('''\
#@title Parameters
OBSERVER = (37.4877, 139.9299)    # 観測地点 (緯度, 経度): 会津若松 鶴ヶ城付近
OBSERVER_GROUND_M = None          # None -> DEM
CAMERA_HEIGHT_M = 1.5
MAX_DISTANCE_KM = 100
AZ_STEP_DEG = 0.1
# --- カメラ (YAW=None: 最も仰角の高い可視山頂の方角を自動選択)
YAW, PITCH, ROLL = None, 3.0, 0.0
IMAGE_W, IMAGE_H = 4032, 3024      # 横向き。縦向きは 3024, 4032
F35_MM = 26.0                      # 35mm換算焦点距離。HFOV_DEG を指定するとそちらを優先
HFOV_DEG = None
ZOOM = 1.0                         # デジタルズーム倍率 (中央クロップ相当)
PRINCIPAL_POINT_OFFSET = (0.0, 0.0)   # 主点のずれ [px]
DISTORTION = None                  # None / {"model": "brown", "k1": -0.1, "k2": 0, "p1": 0, "p2": 0} / {"model": "fisheye", "k1": 0.02, ...}
PREVIEW_PX = 1100                  # 表示用の最大画素数 (座標は常にフル解像度)
'''),
        md("## 6. 地形の計算 (観測地点ごとに1回だけ)"),
        code('''\
import numpy as np, pandas as pd, time, json, math
from IPython.display import display, Image as IPImage
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import (Attitude, BrownConrady, Camera, Intrinsics, KannalaBrandt, horizon_line, pixel_to_az_el,
                                  project_az_el, project_skyline, skyline_columns)
from mountview.rendering.overlay import figure_to_array, figure_to_png, render_layers_rgba, render_overlay

STATE = {}
def compute_terrain(lat, lon):
    t = time.perf_counter()
    store = TileStore(cache_dir=CACHE_DIR)
    res, peaks = labeled_panorama(lat, lon, observer_ground_m=OBSERVER_GROUND_M, camera_height_m=CAMERA_HEIGHT_M, max_distance_m=MAX_DISTANCE_KM * 1000,
                                  az_step_deg=AZ_STEP_DEG, db_path=find_peak_db(SRC), store=store)
    STATE.update(res=res, peaks=peaks, observer=(lat, lon), seconds=time.perf_counter() - t)
    return STATE
compute_terrain(*OBSERVER)
res, peaks = STATE["res"], STATE["peaks"]
az, el = res.azimuth_deg, res.max_elev_deg
vis = [p for p in peaks if p["status"] == "visible"]
if YAW is None:
    best = max(vis, key=lambda p: p["elevation_deg"]); YAW = round(best["azimuth_deg"], 1)
    print("auto yaw ->", YAW, "toward", best["name_ja"], f"({best['distance_m']/1000:.1f} km, elev angle {best['elevation_deg']:.2f} deg)")
print(f"terrain computed once in {STATE['seconds']:.1f}s | peaks {len(peaks)} (visible {len(vis)}) | observer ground {res.observer_ground_m:.0f} m")

def make_camera(yaw=None, pitch=None, roll=None, w=None, h=None, f35=None, hfov=None, zoom=None, pp=None, dist=None):
    yaw = YAW if yaw is None else yaw; pitch = PITCH if pitch is None else pitch; roll = ROLL if roll is None else roll
    w = IMAGE_W if w is None else w; h = IMAGE_H if h is None else h
    f35 = F35_MM if f35 is None else f35; hfov = HFOV_DEG if hfov is None else hfov
    zoom = ZOOM if zoom is None else zoom; pp = PRINCIPAL_POINT_OFFSET if pp is None else pp; dist = DISTORTION if dist is None else dist
    K = Intrinsics.from_hfov(w, h, hfov) if hfov else Intrinsics.from_focal_35mm(w, h, f35)
    K = K.zoomed(zoom)
    K = Intrinsics(K.image_width, K.image_height, K.fx, K.fy, K.cx + pp[0], K.cy + pp[1])
    d = None
    if dist:
        d = (BrownConrady(dist.get("k1", 0), dist.get("k2", 0), dist.get("p1", 0), dist.get("p2", 0), dist.get("k3", 0)) if dist.get("model", "brown") == "brown"
             else KannalaBrandt(dist.get("k1", 0), dist.get("k2", 0), dist.get("k3", 0), dist.get("k4", 0)))
    return Camera(K, Attitude(yaw, pitch, roll), d)
cam = make_camera()
print(f"camera: {cam.intrinsics.image_width}x{cam.intrinsics.image_height}  fx={cam.intrinsics.fx:.1f}  HFOV={cam.intrinsics.hfov_deg:.1f}  VFOV={cam.intrinsics.vfov_deg:.1f}  35mm-equiv={cam.intrinsics.focal_35mm_equiv():.1f}  attitude={cam.attitude}")
ATTR = "標高: 国土地理院標高タイルを加工して作成 / 山岳: 国土地理院 日本の主な山岳標高"
BAND = res.band_max_elev_deg
'''),
        md("## 7. 360度パノラマとカメラの視野範囲\n画像4辺を逆投影して(方位, 仰角)平面に描く。ピッチ・ロールがあると視野は傾いた四角形になる。"),
        code('''\
def footprint(cam, n=60):
    K = cam.intrinsics; W, H = K.image_width, K.image_height
    us = np.r_[np.linspace(-.5, W-.5, n), np.full(n, W-.5), np.linspace(W-.5, -.5, n), np.full(n, -.5)]
    vs = np.r_[np.full(n, -.5), np.linspace(-.5, H-.5, n), np.full(n, H-.5), np.linspace(H-.5, -.5, n)]
    a, e = pixel_to_az_el(cam, us, vs); return a, e
fig, ax = plt.subplots(figsize=(16, 4.2))
ax.plot(az, el, color="#2f3e4e", lw=.8)
fa, fe = footprint(cam); c = YAW
rel = (fa - c + 180) % 360 - 180
ax.fill(c + rel, fe, color="#ffd23f", alpha=.35, label=f"camera field of view ({cam.intrinsics.hfov_deg:.0f} x {cam.intrinsics.vfov_deg:.0f} deg)")
for p in vis[:25]:
    ax.plot(p["azimuth_deg"], p["elevation_deg"], "k.", ms=4)
ax.set_xlim(0, 360); ax.set_xlabel("azimuth [deg] (north 0, clockwise)"); ax.set_ylabel("elevation angle [deg]"); ax.legend(loc="upper right"); ax.set_title("360-degree skyline and the camera footprint")
if c - 60 < 0 or c + 60 > 360: ax.text(.01, .9, "(the FOV wraps across north)", transform=ax.transAxes, fontsize=8)
savefig("06_panorama_fov"); plt.show()
'''),
        md("## 8. 透視投影後の画像 (地形レイヤー・稜線・山頂ラベル)\n座標はフル解像度の画素。表示は縮小。"),
        code('''\
fig, info = render_overlay(None, cam, az, el, peaks, layers=(az, BAND), max_px=PREVIEW_PX, attribution=ATTR, return_info=True,
                           title=f"yaw {cam.attitude.yaw_deg:.1f}  pitch {cam.attitude.pitch_deg:.1f}  roll {cam.attitude.roll_deg:.1f}  f35 {cam.intrinsics.focal_35mm_equiv():.0f} mm")
fig.savefig(FIG_DIR / "06_perspective.png", dpi=fig.dpi); display(IPImage(figure_to_png(fig)))
print(len(info["labels_placed"]), "labels placed,", len(info["labels_dropped"]), "dropped (overlap)")
'''),
        md("## 9. 広角・標準・望遠の比較 (同じ方位・ピッチ)\n35mm換算 13 / 26 / 52 / 120 mm。画角が狭いほど稜線は拡大され、少数の山が大きく写る。"),
        code('''\
FOCALS = [13, 26, 52, 120]
fig, axs = plt.subplots(2, 2, figsize=(15, 11.5))
rows = []
for ax, f in zip(axs.ravel(), FOCALS):
    c = make_camera(f35=f, hfov=None, zoom=1.0, dist=None)
    f_, i_ = render_overlay(None, c, az, el, peaks, layers=(az, BAND), max_px=800, return_info=True, max_labels=14)
    ax.imshow(figure_to_array(f_)); ax.axis("off"); ax.set_title(f"35mm-equiv {f} mm  (HFOV {c.intrinsics.hfov_deg:.0f} deg, VFOV {c.intrinsics.vfov_deg:.0f} deg)")
    rows.append(dict(f35_mm=f, hfov_deg=round(c.intrinsics.hfov_deg, 1), vfov_deg=round(c.intrinsics.vfov_deg, 1), fx_px=round(c.intrinsics.fx, 1), labels=len(i_["labels_placed"])))
plt.tight_layout(); savefig("06_focal_comparison"); plt.show(); display(pd.DataFrame(rows))
'''),
        md("## 10. ロール角による変化\nロールは光軸まわりの回転。地平線(稜線の平均的な傾き)が画像上で傾く。正のロール = カメラ右側が下がる → 画面右側の景色が上がる。"),
        code('''\
fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
for ax, r in zip(axs, (-10, 0, 10)):
    c = make_camera(roll=r)
    f_ = render_overlay(None, c, az, el, [], layers=(az, BAND), max_px=700)
    ax.imshow(figure_to_array(f_)); ax.axis("off")
    h = horizon_line(c)["segments"]
    if h:
        us, vs = h[0]; s = 700 / c.intrinsics.image_width; ax.plot(us * s, vs * s, "r--", lw=1, label="mathematical horizon (el=0)")
    ax.set_title(f"roll {r:+d} deg"); ax.legend(loc="lower left", fontsize=7)
plt.tight_layout(); savefig("06_roll"); plt.show()
'''),
        md("## 11. レンズ歪みモデルの比較\n(a) 歪み格子 (b) 歪みなし/樽型/糸巻き/魚眼で同じ稜線を投影した際の画素ずれ。(c) 逆変換(undistort)の往復誤差。\n※ 超広角だから魚眼投影とは限らない。端末補正済みの写真に歪み補正を二重にかけない。"),
        code('''\
MODELS = {"none (rectilinear)": None, "barrel k1=-0.10": {"model": "brown", "k1": -0.10}, "pincushion k1=+0.15": {"model": "brown", "k1": 0.15},
          "tangential p1=0.01": {"model": "brown", "p1": 0.01}, "fisheye (equidistant)": {"model": "fisheye"}}
fig, axs = plt.subplots(1, 5, figsize=(22, 4.4))
from mountview.projection import direction_enu
for ax, (name, d) in zip(axs, MODELS.items()):
    c = make_camera(f35=18, dist=d, pitch=0, roll=0)
    K = c.intrinsics
    for a0 in np.arange(YAW - 50, YAW + 51, 10):
        e = np.linspace(-45, 45, 200); u, v, z, ok = project_az_el(c, np.full_like(e, a0), e); ax.plot(np.where(ok, u, np.nan), np.where(ok, v, np.nan), "k", lw=.5)
    for e0 in np.arange(-40, 41, 10):
        a = np.linspace(YAW - 60, YAW + 60, 200); u, v, z, ok = project_az_el(c, a, np.full_like(a, e0)); ax.plot(np.where(ok, u, np.nan), np.where(ok, v, np.nan), "k", lw=.5)
    ax.set_xlim(0, K.image_width); ax.set_ylim(K.image_height, 0); ax.set_aspect(1); ax.grid(False); ax.set_title(name, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); savefig("06_distortion_grid"); plt.show()

rows = []
base = make_camera(f35=18, dist=None, pitch=0, roll=0)
u0, v0 = base.intrinsics.cx, base.intrinsics.cy
for name, d in MODELS.items():
    c = make_camera(f35=18, dist=d, pitch=0, roll=0)
    seg = project_skyline(c, az, el)["segments"]
    ub = skyline_columns(base, az, el); uc = skyline_columns(c, az, el)
    ok = np.isfinite(ub) & np.isfinite(uc)
    dv = np.abs(ub[ok] - uc[ok]) if ok.any() else np.array([np.nan])
    rows.append(dict(model=name, columns_compared=int(ok.sum()), mean_dv_px=round(float(np.nanmean(dv)), 2), p95_dv_px=round(float(np.nanpercentile(dv, 95)), 2), max_dv_px=round(float(np.nanmax(dv)), 2)))
display(pd.DataFrame(rows))
# undistort round trip
rng = np.random.default_rng(0); xs, ys = rng.uniform(-.6, .6, 2000), rng.uniform(-.45, .45, 2000)
rt = []
for name, d in MODELS.items():
    if d is None: continue
    cc = make_camera(dist=d).distortion; xd, yd = cc.distort(xs, ys); xu, yu = cc.undistort(xd, yd)
    rt.append(dict(model=name, max_roundtrip_error_normalized=float(np.max(np.hypot(xu - xs, yu - ys)))))
display(pd.DataFrame(rt))
'''),
        md("## 12. OpenCV との数値比較 / 投影方式の比較"),
        code('''\
import cv2
rng = np.random.default_rng(1); a = rng.uniform(0, 360, 500); e = rng.uniform(-30, 60, 500)
checks = []
for name, d, kind in [("pinhole", None, "pin"), ("brown-conrady", {"model": "brown", "k1": -.12, "k2": .03, "p1": .001, "p2": -.0008, "k3": -.004}, "pin"),
                      ("fisheye (KB)", {"model": "fisheye", "k1": .02, "k2": -.01, "k3": .003, "k4": -.0005}, "fish")]:
    c = make_camera(yaw=200, pitch=12, roll=7, hfov=100 if kind == "fish" else 70, dist=d, zoom=1.0)
    u, v, z, front = project_az_el(c, a, e)
    from mountview.projection import in_image
    ok = front & in_image(c, u, v, 2000.0)          # points up to 2000 px outside the image; grazing points (u ~ 1e15 px) are compared in float noise
    X = direction_enu(a, e)[ok] * 1000
    if kind == "pin":
        ref, _ = cv2.projectPoints(X, cv2.Rodrigues(c.R)[0], np.zeros(3), c.intrinsics.K, None if c.distortion is None else c.distortion.cv_coeffs())
    else:
        ref, _ = cv2.fisheye.projectPoints((X @ c.R.T).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c.intrinsics.K, c.distortion.cv_coeffs())
    err = np.abs(ref.reshape(-1, 2) - np.stack([u[ok], v[ok]], 1))
    checks.append(dict(model=name, n_compared=int(ok.sum()), n_in_front_but_far_outside=int(front.sum() - ok.sum()), max_abs_diff_px=float(err.max()), mean_abs_diff_px=float(err.mean())))
CHECK_DF = pd.DataFrame(checks); display(CHECK_DF)
assert CHECK_DF.max_abs_diff_px.max() < 1e-6, "projection disagrees with OpenCV"

th = np.linspace(0.001, np.radians(85), 400)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
from mountview.projection.lens_distortion import equidistant_radius, equisolid_radius, perspective_radius, stereographic_radius
for nm, fn in [("rectilinear  r=f tan(t)", perspective_radius), ("equidistant r=f t", equidistant_radius), ("stereographic r=2f tan(t/2)", stereographic_radius), ("equisolid r=2f sin(t/2)", equisolid_radius)]:
    axs[0].plot(np.degrees(th), fn(th), label=nm)
    axs[1].plot(np.degrees(th), fn(th) / perspective_radius(th), label=nm)
axs[0].set_ylim(0, 4); axs[0].set_xlabel("angle from optical axis [deg]"); axs[0].set_ylabel("image radius / f"); axs[0].legend(fontsize=8)
axs[1].set_xlabel("angle from optical axis [deg]"); axs[1].set_ylabel("radius relative to rectilinear"); axs[1].axvline(33, color="gray", ls=":"); axs[1].text(34, .15, "half-HFOV of a 66 deg lens", fontsize=8)
plt.suptitle("Projection families (same f): they agree near the axis; the gap grows with the field angle"); plt.tight_layout(); savefig("06_projection_families"); plt.show()
'''),
        md("## 13. インタラクティブ操作 (地形を再計算せずに描画のみ更新)\nスライダーを動かしても DEM 取得・地形計算は走らない。観測地点を変えるときだけ下のボタンで再計算する。"),
        code('''\
import ipywidgets as W
ST = dict(continuous_update=False, layout=W.Layout(width="340px"), style={"description_width": "70px"})
w = dict(
    yaw=W.FloatSlider(value=float(YAW), min=0, max=360, step=0.5, description="yaw", **ST),
    pitch=W.FloatSlider(value=PITCH, min=-30, max=60, step=0.25, description="pitch", **ST),
    roll=W.FloatSlider(value=ROLL, min=-45, max=45, step=0.25, description="roll", **ST),
    f35=W.FloatLogSlider(value=F35_MM, base=10, min=1, max=2.5, step=0.01, description="f35 [mm]", **ST),
    zoom=W.FloatSlider(value=ZOOM, min=1, max=10, step=0.1, description="zoom", **ST),
    size=W.Dropdown(options=[("4032x3024 landscape", (4032, 3024)), ("3024x4032 portrait", (3024, 4032)), ("1920x1080 (16:9)", (1920, 1080)), ("2000x2000", (2000, 2000))], value=(IMAGE_W, IMAGE_H), description="size"),
    k1=W.FloatSlider(value=0, min=-0.4, max=0.4, step=0.005, description="k1", **ST),
    k2=W.FloatSlider(value=0, min=-0.2, max=0.2, step=0.005, description="k2", **ST),
    p1=W.FloatSlider(value=0, min=-0.02, max=0.02, step=0.0005, description="p1", **ST),
    p2=W.FloatSlider(value=0, min=-0.02, max=0.02, step=0.0005, description="p2", **ST),
    layers=W.Checkbox(value=True, description="terrain layers"), labels=W.Checkbox(value=True, description="peak labels"),
)
lat_w = W.FloatText(value=OBSERVER[0], description="lat", layout=W.Layout(width="200px")); lon_w = W.FloatText(value=OBSERVER[1], description="lon", layout=W.Layout(width="200px"))
btn = W.Button(description="recompute terrain for this location", button_style="warning"); status = W.HTML()
img = W.Image(format="png", layout=W.Layout(max_width="100%"))
def redraw(*_):
    t = time.perf_counter()
    dist = None if not (w["k1"].value or w["k2"].value or w["p1"].value or w["p2"].value) else {"model": "brown", "k1": w["k1"].value, "k2": w["k2"].value, "p1": w["p1"].value, "p2": w["p2"].value}
    c = make_camera(yaw=w["yaw"].value, pitch=w["pitch"].value, roll=w["roll"].value, w=w["size"].value[0], h=w["size"].value[1], f35=w["f35"].value, hfov=None, zoom=w["zoom"].value, dist=dist)
    r_, p_ = STATE["res"], STATE["peaks"]
    f_ = render_overlay(None, c, r_.azimuth_deg, r_.max_elev_deg, p_ if w["labels"].value else [], layers=(r_.azimuth_deg, r_.band_max_elev_deg) if w["layers"].value else None, max_px=900, attribution=ATTR)
    img.value = figure_to_png(f_)
    status.value = f"HFOV {c.intrinsics.hfov_deg:.1f} deg | VFOV {c.intrinsics.vfov_deg:.1f} deg | render {1000*(time.perf_counter()-t):.0f} ms (terrain computed {STATE['seconds']:.1f}s once, at {STATE['observer'][0]:.4f},{STATE['observer'][1]:.4f})"
def recompute(_):
    status.value = "computing terrain..."; compute_terrain(lat_w.value, lon_w.value); redraw()
for x in w.values(): x.observe(redraw, names="value")
btn.on_click(recompute)
display(W.VBox([W.HBox([W.VBox([w["yaw"], w["pitch"], w["roll"], w["f35"], w["zoom"], w["size"]]), W.VBox([w["k1"], w["k2"], w["p1"], w["p2"], w["layers"], w["labels"]])]), W.HBox([lat_w, lon_w, btn]), status, img]))
redraw()
'''),
        md("## 14. カメラ変更の処理時間 (地形は再計算しない)"),
        code('''\
rng = np.random.default_rng(3); times = []
for _ in range(12):
    c = make_camera(yaw=rng.uniform(0, 360), pitch=rng.uniform(-5, 20), roll=rng.uniform(-15, 15), f35=float(rng.choice([13, 26, 52, 77])), dist=None)
    t = time.perf_counter(); render_layers_rgba(c, az, BAND, max_px=900); t1 = time.perf_counter() - t
    t = time.perf_counter(); project_skyline(c, az, el); t2 = time.perf_counter() - t
    times.append((t1 * 1000, t2 * 1000))
tm = pd.DataFrame(times, columns=["layers_render_ms", "skyline_projection_ms"])
display(tm.describe().loc[["mean", "min", "max"]].round(1))
print(f"terrain computation (once per location): {STATE['seconds']:.1f} s vs. per-camera-change cost above (no DEM access)")
'''),
        md("## 15. 結果の保存 (JSON) と Swift 比較用の基準データ"),
        code('''\
from mountview.experiment import save_run
from mountview.projection.reference import build_reference_cases, check_reference
ref = build_reference_cases(); assert check_reference(ref) < 1e-6
REF_PATH = Path(RESULTS_DIR).parent.parent / "benchmarks" / "reference" / "camera_projection_reference.json"
REF_PATH.parent.mkdir(parents=True, exist_ok=True); REF_PATH.write_text(json.dumps(ref, indent=1))
path, _ = save_run("06_camera_projection", dict(observer=OBSERVER, yaw=float(YAW), pitch=PITCH, roll=ROLL, image=[IMAGE_W, IMAGE_H], f35_mm=F35_MM, hfov_deg=HFOV_DEG, zoom=ZOOM, distortion=DISTORTION,
                   max_distance_km=MAX_DISTANCE_KM), dict(terrain_seconds=STATE["seconds"], n_peaks=len(peaks)),
                   metrics=dict(opencv_agreement=CHECK_DF.to_dict(orient="records"), camera_update_ms=tm.mean().round(1).to_dict(),
                                camera=cam.to_dict(), reference_file=str(REF_PATH.name)), out_dir=RESULTS_DIR,
                   notes="projection verified against OpenCV (pinhole, Brown-Conrady, fisheye); no real-photo accuracy evaluated here")
print("saved", path, "| reference cases:", len(ref["cases"]))
'''),
        md("""## 16. 考察・限界
* 透視投影は OpenCV の `projectPoints` / `fisheye.projectPoints` と 1e-6 画素以内で一致(上表)。数式の正しさの確認であり、**実カメラとの一致精度は未評価**(実写真は 07 以降)。
* 地形計算は観測地点が変わらない限り再利用される。カメラ変更の描画は数十〜数百ミリ秒(Python)。
* レンズ歪みは既定オフ。端末が補正済みの画像に追加の歪みを与えない。歪みを推定対象にするのは位置合わせの第4段階のみ(09)。
* 35mm換算の解釈(対角/長辺)に約4%の不確実性がある。焦点距離は位置合わせで最終的に画像から推定する。
* 縦向き画像: `rotated90` + roll ∓90 と等価(単体テストで確認)。EXIFの回転は 07 で読み込み時に適用済み。
* 地形は DEM 由来(樹木・建物・雲を含まない)。"""),
    ])


def nb07():
    return nb([
        md("""# 07. 実写真との重ね合わせ (手動)

## 1. 目的
利用者の風景写真に、DEMから計算した山岳地形(稜線・山名・標高・距離)を**カメラパラメータを変えて再投影**しながら手動で重ね合わせる。自動補正は使わない。稜線を単純に平行移動するのではなく、Yaw/Pitch/Roll・焦点距離・主点・歪みを変更して 06 の投影で再描画する。

## 2. 使い方
1. Colab: 下の `PHOTO_PATH = None` のままセルを実行 → アップロードダイアログ(JPEG/PNG/HEIC)。ローカル/Drive: `PHOTO_PATH` にパスを指定。写真が無い場合は**合成写真(地形から生成した人工画像)**で動作を確認する。
2. EXIFのGPSがあれば観測地点に使う。無ければ `OBSERVER` に緯度経度を入力する(必須)。
3. スライダーで合わせる。観測地点・高さを変えたら「apply location」で地形を再計算(それ以外のスライダー操作では地形を再計算しない)。
4. 「save」で調整結果(JSON)・PNGを `research/results/user/<photo_id>/` に保存。次回 `LOAD_ADJUSTMENT` で再読み込みできる。

## 3. 重要な注意
* **EXIFの値と推定値は区別して表示**する(source 列: exif / estimated / assumed / user)。画角を35mm換算から推定する際の対角/長辺の解釈差(4:3で約4%)は不確実性として残る。
* **手動で合わせたカメラ姿勢を真値とみなさない。** 手動調整は DEM・観測点・高度・歪みの誤差まで吸収してしまう。末尾の「誤差の切り分け」で、残差が「姿勢で吸収できる滑らかな成分」か「地形・検出由来の細かい成分」かを分けて示す。
* 合成写真の結果は**アルゴリズムの確認**であり、実景の精度ではない。
* **個人写真・GPS を GitHub にコミットしない**: 出力先 `research/results/user/` と `data/user_photos/` は .gitignore 済み。共有する前に EXIF/GPS を確認すること。"""),
        md("## 4. セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## 5. パラメータ (ここだけ変更)"),
        code("""\
#@title Parameters
PHOTO_PATH = None            # 例: "/content/drive/MyDrive/IMG_0001.HEIC"。None: Colabならアップロード、それ以外は合成写真
UPLOAD_IN_COLAB = True
OBSERVER = (37.4877, 139.9299)   # 撮影地点 (緯度, 経度)。EXIFにGPSがあれば None にするとEXIFを使う。写真が無い場合の合成デモの地点
OBSERVER_GROUND_M = None     # 撮影地点の地面標高 [m]。None -> DEM
CAMERA_HEIGHT_M = 1.5        # 地面からカメラまで [m]
YAW, PITCH, ROLL = None, 0.0, 0.0     # YAW=None: EXIFの撮影方向 -> 無ければ最も仰角の高い可視山頂の方角(推測)
F35_MM, HFOV_DEG = None, None         # None: EXIFの35mm換算から推定 / 無ければ仮定値
MAX_DISTANCE_KM = 100
MAX_PIXELS = 24_000_000      # これを超える画像は縮小して読み込む
PREVIEW_PX = 1300            # 調整中の表示サイズ (座標はフル解像度のまま)
PHOTO_ID = None              # None -> ファイル名
LOAD_ADJUSTMENT = None       # 保存済みJSONのパス
ANNOTATION_PATH = None       # 08で作成した正解稜線JSON (任意)
OUTPUT_DIR = None            # None -> research/results/user
"""),
        md("## 6. 写真の読み込み (EXIF Orientation を適用)"),
        code("""\
import numpy as np, pandas as pd, time, json, math
from IPython.display import display, Image as IPImage
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import Attitude, BrownConrady, Camera, Intrinsics, project_az_el
from mountview.photo import PhotoError, estimate_intrinsics, load_image
from mountview.photo.adjustment import adjustment_dict, load_adjustment, save_adjustment
from mountview.photo.synthetic import render_synthetic_photo
from mountview.rendering.overlay import figure_to_png, render_overlay
from mountview.alignment.errors import decompose_residual, skyline_errors
from mountview.evaluation.annotations import load_annotation, skyline_to_columns

OUT_ROOT = Path(OUTPUT_DIR) if OUTPUT_DIR else Path(RESULTS_DIR) / "user"
photo = None; SYNTHETIC = False
try:
    if PHOTO_PATH:
        photo = load_image(PHOTO_PATH, max_pixels=MAX_PIXELS); PHOTO_ID = PHOTO_ID or Path(PHOTO_PATH).stem
    elif "google.colab" in sys.modules and UPLOAD_IN_COLAB:
        from google.colab import files
        up = files.upload(); name, data = next(iter(up.items())); photo = load_image(data, max_pixels=MAX_PIXELS); PHOTO_ID = PHOTO_ID or Path(name).stem
except PhotoError as e:
    print("!! 画像を読み込めません:", e); raise
if photo is None:
    SYNTHETIC = True; PHOTO_ID = PHOTO_ID or "synthetic_demo"
    print("写真が指定されていないため、地形から生成した【合成写真】で動作確認します (実景ではありません)。")
else:
    meta = photo.meta
    rows = [dict(item=k, value=v, source=meta.source.get(k)) for k, v in meta.values.items()]
    display(pd.DataFrame(rows)); print("size (upright):", photo.size, "| stored:", photo.stored_size, "| EXIF orientation applied:", photo.orientation_applied)
    for w_ in meta.warnings: print("warning:", w_)
"""),
        md("## 7. 撮影地点の決定と地形の計算 (1回だけ)"),
        code("""\
meta_vals = {} if SYNTHETIC else photo.meta.values
meta_src = {} if SYNTHETIC else photo.meta.source
if OBSERVER is not None:
    lat0, lon0 = OBSERVER; obs_src = "user"
elif meta_vals.get("lat") is not None:
    lat0, lon0 = meta_vals["lat"], meta_vals["lon"]; obs_src = "exif"
else:
    raise ValueError("撮影地点が不明です: EXIFにGPSがありません。OBSERVER = (緯度, 経度) を指定してください。")
print(f"observer ({lat0:.5f}, {lon0:.5f}) from {obs_src}" + (f" | EXIF GPS accuracy {meta_vals['gps_accuracy_m']:.0f} m" if meta_vals.get("gps_accuracy_m") else ""))
STATE = {}
def compute_terrain(lat, lon, ground, cam_h):
    t = time.perf_counter(); store = TileStore(cache_dir=CACHE_DIR)
    res, peaks = labeled_panorama(lat, lon, observer_ground_m=ground, camera_height_m=cam_h, max_distance_m=MAX_DISTANCE_KM * 1000, az_step_deg=0.1,
                                  db_path=find_peak_db(SRC), store=store)
    STATE.update(res=res, peaks=peaks, observer=(lat, lon), ground=ground, cam_h=cam_h, seconds=time.perf_counter() - t)
compute_terrain(lat0, lon0, OBSERVER_GROUND_M, CAMERA_HEIGHT_M)
res, peaks = STATE["res"], STATE["peaks"]; vis = [p for p in peaks if p["status"] == "visible"]
az, el = res.azimuth_deg, res.max_elev_deg
print(f"terrain: {STATE['seconds']:.1f}s, ground {res.observer_ground_m:.0f} m, peaks {len(peaks)} (visible {len(vis)})")
ATTR = "標高: 国土地理院標高タイルを加工して作成 / 山岳: 国土地理院 日本の主な山岳標高"
"""),
        md("## 8. 初期カメラ (値の出所を明示)"),
        code("""\
SYN_TRUTH = None
if SYNTHETIC:
    best = max(vis, key=lambda p: p["elevation_deg"])
    true_cam = Camera(Intrinsics.from_focal_35mm(2016, 1512, 26.0), Attitude(round(best["azimuth_deg"], 1) + 2.0, 2.0, 1.5))
    img_syn, truth = render_synthetic_photo(true_cam, az, res.band_max_elev_deg, el, seed=3, clouds=1, pole=True)
    class _P: pass
    photo = _P(); photo.image = img_syn; photo.size = img_syn.size; photo.meta = None; SYN_TRUTH = (true_cam, truth)
W_, H_ = photo.size
prov = []
def pick_yaw():
    if YAW is not None: return YAW, "user"
    if meta_vals.get("heading_deg") is not None: return meta_vals["heading_deg"], "exif" + ("" if meta_vals.get("heading_ref") == "true" else " (magnetic/unknown reference -> uncertain)")
    best = max(vis, key=lambda p: p["elevation_deg"]); return round(best["azimuth_deg"], 1), f"assumed (toward {best['name_ja']})"
yaw0, yaw_src = pick_yaw(); prov.append(("yaw", yaw0, yaw_src)); prov += [("pitch", PITCH, "user"), ("roll", ROLL, "user")]
K0, kinfo, kw = estimate_intrinsics(photo.meta if photo.meta else __import__("mountview.photo", fromlist=["PhotoMeta"]).PhotoMeta(), W_, H_, hfov_deg=HFOV_DEG, f35_mm=F35_MM)
if SYNTHETIC: K0 = Intrinsics.from_focal_35mm(W_, H_, 26.0 * 1.08); kinfo = dict(source="assumed", note="synthetic demo: deliberately 8% off the truth")
prov.append(("focal / fov", f"{K0.focal_35mm_equiv():.1f} mm-eq ({K0.hfov_deg:.1f} deg)", f"{kinfo['source']}: {kinfo['note']}"))
for w_ in kw: print("warning:", w_)
display(pd.DataFrame(prov, columns=["parameter", "initial value", "source"]))
cam0 = Camera(K0, Attitude(yaw0, PITCH, ROLL))
if LOAD_ADJUSTMENT:
    d_, cam0 = load_adjustment(LOAD_ADJUSTMENT); print("loaded adjustment:", LOAD_ADJUSTMENT, "| method:", d_["method"])
"""),
        md("## 9. 重ね合わせの手動調整 (地形は再計算しない)"),
        code("""\
import ipywidgets as W
prev = photo.image.copy(); prev.thumbnail((PREVIEW_PX, PREVIEW_PX))
ST = dict(continuous_update=False, layout=W.Layout(width="360px"), style={"description_width": "78px"})
def slider(name, val, lo, hi, step): 
    s = W.FloatSlider(value=val, min=lo, max=hi, step=step, description=name, readout_format=".2f", **ST); t = W.FloatText(value=val, layout=W.Layout(width="90px")); W.link((s, "value"), (t, "value")); return s, t
yaw_s, yaw_t = slider("yaw", cam0.attitude.yaw_deg, 0, 360, 0.05); pitch_s, pitch_t = slider("pitch", cam0.attitude.pitch_deg, -30, 60, 0.05); roll_s, roll_t = slider("roll", cam0.attitude.roll_deg, -45, 45, 0.05)
f_s, f_t = slider("f35 [mm]", round(cam0.intrinsics.focal_35mm_equiv(), 2), 8, 300, 0.1)
cx_s, _ = slider("cx offset px", 0.0, -0.1 * W_, 0.1 * W_, 1.0); cy_s, _ = slider("cy offset px", 0.0, -0.1 * H_, 0.1 * H_, 1.0)
k1_s, _ = slider("k1", 0.0, -0.3, 0.3, 0.002); k2_s, _ = slider("k2", 0.0, -0.2, 0.2, 0.002); p1_s, _ = slider("p1", 0.0, -0.02, 0.02, 0.0002); p2_s, _ = slider("p2", 0.0, -0.02, 0.02, 0.0002)
a_s, _ = slider("line alpha", 0.95, 0.1, 1.0, 0.05); lw_s, _ = slider("line px", 0.0, 0.0, 12.0, 0.5); la_s, _ = slider("terrain tint", 0.0, 0.0, 0.8, 0.05)
names_c = W.Checkbox(value=True, description="peak names"); elev_c = W.Checkbox(value=True, description="elevation"); dist_c = W.Checkbox(value=True, description="distance"); mark_c = W.Checkbox(value=True, description="markers")
lat_w = W.FloatText(value=lat0, description="lat", layout=W.Layout(width="190px")); lon_w = W.FloatText(value=lon0, description="lon", layout=W.Layout(width="190px"))
gr_w = W.FloatText(value=float(res.observer_ground_m), description="ground m", layout=W.Layout(width="190px")); ch_w = W.FloatText(value=CAMERA_HEIGHT_M, description="cam h m", layout=W.Layout(width="190px"))
apply_b = W.Button(description="apply location (recompute terrain)", button_style="warning"); save_b = W.Button(description="save adjustment + PNGs", button_style="success")
status = W.HTML(); img = W.Image(format="png", layout=W.Layout(max_width="100%"))
def current_camera():
    K = Intrinsics.from_focal_35mm(W_, H_, f_s.value); K = Intrinsics(W_, H_, K.fx, K.fy, K.cx + cx_s.value, K.cy + cy_s.value)
    d = None if not (k1_s.value or k2_s.value or p1_s.value or p2_s.value) else BrownConrady(k1_s.value, k2_s.value, p1_s.value, p2_s.value)
    return Camera(K, Attitude(yaw_s.value, pitch_s.value, roll_s.value), d)
def draw(*_):
    t = time.perf_counter(); c = current_camera(); r_, p_ = STATE["res"], STATE["peaks"]
    f_ = render_overlay(prev, c, r_.azimuth_deg, r_.max_elev_deg, p_, layers=(r_.azimuth_deg, r_.band_max_elev_deg) if la_s.value > 0 else None, layer_alpha=la_s.value,
                        sky_alpha=a_s.value, sky_width_px=(lw_s.value or None), show_names=names_c.value, show_elev=elev_c.value, show_dist=dist_c.value, show_markers=mark_c.value,
                        max_px=PREVIEW_PX, attribution=ATTR, font_px=PREVIEW_PX / 70)
    img.value = figure_to_png(f_); import matplotlib; del f_
    status.value = f"HFOV {c.intrinsics.hfov_deg:.1f} | VFOV {c.intrinsics.vfov_deg:.1f} deg | draw {1000*(time.perf_counter()-t):.0f} ms | terrain from ({STATE['observer'][0]:.4f},{STATE['observer'][1]:.4f}) computed once ({STATE['seconds']:.1f}s)"
for x in (yaw_s, pitch_s, roll_s, f_s, cx_s, cy_s, k1_s, k2_s, p1_s, p2_s, a_s, lw_s, la_s, names_c, elev_c, dist_c, mark_c): x.observe(draw, names="value")
def on_apply(_):
    status.value = "computing terrain ..."; compute_terrain(lat_w.value, lon_w.value, gr_w.value, ch_w.value); draw()
apply_b.on_click(on_apply)
def on_save(_):
    c = current_camera(); d = OUT_ROOT / PHOTO_ID; d.mkdir(parents=True, exist_ok=True); r_, p_ = STATE["res"], STATE["peaks"]
    adj = adjustment_dict(PHOTO_ID, STATE["observer"], c, observer_ground_m=float(r_.observer_ground_m), camera_height_m=STATE["cam_h"], image_size=[W_, H_],
                          provenance={k: dict(value=str(v), source=s) for k, v, s in prov} | dict(observer=dict(value=list(STATE["observer"]), source=obs_src)),
                          method="manual", notes="manual overlay; NOT a ground-truth pose", extra=dict(synthetic=SYNTHETIC))
    save_adjustment(d / "adjustment.json", adj)
    photo.image.save(d / "original.png")
    for name, kw_ in [("terrain_projection", dict(photo=None, layers=(r_.azimuth_deg, r_.band_max_elev_deg), peaks=[])), ("overlay_skyline", dict(photo=photo.image, peaks=[])),
                      ("overlay_labeled", dict(photo=photo.image, peaks=p_, show_markers=True))]:
        f_ = render_overlay(kw_.pop("photo"), c, r_.azimuth_deg, r_.max_elev_deg, kw_.pop("peaks"), max_px=2400, attribution=ATTR, sky_alpha=a_s.value, sky_width_px=(lw_s.value or None), **kw_)
        f_.savefig(d / f"{name}.png", dpi=f_.dpi); del f_
    status.value = f"saved to {d}"
save_b.on_click(on_save)
yaw_s.value = cam0.attitude.yaw_deg
display(W.VBox([W.HBox([W.VBox([W.HBox([yaw_s, yaw_t]), W.HBox([pitch_s, pitch_t]), W.HBox([roll_s, roll_t]), W.HBox([f_s, f_t]), cx_s, cy_s]), W.VBox([k1_s, k2_s, p1_s, p2_s, a_s, lw_s, la_s])]),
                W.HBox([names_c, elev_c, dist_c, mark_c]), W.HBox([lat_w, lon_w, gr_w, ch_w]), W.HBox([apply_b, save_b]), status, img]))
draw()
"""),
        md("## 10. 現在のカメラでの出力 (静止画)"),
        code("""\
c = current_camera(); r_, p_ = STATE["res"], STATE["peaks"]
panels = [("original", dict(photo=photo.image, show_markers=False, peaks=[], az=None)), ("terrain projection", dict(photo=None, peaks=[], layers=(r_.azimuth_deg, r_.band_max_elev_deg), az=r_.azimuth_deg)),
          ("skyline on photo", dict(photo=photo.image, peaks=[], az=r_.azimuth_deg)), ("labelled", dict(photo=photo.image, peaks=p_, az=r_.azimuth_deg))]
from mountview.rendering.overlay import figure_to_array
fig, axs = plt.subplots(2, 2, figsize=(15, 11.2))
for ax, (title, kw_) in zip(axs.ravel(), panels):
    az_ = kw_.pop("az"); f_ = render_overlay(kw_.pop("photo"), c, az_, None if az_ is None else r_.max_elev_deg, kw_.pop("peaks"), max_px=900, attribution=ATTR if title == "labelled" else None, **kw_)
    ax.imshow(figure_to_array(f_)); ax.set_title(title); ax.axis("off")
plt.tight_layout(); savefig("07_overlay_panels"); plt.show()
print("synthetic demo image" if SYNTHETIC else "real photo")
"""),
        md("""## 11. 評価と誤差の切り分け
正解稜線(08で作成した `ANNOTATION_PATH`)があれば、現在のカメラによる予測稜線との差を計算する。合成写真では地形から作った真の稜線を使う(**アルゴリズム確認のみ**)。

誤差を `a + b·x + c·x²`(オフセット→pitch、傾き→roll、曲率→画角で吸収されうる成分) と、それで説明できない残差(地形/DEM・検出ノイズ等)に分ける。これは**どのパラメータが間違っているかの証明ではない**(滑らかな地形誤差もこの形で現れうる)。"""),
        code("""\
c = current_camera(); r_ = STATE["res"]
if ANNOTATION_PATH:
    ann = load_annotation(ANNOTATION_PATH); gt = skyline_to_columns(ann, W_); gt_src = "annotation (human)"
elif SYNTHETIC:
    gt = SYN_TRUTH[1]["skyline_v"].copy()
    for x0, x1 in SYN_TRUTH[1]["uncertain_x_ranges"]: gt[int(max(0, x0)):int(x1) + 1] = np.nan
    gt_src = "synthetic truth (algorithm check only)"
else:
    gt = None
if gt is None:
    print("正解稜線がありません。08 の注釈ツールで作成するか ANNOTATION_PATH を指定してください。")
else:
    m = skyline_errors(c, r_.azimuth_deg, r_.max_elev_deg, gt)
    dec = decompose_residual(m["error_px"])
    print("ground truth:", gt_src); display(pd.DataFrame([dict(metric=k, px=m["px"][k], deg=m["deg"][k]) for k in ("n", "mae", "rmse", "median", "p95", "max", "bias")]))
    print(f"coverage (evaluated columns where a prediction exists): {m['coverage']:.1%}  of {m['n_evaluated']} annotated columns")
    print("residual decomposition [px]:", {k: round(v, 2) for k, v in dec.items() if k != 'n'})
    fig, ax = plt.subplots(figsize=(13, 3.2)); ax.plot(m["error_px"], lw=.7); ax.axhline(0, color="k", lw=.5); ax.set_xlabel("image column x"); ax.set_ylabel("pred - gt [px] (+ = lower)"); ax.set_title(f"skyline error vs {gt_src}"); savefig("07_error_vs_x"); plt.show()
    if SYNTHETIC:
        tc = SYN_TRUTH[0]
        print(f"pose error vs truth (synthetic only): yaw {c.attitude.yaw_deg - tc.attitude.yaw_deg:+.2f}, pitch {c.attitude.pitch_deg - tc.attitude.pitch_deg:+.2f}, roll {c.attitude.roll_deg - tc.attitude.roll_deg:+.2f} deg; f35 {c.intrinsics.focal_35mm_equiv():.1f} vs {tc.intrinsics.focal_35mm_equiv():.1f} mm")
"""),
        md("""## 12. 考察・限界
* 06 で投影の数式は検証済み。本ノートブックの手動調整は**実写真の精度評価ではない**。実写真(会津若松周辺)が提供され次第、手動調整→残差分解→注釈との比較の順で評価する。
* 画角はEXIFの35mm換算から推定(対角換算)。機種により長辺換算の場合があり、約4%の差が生じる → スライダーで調整し、最終値は画像から推定する。
* HEIC は pillow-heif がある場合に読める(Colab では自動インストール)。
* 山の見えは地形のみ(樹木・建物・雲を含まない)。"""),
    ])


def nb11():
    return nb([
        md("""# 11. 山頂の過小評価と対策 (人工地形)

## 1. 目的
点サンプリングの稜線計算は、サンプル間に挟まれた鋭い山頂を取りこぼす(稜線が低く出る)。**人工地形**で過小評価の大きさを定量化し、対策を比較する。

## 2. 設定と重要な注意
* 地形: 平坦な基準面上のガウス型の山頂 h = H·exp(-(d/σ)²)。σ(山頂の鋭さ)と観測点からの距離 D、方位(サンプル位相)を変えた格子。高さ H は頂点の見かけ仰角が距離によらず一定(既定1.5°)になるよう設定(近距離の山の裾野が遠方の山の測定を隠さないため)。**人工地形であり、実際の山の形・DEMの誤差は含まない。実景での過小評価量ではない。**
* 真値は2種類: **A: 解析的な山頂**(連続面の最大) / **B: 10m級DEMで表現できる最大**(z14タイルの局所最大)。DEM自体が表現できない鋭さまでは取り戻せないので、**対策の効果は B 基準で評価**し、A は残る限界として併記。
* 過小評価 = 真値の仰角 − 計算スカイラインの山頂付近の最大(度)。画素換算は f=3028 px(26mm換算, 4032px)で 1° ≈ 53 px。
* 比較する方式: (D) 現状 点サンプリング / (D2) 方位刻みを細かく / (P) 最大値保持ピラミッド(各画素=画素内の最大; モデル) / (L) DB座標周りの局所高密度サンプリング / (A) 適応的な光線方向の再サンプリング / (組合せ)。地形メッシュ描画は**未実装**(考察のみ)。
* **DBの公称標高を無条件で稜線に入れない**: (L) は DEM を細かく再サンプルするだけで、採用値は常に DEM 由来(DB標高は使わない)。公称標高とDEMの差は診断(取りこぼしうる量の上限の目安)として出し、稜線には入れない。(Lg) は差が許容を超える候補を採用しない厳格版で、DEMが解像できない鋭い山頂まで除外される副作用を示す。負の対照として「公称標高を直接投入」した場合の誤スパイクも測る。
* 最大値保持ピラミッドは、GSIの粗いズームのタイルがどう作られているかとは無関係な**モデル**。実タイルの生成方法の確認は未実施。"""),
        md("## 3. セットアップ"), code(SETUP3), code(FIG_SETUP),
        md("## 4. 実験パラメータ"),
        code("""\
#@title Parameters
OBS = (36.0, 138.0); OBS_GROUND_M = 0.0; CAMERA_H = 1.5     # 観測点 (人工地形なので位置は任意)
APEX_DEG = 1.5                                              # 各山頂の頂点の見かけ仰角 [deg]。距離によらず同じにして、近い山の裾野が遠い山の測定を隠さないようにする
SIGMAS_M = [15, 30, 60, 120, 250]                           # 山頂の鋭さ σ [m] (FWHM ≈ 1.67σ)
DISTANCES_KM = [5, 15, 30, 60, 100]
PHASES = 4                                                  # 各セルの方位位相 (サンプル格子に対する山頂の位置)
AZ_STEP_DEG = 0.1
EXTRA_AZ_STEPS = [0.05, 0.02]                               # 方位刻みを細かくする比較
DB_POSITION_ERRORS_M = [0, 50, 100, 300]                    # DB座標の位置誤差の想定
DB_ELEV_ERRORS_M = [0, 30, 100]                             # DB公称標高の誤差の想定
PATCH_RADIUS_M, PATCH_STEP_M = 200.0, 4.0                   # (L) の局所サンプリング
NOMINAL_TOL_M = 20.0                                        # DB標高とDEM局所最大の許容差
F_PX = 3028.0                                               # 画素換算用 (26mm換算, 4032px)
"""),
        md("## 5. 人工地形の生成"),
        code("""\
import numpy as np, pandas as pd, time, json
from mountview.terrain import PanoramaParams, compute_panorama
from mountview.terrain.synthetic_terrain import FunctionStore, summit_at
from mountview.terrain.refine import inject_nominal_elevation, refine_adaptive_alongray, refine_at_candidates
from mountview.dem.tiles import DemSampler
from mountview.geodesy.coords import geodesic_inverse, geodetic_to_enu
lat0, lon0 = OBS
summits, meta = [], []
n = 0
for si, sg in enumerate(SIGMAS_M):
    for di, dk in enumerate(DISTANCES_KM):
        for ph in range(PHASES):
            az = (3.6 * n + AZ_STEP_DEG * ((n * 0.6180339887) % 1.0)) % 360.0          # quasi-random phase inside one azimuth bin
            Rm = 6371008.8; Hm = dk * 1000.0 * np.tan(np.radians(APEX_DEG)) + (dk * 1000.0) ** 2 / (2 * Rm) + CAMERA_H     # summit height giving apex elevation APEX_DEG
            summits.append(summit_at(lat0, lon0, az, dk * 1000.0, Hm, sg, f"s{sg}_d{dk}_{ph}")); meta.append(dict(sigma_m=sg, dist_km=dk, phase=ph, az=az, height_m=Hm)); n += 1
M = pd.DataFrame(meta); print(len(summits), "summits; spacing 3.6 deg; flat base 0 m; observer eye", OBS_GROUND_M + CAMERA_H, "m")
store_pt = FunctionStore(summits, 0.0, "point", tmp="/tmp/mv_study_pt"); store_mx = FunctionStore(summits, 0.0, "max", tmp="/tmp/mv_study_mx")
def params(step=AZ_STEP_DEG): return PanoramaParams(lat0, lon0, camera_height_m=CAMERA_H, observer_ground_m=OBS_GROUND_M, max_distance_m=max(DISTANCES_KM) * 1000.0 * 1.01, az_step_deg=step)
def ang(lat, lon, h):
    e, nn, u = geodetic_to_enu(lat, lon, h, lat0, lon0, OBS_GROUND_M + CAMERA_H); return float(np.degrees(np.arctan2(u, np.hypot(e, nn))))
# truth A: analytic summit.  truth B: best the z14 tiles (7.6 m px) can represent = max of the point-sampled z14 DEM in a patch around the summit
sm_pt = DemSampler(store_pt)
truthA, truthB = [], []
for s in summits:
    truthA.append(ang(s.lat, s.lon, s.height_m))
    d = np.arange(-120, 120.1, 1.5); de, dn = np.meshgrid(d, d)
    lat = s.lat + dn / 111132.0; lon = s.lon + de / (111132.0 * np.cos(np.radians(s.lat)))
    h = sm_pt.sample(lon, lat, 14); i = np.unravel_index(np.nanargmax(h), h.shape)
    truthB.append(ang(lat[i], lon[i], h[i]))
M["truthA_deg"], M["truthB_deg"] = truthA, truthB
print("A - B (what the 10 m DEM cannot represent), by sigma [deg]:"); print(M.assign(AmB=M.truthA_deg - M.truthB_deg).groupby("sigma_m").AmB.max().round(3).to_dict())
az_of = {i: summits[i] for i in range(len(summits))}
def summit_az_bin(i, step):
    a, _ = geodesic_inverse(lat0, lon0, summits[i].lat, summits[i].lon); return int(round((a % 360.0) / step))
def score(res, step=AZ_STEP_DEG):
    out = []
    for i in range(len(summits)):
        b = summit_az_bin(i, step); idx = [(b + k) % res.n_azimuth for k in range(-2, 3)]
        out.append(np.nanmax(res.max_elev_deg[idx]))
    return np.array(out)
RUNS = {}
def record(name, res, seconds, extra_samples=0, step=AZ_STEP_DEG):
    c = score(res, step); RUNS[name] = dict(computed=c, uA=M.truthA_deg.values - c, uB=M.truthB_deg.values - c, seconds=seconds, extra_samples=extra_samples)
"""),
        md("## 6. 方式ごとの計算"),
        code("""\
t = time.perf_counter(); res_D = compute_panorama(params(), store_pt); tD = time.perf_counter() - t; record("D point sampling (current)", res_D, tD)
for st in EXTRA_AZ_STEPS:
    t = time.perf_counter(); r = compute_panorama(params(st), store_pt); record(f"D2 azimuth step {st} deg", r, time.perf_counter() - t, step=st)
t = time.perf_counter(); res_P = compute_panorama(params(), store_mx); tP = time.perf_counter() - t; record("P max-preserving pyramid", res_P, tP)
cands = [dict(latitude=s.lat, longitude=s.lon, elevation_m=s.height_m) for s in summits]
t = time.perf_counter(); r, info = refine_at_candidates(res_D, sm_pt, lat0, lon0, cands, radius_m=PATCH_RADIUS_M, step_m=PATCH_STEP_M, nominal_tol_m=None); record("L local dense sampling at DB peaks (DEM only)", r, tD + time.perf_counter() - t, info["samples"]); print("L:", {k: v for k, v in info.items() if k != "candidates"}); L_INFO = info
r, infog = refine_at_candidates(res_D, sm_pt, lat0, lon0, cands, radius_m=PATCH_RADIUS_M, step_m=PATCH_STEP_M, nominal_tol_m=NOMINAL_TOL_M); record("Lg same, but skip candidates with |DB - DEM| > tol", r, tD, infog["samples"]); print("Lg:", {k: v for k, v in infog.items() if k != "candidates"})
t = time.perf_counter(); r, info = refine_adaptive_alongray(res_D, sm_pt, params()); record("A adaptive along-ray refinement", r, tD + time.perf_counter() - t, info["samples"]); print("A:", info)
sm_mx = DemSampler(store_mx)
r, info = refine_at_candidates(res_P, sm_mx, lat0, lon0, cands, radius_m=PATCH_RADIUS_M, step_m=PATCH_STEP_M, nominal_tol_m=None); record("P+L pyramid + DB local sampling", r, tP, info["samples"])
base = pd.DataFrame([dict(method=k, seconds=round(v["seconds"], 1), extra_samples=v["extra_samples"],
                          mean_uB_deg=v["uB"].mean(), p95_uB_deg=np.percentile(v["uB"], 95), max_uB_deg=v["uB"].max(),
                          mean_uA_deg=v["uA"].mean(), max_uA_deg=v["uA"].max(), max_uB_px=v["uB"].max() * np.radians(1) * F_PX) for k, v in RUNS.items()]).round(4)
display(base)
"""),
        md("## 7. 過小評価マップ (σ × 距離, B基準の平均, 度)"),
        code("""\
import matplotlib.pyplot as plt
show = ["D point sampling (current)", "P max-preserving pyramid", "L local dense sampling at DB peaks (DEM only)", "A adaptive along-ray refinement"]
fig, axs = plt.subplots(1, 4, figsize=(20, 4.4)); vmax = 1.5
for ax, k in zip(axs, show):
    g = M.assign(u=RUNS[k]["uB"]).groupby(["sigma_m", "dist_km"]).u.mean().unstack()
    im = ax.imshow(g.values, cmap="magma_r", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(g.columns))); ax.set_xticklabels(g.columns); ax.set_yticks(range(len(g.index))); ax.set_yticklabels(g.index)
    for (i, j), v in np.ndenumerate(g.values): ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v > vmax / 2 else "k", fontsize=8)
    ax.set_title(k, fontsize=9); ax.set_xlabel("distance [km]"); ax.set_ylabel("sigma [m]"); ax.grid(False)
fig.colorbar(im, ax=axs, label="underestimation vs truth B [deg] (1 deg ~ 53 px)", shrink=.9); savefig("11_underestimation_maps"); plt.show()
"""),
        md("## 8. 理論との照合 (方位サンプリングによる取りこぼし)\n山頂が最寄りの光線から δ だけ離れていると、高さは H(1-exp(-(δ/σ)²)) だけ低く出る。角度では ÷D。δ は 0〜(D·刻み/2)。"),
        code("""\
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for sg, c in zip(SIGMAS_M, plt.cm.viridis(np.linspace(0, .9, len(SIGMAS_M)))):
    g = M.assign(u=RUNS["D point sampling (current)"]["uA"]).query("sigma_m == @sg").groupby("dist_km").u.mean()
    ax.plot(g.index, g.values, "o-", color=c, label=f"measured sigma={sg} m")
    dk = np.linspace(min(DISTANCES_KM), max(DISTANCES_KM), 100); half = dk * 1000 * np.radians(AZ_STEP_DEG) / 2
    dlt = np.linspace(0, 1, 200)[:, None] * half[None, :]
    Hd = dk * 1000 * np.tan(np.radians(APEX_DEG)) + (dk * 1000) ** 2 / (2 * 6371008.8) + CAMERA_H
    th = (Hd * (1 - np.exp(-(dlt / sg) ** 2)) / (dk * 1000)).mean(axis=0) * 180 / np.pi
    ax.plot(dk, th, "--", color=c, lw=.8)
ax.set_xlabel("distance [km]"); ax.set_ylabel("mean underestimation vs truth A [deg]"); ax.set_yscale("symlog", linthresh=0.01); ax.legend(fontsize=7); ax.set_title("azimuth under-sampling: measured (o) vs model (dashed; DEM-pixel loss not in the model)"); savefig("11_theory_vs_measured"); plt.show()
"""),
        md("## 9. DB座標の位置誤差・標高誤差の影響\n(L) は半径200 m以内なら位置誤差を許容。DB公称標高にDEMと食い違う値がある場合、整合性確認で採用しない。比較として公称標高を直接投入した場合(負の対照)の**誤スパイク**(計算 − 真値B, 正 = 本来より高く出す)を示す。"),
        code("""\
rows = []
for pe in DB_POSITION_ERRORS_M:
    rng = np.random.default_rng(7); ang_ = rng.uniform(0, 2 * np.pi, len(summits))
    c2 = [dict(latitude=s.lat + pe * np.sin(a) / 111132.0, longitude=s.lon + pe * np.cos(a) / (111132.0 * np.cos(np.radians(s.lat))), elevation_m=s.height_m) for s, a in zip(summits, ang_)]
    r, info = refine_at_candidates(res_D, sm_pt, lat0, lon0, c2, radius_m=PATCH_RADIUS_M, step_m=PATCH_STEP_M, nominal_tol_m=None)
    c = score(r); u = M.truthB_deg.values - c
    rows.append(dict(db_position_error_m=pe, mean_uB=u.mean(), p95_uB=np.percentile(u, 95), max_uB=u.max(), n_summits_still_missed_over_0p05deg=int((u > 0.05).sum())))
POS = pd.DataFrame(rows).round(4); display(POS)
rows = []
for ee in DB_ELEV_ERRORS_M:
    c3 = [dict(latitude=s.lat, longitude=s.lon, elevation_m=s.height_m + ee) for s in summits]
    r1, info = refine_at_candidates(res_D, sm_pt, lat0, lon0, c3, radius_m=PATCH_RADIUS_M, step_m=PATCH_STEP_M, nominal_tol_m=None)
    rg, infog_ = refine_at_candidates(res_D, sm_pt, lat0, lon0, c3, radius_m=PATCH_RADIUS_M, step_m=PATCH_STEP_M, nominal_tol_m=NOMINAL_TOL_M)
    r2 = inject_nominal_elevation(res_D, lat0, lon0, c3)
    o1 = score(r1) - M.truthA_deg.values; o2 = score(r2) - M.truthA_deg.values       # overshoot vs the TRUE apex (A): >0 would be a false spike
    rows.append(dict(db_elev_error_m=ee, DEM_only_max_overshoot_deg=max(o1.max(), 0), DEM_only_refined=info["accepted"], gated_refined=infog_["accepted"],
                     nominal_injection_max_overshoot_deg=max(o2.max(), 0), nominal_injection_max_overshoot_px=max(o2.max(), 0) * np.radians(1) * F_PX))
ELEV = pd.DataFrame(rows).round(4); display(ELEV)
dg = pd.DataFrame(L_INFO["candidates"]); dg["sigma_m"] = M.sigma_m.values; dg["dist_km"] = M.dist_km.values
dg["resid_after_L_vs_A_deg"] = M.truthA_deg.values - RUNS["L local dense sampling at DB peaks (DEM only)"]["computed"]
print("diagnostic: potential_underestimate_deg = (DB nominal - DEM max) / distance, an upper-bound hint of what the DEM cannot show; compared with what actually remains after L:")
display(dg.groupby("sigma_m")[["diff_m", "potential_underestimate_deg", "resid_after_L_vs_A_deg"]].max().round(3))
"""),
        md("## 10. 費用と効果 (B基準)"),
        code("""\
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
names = list(RUNS); x = np.arange(len(names))
axs[0].bar(x - .2, [RUNS[k]["uB"].mean() for k in names], .4, label="mean"); axs[0].bar(x + .2, [np.percentile(RUNS[k]["uB"], 95) for k in names], .4, label="P95")
axs[0].set_xticks(x); axs[0].set_xticklabels([k.split(" ")[0] for k in names]); axs[0].set_ylabel("underestimation vs truth B [deg]"); axs[0].legend(); axs[0].set_yscale("symlog", linthresh=0.01)
axs[1].scatter([RUNS[k]["seconds"] for k in names], [np.percentile(RUNS[k]["uB"], 95) for k in names])
for k in names: axs[1].annotate(k.split(" ")[0], (RUNS[k]["seconds"], np.percentile(RUNS[k]["uB"], 95)), fontsize=8, xytext=(4, 4), textcoords="offset points")
axs[1].set_xlabel("seconds (store/tile build excluded for P)"); axs[1].set_ylabel("P95 underestimation [deg]"); axs[1].set_yscale("symlog", linthresh=0.01); axs[1].set_title("cost vs benefit (Python reference implementation)")
plt.tight_layout(); savefig("11_cost_benefit"); plt.show()
"""),
        md("## 11. 保存"),
        code("""\
from mountview.experiment import save_run
out = M.copy()
for k, v in RUNS.items(): out["uB_" + k.split(" ")[0]] = v["uB"]; out["uA_" + k.split(" ")[0]] = v["uA"]
out.to_csv(Path(RESULTS_DIR) / "11_underestimation_per_summit.csv", index=False); base.to_csv(Path(RESULTS_DIR) / "11_underestimation_summary.csv", index=False)
path, _ = save_run("11_peak_underestimation", dict(obs=OBS, apex_deg=APEX_DEG, sigmas_m=SIGMAS_M, distances_km=DISTANCES_KM, phases=PHASES, az_step=AZ_STEP_DEG, patch=[PATCH_RADIUS_M, PATCH_STEP_M], tol_m=NOMINAL_TOL_M),
                   dict(terrain="synthetic gaussian summits on a flat base"), metrics=dict(summary=base.to_dict(orient="records"), db_position_error=POS.to_dict(orient="records"), db_elev_error=ELEV.to_dict(orient="records")),
                   out_dir=RESULTS_DIR, notes="synthetic terrain only: quantifies point-sampling under-estimation and mitigations; NOT real-scenery accuracy")
print("saved", path)
"""),
        md("""## 12. 考察 (結果は上の表・図を参照。数値は実行ごとに保存)
* 過小評価は **σ が小さく距離が大きいほど** 大きい。主因は (1) 方位刻みの間に山頂が落ちる (2) 距離方向の間引き (3) 粗いタイルが鋭い山頂をならす、の3つ。
* 方位刻みを細かくする(D2)は効くが計算量が方位数に比例する。最大値保持ピラミッド(P)は(3)にしか効かない。適応的な光線方向の再サンプリング(A)は(2)(3)に効くが、山頂が光線の間にある(1)は救えない。
* **DB座標周りの局所高密度サンプリング(L)は、(1)〜(3)を同時に救える**(DEM自体が表現できる範囲で)。費用は候補数に比例し小さい。DB座標の位置誤差は半径内なら許容、超えると取りこぼす。
* DB公称標高を直接投入するとDB誤りがそのまま誤スパイクになる(負の対照)。DEMだけを使う (L) は構造上これを受けない。厳格な整合性ゲート (Lg) は、DEMが鋭い山頂を表現できず公称標高と差が出る候補を除外するため、最も過小評価が大きい山頂が救われなくなる(トレードオフ)。差は「取りこぼしうる量の診断」としてのみ使う。
* 地形メッシュ描画(三角形の投影)は方位の離散化がそもそも無いが、**未実装・未評価**。
* 人工地形での結果であり、実際のDEMの鋭い山頂(σ≈50〜150 m 程度が多い想定)での過小評価量は実DEMで要確認。実タイルの粗いズームの作られ方も未確認。"""),
    ])


def nb05b():
    return nb([
        md("""# 05b. 可視性判定の境界例と観測点近傍の地形

## 1. 目的
(A) 05 で「スカイライン単純比較では可視、視線判定では遮蔽」となった境界例(安曇野7件)を、山頂仰角・遮蔽地形の仰角・スカイライン仰角・サンプリング・DEM解像度・許容誤差・信頼度に分けて整理し、誤差範囲内の判定を「判定不能」とする方式を検討する。
(B) 観測点のごく近傍の地形点が異常な仰角を作っていないかを、DEM解像度の違い(10m と 5m)で検証する。

## 2. 用語 (区別が重要)
* **山頂仰角** = 観測点から山頂(DB座標・公称標高)を見る仰角。
* **遮蔽地形の仰角** = 観測点と山頂の*間*にある地形の最大仰角(視線判定が使う)。
* **スカイライン仰角** = その方位の全距離の最大仰角(山頂より*奥*の地形も含む)。単純比較はこちらを使うため、奥の地形が高いと「遮蔽」と誤認する。
* 判定は DEM 上の地形のみ。樹木・建物・雲は考慮しない。信頼度は経験値であり確率ではない。"""),
        md("## 3. セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## 4. パラメータ"),
        code("""\
#@title Parameters
OBSERVERS = {"Azumino": (36.3047, 137.9047), "Aizuwakamatsu": (37.4877, 139.9299)}
MAX_DISTANCE_KM = 100
TOL_M = 10.0                   # 既存の判定で使うDEM許容差 (距離500mまでランプ)
SIMPLE_TOL_DEG = 0.05          # 05の単純比較の許容幅
ROBUST_POS_SIGMA_M, ROBUST_ELEV_SIGMA_M = 30.0, 5.0     # 山頂の水平位置・標高の不確かさ (仮定値: 実測根拠は未確認)
# (B) 観測点近傍
N_RANDOM_OBSERVERS = 16        # 領域あたり
NEAR_BOXES = {"Azumino": (36.0, 36.6, 137.6, 138.2), "Aizu": (37.2, 37.7, 139.6, 140.2)}
NEAR_RADIUS_M = 300.0; D_NEAR_M = 200.0
F_PX = 3028.0
"""),
        md("## 5. (A) 境界例の分解"),
        code("""\
import numpy as np, pandas as pd, time, json
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.terrain.panorama import LOD_BANDS_DEFAULT
store = TileStore(cache_dir=CACHE_DIR)
DATA = {}
for name, (la, lo) in OBSERVERS.items():
    t = time.perf_counter()
    res, peaks = labeled_panorama(la, lo, max_distance_m=MAX_DISTANCE_KM * 1000, tol_m=TOL_M, db_path=find_peak_db(SRC), store=store, keep_profiles=True,
                                  robust=True, robust_pos_sigma_m=ROBUST_POS_SIGMA_M, robust_elev_sigma_m=ROBUST_ELEV_SIGMA_M)
    DATA[name] = (res, peaks); print(f"{name}: {len(peaks)} peaks, {time.perf_counter()-t:.0f}s")
def band_of(d):
    for d0, d1, step, z in LOD_BANDS_DEFAULT:
        if d0 <= d < d1: return step, z
    return LOD_BANDS_DEFAULT[-1][2], LOD_BANDS_DEFAULT[-1][3]
def decompose(res, p):
    pr = p["profile"]
    if not pr: return None
    v = pr["valid"]; d = pr["dist"][v]; el = pr["el_valid"]; far = d >= 100.0
    k = int(np.flatnonzero(far)[np.argmax(el[far])]) if far.any() else int(np.argmax(el))
    b = int(round(p["azimuth_deg"] / (res.azimuth_deg[1] - res.azimuth_deg[0]))) % res.n_azimuth
    step, z = band_of(d[k])
    tol_at = TOL_M * min(1.0, d[k] / 500.0)
    return dict(name=p["name_ja"], dist_km=p["distance_m"] / 1000, peak_el=p["elevation_deg"], occluder_el=float(el[k]), occluder_km=float(d[k] / 1000),
                skyline_el=float(res.max_elev_deg[b]), skyline_from_km=float(res.dist_at_max_m[b] / 1000),
                occluder_minus_peak_deg=float(el[k] - p["elevation_deg"]), skyline_minus_peak_deg=float(res.max_elev_deg[b] - p["elevation_deg"]),
                excess_m=p["max_excess_m"], tol_at_occluder_m=tol_at, dem_zoom=z, sample_step_m=step, status_nominal=p.get("status_nominal", p["status"]), status_robust=p["status"], confidence=p["confidence"])
ALL = []
for name, (res, peaks) in DATA.items():
    for p in peaks:
        d_ = decompose(res, p)
        if d_: ALL.append({"observer": name, **d_})
T = pd.DataFrame(ALL)
T["simple_visible"] = T.skyline_minus_peak_deg <= SIMPLE_TOL_DEG
border = T[(T.simple_visible) & (T.status_nominal == "occluded")].copy()
border["px_at_f3028"] = border.skyline_minus_peak_deg * np.radians(1) * F_PX
print(f"boundary cases (simple test says visible, line-of-sight says occluded): {len(border)}")
pd.set_option("display.width", 250); display(border[["observer", "name", "dist_km", "peak_el", "occluder_el", "occluder_km", "skyline_el", "skyline_from_km", "occluder_minus_peak_deg", "skyline_minus_peak_deg", "excess_m", "tol_at_occluder_m", "dem_zoom", "sample_step_m", "status_robust", "confidence"]].round(3))
"""),
        md("""### 読み方
* `occluder_minus_peak_deg` > 0: 手前の地形が山頂より高く見える量(視線判定の根拠)。`skyline_minus_peak_deg` は奥の地形も含んだ量。両者の差は「スカイライン全体の最大仰角」と「山頂より手前の遮蔽地形の最大仰角」の違い。
* `excess_m` = 遮蔽地形が視線を上回る高さ [m]。`tol_at_occluder_m` = その距離でのDEM許容差。`excess - tol` が数mしかない場合、DEM鉛直誤差(10m級DEMで数m)・山頂位置の丸め・標高の差で結論が反転しうる。
* サンプリング: 視線上は `sample_step_m` 間隔・ズーム `dem_zoom`。鋭い遮蔽地形は取りこぼされて遮蔽が過小評価される側にバイアスする(実験11)ので、**遮蔽 → 可視への反転は無いが、可視判定は遮蔽地形の取りこぼしで過信されうる**。"""),
        md("## 6. 頑健化: 山頂の位置・標高を摂動してもすべて同じ判定のときだけ確定する"),
        code("""\
cnt = T.groupby("observer").apply(lambda g: pd.Series({"peaks": len(g), **{f"nominal_{k}": int((g.status_nominal == k).sum()) for k in ("visible", "occluded", "undetermined", "data_missing")},
                                                         **{f"robust_{k}": int((g.status_robust == k).sum()) for k in ("visible", "occluded", "undetermined", "data_missing")}}), include_groups=False)
display(cnt)
chg = T[T.status_nominal != T.status_robust]
print("changed by the ensemble:", len(chg), "| of which 'occluded'->'undetermined':", int(((chg.status_nominal == 'occluded') & (chg.status_robust == 'undetermined')).sum()),
      "| 'visible'->'undetermined':", int(((chg.status_nominal == 'visible') & (chg.status_robust == 'undetermined')).sum()),
      "| opposite flips (must be 0):", int((((chg.status_nominal == 'visible') & (chg.status_robust == 'occluded')) | ((chg.status_nominal == 'occluded') & (chg.status_robust == 'visible'))).sum()))
print("the boundary cases ->", border.status_robust.value_counts().to_dict())
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
col = {"visible": "#1b7f3b", "occluded": "#8a8f98", "undetermined": "#e0a100", "data_missing": "#c0392b"}
for st, c in col.items():
    g = T[T.status_robust == st]; axs[0].scatter(g.dist_km, g.excess_m, s=12, c=c, label=f"{st} ({len(g)})", alpha=.8)
axs[0].scatter(border.dist_km, border.excess_m, s=90, facecolors="none", edgecolors="k", label="7 boundary cases")
dd = np.linspace(0.05, MAX_DISTANCE_KM, 200); tol = TOL_M * np.minimum(1, dd * 1000 / 500)
axs[0].fill_between(dd, -tol, tol, color="gray", alpha=.2, label="DEM tolerance band"); axs[0].set_ylim(-150, 150); axs[0].set_xlabel("distance to peak [km]"); axs[0].set_ylabel("terrain above sight line [m]"); axs[0].legend(fontsize=7); axs[0].set_title("margin vs. tolerance (robust verdict colours)")
b = border.sort_values("occluder_minus_peak_deg"); y = np.arange(len(b))
axs[1].barh(y - .2, b.occluder_minus_peak_deg * 1000, .4, label="occluder - peak [mdeg]"); axs[1].barh(y + .2, b.skyline_minus_peak_deg * 1000, .4, label="skyline - peak [mdeg]")
axs[1].set_yticks(y); axs[1].set_yticklabels(b.name); axs[1].legend(fontsize=8); axs[1].set_xlabel("milli-degrees (1 mdeg = 0.05 px at f=3028)"); axs[1].set_title("the boundary cases are tens of milli-degrees apart")
plt.tight_layout(); savefig("05b_boundary_cases"); plt.show()
"""),
        md("## 7. (B) 観測点近傍の地形: 10 m DEM と 5 m DEM の食い違い\nランダムな観測点(急峻な領域)で、観測点から300 m以内の最大仰角を z14(10m) と z15(dem5a, 5m: 未整備地域は10mに自動フォールバック)で比較する。観測点の地面標高も同じDEMから取る(以前の57°の誤りの原因の再発防止)。"),
        code("""\
from mountview.terrain import PanoramaParams, compute_panorama
from mountview.terrain.diagnostics import near_field_report
rng = np.random.default_rng(11); rows = []
for region, (a, b_, c, d) in NEAR_BOXES.items():
    for _ in range(N_RANDOM_OBSERVERS):
        la, lo = rng.uniform(a, b_), rng.uniform(c, d)
        try:
            o = {tag: compute_panorama(PanoramaParams(la, lo, max_distance_m=NEAR_RADIUS_M, az_step_deg=1.0, bands=((0.0, NEAR_RADIUS_M, 5.0, z),)), store) for tag, z in (("z14", 14), ("z15", 15))}
            far = compute_panorama(PanoramaParams(la, lo, max_distance_m=3000, az_step_deg=0.5), store)
        except Exception as ex:
            continue
        e14, e15 = o["z14"].max_elev_deg, o["z15"].max_elev_deg; df_ = np.abs(e14 - e15)
        rep = near_field_report(far, D_NEAR_M)
        rows.append(dict(region=region, lat=la, lon=lo, ground_z14=o["z14"].observer_ground_m, ground_z15=o["z15"].observer_ground_m, has_5m=bool(np.nanmax(df_) > 1e-9),
                         med_abs_diff_deg=float(np.nanmedian(df_)), p95_abs_diff_deg=float(np.nanpercentile(df_, 95)), max_abs_diff_deg=float(np.nanmax(df_)),
                         near_dominated_fraction=rep["fraction"], max_el_near_deg=rep["max_el_near_deg"]))
NF = pd.DataFrame(rows); NF["ground_diff_m"] = (NF.ground_z15 - NF.ground_z14).abs()
S = NF[NF.has_5m]
print(f"{len(NF)} random observers; 5 m DEM available at {len(S)}")
display(pd.DataFrame({"median |ground z15 - z14| [m]": [S.ground_diff_m.median()], "max [m]": [S.ground_diff_m.max()], "median of per-observer median |d el| [deg]": [S.med_abs_diff_deg.median()],
                      "median of per-observer P95 |d el| [deg]": [S.p95_abs_diff_deg.median()], "max |d el| [deg]": [S.max_abs_diff_deg.max()], "observers with >=1% near-dominated azimuths": [int((NF.near_dominated_fraction >= .01).sum())]}).round(2))
fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
axs[0].hist(S.ground_diff_m, bins=15); axs[0].set_xlabel("|observer ground z15 - z14| [m]"); axs[0].set_ylabel("observers")
axs[1].hist(S.p95_abs_diff_deg, bins=15); axs[1].set_xlabel("P95 of |near-field skyline z15 - z14| [deg]")
axs[2].scatter(NF.near_dominated_fraction * 100, NF.p95_abs_diff_deg, c=NF.region.map({"Azumino": "C0", "Aizu": "C1"})); axs[2].set_xlabel(f"% azimuths whose skyline comes from < {D_NEAR_M:.0f} m"); axs[2].set_ylabel("P95 |dz15 - dz14| [deg]")
plt.tight_layout(); savefig("05b_near_field"); plt.show()
"""),
        md("## 8. 57°の誤りの回帰確認 (会津若松, 5 m DEM 使用)"),
        code("""\
la, lo = OBSERVERS["Aizuwakamatsu"]
r5 = compute_panorama(PanoramaParams(la, lo, max_distance_m=20000, az_step_deg=0.2, use_5m_near=True), store); r10 = compute_panorama(PanoramaParams(la, lo, max_distance_m=20000, az_step_deg=0.2), store)
dl = np.abs(r5.max_elev_deg - r10.max_elev_deg)
print(f"5 m vs 10 m skyline: MAE {np.nanmean(dl):.3f} deg, max {np.nanmax(dl):.3f} deg (the earlier bug gave MAE 57 deg)"); assert np.nanmax(dl) < 3.0
print("observer ground: z14", round(r10.observer_ground_m, 2), "m | z15", round(r5.observer_ground_m, 2), "m")
"""),
        md("""## 9. 保存"""),
        code("""\
from mountview.experiment import save_run
T.to_csv(Path(RESULTS_DIR) / "05b_peak_decomposition.csv", index=False); border.to_csv(Path(RESULTS_DIR) / "05b_boundary_cases.csv", index=False); NF.to_csv(Path(RESULTS_DIR) / "05b_near_field.csv", index=False)
path, _ = save_run("05b_boundary_and_nearfield", dict(observers=OBSERVERS, tol_m=TOL_M, simple_tol_deg=SIMPLE_TOL_DEG, robust=[ROBUST_POS_SIGMA_M, ROBUST_ELEV_SIGMA_M], n_random=N_RANDOM_OBSERVERS), dict(db="peaks_gsi1003.sqlite"),
                   metrics=dict(status_counts=cnt.to_dict(orient="index"), n_boundary=int(len(border)), boundary_robust=border.status_robust.value_counts().to_dict(),
                                near_field=dict(n_observers=int(len(NF)), with_5m=int(len(S)), ground_diff_median_m=float(S.ground_diff_m.median()) if len(S) else None, p95_diff_median_deg=float(S.p95_abs_diff_deg.median()) if len(S) else None)),
                   out_dir=RESULTS_DIR, notes="terrain-only; robust sigmas are assumptions, not measured")
print("saved", path)
"""),
        md("""## 10. 考察と限界
**(A)** 境界例は、山頂仰角と遮蔽地形仰角の差が数十ミリ度(1ミリ度 = f=3028 pxで0.05 px)しかなく、DEM許容差・山頂位置・標高の不確かさの内側にある。山頂を水平30 m・標高5 mずらすだけで判定が揺れるものは「判定不能」とするのが妥当で、遮蔽↔可視の反転は起こさない設計にした(上の `opposite flips = 0`)。山頂位置(30 m)・標高(5 m)の不確かさは**仮定値**で、実測に基づくものではない。
**(B)** 近傍(数百m以内)の仰角は10 m DEM と 5 m DEM で大きく食い違う(地面標高の差が数mあるだけで、近傍では数十度の差になる)。実装の誤りではなくDEMの鉛直誤差の影響。**近傍で決まる方位**は実写との照合では使わない(`near_field_mask`)。開けた観測地点ではそのような方位がほぼ無く、斜面上では数百方位に及ぶことがある。
* 観測点に近い点が不自然な仰角を作る問題への対策: (1) 観測者地面は同じDEMから取る(修正・回帰テスト済み) (2) 近傍で決まる方位をマスクする診断(実装) (3) DEMの切替による段差は上記の回帰確認で検出されない。
* 5 m DEMは領域により未整備。未整備の領域では10 mに自動フォールバックするため、「5 mと10 mの差」はその領域では比較できない。"""),
    ])


def nb08():
    return nb([
        md("""# 08. 画像からの稜線抽出

## 1. 目的
風景写真から山と空の境界線(稜線)を自動抽出し、後段の自動位置合わせ(09)が使える**共通データ形式**で出力する。

## 2. 比較するアルゴリズム
| 名前 | 方式 |
|---|---|
| `canny` | Canny エッジ → 列ごとに最上端のエッジ(+孤立点除去) |
| `sobel_dp` | 縦方向 Sobel 勾配のみ + 動的計画法(連続性) |
| `color_otsu` | 空の色モデル(Lab, 行ごとの2次式)に基づく適応閾値で空領域を決め、列ごとの最上端の非空領域 |
| `hsv` | HSV の規則(青系 or 明るく低彩度)で空を決める |
| `region_dp` | 空確率に基づく領域エネルギー + 動的計画法(連続な稜線) |
| `segformer` | 学習済みセマンティックセグメンテーション(SegFormer-B0/ADE20K の sky クラス)。**Colab用・本環境では未実行** |

## 3. 共通データ形式 (将来の自動マッチングが使う)
列 x=0..W-1 ごとに `y`(画素, NaN=未検出), `confidence`(0-1), `valid`(有効/無効)。JSON: `{schema_version, image_width, image_height, method, points:[{x,y,confidence,valid}]}`。検出できない列は**補間せず無効**のまま。

## 4. 区別すべき対象と限界
雲・建物・電線・電柱・樹木・雪岩境界・斜面の影・水平線は稜線ではない。完全には除外できないので、**低信頼度領域**として扱う(`confidence`が低い/無効)。全列で無理に検出しない。
* 実写真の評価は未実施。**この本ノートブックの数値は合成写真(地形から生成, 雲・電柱・電線・霞・ノイズを付加)での比較**であり、実景での精度ではない。霞・雲・樹木など実写真特有の難しさは合成では再現しきれない。

## 5. 評価指標
稜線の画素誤差・角度誤差(MAE/RMSE/P95)・検出率・誤検出率(誤差 >8px)・処理時間。**未検出列を除いた誤差だけでなく、有効な検出範囲の割合(検出率)を併記**する。"""),
        md("## 6. セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## 7. パラメータ"),
        code("""\
#@title Parameters
PHOTO_PATH = None                  # 実写真のパス(任意)。None: 合成写真で比較。Colabではアップロードも可
UPLOAD_IN_COLAB = False
OBSERVER = (36.3047, 137.9047)     # 合成写真に使う地形の観測地点 (安曇野: 起伏が豊富)
CAMERA = dict(yaw=300.0, pitch=4.0, roll=0.0, f35=26.0, size=(1600, 1200))   # 合成写真の真のカメラ
MAX_DISTANCE_KM = 80
METHODS = ["canny", "sobel_dp", "color_otsu", "hsv", "region_dp"]
RUN_SEGMENTATION = False           # Colab + torch/transformers があれば True (初回に重みをダウンロード)
SCENARIOS = {                      # 合成写真の条件 (霞, ノイズ, 雲, 電柱・電線)
    "clean": dict(noise_sigma=1.0, haze=0.0), "hazy": dict(noise_sigma=2.0, haze=0.55), "noisy": dict(noise_sigma=12.0, haze=0.2),
    "clouds": dict(noise_sigma=2.0, haze=0.2, clouds=2), "pole+wire": dict(noise_sigma=2.0, haze=0.2, pole=True, wire=True),
    "hard (all)": dict(noise_sigma=8.0, haze=0.45, clouds=2, pole=True, wire=True),
}
WRONG_PX = 8.0                     # 誤検出とみなす誤差 [px]
"""),
        md("## 8. 地形と合成写真"),
        code("""\
import numpy as np, pandas as pd, time, json
from IPython.display import display
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import Attitude, Camera, Intrinsics
from mountview.photo.synthetic import render_synthetic_photo
from mountview.skyline import DETECTORS, BackendUnavailable, detect_segformer, evaluate_detection, save_detection
res, peaks = labeled_panorama(*OBSERVER, max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=TileStore(cache_dir=CACHE_DIR))
az, el, band = res.azimuth_deg, res.max_elev_deg, res.band_max_elev_deg
W, H = CAMERA["size"]
cam = Camera(Intrinsics.from_focal_35mm(W, H, CAMERA["f35"]), Attitude(CAMERA["yaw"], CAMERA["pitch"], CAMERA["roll"]))
IMAGES = {}
for name, kw in SCENARIOS.items():
    img, truth = render_synthetic_photo(cam, az, band, el, seed=5, **kw)
    gt = truth["skyline_v"].copy()
    for a, b in truth["uncertain_x_ranges"]: gt[int(max(a, 0)):int(b) + 1] = np.nan           # a human would exclude cloud/pole columns
    IMAGES[name] = (img, gt, truth)
print("synthetic scenarios:", list(IMAGES), "| image", (W, H), "| terrain from", OBSERVER)
"""),
        md("## 9. 全手法 × 全条件の評価"),
        code("""\
methods = list(METHODS)
if RUN_SEGMENTATION: methods.append("segformer")
DET, rows = {}, []
fn_of = dict(DETECTORS, segformer=detect_segformer)
for sc, (img, gt, truth) in IMAGES.items():
    for m in methods:
        try:
            d = fn_of[m](img)
        except BackendUnavailable as e:
            print("skip", m, ":", e); continue
        DET[(sc, m)] = d
        r = evaluate_detection(d, gt, cam.intrinsics.fx, wrong_px=WRONG_PX)
        rows.append(dict(scenario=sc, method=m, detection_rate=r["detection_rate"], mae_px=r["px"]["mae"], median_px=r["px"]["median"], p95_px=r["px"]["p95"], rmse_px=r["px"]["rmse"],
                         mae_deg=r["deg"]["mae"], false_rate=r["false_rate"], spurious_rate=r["spurious_rate"], seconds=r["seconds"]))
R = pd.DataFrame(rows).round(3); pd.set_option("display.width", 220); display(R)
"""),
        code("""\
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 4, figsize=(21, 4.6))
for ax, (col, ttl, cm, fmt) in zip(axs, [("median_px", "median |error| [px] (lower is better)", "viridis_r", ".1f"), ("p95_px", "P95 |error| [px]", "viridis_r", ".0f"), ("detection_rate", "detection rate (annotated columns detected)", "viridis", ".2f"), ("false_rate", "false rate (error > %g px)" % WRONG_PX, "viridis_r", ".2f")]):
    g = R.pivot(index="scenario", columns="method", values=col).reindex(index=list(SCENARIOS))
    im = ax.imshow(g.values.astype(float), cmap=cm, aspect="auto"); ax.set_xticks(range(g.shape[1])); ax.set_xticklabels(g.columns, rotation=30); ax.set_yticks(range(g.shape[0])); ax.set_yticklabels(g.index); ax.grid(False); ax.set_title(ttl, fontsize=9)
    for (i, j), v in np.ndenumerate(g.values.astype(float)): ax.text(j, i, f"{v:{fmt}}", ha="center", va="center", color="w", fontsize=8)
plt.tight_layout(); savefig("08_method_comparison"); plt.show()
"""),
        md("## 10. 検出結果の重ね描き (易しい条件と難しい条件)"),
        code("""\
show = ["clean", "hard (all)"]
fig, axs = plt.subplots(len(show), len(methods), figsize=(4.4 * len(methods), 3.6 * len(show)), squeeze=False)
for i, sc in enumerate(show):
    img, gt, truth = IMAGES[sc]
    for j, m in enumerate(methods):
        ax = axs[i, j]; ax.imshow(img); ax.axis("off"); ax.set_title(f"{sc} / {m}", fontsize=9)
        d = DET.get((sc, m))
        if d is None: continue
        x = np.arange(W); ok = d.valid
        ax.scatter(x[ok][::6], d.y[ok][::6], s=3, c=d.confidence[ok][::6], cmap="autumn_r", vmin=0, vmax=1)
        ax.plot(x, gt, "c-", lw=.8, alpha=.8)
plt.suptitle("cyan = ground truth (columns hidden by cloud/pole excluded); dots = detection coloured by confidence", fontsize=10); plt.tight_layout(); savefig("08_detections"); plt.show()
"""),
        md("## 11. 信頼度の妥当性 (信頼度が高い列ほど誤差は小さいか)"),
        code("""\
sc, m = "hard (all)", "color_otsu"
d = DET[(sc, m)]; gt = IMAGES[sc][1]
err = np.abs(d.y - gt); ok = np.isfinite(err)
bins = [0, .3, .5, .7, .9, 1.01]; lab = pd.cut(d.confidence[ok], bins, right=False)
T = pd.DataFrame(dict(conf=lab, err=err[ok])).groupby("conf", observed=True).err.agg(["count", "median", lambda x: np.percentile(x, 95)]).rename(columns={"<lambda_0>": "p95"}).round(2)
display(T); print("(synthetic images: confidence reliability on real photos is NOT established)")
"""),
        md("## 12. 手動の正解稜線 (アノテーション)\n実写真に対して、クリックで稜線の折れ線を指定する。雲・建物などで隠れた範囲は「不確実範囲」として評価から除外できる。Colab ではボタンの Save で Python に渡る。それ以外では JSON を貼り付ける。"),
        code("""\
from IPython.display import HTML
from mountview.skyline.annotation_tool import annotation_html, annotation_from_points, parse_points_json, register_colab_callback
from mountview.evaluation.annotations import save_annotation
from mountview.skyline import detection_from_annotation
STORE = {}
target_img = IMAGES["clean"][0]
if PHOTO_PATH:
    from mountview.photo import load_image
    target_img = load_image(PHOTO_PATH, max_pixels=24_000_000).image
colab = register_colab_callback(STORE)
display(HTML(annotation_html(target_img, max_width=1000)))
print("annotation tool ready (", "Colab callback" if colab else "copy-paste mode", ")  -> after clicking Save run the next cell")
"""),
        code("""\
# 注釈の取り込み。クリックしていなければ、デモとして合成写真の真の稜線から人手風の折れ線(20点)を作る。
if STORE.get("json"):
    ann = parse_points_json(STORE["json"], "annotated", *target_img.size, annotator="user"); src = "your clicks"
else:
    gt = IMAGES["clean"][1]; xs = np.linspace(0, W - 1, 20).astype(int); xs = xs[np.isfinite(gt[xs])]
    ann = annotation_from_points("demo", W, H, [[float(x), float(gt[x])] for x in xs], [], "demo (derived from synthetic truth)"); src = "DEMO polyline from synthetic truth (not a human annotation)"
print("annotation source:", src, "|", len(ann.skyline), "points")
OUT = Path(RESULTS_DIR) / "user"; OUT.mkdir(parents=True, exist_ok=True)
save_annotation(ann, OUT / f"{ann.photo_id}_skyline_annotation.json")
gt_cols = detection_from_annotation(ann).y
if not PHOTO_PATH:
    d = DET[("clean", "region_dp")]; r = evaluate_detection(d, gt_cols, cam.intrinsics.fx)
    print("region_dp vs the polyline annotation: detection rate %.2f, MAE %.2f px, P95 %.2f px" % (r["detection_rate"], r["px"]["mae"], r["px"]["p95"]))
"""),
        md("## 13. 実写真 (任意)\n`PHOTO_PATH` を指定すると、同じ検出器を実写真に適用して結果を保存する(正解が無いので評価は注釈を作ってから)。"),
        code("""\
if PHOTO_PATH:
    from mountview.photo import load_image
    ph = load_image(PHOTO_PATH, max_pixels=24_000_000)
    fig, axs = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 4), squeeze=False)
    for ax, m in zip(axs[0], methods):
        d = fn_of[m](ph.image); ax.imshow(ph.image); ax.axis("off"); ax.set_title(f"{m}  coverage {d.coverage:.0%}", fontsize=9)
        x = np.arange(d.width); ok = d.valid; ax.scatter(x[ok][::6], d.y[ok][::6], s=3, c=d.confidence[ok][::6], cmap="autumn_r", vmin=0, vmax=1)
        save_detection(d, OUT / f"{Path(PHOTO_PATH).stem}_skyline_{m}.json")
    plt.tight_layout(); plt.show()
else:
    print("PHOTO_PATH is None: only synthetic images were used.")
"""),
        md("## 14. 保存"),
        code("""\
from mountview.experiment import save_run
R.to_csv(Path(RESULTS_DIR) / "08_skyline_detection.csv", index=False)
d_demo = DET[("clean", "region_dp")]; save_detection(d_demo, Path(RESULTS_DIR) / "08_example_detection_region_dp.json")
path, _ = save_run("08_skyline_detection", dict(observer=OBSERVER, camera=CAMERA, scenarios=list(SCENARIOS), methods=methods, wrong_px=WRONG_PX), dict(images="synthetic (rendered from DEM-derived terrain)"),
                   metrics=dict(table=R.to_dict(orient="records")), out_dir=RESULTS_DIR, notes="SYNTHETIC images only; segformer not run locally; real-photo accuracy not evaluated")
print("saved", path)
"""),
        md("""## 15. 考察・限界
* 合成写真では輪郭が明瞭なため `canny` / `color_otsu` が良い値を示すが、**実写真では霞・樹木・雪・雲により大きく悪化しうる**。実写真が得られたら同じ表を作り直す。
* `hsv` は霞んだ遠景を「空」と取り違える(明るい低彩度)。`sobel_dp` は電線・雲の縁など最も強い横方向の勾配を拾う。いずれも**手法の弱点**であり、信頼度で下げるだけでは救えないことがある。
* 電柱・電線・雲は検出器が自力で「稜線ではない」と判別できない(誤検出率に現れる)。後段の位置合わせはロバスト損失と信頼度重みで影響を抑える(09)。
* SegFormer 等の学習済みモデル: 将来のiPhone移植には Core ML 変換と処理時間の評価が必要。モデルのライセンス確認も未実施。
* 全列で検出しない設計: 信頼度が低い/無効の列は位置合わせから除外される。"""),
    ])


def nb09():
    return nb([
        md("""# 09. 自動位置合わせ

## 1. 目的
DEM から計算した予測稜線と、画像から抽出した実際の稜線(08)を自動的に一致させ、カメラ姿勢(Yaw/Pitch/Roll)と画角を推定する。**信頼度が不十分なら補正を拒否**する。

## 2. 方法
* **段階的な最適化**: 段階1 = Yaw・Pitch / 段階2 = +Roll / 段階3 = +焦点距離(画角) / 段階4(必要時のみ) = +観測高度・主点・歪み k1。緯度・経度は最適化しない。段階2以降の追加パラメータにはガウス事前分布(正則化)を課し、相互依存による過剰適合を抑える。
* **探索**: 粗探索(Yaw×Pitch の全探索。Yaw は方位に加算されるため一括評価。Roll・画角は少数の候補を同時に走査)→ 有力候補を複数取得 → 各候補をロバスト最小二乗(soft-L1)で精密化 → 最良と次点(別解)を比較。撮影方向が不明なときは Yaw を 0-360° で全探索。
* **残差**: 各検出画素を候補カメラで方位・仰角へ逆投影し、予測稜線の同方位の仰角との差を画素へ換算(角度空間)。最終精度は常に画像空間の列ごとの誤差で報告。
* **信頼度**: 一致度(インライア率・RMS)、有効な稜線の割合、最良と次点の差、Yaw情報量(稜線の起伏と形式的なYaw不確かさ)、初期姿勢との整合、山頂(局所最大)の一致 を組み合わせる。ゲート条件(稜線不足・次点との差が小さい・境界張り付き等)に該当すれば**拒否**し、初期姿勢のまま返す。しきい値は**合成画像で決めた経験則**で、確率ではない。

## 3. 評価上の注意 (重要)
* ここでの画像は**合成**(DEM 由来の地形から生成)であり、予測稜線と同じ地形から作られているため、実写真より遥かに易しい。結果は**アルゴリズムの確認**であり、実景での精度・成功率ではない。地形誤差の影響は 10 節で意図的に与えて調べる。
* **手動調整後の姿勢を正解として扱わない**: 位置合わせは DEM・観測点・高度・歪みの誤差まで吸収して姿勢を歪めうる(11 節)。"""),
        md("## 4. セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## 5. パラメータ"),
        code("""\
#@title Parameters
OBSERVER = (36.3047, 137.9047)       # 安曇野 (起伏が豊富)。会津若松など他の地点も試せる
MAX_DISTANCE_KM = 80
TRUE_CAMERA = dict(yaw=300.0, pitch=4.0, roll=1.0, f35=26.0, size=(1600, 1200))        # 合成写真の真のカメラ
DETECTOR = "color_otsu"              # 08 で良好だった検出器
STAGE = 3                            # 1: yaw,pitch / 2: +roll / 3: +画角 / 4: +高度,主点,k1
INITIAL_ERROR = dict(yaw=6.0, pitch=-3.0, roll=2.0, fov_frac=0.10)     # デモ(4節)の初期誤差
PRIOR_SIGMA = dict(yaw=10.0, pitch=5.0, roll=5.0, fov_frac=0.12)        # 初期姿勢(センサ/EXIF)の不確かさ(仮定)
SUCCESS = dict(yaw=0.3, pitch=0.3, roll=0.5, fov_frac=0.02)             # 成功とみなす誤差(合成画像)
YAW_ERRORS, PITCH_ERRORS, ROLL_ERRORS, FOV_ERRORS = [1, 3, 5, 10, 20], [1, 3, 5, 10], [1, 3, 5], [0.05, 0.10, 0.20]
N_COMPOUND = 24                      # 複合誤差のランダム試行数
TERRAIN_ERRORS_DEG = [0.0, 0.03, 0.1, 0.2]   # 10節: 予測稜線に与える滑らかな地形誤差 (RMS)
SEED = 7
"""),
        md("## 6. 地形(1回だけ)と合成写真"),
        code("""\
import numpy as np, pandas as pd, time, json
from IPython.display import display
import matplotlib.pyplot as plt
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import Attitude, Camera, Intrinsics, BrownConrady, skyline_columns
from mountview.photo.synthetic import render_synthetic_photo
from mountview.skyline import DETECTORS, SkylineDetection, evaluate_detection
from mountview.alignment import AlignConfig, SkylineModel, align, detection_points, estimate_confidence
from mountview.alignment.skyline_matching import (chamfer_cost, detection_distance_transform, ncc_profile, yaw_scan_cost)
from mountview.alignment.errors import decompose_residual, skyline_errors
from mountview.photo_alignment import auto_align
rng = np.random.default_rng(SEED)
res, peaks = labeled_panorama(*OBSERVER, max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=TileStore(cache_dir=CACHE_DIR))
az, el, band, dist = res.azimuth_deg, res.max_elev_deg, res.band_max_elev_deg, res.dist_at_max_m
W, H = TRUE_CAMERA["size"]
true_cam = Camera(Intrinsics.from_focal_35mm(W, H, TRUE_CAMERA["f35"]), Attitude(TRUE_CAMERA["yaw"], TRUE_CAMERA["pitch"], TRUE_CAMERA["roll"]))
img, truth = render_synthetic_photo(true_cam, az, band, el, seed=3, noise_sigma=4.0, haze=0.35, clouds=1, pole=True, wire=True)
gt = truth["skyline_v"].copy()
for a, b in truth["uncertain_x_ranges"]: gt[int(max(a, 0)):int(b) + 1] = np.nan
det_img = DETECTORS[DETECTOR](img)
res_other, _ = labeled_panorama(37.4877, 139.9299, max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=TileStore(cache_dir=CACHE_DIR))     # a DIFFERENT place (Aizuwakamatsu) for the wrong-terrain test
el_other = res_other.max_elev_deg
oracle = SkylineDetection("oracle", W, H, truth["skyline_v"], np.isfinite(truth["skyline_v"]).astype(float), np.isfinite(truth["skyline_v"]))
print(f"terrain skyline from {OBSERVER}; synthetic photo {W}x{H}; detector {DETECTOR}: coverage {det_img.coverage:.0%}", evaluate_detection(det_img, gt, true_cam.intrinsics.fx)["px"]["median"], "px median error")
def initial_camera(dyaw=0.0, dpitch=0.0, droll=0.0, dfov=0.0, base=true_cam):
    K = base.intrinsics; hf = np.degrees(2 * np.arctan(K.image_width / 2 / K.fx))
    K2 = Intrinsics.from_hfov(K.image_width, K.image_height, np.degrees(2 * np.arctan(np.tan(np.radians(hf / 2)) / (1 + dfov))))
    a = base.attitude; return Camera(K2, Attitude(a.yaw_deg + dyaw, a.pitch_deg + dpitch, a.roll_deg + droll))
def pose_error(cam, truth_cam=true_cam):
    a, b = cam.attitude, truth_cam.attitude
    return dict(yaw=((a.yaw_deg - b.yaw_deg + 180) % 360) - 180, pitch=a.pitch_deg - b.pitch_deg, roll=a.roll_deg - b.roll_deg, fov_frac=cam.intrinsics.fx / truth_cam.intrinsics.fx - 1)
def is_success(e, crit=SUCCESS): return abs(e["yaw"]) < crit["yaw"] and abs(e["pitch"]) < crit["pitch"] and abs(e["roll"]) < crit["roll"] and abs(e["fov_frac"]) < crit["fov_frac"]
"""),
        md("## 7. 1枚の詳細: 補正前後・稜線誤差・スコアのヒートマップ・収束・最良/次点・信頼度"),
        code("""\
cam0 = initial_camera(INITIAL_ERROR["yaw"], INITIAL_ERROR["pitch"], INITIAL_ERROR["roll"], INITIAL_ERROR["fov_frac"])
out = auto_align(img, cam0, az, el, dist_m=dist, detection=det_img, stage=STAGE, prior_sigma=PRIOR_SIGMA)
r, conf = out.result, out.confidence
print("status:", out.status, "| confidence %.2f" % conf["overall"], "| reasons:", out.reasons)
print("time: detect %.2fs, align %.2fs" % (out.seconds["detect"], out.seconds["align"]))
est, truth_e, init_e = pose_error(out.estimated_camera), None, pose_error(cam0)
P = pd.DataFrame({"initial error": init_e, "estimated error": est, "param std (formal)": {"yaw": r.param_std.get("yaw"), "pitch": r.param_std.get("pitch"), "roll": r.param_std.get("roll"), "fov_frac": r.param_std.get("logf")}}).round(3); display(P)
print("confidence components:", {k: round(v, 2) for k, v in conf["components"].items()})
fig = plt.figure(figsize=(19, 11.5)); gs = fig.add_gridspec(3, 3)
def overlay(ax, cam, title, det=det_img):
    ax.imshow(img); ax.axis("off"); x = np.arange(W)
    ax.plot(x, skyline_columns(cam, az, el), "y-", lw=1.4, label="predicted (terrain)"); ok = det.valid; ax.scatter(x[ok][::8], det.y[ok][::8], s=4, c="c", label="detected"); ax.set_title(title, fontsize=10); ax.legend(loc="lower left", fontsize=7)
overlay(fig.add_subplot(gs[0, 0]), cam0, "before (initial pose)"); overlay(fig.add_subplot(gs[0, 1]), out.estimated_camera, f"after ({out.status}, conf {conf['overall']:.2f})")
ax = fig.add_subplot(gs[0, 2]); e0 = skyline_errors(cam0, az, el, det_img.masked())["error_px"]; e1 = skyline_errors(out.estimated_camera, az, el, det_img.masked())["error_px"]
ax.hist(np.clip(e0[np.isfinite(e0)], -150, 150), bins=60, alpha=.6, label="before"); ax.hist(np.clip(e1[np.isfinite(e1)], -150, 150), bins=60, alpha=.6, label="after"); ax.set_xlabel("predicted - detected [px]"); ax.legend(); ax.set_title("skyline error distribution")
ax = fig.add_subplot(gs[1, 0]); cm = r.cost_map; im = ax.imshow(cm["cost"], extent=[cm["yaws"][0], cm["yaws"][-1], cm["pitches"][-1], cm["pitches"][0]], aspect="auto", cmap="viridis_r"); ax.grid(False)
ax.plot(true_cam.attitude.yaw_deg, true_cam.attitude.pitch_deg, "w*", ms=14, label="true"); ax.plot([c.params["yaw"] for c in r.candidates], [c.params["pitch"] for c in r.candidates], "rx", ms=8, label="candidates (refined)")
ax.set_xlabel("yaw [deg]"); ax.set_ylabel("pitch [deg]"); ax.set_title("coarse matching score (robust cost, lower = better)"); ax.legend(fontsize=7); fig.colorbar(im, ax=ax)
ax = fig.add_subplot(gs[1, 1]); ax.semilogy(r.trace, lw=1); ax.set_xlabel("residual evaluations (best candidate, all stages)"); ax.set_ylabel("mean robust cost [Huber]"); ax.set_title("optimisation convergence")
ax = fig.add_subplot(gs[1, 2]); names = list(conf["components"]); ax.barh(names, [conf["components"][k] for k in names]); ax.set_xlim(0, 1); ax.axvline(0.6, color="r", ls=":"); ax.set_title(f"confidence components (overall {conf['overall']:.2f})")
cand2 = r.candidates[1] if len(r.candidates) > 1 else None
overlay(fig.add_subplot(gs[2, 0]), r.candidates[0].camera, f"best candidate: cost {r.candidates[0].cost:.2f}")
if cand2: overlay(fig.add_subplot(gs[2, 1]), cand2.camera, f"second-best candidate: cost {cand2.cost:.2f}  (yaw {cand2.params['yaw']:.1f})")
ax = fig.add_subplot(gs[2, 2]); ax.plot(np.arange(W), e1, lw=.6); ax.axhline(0, color="k", lw=.5); ax.set_xlabel("image column"); ax.set_ylabel("error after [px]"); dec = decompose_residual(e1); ax.set_title("residual vs x  (smooth part: offset %.1f, tilt %.1f px)" % (dec.get("offset_px", np.nan), dec.get("tilt_px_per_width", np.nan)))
plt.tight_layout(); savefig("09_detail"); plt.show()
"""),
        md("## 8. マッチング方式の比較 (単純 → 複雑)\nYaw 初期誤差 ±1〜20°、Pitch/Roll/画角は既知。検出は実際の画像処理結果(雲・電柱・電線の誤検出を含む)を使う。成功 = Yaw・Pitch 誤差 < 0.3°。"),
        code("""\
dt, dts = detection_distance_transform(det_img, 0.25)
pts_all = detection_points(det_img, stride=2)
K = true_cam.intrinsics; a0 = true_cam.attitude
def method_ncc(cam0):
    yaws = np.arange(cam0.attitude.yaw_deg - 25, cam0.attitude.yaw_deg + 25.01, 0.25); c = ncc_profile(SkylineModel(az, el), K, pts_all, yaws, cam0.attitude.pitch_deg, cam0.attitude.roll_deg)
    y = yaws[np.argmax(c)]; from mountview.alignment.skyline_matching import directions_cam, residuals_px
    cam = Camera(K, Attitude(y, cam0.attitude.pitch_deg, cam0.attitude.roll_deg)); r_ = residuals_px(cam, SkylineModel(az, el), pts_all)
    from mountview.projection import az_el_from_enu
    pitch = cam0.attitude.pitch_deg - np.degrees(np.median(r_) / K.fy)             # NCC cannot see the offset: take the median residual
    return y, pitch
def method_grid(cam0, loss):
    yaws = np.arange(cam0.attitude.yaw_deg - 25, cam0.attitude.yaw_deg + 25.01, 0.25); pitches = np.arange(cam0.attitude.pitch_deg - 8, cam0.attitude.pitch_deg + 8.01, 0.25)
    C = np.array([yaw_scan_cost(SkylineModel(az, el), K, pts_all, yaws, p, a0.roll_deg, loss=loss, scale_px=6.0) for p in pitches]); i = np.unravel_index(np.argmin(C), C.shape); return yaws[i[1]], pitches[i[0]]
def method_chamfer(cam0):
    yaws = np.arange(cam0.attitude.yaw_deg - 25, cam0.attitude.yaw_deg + 25.01, 1.0); pitches = np.arange(cam0.attitude.pitch_deg - 8, cam0.attitude.pitch_deg + 8.01, 1.0)
    C = np.array([[chamfer_cost(Camera(K, Attitude(y, p, a0.roll_deg)), az, el, dt, dts) for y in yaws] for p in pitches]); i = np.unravel_index(np.argmin(C), C.shape)
    best = (yaws[i[1]], pitches[i[0]]); fy = np.arange(best[0] - 1, best[0] + 1.01, 0.1); fp = np.arange(best[1] - 1, best[1] + 1.01, 0.1)
    C2 = np.array([[chamfer_cost(Camera(K, Attitude(y, p, a0.roll_deg)), az, el, dt, dts) for y in fy] for p in fp]); j = np.unravel_index(np.argmin(C2), C2.shape); return fy[j[1]], fp[j[0]]
def method_ours(cam0):
    o = auto_align(img, cam0, az, el, detection=det_img, stage=1, prior_sigma=None); c = o.estimated_camera or cam0; return c.attitude.yaw_deg, c.attitude.pitch_deg
M = {"NCC profile (shape only) + median pitch": method_ncc, "L2 grid (non-robust)": lambda c: method_grid(c, "l2"), "Huber grid": lambda c: method_grid(c, "huber"), "Cauchy grid": lambda c: method_grid(c, "cauchy"),
     "Tukey grid": lambda c: method_grid(c, "tukey"), "Chamfer distance (distance transform, coarse->fine)": method_chamfer, "coarse search + local robust LSQ (ours, stage 1)": method_ours}
rows = []
for dy in YAW_ERRORS:
    for sgn in (-1, 1):
        cam0 = initial_camera(sgn * dy, 0.0, 0.0, 0.0)
        for name, fn in M.items():
            t = time.perf_counter(); y, p = fn(cam0); dt_ = time.perf_counter() - t
            ey, ep = ((y - a0.yaw_deg + 180) % 360) - 180, p - a0.pitch_deg
            rows.append(dict(method=name, init_yaw_error=sgn * dy, yaw_err=ey, pitch_err=ep, ok=abs(ey) < 0.3 and abs(ep) < 0.3, seconds=dt_))
MR = pd.DataFrame(rows)
S = MR.groupby("method").agg(success_rate=("ok", "mean"), median_yaw_err=("yaw_err", lambda x: np.median(np.abs(x))), median_pitch_err=("pitch_err", lambda x: np.median(np.abs(x))), mean_seconds=("seconds", "mean")).round(3); display(S)
fig, ax = plt.subplots(figsize=(9, 4)); g = MR.groupby(["method", MR.init_yaw_error.abs()]).ok.mean().unstack(0); g.plot(marker="o", ax=ax); ax.set_xlabel("|initial yaw error| [deg]"); ax.set_ylabel("success rate"); ax.legend(fontsize=6); ax.set_xscale("log"); savefig("09_matching_methods"); plt.show()
"""),
        md("## 9. 初期姿勢誤差からの復元 (単独誤差・複合誤差) — 合成画像\n人工的な初期誤差を与え、復元できるか。**検出はオラクル(真の稜線)と実際の画像処理結果の2通り**を区別する。成功 = 姿勢誤差が基準内 かつ 採用。誤補正 = 採用されたが基準外。拒否(姿勢は誤り) = 正しい拒否、拒否(姿勢は正しかった) = 不要な拒否。**この試行は較正セットと重なる**(最終評価は 09b)。"),
        code("""\
cases = []
for d in YAW_ERRORS: cases += [("yaw", s * d, dict(dyaw=s * d)) for s in (-1, 1)]
for d in PITCH_ERRORS: cases += [("pitch", s * d, dict(dpitch=s * d)) for s in (-1, 1)]
for d in ROLL_ERRORS: cases += [("roll", s * d, dict(droll=s * d)) for s in (-1, 1)]
for d in FOV_ERRORS: cases += [("fov", s * d, dict(dfov=s * d)) for s in (-1, 1)]
rr = np.random.default_rng(SEED)
for i in range(N_COMPOUND): cases.append(("compound", i, dict(dyaw=rr.uniform(-20, 20), dpitch=rr.uniform(-10, 10), droll=rr.uniform(-5, 5), dfov=rr.uniform(-0.2, 0.2))))
cfg_demo = AlignConfig(stage=STAGE, yaw_range_deg=30.0, pitch_range_deg=14.0)
rows = []
for mode, det in (("oracle detection", oracle), (f"detected ({DETECTOR})", det_img)):
    for kind, mag, kw in cases:
        cam0 = initial_camera(**kw); o = auto_align(img, cam0, az, el, detection=det, stage=STAGE, cfg=cfg_demo, prior_sigma=dict(yaw=25, pitch=12, roll=6, fov_frac=0.25))
        e = pose_error(o.estimated_camera) if o.estimated_camera is not None else None
        ok = (e is not None) and is_success(e)
        outcome = "success" if (o.accepted and ok) else "false correction" if (o.accepted and not ok) else "rejected (pose was right)" if ok else "rejected (pose was wrong)"
        rows.append(dict(mode=mode, kind=kind, magnitude=mag, outcome=outcome, confidence=o.confidence["overall"] if o.confidence else np.nan, seconds=o.seconds.get("align", np.nan), **({f"err_{k}": v for k, v in e.items()} if e else {})))
G = pd.DataFrame(rows)
summary = G.groupby(["mode", "kind"]).outcome.value_counts().unstack(fill_value=0); display(summary)
from mountview.alignment.trials import outcome_table, OUTCOMES
tot = G.groupby("mode").outcome.value_counts(normalize=True).unstack(fill_value=0).round(3); display(tot)
display(outcome_table(G, by="mode").round(1))              # counts, n, percent and Wilson 95% interval per outcome
print("注意: この試行の画像・初期誤差分布は 09b の較正セットと重なる(しきい値の決定に使った)。独立な最終評価は 09b のホールドアウトを参照。")
print("median align time [s]:", G.groupby("mode").seconds.median().round(2).to_dict())
"""),
        code("""\
fig, axs = plt.subplots(1, 2, figsize=(15, 4.2))
for ax, mode in zip(axs, G["mode"].unique()):
    g = G[G["mode"] == mode]; ct = g.groupby("kind").outcome.value_counts(normalize=True).unstack(fill_value=0)
    cols_ = [c for c in ["success", "false correction", "rejected (pose was right)", "rejected (pose was wrong)"] if c in ct.columns]; ct = ct.reindex(columns=cols_); ct.plot.bar(stacked=True, ax=ax, color={"success": "#1b7f3b", "false correction": "#c0392b", "rejected (pose was right)": "#e0a100", "rejected (pose was wrong)": "#8a8f98"}); ax.set_title(mode); ax.set_ylabel("share of trials"); ax.set_xlabel("")
plt.tight_layout(); savefig("09_recovery_outcomes"); plt.show()
"""),
        md("## 10. 方位不明モード (360°探索) と 拒否すべきケース"),
        code("""\
rows = []
for i in range(10):
    y0 = rr.uniform(0, 360); cam0 = initial_camera(dyaw=0.0); cam0 = Camera(cam0.intrinsics, Attitude(y0, 0.0, 0.0))
    o = auto_align(img, cam0, az, el, detection=det_img, stage=2, full_circle=True, prior_sigma=None)
    e = pose_error(o.estimated_camera) if o.estimated_camera is not None else None
    rows.append(dict(start_yaw=round(y0), status=o.status, yaw_err=None if e is None else round(e["yaw"], 2), pitch_err=None if e is None else round(e["pitch"], 2), confidence=None if not o.confidence else round(o.confidence["overall"], 2), seconds=round(o.seconds.get("align", 0), 2)))
FC = pd.DataFrame(rows); display(FC); print("full-circle: accepted & correct %d/10, accepted & wrong %d/10" % (((FC.status == "accepted") & (FC.yaw_err.abs() < 0.5)).sum(), ((FC.status == "accepted") & (FC.yaw_err.abs() >= 0.5)).sum()))
"""),
        code("""\
# 拒否すべきケース: 類似稜線(周期的な稜線) / 特徴不足(平坦) / 別の場所の地形 / 稜線の大半が隠れている
base = np.interp(az % 40.0, az[:400], el[:400]); flat = np.full_like(az, 2.0) + 0.002 * np.sin(np.radians(az * 5))
def synth_case(name, el_true, el_model, cam_t, cam_i, mask=None):
    im, tr = render_synthetic_photo(cam_t, az, np.stack([el_true - 1, el_true]), el_true, seed=1, noise_sigma=2.0, haze=0.2)
    d = DETECTORS[DETECTOR](im)
    if mask is not None:
        y = d.y.copy(); y[mask] = np.nan; v = d.valid.copy(); v[mask] = False; d = SkylineDetection(d.method, d.width, d.height, y, d.confidence, v)
    o = auto_align(im, cam_i, az, el_model, detection=d, stage=2, full_circle=True, prior_sigma=None)
    e = pose_error(o.estimated_camera, cam_t) if o.estimated_camera is not None else None
    return dict(case=name, status=o.status, accepted=o.accepted, yaw_err=None if e is None else round(e["yaw"], 2), confidence=None if not o.confidence else round(o.confidence["overall"], 2), reasons="; ".join(o.reasons)[:150])
cT = Camera(Intrinsics.from_hfov(W, H, 25.0), Attitude(100.0, 3.0, 0.0)); cI = Camera(cT.intrinsics, Attitude(95.0, 3.0, 0.0))
cT2 = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(31.0, 3.0, 0.0)); cI2 = Camera(cT2.intrinsics, Attitude(35.0, 2.0, 0.0))
rej = [synth_case("look-alike ridge (period 40 deg)", base, base, cT, cI), synth_case("feature-poor flat skyline", flat, flat, cT2, cI2),
       synth_case("another place's terrain (Aizuwakamatsu skyline for an Azumino photo)", el, el_other, true_cam, initial_camera(3, 1, 0, 0)),
       synth_case("85% of the skyline hidden", el, el, true_cam, initial_camera(3, 1, 0, 0), mask=np.arange(W) > 0.15 * W)]
RJ = pd.DataFrame(rej); pd.set_option("display.max_colwidth", 160); display(RJ)
"""),
        md("## 11. 誤差要因の切り分け: 地形誤差・観測高度・歪み・検出誤差が姿勢推定に与える影響\n位置合わせは画像と地形の食い違いを**姿勢で吸収**できてしまう。ここでは要因を一つずつ与えて、推定姿勢がどれだけずれるか(`fit_resid` = 利用者に見える当てはめ残差が小さいまま姿勢だけがずれるか)を示す。真の姿勢は既知(合成)。`vs_true_terrain` は真の地形との残差(実際には分からない)。"),
        code("""\
def smooth_noise(n, rms_deg, corr_deg=1.0, seed=0):
    r = np.random.default_rng(seed).standard_normal(n); k = max(3, int(corr_deg / 0.1)); w = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    x = np.convolve(r, w / w.sum(), mode="same"); return x / x.std() * rms_deg
def run_factor(name, img_, el_model, cam_i, det=None, stage=STAGE):
    d = det or DETECTORS[DETECTOR](img_); o = auto_align(img_, cam_i, az, el_model, dist_m=dist, detection=d, stage=stage, cfg=AlignConfig(stage=stage, yaw_range_deg=20, pitch_range_deg=10), prior_sigma=dict(yaw=25, pitch=12, roll=6, fov_frac=0.25))
    e = pose_error(o.estimated_camera) if o.estimated_camera is not None else {k: np.nan for k in ("yaw", "pitch", "roll", "fov_frac")}
    cam_e = o.estimated_camera or cam_i
    fit_resid = skyline_errors(cam_e, az, el_model, d.masked())["px"]["rmse"] if o.estimated_camera else np.nan     # what the user sees: vs the MODEL used for fitting
    true_resid = skyline_errors(cam_e, az, el, d.masked())["px"]["rmse"] if o.estimated_camera else np.nan          # vs the TRUE terrain (unknowable in practice)
    return dict(factor=name, status=o.status, **{f"d{k}": round(v, 3) for k, v in e.items()}, fit_resid_rmse_px=round(fit_resid, 2), vs_true_terrain_rmse_px=round(true_resid, 2), confidence=round(o.confidence["overall"], 2) if o.confidence else np.nan)
cam_i = initial_camera(3, 1, 1, 0.05); img_ok, _ = render_synthetic_photo(true_cam, az, band, el, seed=3, noise_sigma=3.0, haze=0.25)
rows = [run_factor("none (reference)", img_ok, el, cam_i)]
for rms in TERRAIN_ERRORS_DEG[1:]: rows.append(run_factor(f"terrain error {rms:.2f} deg rms (smooth, 1 deg corr.)", img_ok, el + smooth_noise(el.size, rms, 1.0, 5), cam_i))
for dh in (+10.0, -10.0):      # observer height error: photo taken dh higher than assumed -> far terrain appears lower by dh/D
    el_h = el - np.degrees(dh / np.maximum(dist, 100.0)); im_h, _ = render_synthetic_photo(true_cam, az, np.stack([el_h - 1, el_h]), el_h, seed=3, noise_sigma=3.0, haze=0.25)
    rows.append(run_factor(f"observer height off by {dh:+.0f} m (stage {STAGE})", im_h, el, cam_i))
    rows.append(run_factor(f"observer height off by {dh:+.0f} m (stage 4: dh free)", im_h, el, cam_i, stage=4))
cam_d = Camera(true_cam.intrinsics, true_cam.attitude, BrownConrady(k1=-0.04)); im_d, _ = render_synthetic_photo(cam_d, az, band, el, seed=3, noise_sigma=3.0, haze=0.25)
rows.append(run_factor("lens distortion k1=-0.04 not modelled", im_d, el, cam_i)); rows.append(run_factor("lens distortion k1=-0.04 (stage 4: k1 free)", im_d, el, cam_i, stage=4))
d_ok = DETECTORS[DETECTOR](img_ok); yb = d_ok.y + 6.0
rows.append(run_factor("detection bias +6 px (e.g. tree line above ridge)", img_ok, el, cam_i, det=SkylineDetection("biased", W, H, yb, d_ok.confidence, d_ok.valid)))
yn = d_ok.y + np.random.default_rng(2).normal(0, 6, W); rows.append(run_factor("detection noise 6 px rms", img_ok, el, cam_i, det=SkylineDetection("noisy", W, H, yn, d_ok.confidence, d_ok.valid)))
FA = pd.DataFrame(rows); display(FA)
"""),
        md("## 12. Swift 比較用の基準データ・結果保存"),
        code("""\
from mountview.experiment import save_run
G.to_csv(Path(RESULTS_DIR) / "09_recovery_trials.csv", index=False); FA.to_csv(Path(RESULTS_DIR) / "09_error_factors.csv", index=False); MR.to_csv(Path(RESULTS_DIR) / "09_matching_methods.csv", index=False)
cam_ref0 = initial_camera(4, -2, 1.5, 0.08)
o = auto_align(img, cam_ref0, az, el, dist_m=dist, detection=oracle, stage=3, prior_sigma=PRIOR_SIGMA)
sub = np.arange(0, az.size, 10)
ref = dict(format_version=1, note="inputs and expected outputs of the Python reference implementation (synthetic skyline); a Swift port must reproduce these within the stated tolerances",
           tolerance=dict(angle_deg=0.05, fov_frac=0.005, confidence=0.05), predicted_skyline=dict(az_deg=az[sub].tolist(), el_deg=np.round(el[sub], 5).tolist()),
           detection_points=[dict(x=int(x), y=float(oracle.y[x]), confidence=1.0) for x in range(0, W, 8) if np.isfinite(oracle.y[x])],
           initial_camera=cam_ref0.to_dict(), config=dict(stage=3, loss="soft_l1", scale_px=0.004 * W, stride=2), expected=dict(params={k: float(v) for k, v in o.result.params.items()}, status=o.status, confidence=o.confidence["overall"]))
REF = Path(RESULTS_DIR).parent.parent / "benchmarks" / "reference" / "alignment_reference.json"; REF.write_text(json.dumps(ref)); print("reference saved:", REF.name, REF.stat().st_size // 1024, "KB")
path, _ = save_run("09_automatic_alignment", dict(observer=OBSERVER, true_camera=TRUE_CAMERA, stage=STAGE, detector=DETECTOR, success=SUCCESS, n_cases=len(cases), prior_sigma=PRIOR_SIGMA), dict(images="synthetic"),
                   metrics=dict(matching_methods=S.reset_index().to_dict(orient="records"), outcomes=tot.reset_index().to_dict(orient="records"), error_factors=FA.to_dict(orient="records"), full_circle=FC.to_dict(orient="records"), rejection_cases=RJ.to_dict(orient="records")),
                   out_dir=RESULTS_DIR, notes="SYNTHETIC images only (same terrain as prediction unless stated); thresholds heuristic; no real-photo accuracy")
print("saved", path)
"""),
        md("""## 13. 考察・限界・未解決
* 合成画像は予測稜線と同じ地形から作るため、実写真より容易。**実写真での成功率・誤補正率は未評価**。
* 地形誤差(10 m級DEMの数m〜十数m、樹木・建物の高さ)は、小さな姿勢誤差として吸収される(11節)。手動/自動のどちらでも、合わせた姿勢をそのまま正解としない。
* 信頼度のしきい値(採用 0.60・tightインライア率 0.80・次点とのインライア率比 1.15 等)は合成画像 360 試行からの経験則(正しい姿勢はインライア率 ≥0.84、誤った姿勢は ≤0.77。緩い基準では誤った姿勢が通った)。実写真で再調整が必要。
* 検出の誤り(雲・樹木)は稜線の一部を偏らせ、Roll・画角に偏りを生む。ロバスト損失と信頼度重みで緩和しているが、解消はしない。
* 方位不明モードは稜線が豊富なら成功するが、類似稜線・平坦な稜線では拒否される設計(10節)。
* 段階4(観測高度・主点・歪み)は、必要性が確認された場合のみ。事前分布で正則化しても、独立な情報がなければ値は識別できない。"""),
    ])


def nb14():
    return nb([
        md("""# 14. 写真解析の統合デモ — 写真をアップロードすると山岳地形が重なる

**開発者本人が実写真を検証するためのノートブック**。06〜09 の機能を統合し、最小限の操作で写真に山名・標高・距離を重ねる。

## 基本操作 (Colab: 「ランタイム → すべてのセルを実行」)
1. **写真をアップロード** — 実行すると「ファイルを選択」が出る(JPEG/PNG/HEIC)。写真は Colab のメモリ上でのみ扱い、**GitHub には保存されない**
2. **EXIF を自動取得** — GPS・撮影方向・焦点距離など(値の出所を表示)
3. **撮影地点を確認** — 座標と地図リンクを表示。違えば `OBSERVER` を指定して再実行
4. **地形データを取得** — DEM と 360° パノラマ(観測地点ごとに 1 回だけ)
5. **稜線を抽出**
6. **自動位置合わせ** — 信頼度で採否(拒否時は初期姿勢のまま)
7. **山名・標高・距離を表示**
8. **必要なら手動で調整** — スライダー(地形は再計算しない)

## 結果の見方
7 種類の画像: ①オリジナル ②画像処理の稜線 ③DEM から生成した地形 ④自動補正前 ⑤自動補正後 ⑥手動調整後 ⑦山名入りの最終画像。補正前後は色分けした線・拡大・ワイプ(スライダー)で比べられる。

## 重要な注意
* **正解(人手の稜線注釈)が無い限り、重ね合わせの精度は分からない。** マッチング残差が小さくても姿勢が誤っていることがある(09)。注釈を付ける手順を後半に用意した。
* 信頼度のしきい値は**暫定**(合成画像での経験則。実写真で未評価)。
* 地形は DEM のみ(樹木・建物・雲なし)。
* 写真が無いときは合成写真で動作を確認する(`DEMO_SCENARIO`)。合成の結果は実景の精度ではない。
* 個人写真・GPS を GitHub に置かない。保存先 `research/results/user/` は .gitignore 済み。"""),
        md("## セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## パラメータ"),
        code("""\
#@title Parameters
PHOTO_PATH = None               # 例: "/content/drive/MyDrive/IMG_0001.HEIC"。None: Colab ならアップロード、無ければ合成写真
UPLOAD_IN_COLAB = True
DEMO_SCENARIO = "good"          # 合成写真のみ: good | no_gps | unknown_heading | cloudy | wrong_terrain | hillside(斜面上の観測点: 近傍の重みを確認)
OBSERVER = None                 # (緯度, 経度)。None -> EXIF の GPS。GPS が無い写真では必須
OBSERVER_GROUND_M = None        # None -> DEM
CAMERA_HEIGHT_M = 1.5
YAW, PITCH, ROLL = None, 0.0, 0.0    # None -> EXIF の撮影方向。無ければ 360° 探索
F35_MM, HFOV_DEG = None, None        # None -> EXIF の 35mm 換算から推定
MAX_DISTANCE_KM = 60            # 地形の計算範囲。重いと感じたら小さく
ROBUST_VISIBILITY = False       # True: 山頂の可視判定を頑健化 (計算が約5倍)
DETECTOR = "color_otsu"         # 08 の合成比較で良好だった検出器 (実写真では要再比較: 08b)
STAGE = 3                       # 1 yaw,pitch / 2 +roll / 3 +画角
ACCEPT_THRESHOLD = 0.6          # 信頼度の採用しきい値 (暫定: 合成画像での経験則)
HEADING_SIGMA_EXIF = 12.0       # EXIF 撮影方向の不確かさ [deg] (仮定)
LOW_CONFIDENCE = 0.8            # これ未満で採用した場合は「推定結果」と表示
NEAR_FIELD_SIGMA_H_M = 4.0      # 近傍地形の重み: DEM 鉛直不確かさの仮定 [m]。None で無効
ANNOTATION_PATH = None          # 08 の注釈ツールで作った正解稜線 JSON。None: research/results/user/<photo_id>_skyline_annotation.json があれば使う
PREVIEW_PX = 1300
MAX_PIXELS = 24_000_000
"""),
        md("## 手順1-2: 写真のアップロードと EXIF"),
        code("""\
import numpy as np, pandas as pd, time, json, math
from IPython.display import display, HTML, Image as IPImage
import matplotlib.pyplot as plt
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import Attitude, BrownConrady, Camera, Intrinsics, view_azimuth_range
from mountview.photo import PhotoError, PhotoMeta, estimate_intrinsics, load_image
from mountview.photo.synthetic import render_synthetic_photo
from mountview.photo.adjustment import adjustment_dict, save_adjustment
from mountview.photo_alignment import auto_align
from mountview.rendering.overlay import figure_to_array, figure_to_png, render_overlay, render_layers_rgba
from mountview.terrain.diagnostics import missing_azimuth_ranges, near_field_segments, near_field_weights
from mountview.skyline import DETECTORS
from mountview.evaluation.photo_report import build_photo_report, errors_vs_annotation, save_report, summary_row\nfrom mountview.notebook_ui import ManualAligner\nfrom mountview.debug_view import debug_table, dem_bands_table, geometry_selfcheck, heading_report, peak_table
photo = None; PHOTO_ID = None; SYN = False; FILENAME = None
try:
    if PHOTO_PATH:
        photo = load_image(PHOTO_PATH, max_pixels=MAX_PIXELS); PHOTO_ID = Path(PHOTO_PATH).stem; FILENAME = Path(PHOTO_PATH).name
    elif "google.colab" in sys.modules and UPLOAD_IN_COLAB:
        from google.colab import files
        print("写真を 1 枚選択してください (Colab のメモリ上のみで扱われ、GitHub には保存されません)")
        up = files.upload(); name, data = next(iter(up.items())); photo = load_image(data, max_pixels=MAX_PIXELS); PHOTO_ID = Path(name).stem; FILENAME = name
except PhotoError as e:
    raise SystemExit(f"画像を読み込めません: {e}")
if photo is None:
    SYN = True; PHOTO_ID = f"synthetic_{DEMO_SCENARIO}"; FILENAME = None; print(f"写真が無いため合成写真(シナリオ: {DEMO_SCENARIO})で実行します。実景ではありません。")
    meta = PhotoMeta()
else:
    meta = photo.meta
    display(pd.DataFrame([dict(item=k, value=v, source=meta.source.get(k)) for k, v in meta.values.items()])); [print("warning:", w) for w in meta.warnings]
OUT = Path(RESULTS_DIR) / "user" / PHOTO_ID; OUT.mkdir(parents=True, exist_ok=True)
"""),
        md("## 手順3: 撮影地点の確認"),
        code("""\
SYN_DEFAULT_OBS = (36.520, 137.677) if DEMO_SCENARIO == "hillside" else (37.4877, 139.9299)       # hillside: a steep-terrain observer (near terrain sets many azimuths)
if SYN and DEMO_SCENARIO != "no_gps":
    meta.set("lat", SYN_DEFAULT_OBS[0], "exif"); meta.set("lon", SYN_DEFAULT_OBS[1], "exif")        # simulated EXIF GPS
if OBSERVER is not None: lat0, lon0 = OBSERVER; obs_src = "user"
elif meta.get("lat") is not None: lat0, lon0 = meta.get("lat"), meta.get("lon"); obs_src = "exif"
elif SYN: lat0, lon0 = SYN_DEFAULT_OBS; obs_src = "user (demo default for the no_gps scenario)"; print("[no_gps] 実際の写真ではここで停止し OBSERVER の入力を求めます。デモでは既定の地点を使います。")
else: raise SystemExit("撮影地点が不明です: EXIF に GPS がありません。OBSERVER = (緯度, 経度) を指定して再実行してください。")
acc = meta.get("gps_accuracy_m")
print(f"撮影地点: 緯度 {lat0:.5f}, 経度 {lon0:.5f}  (出所: {obs_src}" + (f", GPS水平誤差 {acc:.0f} m" if acc else ", GPS誤差情報なし") + ")")
display(HTML(f'<a target="_blank" href="https://maps.gsi.go.jp/#17/{lat0:.6f}/{lon0:.6f}/&base=std&ls=std&disp=1&vs=c1j0l0u0t0z0r0s0m0f0">国土地理院地図で撮影地点を確認</a> — 違う場合は <code>OBSERVER = (緯度, 経度)</code> を指定して再実行。GPS 誤差は位置合わせに含まれない(未評価)。'))
"""),
        md("## 手順4: 地形データの取得 (撮影地点ごとに 1 回だけ。以降のスライダー操作では再計算しない)"),
        code("""\
store = TileStore(cache_dir=CACHE_DIR)
def mem_mb():
    try:
        import psutil, os as _os; return psutil.Process(_os.getpid()).memory_info().rss / 1e6
    except Exception:
        import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
def terrain(lat, lon):
    print(f"地形の計算を開始 (範囲 {MAX_DISTANCE_KM} km)。初回は標高タイルの取得で数十秒〜数分かかることがあります。メモリ {mem_mb():.0f} MB", flush=True)
    t = time.perf_counter(); r, p = labeled_panorama(lat, lon, observer_ground_m=OBSERVER_GROUND_M, camera_height_m=CAMERA_HEIGHT_M, max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=store, robust=ROBUST_VISIBILITY,
                           progress=lambda i, n, d: print(f"  距離帯 {i}/{n} (〜{d / 1000:.0f} km) 完了 {time.perf_counter() - t:.0f}s メモリ {mem_mb():.0f} MB", flush=True))
    return r, p, time.perf_counter() - t
res, peaks, t_ter = terrain(lat0, lon0)
az, el, dist, band = res.azimuth_deg, res.max_elev_deg, res.dist_at_max_m, res.band_max_elev_deg
vis = [p for p in peaks if p["status"] == "visible"]
print(f"terrain {t_ter:.1f}s | ground {res.observer_ground_m:.0f} m | peaks {len(peaks)} (visible {len(vis)}, undetermined {sum(p['status']=='undetermined' for p in peaks)})")
gaps = missing_azimuth_ranges(res)
print("DEM データはすべての方位で揃っています。" if not gaps else "地形データ不足の方位: " + ", ".join(f"{g['az_from']:.0f}-{g['az_to']:.0f} deg ({g['mean_missing_fraction']:.0%} 欠損)" for g in gaps))
"""),
        md("## 初期カメラ (値の出所を明示) と、合成のときの写真生成"),
        code("""\
TRUE_CAM = None
if SYN:
    best = max(vis, key=lambda p: p["elevation_deg"]); ty = round(best["azimuth_deg"], 1) + 8.0
    TRUE_CAM = Camera(Intrinsics.from_focal_35mm(1600, 1200, 26.0), Attitude(ty, 3.0, 1.0))
    kw = dict(noise_sigma=3.0, haze=0.3)
    if DEMO_SCENARIO == "cloudy": kw = dict(noise_sigma=8.0, haze=0.45, clouds=3, pole=True, wire=True)
    res_img, peaks_img = (res, peaks)
    if DEMO_SCENARIO == "wrong_terrain":                  # the PHOTO shows another place; the user typed the wrong coordinates
        res_img, peaks_img, _ = terrain(36.3047, 137.9047)
    img_syn, truth = render_synthetic_photo(TRUE_CAM, res_img.azimuth_deg, res_img.band_max_elev_deg, res_img.max_elev_deg, seed=4, **kw)
    class _P: pass
    photo = _P(); photo.image = img_syn; photo.size = img_syn.size
    if DEMO_SCENARIO != "unknown_heading": meta.set("heading_deg", (ty + 6.0) % 360, "exif"); meta.set("heading_ref", "magnetic", "exif")
    meta.set("focal_length_35mm_mm", 26.0 * 1.08, "exif")
W_, H_ = photo.size
if YAW is not None: yaw0, ysrc, prior_yaw = YAW, "user", 12.0
elif meta.get("heading_deg") is not None: yaw0, ysrc, prior_yaw = meta.get("heading_deg"), "exif" + (" (true north)" if meta.get("heading_ref") == "true" else " (magnetic/unknown: uncertain)"), HEADING_SIGMA_EXIF
else: yaw0, ysrc, prior_yaw = 0.0, "unknown -> 360 deg search", None
K0, kinfo, kw_warn = estimate_intrinsics(meta, W_, H_, hfov_deg=HFOV_DEG, f35_mm=F35_MM)
FULL_CIRCLE = prior_yaw is None
prov = [("yaw", yaw0, ysrc), ("pitch", PITCH, "user"), ("roll", ROLL, "user"), ("focal/fov", f"{K0.focal_35mm_equiv():.1f} mm-eq ({K0.hfov_deg:.1f} deg)", f"{kinfo['source']}: {kinfo['note']}")]
display(pd.DataFrame(prov, columns=["parameter", "initial value", "source"])); [print("warning:", w) for w in kw_warn]
cam0 = Camera(K0, Attitude(yaw0, PITCH, ROLL))
prior = None if FULL_CIRCLE else dict(yaw=prior_yaw, pitch=8.0, roll=6.0, fov_frac=0.15)
"""),
        md("## デバッグ情報 (撮影地点・観測高度・DEM・カメラ・方位の基準・値の出所) と幾何の自己点検\n計算した稜線が実景とずれるとき、まずここを見る。**EXIF の撮影方向が磁北基準・コンパス誤差で数度〜十数度ずれる**ことが多い。縦向き写真では水平画角が小さく、垂直画角が大きい。"),
        code("""\
hr = heading_report(meta.values, meta.source, None)
print("撮影方向(EXIF):", hr["heading_deg"], "基準:", hr["ref"], "| 真北への換算後:", hr["true_heading_deg"]); [print("  -", n) for n in hr["notes"]]
sc = geometry_selfcheck(cam0)
display(pd.DataFrame([dict(check=n, ok="OK" if ok else "FAIL", detail=d) for n, ok, d in sc]))
assert all(ok for _, ok, _ in sc), "the camera model failed a self-check: this is a code bug, not a photo problem"
display(dem_bands_table(res.params))
display(debug_table(cam=cam0, cam_label="initial", observer=(lat0, lon0), observer_source=obs_src, ground_m=float(res.observer_ground_m), camera_height_m=CAMERA_HEIGHT_M, dem_note="GSI elevation tiles", provenance=prov, meta=None if SYN else meta))
print("各山岳が初期カメラで画像のどこに写る予定か (画像の外でも表示。全体が同じ向きにずれていれば方位誤差):"); display(peak_table(cam0, peaks).head(12))
"""),
        md("## 手順5-6: 稜線抽出 → 自動位置合わせ → 信頼度で採否\n近傍地形は一律に除外せず、**DEM の不確かさに応じた連続的な重み**で影響を下げる(後の「近傍地形」の節で詳細)。"),
        code("""\
out = auto_align(photo.image, cam0, az, el, dist_m=dist, detector=DETECTOR, stage=STAGE, full_circle=FULL_CIRCLE, prior_sigma=prior, accept_threshold=ACCEPT_THRESHOLD, near_field_sigma_h_m=NEAR_FIELD_SIGMA_H_M, retry_full_circle_if_rejected=True)
out_nw = auto_align(photo.image, cam0, az, el, dist_m=dist, detection=out.detection, stage=STAGE, full_circle=FULL_CIRCLE, prior_sigma=prior, accept_threshold=ACCEPT_THRESHOLD) if NEAR_FIELD_SIGMA_H_M else None   # same detection, no near-field weighting
print("status:", out.status.upper(), "| confidence:", None if out.confidence is None else round(out.confidence["overall"], 2), "| detect %.2fs align %.2fs" % (out.seconds.get("detect", 0), out.seconds.get("align", 0)))
for r_ in out.reasons: print("  reason:", r_)
if out.confidence: print("  components:", {k: round(v, 2) for k, v in out.confidence["components"].items()}); print("  corrections vs initial:", {k: round(float(v), 2) for k, v in out.confidence["details"]["corrections"].items()})
lo_, hi_, _pole = view_azimuth_range(out.camera)
for g in gaps:
    a0, a1 = lo_ % 360, hi_ % 360
    if (g["az_from"] <= a1 and g["az_to"] >= a0) if a0 <= a1 else True: print(f"  warning: DEM data missing in {g['az_from']:.0f}-{g['az_to']:.0f} deg overlaps the camera view ({lo_:.0f}-{hi_:.0f})")
MODE = {"accepted": "auto", "rejected": "manual", "no_skyline": "manual"}[out.status]
cam_final = out.camera
if MODE == "auto" and out.confidence["overall"] < LOW_CONFIDENCE: LABEL = f"推定結果 (信頼度 {out.confidence['overall']:.2f}, 低め)"
elif MODE == "auto": LABEL = f"自動補正 (信頼度 {out.confidence['overall']:.2f})"
else: LABEL = "自動補正を採用しませんでした — 手動調整が必要"
print("→", LABEL)
"""),
        md("## 手順7: 画像の比較 (①〜⑦)\n⑥の手動調整後は、下の「手動調整」で動かしたあとにこのセルを再実行すると反映される(動かすまでは自動補正後と同じ)。"),
        code("""\
prev = photo.image.copy(); prev.thumbnail((PREVIEW_PX, PREVIEW_PX)); PS = prev.size[0] / W_
ATTR = "標高: 国土地理院DEMを加工 / 山岳: 国土地理院"
peaks_show = [p for p in peaks if p["status"] in ("visible", "undetermined")]
MANUAL = dict(cam=None, dh=0.0)                          # filled by the widget below
def height_adjusted(dh):
    \"\"\"first-order observer-height change (no terrain recompute): far terrain's elevation angle drops by dh/D.\"\"\"
    if not dh: return el, peaks_show
    el2 = el - np.degrees(dh / np.maximum(dist, 100.0))
    pk = [dict(p, elevation_deg=p["elevation_deg"] - math.degrees(dh / max(p["distance_m"], 100.0))) for p in peaks_show]
    return el2, pk
def draw(cam, *, base=prev, labels=False, sky=True, dh=0.0, alpha=0.95, names=True, title=None, width_px=None):
    el2, pk = height_adjusted(dh)
    return figure_to_array(render_overlay(base, cam, az if sky else None, el2 if sky else None, pk if labels else [], max_px=900, sky_alpha=alpha, sky_width_px=width_px, show_names=names, title=title, attribution=ATTR if labels else None, font_px=PREVIEW_PX / 75))
def terrain_only(cam):
    return figure_to_array(render_overlay(None, cam, az, el, [], layers=(az, band), max_px=900, background="#dbe6f0"))
est = out.estimated_camera or cam0
cam_man = MANUAL["cam"] or cam_final
def seven_panel():
    if "sync_manual" in globals(): sync_manual()
    cam_man = MANUAL["cam"] or cam_final
    fig, axs = plt.subplots(2, 4, figsize=(24, 10.2)); axs = axs.ravel(); d = out.detection; x = np.arange(d.width); ok = d.valid
    axs[0].imshow(prev); axs[0].set_title("1. original")
    axs[1].imshow(prev); axs[1].scatter(x[ok][::6] * PS, d.y[ok][::6] * PS, s=3, c=d.confidence[ok][::6], cmap="autumn_r", vmin=0, vmax=1); axs[1].set_title(f"2. detected skyline ({d.method}, valid {d.coverage:.0%}; colour = confidence)")
    axs[2].imshow(terrain_only(est)); axs[2].set_title("3. terrain from DEM (distance layers, at the estimated pose)")
    axs[3].imshow(draw(cam0, title="before")); axs[3].set_title("4. auto: before (initial pose)")
    axs[4].imshow(draw(est, title=f"after ({out.status})")); axs[4].set_title(f"5. auto: after (optimiser result; applied = {out.accepted})")
    axs[5].imshow(draw(cam_man, dh=MANUAL["dh"], title="manual")); axs[5].set_title("6. after manual adjustment" + ("" if MANUAL["cam"] else " (not adjusted yet = auto result)"))
    axs[6].imshow(draw(cam_man, labels=True, dh=MANUAL["dh"], title=LABEL if MANUAL["cam"] is None else "手動調整")); axs[6].set_title("7. final: names / elevation / distance")
    note = "" if ANN_PRESENT else "\\n\\nNO human annotation -> accuracy of the overlay is UNKNOWN"
    axs[7].axis("off"); axs[7].text(0, .98, f"status: {out.status}\\nconfidence: {None if not out.confidence else round(out.confidence['overall'], 2)} (provisional gates)\\n" + "\\n".join("- " + r_ for r_ in out.reasons[:4]) + note, va="top", fontsize=10, family="monospace", wrap=True)
    for a in axs[:7]: a.axis("off")
    plt.tight_layout(); savefig("14_seven_panels"); plt.show()
ANN_PRESENT = False
seven_panel()
"""),
        md("## 補正前後の違い: 色分けした線・拡大・ワイプ\nシアン=検出した稜線、赤=補正前の予測、黄緑=補正後の予測。拡大は前後の差が最も大きい場所。"),
        code("""\
import ipywidgets as W
from mountview.projection import skyline_columns
from mountview.alignment.errors import skyline_errors
d = out.detection; xs = np.arange(d.width); okd = d.valid
v_b, v_a = skyline_columns(cam0, az, el), skyline_columns(est, az, el)
diff = np.abs(np.nan_to_num(v_a - v_b)); xc = int(np.argmax(np.where(okd, diff, 0))); half = int(0.12 * W_)
fig, axs = plt.subplots(1, 3, figsize=(23, 5.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1.1]))
axs[0].imshow(photo.image); axs[0].plot(xs, v_b, "r-", lw=1.3, label="before"); axs[0].plot(xs, v_a, "-", color="lime", lw=1.3, label="after"); axs[0].scatter(xs[okd][::10], d.y[okd][::10], s=5, c="cyan", label="detected"); axs[0].legend(loc="lower left"); axs[0].set_title("skyline lines on the photo"); axs[0].axis("off")
axs[1].imshow(photo.image); axs[1].plot(xs, v_b, "r-", lw=1.6); axs[1].plot(xs, v_a, "-", color="lime", lw=1.6); axs[1].scatter(xs[okd], d.y[okd], s=6, c="cyan")
yy = np.nanmedian(np.where(okd, d.y, np.nan)[max(0, xc - half):xc + half]); axs[1].set_xlim(max(0, xc - half), min(W_, xc + half)); axs[1].set_ylim(yy + 0.6 * half, yy - 0.6 * half); axs[1].set_title(f"zoom at x={xc} (largest before/after difference {diff[xc]:.0f} px)"); axs[1].axis("off")
eb, ea = (np.where(okd, v_b - d.y, np.nan), np.where(okd, v_a - d.y, np.nan)); axs[2].plot(xs, eb, "r-", lw=.7, label="before"); axs[2].plot(xs, ea, "-", color="lime", lw=.9, label="after"); axs[2].axhline(0, color="k", lw=.5)
axs[2].set_ylim(-150, 150); axs[2].legend(); axs[2].set_xlabel("image column"); axs[2].set_ylabel("predicted - detected [px]"); axs[2].set_title("fit residual vs the DETECTED skyline (not accuracy)")
plt.tight_layout(); savefig("14_before_after"); plt.show()
print("fit residual vs detection [px]  before: median %.1f  P95 %.1f | after: median %.1f  P95 %.1f   (detection itself can be wrong; this is not recognition accuracy)" % (np.nanmedian(np.abs(eb)), np.nanpercentile(np.abs(eb), 95), np.nanmedian(np.abs(ea)), np.nanpercentile(np.abs(ea), 95)))
b_img, a_img = draw(cam0, title="before"), draw(est, title="after")
wipe, wimg = W.IntSlider(value=50, min=0, max=100, description="wipe %", continuous_update=True, layout=W.Layout(width="500px")), W.Image(format="png", layout=W.Layout(max_width="100%"))
def on_wipe(*_):
    from PIL import Image as _I
    k = int(a_img.shape[1] * wipe.value / 100); m = b_img.copy(); m[:, k:] = a_img[:, k:]; m[:, max(0, k - 1):k + 1] = 255
    import io; buf = io.BytesIO(); _I.fromarray(m[..., :3]).save(buf, "PNG"); wimg.value = buf.getvalue()
wipe.observe(on_wipe, names="value"); display(W.VBox([W.HTML("<b>ワイプ</b>: 左 = 補正前 / 右 = 補正後"), wipe, wimg])); on_wipe()
"""),
        md("## 近傍地形の扱い (一律に除外しない)\n観測点に近い地形は DEM の鉛直誤差(仮定 `NEAR_FIELD_SIGMA_H_M`)が大きな角度誤差になる(例: 4 m / 50 m = 4.6°)。そこで近傍を**一律に除外せず**、角度の不確かさに応じた**連続的な重み** `w = 1/(1+(σ_px/s)²)`(σ_px = f·σ_h/距離, s = 位置合わせの許容画素)で影響を下げる。数百 m 以内はほぼ無視されるが、1 km 以上離れた実在の丘は影響を保つ。"),
        code("""\
Kf = est.intrinsics; f_px = 0.5 * (Kf.fx + Kf.fy); s_px = 0.004 * Kf.image_width
if NEAR_FIELD_SIGMA_H_M:
    wts = near_field_weights(dist, f_px, s_px, NEAR_FIELD_SIGMA_H_M)
    segs = near_field_segments(res, f_px, s_px, NEAR_FIELD_SIGMA_H_M, 0.5, peaks=peaks)
    print(f"重みが 0.5 未満の方位範囲: {len(segs)} 区間 (全方位 {len(az)} ビン中 {(wts < 0.5).sum()} ビン)")
    display(pd.DataFrame([dict(az_from=g["az_from"], az_to=g["az_to"], bins=g["n_bins"], min_dist_m=g["min_distance_m"], median_dist_m=g["median_distance_m"], min_weight=g["min_weight"], max_el_deg=g["max_el_deg"], reason=g["reason"], nearby_peaks=", ".join(f"{p['name']} {p['distance_m']:.0f} m" for p in g["nearby_peaks_inside"])) for g in segs]).round(3) if segs else pd.DataFrame())
    fig, axs = plt.subplots(2, 1, figsize=(17, 6.2), sharex=True)
    axs[0].scatter(az, el, c=wts, s=3, cmap="viridis", vmin=0, vmax=1); axs[0].set_ylabel("skyline elevation [deg]"); axs[0].set_title("skyline coloured by near-field weight (yellow = full weight, purple = ~ignored)")
    for g in segs: axs[0].axvspan(g["az_from"], g["az_to"] if g["az_to"] > g["az_from"] else 360, color="r", alpha=.12)
    axs[1].semilogy(az, np.maximum(dist, 1), lw=.6); axs[1].set_ylabel("distance of the skyline-setting terrain [m]"); axs[1].set_xlabel("azimuth [deg]"); axs[1].axhline(200, color="r", ls=":")
    plt.tight_layout(); savefig("14_near_field"); plt.show()
    if out_nw is not None and out_nw.estimated_camera is not None and out.estimated_camera is not None:
        a, b = out.estimated_camera.attitude, out_nw.estimated_camera.attitude
        print(f"補正姿勢の比較 (重みあり vs なし): yaw {a.yaw_deg:.2f} vs {b.yaw_deg:.2f}, pitch {a.pitch_deg:.2f} vs {b.pitch_deg:.2f}, roll {a.roll_deg:.2f} vs {b.roll_deg:.2f}, 画角 {out.estimated_camera.intrinsics.hfov_deg:.2f} vs {out_nw.estimated_camera.intrinsics.hfov_deg:.2f} deg; 採否 {out.status} vs {out_nw.status}")
    inside = [p for g in segs for p in g["nearby_peaks_inside"]]
    print("重みが下がった方位の中にある 3 km 以内の山岳 (実在の近い山を見落としていないかの確認):", inside or "なし")
else:
    print("近傍の重みは無効 (NEAR_FIELD_SIGMA_H_M=None)")
"""),
        md("## 手順8: 手動調整 (自動補正なし・ドラッグでほぼリアルタイムに再投影・地形は再計算しない)\n**黄 = DEM の稜線 / シアン = 写真から検出した稜線**。まず黄線を写真の山の稜線に重ねる。画角と焦点距離は連動。**観測高度は一次近似**。スマホの写真は端末側で歪み補正済みのことが多く、歪みの既定は 0。山頂を使った位置合わせは `15_manual_and_summit_alignment.ipynb`。"),
        code("""\
start = cam_final if out.accepted else (out.estimated_camera or cam0)
ui = ManualAligner(photo.image, start, az, el, dist, peaks, detection=out.detection, auto_cam=out.estimated_camera, max_px=PREVIEW_PX)
ui.display()
def sync_manual():
    MANUAL["cam"] = ui.camera if ui.touched else None; MANUAL["dh"] = ui.dh.value
"""),
        md("## 正解注釈 (任意だが、精度を知るには必須)\n人手で稜線をクリックして正解を作る(08 と同じツール)。雲・樹木・建物などで隠れた範囲は**種別を選んで範囲指定**する。保存した注釈で、補正前・自動補正後・手動調整後の**稜線誤差(px・度)**が計算される。注釈が無ければ精度は「不明」と記録される。"),
        code("""\
from mountview.evaluation.annotations import load_annotation
from mountview.skyline.annotation_tool import annotation_html, annotation_from_points, parse_points_json, register_colab_callback
from mountview.evaluation.annotations import save_annotation
ann_path = Path(ANNOTATION_PATH) if ANNOTATION_PATH else OUT.parent / f"{PHOTO_ID}_skyline_annotation.json"
ANN = load_annotation(ann_path) if ann_path.exists() else None
ANN_STORE = {}
if ANN is None:
    colab_cb = register_colab_callback(ANN_STORE)
    display(HTML(annotation_html(photo.image, max_width=1000))); print("注釈ツール: 稜線を左から右へクリック → Save。Colab ではそのまま Python に渡る。それ以外は表示された JSON を ANN_STORE['json'] に貼り付ける。保存後、次のセルを実行。")
else:
    print("注釈を読み込みました:", ann_path)
"""),
        code("""\
if ANN is None and ANN_STORE.get("json"):
    ANN = parse_points_json(ANN_STORE["json"], PHOTO_ID, W_, H_, annotator="user"); save_annotation(ANN, OUT.parent / f"{PHOTO_ID}_skyline_annotation.json"); print("注釈を保存:", len(ANN.skyline), "点,", len(ANN.uncertain_x_ranges), "範囲")
ANN_ERR = None
if ANN is not None:
    cams = dict(before=cam0, auto_after=out.estimated_camera)
    ANN_ERR = errors_vs_annotation(cams, az, el, ANN)
    if MANUAL["cam"] is not None: ANN_ERR.update({f"manual": errors_vs_annotation(dict(manual=MANUAL["cam"]), az, height_adjusted(MANUAL["dh"])[0], ANN)["manual"]})
    display(pd.DataFrame({k: dict(n_columns=v["n_evaluated"], coverage=v["coverage"], mae_px=v["px"]["mae"], p95_px=v["px"]["p95"], max_px=v["px"]["max"], mae_deg=v["deg"]["mae"], p95_deg=v["deg"]["p95"]) for k, v in ANN_ERR.items()}).T.round(3))
    print("(注釈で除外した範囲は採点しない。これが人手の正解に対する誤差。)")
else:
    print("正解注釈がありません: 重ね合わせの精度は『不明』として記録されます。マッチング残差は認識精度ではありません。")
"""),
        md("## 評価記録の保存 (写真ごと)"),
        code("""\
if "sync_manual" in globals(): sync_manual()
cam_applied_manual = MANUAL["cam"]
near_info = [] if not NEAR_FIELD_SIGMA_H_M else [{k: v for k, v in g.items()} for g in near_field_segments(res, f_px, s_px, NEAR_FIELD_SIGMA_H_M, 0.5, peaks=peaks)]
user_specified = dict(OBSERVER=OBSERVER, OBSERVER_GROUND_M=OBSERVER_GROUND_M, CAMERA_HEIGHT_M=CAMERA_HEIGHT_M, YAW=YAW, PITCH=PITCH, ROLL=ROLL, F35_MM=F35_MM, HFOV_DEG=HFOV_DEG, MAX_DISTANCE_KM=MAX_DISTANCE_KM, DETECTOR=DETECTOR, STAGE=STAGE,
                     ACCEPT_THRESHOLD=ACCEPT_THRESHOLD, NEAR_FIELD_SIGMA_H_M=NEAR_FIELD_SIGMA_H_M, manual_observer_height_offset_m=MANUAL["dh"] if MANUAL["cam"] is not None else None)
rep = build_photo_report(photo_id=PHOTO_ID, image=photo.image, exif_values={} if SYN else meta.values, exif_sources={} if SYN else meta.source, user_specified=user_specified,
                         estimated_info=[list(map(str, r_)) for r_ in prov], cam_initial=cam0, alignment=out, cam_manual=cam_applied_manual, seconds=dict(terrain=t_ter, **out.seconds), observer=(lat0, lon0), observer_source=obs_src,
                         annotation_errors=ANN_ERR, dem_gaps=gaps, near_field=near_info, extra=dict(synthetic=SYN, scenario=DEMO_SCENARIO if SYN else None, file_name=FILENAME, no_near_field_weighting_status=None if out_nw is None else out_nw.status,
                                                                                                    thresholds_provisional=True))
save_report(rep, OUT / "evaluation_record.json")
CSV = OUT.parent / "photo_reports.csv"
row = summary_row(rep); df_ = pd.DataFrame([row])
if CSV.exists(): df_ = pd.concat([pd.read_csv(CSV).query("photo_id != @PHOTO_ID"), df_], ignore_index=True)
df_.to_csv(CSV, index=False)
f_ = render_overlay(photo.image, MANUAL["cam"] or cam_final, az, height_adjusted(MANUAL["dh"])[0], height_adjusted(MANUAL["dh"])[1], max_px=2400, title=LABEL if MANUAL["cam"] is None else "手動調整", attribution=ATTR); f_.savefig(OUT / "final_labeled.png", dpi=f_.dpi)
print("保存先:", OUT); print(sorted(p_.name for p_ in OUT.iterdir())); print("集計 CSV:", CSV)
print("精度:", rep["accuracy"]["note"])
ANN_PRESENT = ANN is not None
if SYN:
    from mountview.alignment.trials import pose_error
    e = pose_error(cam_final, TRUE_CAM); print(f"[synthetic truth] applied-camera pose error: yaw {e['yaw']:+.2f}, pitch {e['pitch']:+.2f}, roll {e['roll']:+.2f} deg, f {e['fov_frac']:+.1%}")
seven_panel()
"""),
        md("""## 考察・限界
* 実写真での成功率・誤補正率は未評価。合成写真では、`good` は自動補正で採用、`no_gps` は入力要求、`unknown_heading` は360°探索、`cloudy` と `wrong_terrain` は信頼度で拒否され手動調整へ。
* 信頼度ゲートは**暫定**。系統誤差(歪み・検出の偏り・観測高度)は残差を小さく保ったまま姿勢を数10分の1度ずらしうる(09)。**調整後の姿勢を真値としない**。
* 観測高度スライダーは一次近似。GPS(水平位置)誤差は未評価。
* 山名は GSI の 1003 山のみ。"""),
    ])


def nb09b():
    return nb([
        md("""# 09b. 信頼度しきい値の較正データと、最終評価データ(ホールドアウト)

## 目的
`09` の採否基準(信頼度のしきい値)を**決めたデータ**と、**決めた後に一度だけ使う最終評価用データ**を分離して報告する。

* **較正セット**: しきい値の決定に使った 4 画像 × 90 初期誤差 = **360 試行**(画像1=09 の画像、画像2〜4=雲・ノイズ・霞を強めた変種, 初期誤差は seed=7)。
* **ホールドアウト**: しきい値決定後に、**別の観測地点・視線方向・焦点距離・画像サイズ・条件・乱数**で作った 6 画像 × 27 初期誤差 = **162 試行**。しきい値は較正セットから固定(`estimate_confidence` の既定値)で、ここで調整しない。
* **注意**: どちらも**合成画像**(DEM 由来の地形から生成)。実写真での評価ではない。**しきい値は暫定値**で、実写真による評価が完了するまで確定しない。ホールドアウトの結果を見て閾値を変えると、それは較正データになる(その場合は新しいホールドアウトを作ること)。

## 結果の区分(各試行はちょうど 1 つ)
成功 / 誤補正 / 拒否(姿勢は誤り=正しい拒否) / 拒否(姿勢は正しかった=不要な拒否) / 稜線不足(`no_skyline`) / エラー。件数・割合・Wilson 95%信頼区間を併記。"""),
        md("## セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## パラメータ"),
        code("""\
#@title Parameters
RECOMPUTE_CALIBRATION = False    # True: 較正セット(360試行, 約12分)を再計算。False: 保存済み 09b_calibration_trials.csv を読み込む
MAX_DISTANCE_KM = 80
DETECTOR = "color_otsu"
N_SINGLE, N_COMPOUND = 9, 18     # ホールドアウトの画像ごとの初期誤差の数
HOLDOUT_SEED = 1000
SCENARIOS = {                    # 08 と同じ条件の定義
    "clean": dict(noise_sigma=1.0, haze=0.0), "hazy": dict(noise_sigma=2.0, haze=0.55), "noisy": dict(noise_sigma=12.0, haze=0.2),
    "clouds": dict(noise_sigma=2.0, haze=0.2, clouds=2), "pole+wire": dict(noise_sigma=2.0, haze=0.2, pole=True, wire=True),
    "hard": dict(noise_sigma=8.0, haze=0.45, clouds=2, pole=True, wire=True),
}
# ホールドアウト画像: (名前, 観測地点, yaw, pitch, roll, 35mm換算, 画像サイズ, 条件)  -- 較正セットには無い組合せ
HOLDOUT = [
    ("azumino yaw250 clean", "Azumino", 250.0, 3.0, -1.0, 24.0, (1600, 1200), "clean"), ("azumino yaw340 hazy", "Azumino", 340.0, 5.0, 2.0, 35.0, (1600, 1200), "hazy"),
    ("azumino yaw20 noisy", "Azumino", 20.0, 2.0, 0.0, 26.0, (1920, 1080), "noisy"), ("aizu yaw45 clouds", "Aizuwakamatsu", 45.0, 3.0, 1.5, 26.0, (1600, 1200), "clouds"),
    ("aizu yaw135 pole+wire", "Aizuwakamatsu", 135.0, 2.0, -2.0, 35.0, (1600, 1200), "pole+wire"), ("aizu yaw225 hard", "Aizuwakamatsu", 225.0, 4.0, 1.0, 24.0, (1600, 1200), "hard"),
]
OBSERVERS = {"Azumino": (36.3047, 137.9047), "Aizuwakamatsu": (37.4877, 139.9299)}
"""),
        md("## 固定したしきい値 (較正セットで決定。ここでは変更しない)"),
        code("""\
import inspect, numpy as np, pandas as pd, time, json
import matplotlib.pyplot as plt
from IPython.display import display
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import Attitude, Camera, Intrinsics
from mountview.photo.synthetic import render_synthetic_photo
from mountview.skyline import DETECTORS
from mountview.alignment import AlignConfig
from mountview.alignment import confidence as _conf
from mountview.alignment.trials import SUCCESS, OUTCOMES, classify, draw_initial_errors, is_success, outcome_table, perturbed_camera, pose_error
from mountview.photo_alignment import auto_align
FROZEN = dict(accept_threshold=inspect.signature(_conf.estimate_confidence).parameters["accept_threshold"].default, tight_inlier_share_gate=0.8, inlier_ratio_vs_second_gate=1.15)
src = inspect.getsource(_conf)
assert "inlier_frac < 0.8" in src and "inl_ratio < 1.15" in src, "the frozen gates in confidence.py changed: this evaluation is no longer the held-out test of those thresholds"
print("frozen thresholds (provisional):", FROZEN, "| success criteria:", SUCCESS)
"""),
        md("## 較正セット(しきい値を決めたデータ, 360 試行)"),
        code("""\
CAL_PATH = Path(RESULTS_DIR) / "09b_calibration_trials.csv"
if RECOMPUTE_CALIBRATION:
    res_az, _ = labeled_panorama(*OBSERVERS["Azumino"], max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=TileStore(cache_dir=CACHE_DIR))
    az, el, dist, band = res_az.azimuth_deg, res_az.max_elev_deg, res_az.dist_at_max_m, res_az.band_max_elev_deg
    true_cam = Camera(Intrinsics.from_focal_35mm(1600, 1200, 26.0), Attitude(300.0, 4.0, 1.0))
    imgs = [("base", dict(seed=3, noise_sigma=4.0, haze=0.35, clouds=1, pole=True, wire=True))] + [(f"var{k}", dict(seed=20 + k, noise_sigma=nz, haze=hz, clouds=cl, pole=(k % 2 == 0), wire=True)) for k, (cl, nz, hz) in enumerate([(2, 6, 0.4), (3, 8, 0.5), (1, 3, 0.2)])]
    cases = [("yaw", dict(dyaw=s * d)) for d in (1, 3, 5, 10, 20) for s in (-1, 1)] + [("pitch", dict(dpitch=s * d)) for d in (1, 3, 5, 10) for s in (-1, 1)] + [("roll", dict(droll=s * d)) for d in (1, 3, 5) for s in (-1, 1)] + [("fov", dict(dfov=s * d)) for d in (0.05, 0.10, 0.20) for s in (-1, 1)]
    cases += [("compound", kw) for kw in draw_initial_errors(np.random.default_rng(7), 60)]
    rows = []
    for iname, kw in imgs:
        im, _ = render_synthetic_photo(true_cam, az, band, el, **kw); det = DETECTORS[DETECTOR](im)
        for kind, c in cases:
            o = auto_align(im, perturbed_camera(true_cam, **c), az, el, dist_m=dist, detection=det, stage=3, cfg=AlignConfig(stage=3, yaw_range_deg=30.0, pitch_range_deg=14.0), prior_sigma=dict(yaw=25, pitch=12, roll=6, fov_frac=0.25), accept_threshold=0.0)
            e = pose_error(o.estimated_camera, true_cam); d_ = o.confidence["details"]
            rows.append(dict(img=iname, kind=kind, pose_ok=is_success(e), confidence_overall=o.confidence["overall"], inlier_share=d_["inlier_frac"], inlier_ratio_vs_second=d_["second_best_inlier_ratio"], rms_inlier_px=d_["rms_inlier_px"], coverage=d_["coverage"], at_bound=len(o.result.at_bound) > 0))
    CAL = pd.DataFrame(rows); CAL.to_csv(CAL_PATH, index=False)
else:
    CAL = pd.read_csv(CAL_PATH)
CAL["inlier_ratio_vs_second"] = CAL.inlier_ratio_vs_second.fillna(99)
gate = lambda D: (D.inlier_share >= 0.8) & (D.inlier_ratio_vs_second >= 1.15) & (D.confidence_overall >= FROZEN["accept_threshold"]) & ~D.at_bound
a = gate(CAL)
print(f"calibration set: {len(CAL)} trials, {CAL.pose_ok.sum()} with a correct optimiser pose, {int((~CAL.pose_ok).sum())} wrong")
print(f"  frozen gates -> accepted & correct {int((a & CAL.pose_ok).sum())} | accepted & WRONG {int((a & ~CAL.pose_ok).sum())} | refused & correct pose {int((~a & CAL.pose_ok).sum())} | refused & wrong pose {int((~a & ~CAL.pose_ok).sum())}")
print("  tight-inlier share: correct poses min %.3f | wrong poses max %.3f" % (CAL[CAL.pose_ok].inlier_share.min(), CAL[~CAL.pose_ok].inlier_share.max()))
display(CAL.groupby("img").agg(trials=("pose_ok", "size"), pose_right=("pose_ok", "sum")))
"""),
        md("## ホールドアウト(最終評価, 162 試行) — しきい値を固定したまま一度だけ実行"),
        code("""\
terrain = {}
for name, (la, lo) in OBSERVERS.items():
    r, _ = labeled_panorama(la, lo, max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=TileStore(cache_dir=CACHE_DIR)); terrain[name] = r
rows, t0 = [], time.perf_counter()
for i, (name, place, yaw, pitch, roll, f35, size, scen) in enumerate(HOLDOUT):
    r = terrain[place]; az, el, dist, band = r.azimuth_deg, r.max_elev_deg, r.dist_at_max_m, r.band_max_elev_deg
    true_cam = Camera(Intrinsics.from_focal_35mm(size[0], size[1], f35), Attitude(yaw, pitch, roll))
    im, _ = render_synthetic_photo(true_cam, az, band, el, seed=HOLDOUT_SEED + 100 + i, **SCENARIOS[scen]); det = DETECTORS[DETECTOR](im)
    rng = np.random.default_rng(HOLDOUT_SEED + i)
    single = [dict(dyaw=8.0), dict(dyaw=-8.0), dict(dpitch=4.0), dict(dpitch=-4.0), dict(droll=2.0), dict(droll=-2.0), dict(dfov=0.08), dict(dfov=-0.08), dict(dyaw=15.0)]
    cases = [("single", c) for c in single[:N_SINGLE]] + [("compound", c) for c in draw_initial_errors(rng, N_COMPOUND)]
    for kind, c in cases:
        status, pose_ok, conf, reasons, sec = "error", None, np.nan, "", np.nan
        try:
            o = auto_align(im, perturbed_camera(true_cam, **c), az, el, dist_m=dist, detection=det, stage=3, cfg=AlignConfig(stage=3, yaw_range_deg=30.0, pitch_range_deg=14.0), prior_sigma=dict(yaw=25, pitch=12, roll=6, fov_frac=0.25))
            status = o.status; sec = o.seconds.get("align", np.nan)
            if o.estimated_camera is not None: pose_ok = is_success(pose_error(o.estimated_camera, true_cam))
            if o.confidence: conf = o.confidence["overall"]
            reasons = "; ".join(o.reasons)[:200]
            if o.status == "rejected": status = "rejected"
        except Exception as ex:
            reasons = f"{type(ex).__name__}: {ex}"[:200]
        rows.append(dict(image=name, place=place, condition=scen, kind=kind, status=status, pose_ok=pose_ok, outcome=classify(status, pose_ok), confidence=conf, seconds=sec, reasons=reasons))
HO = pd.DataFrame(rows); HO.to_csv(Path(RESULTS_DIR) / "09b_holdout_trials.csv", index=False)
print(f"holdout: {len(HO)} trials in {time.perf_counter() - t0:.0f}s")
T = outcome_table(HO); display(T.round(1))
"""),
        code("""\
display(outcome_table(HO, by="condition").pivot(index="group", columns="outcome", values="count")[OUTCOMES])
print("false corrections (accepted but wrong pose):"); display(HO[HO.outcome == "false correction"][["image", "kind", "confidence", "reasons"]])
print("unnecessary refusals (refused although the pose was right):"); display(HO[HO.outcome == "rejected (pose was right)"][["image", "kind", "confidence", "reasons"]])
print("no_skyline / error trials:"); display(HO[HO.outcome.isin(["no_skyline", "error"])][["image", "kind", "outcome", "reasons"]])
n_wrong = int((HO.pose_ok == False).sum()); k_false = int((HO.outcome == "false correction").sum())   # noqa: E712
from mountview.alignment.trials import wilson
print(f"false-correction rate: {k_false}/{len(HO)} trials; among the {n_wrong} trials where the optimiser's pose was wrong: {k_false}/{n_wrong} were wrongly accepted; 95% upper bound of the per-trial false-correction rate = {100*wilson(k_false, len(HO))[1]:.1f}%")
"""),
        code("""\
fig, axs = plt.subplots(1, 3, figsize=(20, 4.6))
ct = HO.groupby(["condition", "outcome"]).size().unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0)
ct.loc[list(SCENARIOS)].plot.bar(stacked=True, ax=axs[0], color=["#1b7f3b", "#c0392b", "#8a8f98", "#e0a100", "#4c78a8", "#000"]); axs[0].set_title("holdout: outcome counts per condition"); axs[0].set_ylabel("trials"); axs[0].legend(fontsize=7)
for ax, (D, ttl) in zip(axs[1:], [(CAL, f"calibration set (n={len(CAL)})")]):
    ax.scatter(D.inlier_share, D.confidence_overall, c=np.where(D.pose_ok, "#1b7f3b", "#c0392b"), s=9, alpha=.6); ax.axvline(0.8, color="k", ls=":"); ax.axhline(FROZEN["accept_threshold"], color="k", ls=":"); ax.set_xlabel("tight-inlier share"); ax.set_ylabel("confidence"); ax.set_title(ttl + " green = pose right, red = pose wrong")
HOc = HO.copy(); axs[2].scatter(HOc.confidence, HOc.seconds, c=np.where(HOc.pose_ok == True, "#1b7f3b", "#c0392b"), s=12)   # noqa: E712
axs[2].set_xlabel("confidence"); axs[2].set_ylabel("align seconds"); axs[2].set_title("holdout trials (green = pose right)")
plt.tight_layout(); savefig("09b_calibration_vs_holdout"); plt.show()
"""),
        md("## 保存"),
        code("""\
from mountview.experiment import save_run
tabs = lambda t: t.round(2).to_dict(orient="records")
path, _ = save_run("09b_calibration_vs_holdout", dict(frozen_thresholds=FROZEN, success_criteria=SUCCESS, calibration=dict(trials=int(len(CAL)), images=int(CAL.img.nunique())), holdout=dict(trials=int(len(HO)), images=[h[0] for h in HOLDOUT], seed=HOLDOUT_SEED)),
                   dict(images="synthetic"), metrics=dict(holdout_outcomes=tabs(T), calibration=dict(n=int(len(CAL)), pose_right=int(CAL.pose_ok.sum()), accepted_correct=int((a & CAL.pose_ok).sum()), accepted_wrong=int((a & ~CAL.pose_ok).sum()))),
                   out_dir=RESULTS_DIR, notes="SYNTHETIC; thresholds PROVISIONAL until real-photo evaluation; holdout generated after thresholds were fixed")
print("saved", path)
"""),
        md("""## 解釈上の注意
* ホールドアウトも**合成画像**であり、実写真の成功率ではない(同じ地形から画像を生成しているため、実写真より易しい)。
* 誤補正が 0 件でも、**0 は「起きない」ことの証明ではない**(Wilson 区間の上限を併記)。
* しきい値は暫定。実写真での評価で、成功・誤補正・拒否の割合を再測定し、新しい較正セットと新しいホールドアウトで決め直す。"""),
    ])


def nb08b():
    return nb([
        md("""# 08b. SegFormer(セマンティックセグメンテーション)と古典的画像処理の比較

## 目的
Colab 上で SegFormer による「空」セグメンテーションから稜線を取り、08 の古典手法(Canny・Sobel+DP・色モデル・HSV・領域DP)と**同じ写真・同じ指標**で比較する。SegFormer を必ず採用する前提ではなく、**実写真での比較結果から採否を判断**する。

## 比較項目
| 項目 | 測り方 | 正解注釈が必要か |
|---|---|---|
| 稜線検出精度 | MAE / RMSE / P95 [px, deg]、検出率、誤検出率(>8 px) | **必要**(08 の注釈ツールで作成) |
| 雲による誤検出 | 注釈で「雲」と指定した範囲での有効検出の割合・誤差 | 必要(隠れた範囲の種別=cloud) |
| 樹木・建物による誤検出 | 同 tree / building / wire_pole | 必要 |
| 有効な稜線の割合 | 有効列 / 画像幅(注釈不要) | 不要 |
| 処理時間 | 同一画像の中央値(モデルのロード時間は別掲) | 不要 |
| モデル容量 | パラメータ数・FP32 重みサイズ(実測) | 不要 |
| iPhone への移植可能性 | Core ML 変換の見通し(**本ノートブックでは未検証**) | — |
| 利用ライセンス | 下の節で原文を取得して表示 | — |

**注釈が無い写真では、注釈が必要な項目は数値を出さず「注釈なし」と表示する**(推測・捏造しない)。

## 重要な注意
* **ライセンス**: NVIDIA の SegFormer リポジトリは "NVIDIA Source Code License for SegFormer"(第3.3条: **研究・評価目的の非商用に限る**)。Hugging Face のモデルカードは `license: other` とだけ記す。**商用アプリには使えない前提**で扱い、使うなら NVIDIA への確認が必要(下の節で原文を取得して確認できる)。
* 写真が無いとき合成写真で動作だけ確認する。**合成画像は SegFormer にとって分布外**で、その結果は実写真での性能を何も示さない。
* 結果はこの実行環境(CPU/GPU)での時間であり、iPhone の実測ではない。"""),
        md("## セットアップ"), code(SETUP3 + """\
if "google.colab" in sys.modules:
    _ensure("transformers", "transformers")      # torch is pre-installed in Colab
"""), code(FIG_SETUP_JA),
        md("## パラメータ"),
        code("""\
#@title Parameters
PHOTO_PATHS = []                   # 実写真のパス(複数可)。空: Colab ならアップロード、それ以外は合成写真(動作確認のみ)
UPLOAD_IN_COLAB = True             # 複数選択可
ANNOTATION_DIR = None              # 08 で保存した注釈 JSON(<photo_id>_skyline_annotation.json)のあるフォルダ。None: research/results/user
MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"    # 小型(約375万パラメータ)。より大きいモデルも指定可
METHODS = ["canny", "sobel_dp", "color_otsu", "hsv", "region_dp", "segformer"]
MAX_WIDTH = 640                    # 各検出器の内部解像度
TIMING_RUNS = 5                    # 処理時間は 初回(ウォームアップ)を除く中央値
WRONG_PX = 8.0
"""),
        md("## 写真の読み込み (個人写真は GitHub に保存しない: メモリ上のみ。出力は .gitignore 済みの research/results/user/ へ)"),
        code("""\
import numpy as np, pandas as pd, time, json, platform, statistics
import matplotlib.pyplot as plt
from IPython.display import display
from mountview.photo import load_image
from mountview.skyline import DETECTORS, BackendUnavailable, detect_segformer, evaluate_by_kind, evaluate_detection, segformer_model_info
from mountview.evaluation.annotations import load_annotation
from mountview.skyline import detection_from_annotation
USER_DIR = Path(RESULTS_DIR) / "user"; USER_DIR.mkdir(parents=True, exist_ok=True)
PHOTOS = {}                         # photo_id -> PIL image (upright)
SYNTHETIC = False
if PHOTO_PATHS:
    for p_ in PHOTO_PATHS: PHOTOS[Path(p_).stem] = load_image(p_, max_pixels=24_000_000).image
elif "google.colab" in sys.modules and UPLOAD_IN_COLAB:
    from google.colab import files
    for name, data in files.upload().items(): PHOTOS[Path(name).stem] = load_image(data, max_pixels=24_000_000).image
if not PHOTOS:
    SYNTHETIC = True
    from mountview.dem import TileStore
    from mountview.pipeline import find_peak_db, labeled_panorama
    from mountview.projection import Attitude, Camera, Intrinsics
    from mountview.photo.synthetic import render_synthetic_photo
    res, _ = labeled_panorama(36.3047, 137.9047, max_distance_m=80_000, db_path=find_peak_db(SRC), store=TileStore(cache_dir=CACHE_DIR))
    cam = Camera(Intrinsics.from_focal_35mm(1600, 1200, 26.0), Attitude(300.0, 4.0, 0.0))
    PHOTOS["synthetic_clean"], _ = render_synthetic_photo(cam, res.azimuth_deg, res.band_max_elev_deg, res.max_elev_deg, seed=5, noise_sigma=1.0)
    PHOTOS["synthetic_clouds_poles"], _ = render_synthetic_photo(cam, res.azimuth_deg, res.band_max_elev_deg, res.max_elev_deg, seed=6, noise_sigma=3.0, haze=0.3, clouds=2, pole=True, wire=True)
    print("!! 写真が無いため合成写真で動作確認のみ行います。SegFormer にとって合成画像は分布外で、実写真での性能を示しません。")
print("photos:", {k: v.size for k, v in PHOTOS.items()})
"""),
        md("## 検出の実行と処理時間"),
        code("""\
methods = [m for m in METHODS]
fn_of = dict(DETECTORS, segformer=lambda im, **kw: detect_segformer(im, model_id=MODEL_ID, **kw))
DET, TIM, LOAD_S = {}, {}, None
for pid, im in PHOTOS.items():
    for m in list(methods):
        try:
            first = fn_of[m](im)                                       # warm-up (loads/caches the model for segformer)
        except BackendUnavailable as e:
            print("skip", m, ":", e); methods = [x for x in methods if x != m]; continue
        ts = []
        for _ in range(TIMING_RUNS): ts.append(fn_of[m](im).seconds)
        DET[(pid, m)] = first; TIM[(pid, m)] = statistics.median(ts)
        if m == "segformer": LOAD_S = first.meta.get("model_load_seconds")
rows = [dict(photo=pid, method=m, valid_columns_share=DET[(pid, m)].coverage, mean_confidence=float(DET[(pid, m)].confidence[DET[(pid, m)].valid].mean()) if DET[(pid, m)].valid.any() else np.nan, median_seconds=TIM[(pid, m)]) for pid in PHOTOS for m in methods]
V = pd.DataFrame(rows).round(3); display(V)
print("machine:", platform.platform(), "| segformer model load (once, not in the times above): %s s" % (None if LOAD_S is None else round(LOAD_S, 2)))
"""),
        md("## 重ね描き (全手法・全写真。点の色=信頼度)"),
        code("""\
fig, axs = plt.subplots(len(PHOTOS), len(methods), figsize=(3.6 * len(methods), 3.0 * len(PHOTOS)), squeeze=False)
for i, (pid, im) in enumerate(PHOTOS.items()):
    for j, m in enumerate(methods):
        ax = axs[i, j]; ax.imshow(im); ax.axis("off"); ax.set_title(f"{pid[:18]} / {m}", fontsize=8); d = DET[(pid, m)]
        x = np.arange(d.width); ok = d.valid; ax.scatter(x[ok][::8], d.y[ok][::8], s=2, c=d.confidence[ok][::8], cmap="autumn_r", vmin=0, vmax=1)
plt.tight_layout(); savefig("08b_overlays"); plt.show()
"""),
        md("## 正解注釈 (08 の注釈ツールで作成。隠れた範囲は種別 cloud / tree / building / wire_pole を指定)"),
        code("""\
ANN = {}
adir = Path(ANNOTATION_DIR) if ANNOTATION_DIR else USER_DIR
for pid in PHOTOS:
    f = adir / f"{pid}_skyline_annotation.json"
    if f.exists(): ANN[pid] = load_annotation(f)
print("annotated photos:", list(ANN) or "none")
if SYNTHETIC: print("(synthetic images: no human annotation; accuracy columns below stay empty)")
"""),
        md("## 稜線検出精度・雲/樹木/建物による誤検出 (注釈がある写真のみ)"),
        code("""\
if not ANN:
    print("注釈がある写真が無いため、精度・誤検出の数値は出しません(推測しない)。08 のツールで注釈を作ってから再実行してください。")
    ACC = None
else:
    rows, kind_rows = [], []
    for pid, ann in ANN.items():
        W_ = PHOTOS[pid].size[0]; gt = detection_from_annotation(ann, W_).y; f_px = W_ * 0.9
        for m in methods:
            r = evaluate_detection(DET[(pid, m)], gt, f_px, wrong_px=WRONG_PX)
            rows.append(dict(photo=pid, method=m, annotated_columns=r["n_annotated"], detection_rate=r["detection_rate"], mae_px=r["px"]["mae"], p95_px=r["px"]["p95"], false_rate=r["false_rate"]))
            for k, v in evaluate_by_kind(DET[(pid, m)], ann, f_px, wrong_px=WRONG_PX).items():
                kind_rows.append(dict(photo=pid, method=m, kind=k, **{kk: v[kk] for kk in ("columns", "valid_detection_share", "wrong_share_of_valid_with_estimate", "median_abs_error_px")}))
    ACC = pd.DataFrame(rows).round(3); display(ACC); KIND = pd.DataFrame(kind_rows).round(3)
    if len(KIND): print("inside hidden ranges (valid detection over a cloud/tree/building is a candidate false detection):"); display(KIND)
    else: print("no hidden ranges with kinds were annotated: cloud/tree/building false-detection rates are not available")
"""),
        md("## モデル容量・ライセンス・iPhone 移植性"),
        code("""\
info = None
if "segformer" in methods:
    info = segformer_model_info(MODEL_ID); print(f"SegFormer {MODEL_ID}: {info['parameters']:,} parameters = {info['fp32_megabytes']:.1f} MB (FP32 weights, measured)")
print("classical detectors: no learned weights (code only)")
import urllib.request
try:
    txt = urllib.request.urlopen("https://raw.githubusercontent.com/NVlabs/SegFormer/master/LICENSE", timeout=15).read().decode()
    i = txt.find("3.3 Use Limitation"); print("\\n--- NVlabs/SegFormer LICENSE (fetched now) ---\\n" + txt[i:i + 520])
except Exception as e:
    print("could not fetch the licence text:", e, "-> read https://github.com/NVlabs/SegFormer/blob/master/LICENSE")
print("\\nHugging Face model card licence field: 'other' (no terms stated on the card) -> treat as NON-COMMERCIAL unless NVIDIA confirms otherwise.")
print("iPhone portability (NOT tested here): PyTorch -> Core ML via coremltools is the usual route; SegFormer-B0 uses attention/LayerNorm/GELU/conv ops that Core ML supports in principle, but conversion, accuracy after conversion and on-device latency/memory are unmeasured.")
"""),
        md("## 結果の保存と判断メモ"),
        code("""\
from mountview.experiment import save_run
out_dir = RESULTS_DIR if SYNTHETIC else str(USER_DIR)
V.to_csv(Path(out_dir) / ("08b_segformer_vs_classical_synthetic_pipeline_check.csv" if SYNTHETIC else "08b_segformer_vs_classical.csv"), index=False)
if ACC is not None: ACC.to_csv(Path(out_dir) / "08b_accuracy.csv", index=False)
path, _ = save_run("08b_segformer_comparison", dict(model=MODEL_ID, methods=methods, n_photos=len(PHOTOS), synthetic=SYNTHETIC, timing_runs=TIMING_RUNS), dict(machine=platform.platform()),
                   metrics=dict(validity=V.to_dict(orient="records"), model=info, accuracy_available=ACC is not None, accuracy=None if ACC is None else ACC.to_dict(orient="records")),
                   out_dir=out_dir, notes="SYNTHETIC pipeline check: says nothing about real photos" if SYNTHETIC else "real photos")
print("saved", path)
"""),
        md("""### 判断メモ (開発者が実写真の結果を見て記入)
* 精度(MAE/P95/検出率/誤検出率)で古典最良に対して SegFormer は: ______
* 雲・樹木・建物での誤検出: ______
* 処理時間とモデル容量が iPhone に許容できるか: ______
* **ライセンス**: 商用利用できる代替(Apache/MIT 等のセグメンテーションモデル、または自前学習)が必要か: ______
* 採否: ______

(このノートブックは判断を自動化しない。数値は実写真 N 枚・この実行環境のもの。)"""),
    ])


def nb15():
    return nb([
        md("""# 15. 実写真のデバッグ: 中間結果・手動位置合わせ・山頂対応

実写真で「計算した稜線が実景と一致しない」ときの**原因調査用**ノートブック。自動位置合わせは**既定で無効**。まず**手動で一致させられるか**を確認し、できなければ地形計算・観測地点・カメラ投影モデルを疑う。

## 流れ
1. 写真・EXIF・撮影地点・使った DEM・カメラ内部パラメータ・値の出所を**一覧表示**(デバッグ情報)
2. 幾何の**自己点検**(縦向き・画角・回転の正負・方位の基準・リサイズ/クロップ/ズーム)
3. **中間結果を個別に**表示: ①元写真 ②360°山名付きパノラマ ③カメラ画角に対応する範囲 ④透視投影した地形のみ ⑤写真から検出した稜線 ⑥補正前の重ね合わせ ⑦自動補正後 ⑧手動補正後
4. **手動調整**(Yaw・Pitch・Roll・画角・観測高度をドラッグ。数十 ms で再投影。大きな画像を常時表示)
5. **山頂を使った位置合わせ**(写真上で山頂をクリック → データベースの山を指定 → 方位・仰角・ロール・画角を推定。稜線マッチングとは独立)
6. (任意) 自動位置合わせ — 候補を比較表示
7. **最終画像**はデバッグ表示と分離して出力(細い稜線・控えめなラベル)

## 色の約束
**黄 = DEM から計算した稜線 / シアン = 写真から検出した稜線 / マゼンタ = クリックした山頂**。

## 注意
* 正解注釈が無い限り精度は分からない。手動で合わせた姿勢は真値ではない(DEM・観測点・高度・歪みの誤差を吸収する)。
* 個人写真は GitHub に保存しない(Colab ではメモリ上。出力先 `research/results/user/` は .gitignore 済み)。
* 合成写真(写真が無いとき)での動作確認は実景の精度ではない。"""),
        md("## セットアップ"), code(SETUP3), code(FIG_SETUP_JA),
        md("## パラメータ"),
        code("""\
#@title Parameters
PHOTO_PATH = None               # 例: "/content/drive/MyDrive/IMG_0001.HEIC"。None: Colab ならアップロード、無ければ合成写真
UPLOAD_IN_COLAB = True
DEMO_SCENARIO = "heading_off"   # 合成写真のみ: good | heading_off(磁北・コンパス誤差で方位が約15度ずれた写真)
OBSERVER = None                 # (緯度, 経度)。None -> EXIF の GPS
OBSERVER_GROUND_M = None        # None -> DEM
CAMERA_HEIGHT_M = 1.5
HEADING_DEG = None              # 撮影方向(真北から時計回り)を手で指定。None -> EXIF の値(無ければ 0 + 要手動)
MAGNETIC_DECLINATION_DEG = None # EXIF の方位が磁北基準のとき真北へ換算する偏角(東が正, 日本は約 -6〜-9, 会津周辺は西偏 約7度。国土地理院の地磁気値図で確認)
PITCH, ROLL = 0.0, 0.0
F35_MM, HFOV_DEG = None, None   # None -> EXIF の 35mm 換算から推定
MAX_DISTANCE_KM = 60            # 地形の計算範囲。重いと感じたら小さく (磐梯山など近い山は 20-30 km で十分)
ROBUST_VISIBILITY = False       # True: 山頂の可視判定を位置・標高の摂動で頑健化 (計算が約5倍)
DETECTOR = "color_otsu"
RUN_AUTO = False                # True: 自動位置合わせも実行して候補を比較表示
PREVIEW_PX = 1400
MAX_PIXELS = 24_000_000
"""),
        md("## 1. 写真と EXIF (向きの扱いを含む)"),
        code("""\
import numpy as np, pandas as pd, time, json, math
from IPython.display import display, HTML, Image as IPImage
import matplotlib.pyplot as plt
from mountview.dem import TileStore
from mountview.pipeline import find_peak_db, labeled_panorama
from mountview.projection import Attitude, Camera, Intrinsics, view_azimuth_range, project_az_el, skyline_columns
from mountview.photo import PhotoError, PhotoMeta, estimate_intrinsics, load_image
from mountview.photo.synthetic import render_synthetic_photo
from mountview.photo_alignment import PhotoAlignment, auto_align
from mountview.skyline import DETECTORS
from mountview.debug_view import camera_summary, debug_table, dem_bands_table, fov_footprint, geometry_selfcheck, heading_report, peak_table
from mountview.rendering.fast_overlay import FastOverlay
from mountview.rendering.labeled import render_panorama, ensure_japanese_font
from mountview.rendering.overlay import figure_to_png, render_overlay
from mountview.rendering.final_image import export_final_image
from mountview.notebook_ui import ManualAligner
from mountview.alignment.summit_alignment import Correspondence, estimate_pose_from_summits
from mountview.alignment.errors import skyline_errors
ensure_japanese_font()
photo = None; PHOTO_ID = None; SYN = False; FILENAME = None
try:
    if PHOTO_PATH:
        photo = load_image(PHOTO_PATH, max_pixels=MAX_PIXELS); PHOTO_ID = Path(PHOTO_PATH).stem; FILENAME = Path(PHOTO_PATH).name
    elif "google.colab" in sys.modules and UPLOAD_IN_COLAB:
        from google.colab import files
        print("写真を 1 枚選択してください (Colab のメモリ上のみ。GitHub には保存されません)")
        up = files.upload(); name, data = next(iter(up.items())); photo = load_image(data, max_pixels=MAX_PIXELS); PHOTO_ID = Path(name).stem; FILENAME = name
except PhotoError as e:
    raise SystemExit(f"画像を読み込めません: {e}")
if photo is None:
    SYN = True; PHOTO_ID = f"synthetic_{DEMO_SCENARIO}"; print(f"写真が無いため合成写真(シナリオ: {DEMO_SCENARIO})で実行します。実景ではありません。"); meta = PhotoMeta()
else:
    meta = photo.meta
    print(f"保存されていた画像サイズ {photo.stored_size} -> EXIF Orientation={photo.orientation_applied} を適用した向き補正後 {photo.size}  (以降の座標・画角は向き補正後の画像のもの)")
    display(pd.DataFrame([dict(item=k, value=v, source=meta.source.get(k)) for k, v in meta.values.items()])); [print("warning:", w) for w in meta.warnings]
OUT = Path(RESULTS_DIR) / "user" / PHOTO_ID; OUT.mkdir(parents=True, exist_ok=True)
"""),
        md("## 2. 撮影地点・地形・使った DEM"),
        code("""\
SYN_OBS = (37.4877, 139.9299)
if SYN: meta.set("lat", SYN_OBS[0], "exif"); meta.set("lon", SYN_OBS[1], "exif")
if OBSERVER is not None: lat0, lon0 = OBSERVER; obs_src = "user"
elif meta.get("lat") is not None: lat0, lon0 = meta.get("lat"), meta.get("lon"); obs_src = "exif"
else: raise SystemExit("撮影地点が不明です: EXIF に GPS がありません。OBSERVER = (緯度, 経度) を指定してください。")
acc = meta.get("gps_accuracy_m")
print(f"撮影地点: {lat0:.6f}, {lon0:.6f} (出所: {obs_src}" + (f", GPS水平誤差 {acc:.0f} m" if acc else ", GPS誤差情報なし") + ")")
display(HTML(f'<a target="_blank" href="https://maps.gsi.go.jp/#17/{lat0:.6f}/{lon0:.6f}/&base=std&ls=std&disp=1&vs=c1j0l0u0t0z0r0s0m0f0">国土地理院地図で撮影地点を確認</a>'))
store = TileStore(cache_dir=CACHE_DIR)
def mem_mb():
    try:
        import psutil, os as _os; return psutil.Process(_os.getpid()).memory_info().rss / 1e6
    except Exception:
        import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
print(f"地形の計算を開始 (範囲 {MAX_DISTANCE_KM} km)。初回は標高タイルの取得で数十秒〜数分かかることがあります。メモリ使用量 {mem_mb():.0f} MB", flush=True)
t0 = time.perf_counter()
res, peaks = labeled_panorama(lat0, lon0, observer_ground_m=OBSERVER_GROUND_M, camera_height_m=CAMERA_HEIGHT_M, max_distance_m=MAX_DISTANCE_KM * 1000, db_path=find_peak_db(SRC), store=store, robust=ROBUST_VISIBILITY,
                              progress=lambda i, n, d: print(f"  距離帯 {i}/{n} (〜{d / 1000:.0f} km) 完了  {time.perf_counter() - t0:.0f}s  メモリ {mem_mb():.0f} MB", flush=True))
t_ter = time.perf_counter() - t0
az, el, dist, band = res.azimuth_deg, res.max_elev_deg, res.dist_at_max_m, res.band_max_elev_deg
print(f"地形 {t_ter:.1f}s | 観測地点の地面標高 {res.observer_ground_m:.1f} m (DEM) | 目の高さ {res.observer_height_m:.1f} m | 山岳 {len(peaks)} (可視 {sum(p['status']=='visible' for p in peaks)}, 判定不能 {sum(p['status']=='undetermined' for p in peaks)})")
display(dem_bands_table(res.params))
"""),
        md("## 3. 初期カメラ・方位の基準・幾何の自己点検"),
        code("""\
TRUE_CAM = None
if SYN:
    best = max([p for p in peaks if p["status"] == "visible"], key=lambda p: p["elevation_deg"]); ty = round(best["azimuth_deg"], 1) + 8.0
    TRUE_CAM = Camera(Intrinsics.from_focal_35mm(3024, 4032, 26.0), Attitude(ty, 4.0, 1.5))        # PORTRAIT, like a phone photo
    img_syn, _ = render_synthetic_photo(TRUE_CAM, az, band, el, seed=4, noise_sigma=3.0, haze=0.3)
    class _P: pass
    photo = _P(); photo.image = img_syn; photo.size = img_syn.size
    meta.set("heading_deg", (ty + (15.0 if DEMO_SCENARIO == "heading_off" else 2.0)) % 360, "exif"); meta.set("heading_ref", "magnetic", "exif")
    meta.set("focal_length_35mm_mm", 26.0 * (1.08 if DEMO_SCENARIO == "heading_off" else 1.0), "exif")
W_, H_ = photo.size
hr = heading_report(meta.values, meta.source, MAGNETIC_DECLINATION_DEG)
print("撮影方向(EXIF):", hr["heading_deg"], "基準:", hr["ref"], "| 真北への換算後:", hr["true_heading_deg"]); [print("  -", n) for n in hr["notes"]]
if HEADING_DEG is not None: yaw0, ysrc = HEADING_DEG, "user"
elif hr["true_heading_deg"] is not None: yaw0, ysrc = hr["true_heading_deg"], "exif (" + (hr["ref"] or "reference unknown") + ")"
else: yaw0, ysrc = 0.0, "unknown: 0 (set HEADING_DEG or use the manual sliders / summit tool)"
K0, kinfo, kw_warn = estimate_intrinsics(meta, W_, H_, hfov_deg=HFOV_DEG, f35_mm=F35_MM)
prov = [("yaw", f"{yaw0:.1f}", ysrc), ("pitch", PITCH, "user"), ("roll", ROLL, "user"), ("focal/fov", f"{K0.focal_35mm_equiv():.1f} mm-eq ({K0.hfov_deg:.1f} x {K0.vfov_deg:.1f} deg)", f"{kinfo['source']}: {kinfo['note']}")]
cam0 = Camera(K0, Attitude(yaw0, PITCH, ROLL)); [print("warning:", w) for w in kw_warn]
sc = geometry_selfcheck(cam0)
display(pd.DataFrame([dict(check=n, ok="OK" if ok else "FAIL", detail=d) for n, ok, d in sc]))
assert all(ok for _, ok, _ in sc), "the camera model failed a self-check: this is a code bug, not a photo problem"
display(debug_table(cam=cam0, cam_label="initial", observer=(lat0, lon0), observer_source=obs_src, ground_m=float(res.observer_ground_m), camera_height_m=CAMERA_HEIGHT_M,
                    dem_note="GSI elevation tiles (dem_png z14..z9 by distance; see the DEM table above)", provenance=prov, meta=None if SYN else meta))
"""),
        md("## 4. 中間結果を個別に確認"),
        code("""\
fo = FastOverlay(photo.image, max_px=PREVIEW_PX)
det = DETECTORS[DETECTOR](photo.image); dxy = (np.arange(det.width, dtype=float)[det.valid], det.y[det.valid])
print(f"写真から検出した稜線: 有効列 {det.coverage:.0%} (方式 {det.method}, {det.seconds:.2f}s)")
def show(title, img_bytes, width=None):
    display(HTML(f"<h4>{title}</h4>")); display(IPImage(img_bytes, width=width or fo.preview_size[0]))
def stage_photo(title, cam, *, dem=True, detected=False, labels=False, banner=None, el_=None):
    show(title, fo.render(cam, az=az if dem else None, el=(el if el_ is None else el_), detected=dxy if detected else None, peaks=[p for p in peaks if p["status"] in ("visible", "undetermined")] if labels else None, alpha=0.95, line_px=1.8, banner=banner))
display(HTML("<h4>① 元写真</h4>")); display(photo.image.resize(fo.preview_size))
"""),
        code("""\
# ② 360 度の山名付きパノラマ (カメラの視野範囲を重ねる)
fig, placed = render_panorama(res, peaks, center_az=cam0.attitude.yaw_deg, fov_deg=360, show_elev=True, max_labels=45, title=f"② 360° panorama (centre = initial yaw {cam0.attitude.yaw_deg:.0f}°). yellow band = camera field of view", figsize=(26, 6.5), dpi=70)
ax = fig.axes[0]; lo, hi, pole = view_azimuth_range(cam0); wrap = lambda a: ((a - cam0.attitude.yaw_deg + 180) % 360) - 180
ax.axvspan(wrap(lo), wrap(hi), color="gold", alpha=0.25, zorder=0.5); ax.axvline(0, color="orange", lw=1.2)
if hr["heading_deg"] is not None: ax.axvline(wrap(hr["heading_deg"]), color="red", ls="--", lw=1); ax.text(wrap(hr["heading_deg"]), ax.get_ylim()[1], " EXIF heading (raw)", color="red", va="top", fontsize=8)
plt.show()
print(f"初期カメラの水平方向の視野: 方位 {lo % 360:.1f}° 〜 {hi % 360:.1f}° (水平画角 {cam0.intrinsics.hfov_deg:.1f}°, 垂直画角 {cam0.intrinsics.vfov_deg:.1f}°)")
"""),
        code("""\
# ③ カメラ画角に対応する範囲 (方位-仰角平面での画像の枠) と、各山岳が予測される画素
fa, fe = fov_footprint(cam0); rel = ((fa - cam0.attitude.yaw_deg + 180) % 360) - 180
fig, ax = plt.subplots(figsize=(15, 5.2)); relaz = ((az - cam0.attitude.yaw_deg + 180) % 360) - 180; o = np.argsort(relaz)
ax.plot(relaz[o], el[o], color="#2f3e4e", lw=.8, label="DEM skyline"); ax.fill(rel, fe, color="gold", alpha=.35, label="camera frame (initial pose)")
for p in peaks:
    if p["status"] == "visible": ax.plot(((p["azimuth_deg"] - cam0.attitude.yaw_deg + 180) % 360) - 180, p["elevation_deg"], "k.", ms=4)
ax.set_xlim(-60, 60); ax.set_xlabel("azimuth relative to the initial yaw [deg]"); ax.set_ylabel("elevation angle [deg]"); ax.set_title("③ field of view in world angles (portrait frames are tall and narrow)"); ax.legend(); plt.show()
PT = peak_table(cam0, peaks)
print("各山岳が初期カメラで画像のどこに写る予定か(画像の外でも表示。off_by_deg = カメラ方位との差):"); display(PT.head(15))
"""),
        code("""\
# ④ 透視投影した地形のみ  /  ⑤ 写真から検出した稜線  /  ⑥ 補正前の重ね合わせ
f_ = render_overlay(None, cam0, az, el, [], layers=(az, band), max_px=PREVIEW_PX, background="#dbe6f0"); show("④ 透視投影した地形のみ (初期カメラ, 距離別の層)", figure_to_png(f_))
stage_photo("⑤ 写真から検出した稜線 (シアン)", cam0, dem=False, detected=True)
stage_photo("⑥ 補正前の重ね合わせ: 黄 = DEM の稜線 / シアン = 検出した稜線 (初期カメラ)", cam0, dem=True, detected=True, labels=True, banner="before (initial pose)")
"""),
        md("## 5. 手動調整 (自動補正なし・リアルタイムに近い速度で再投影)\nスライダーをドラッグ。**まず黄線(DEM)を写真の山の稜線に重ねる**。画角と焦点距離は連動。観測高度は一次近似。"),
        code("""\
ui = ManualAligner(photo.image, cam0, az, el, dist, peaks, detection=det, max_px=PREVIEW_PX)
ui.display()
"""),
        md("## 6. 山頂による位置合わせ (稜線マッチングとは独立)\n写真上の**特徴的な山頂**(例: 磐梯山)をクリックして対応する山を選ぶ。複数あるほど、方位・仰角に加えロール・画角も推定できる(1点: 方位と仰角のみ / 2点: +画角 / 3点以上: +ロール)。山名のドロップダウンで探せる。**黄色の丸は現在の姿勢での予測位置**。"),
        code("""\
from mountview.skyline.annotation_tool import parse_summit_pairs, register_colab_callback, summit_click_html
cam_now = ui.camera
pk_vis = [p for p in peaks if p["status"] in ("visible", "undetermined")]
cands = []
for i, p in enumerate(pk_vis):
    u, v, z, ok = project_az_el(cam_now, p["azimuth_deg"], p["elevation_deg"])
    cands.append(dict(index=i, name=p["name_ja"], elevation_m=float(p["elevation_m"]), distance_m=float(p["distance_m"]), az_deg=float(p["azimuth_deg"]), el_deg=float(p["elevation_deg"]), u=float(u) if bool(ok) else None, v=float(v) if bool(ok) else None))
SUMMIT_STORE = {}; register_colab_callback(SUMMIT_STORE, "mv_save_summits")
display(HTML(summit_click_html(photo.image, cands, max_width=1000)))
print("クリックして Save したら、次のセルを実行。Colab 以外では表示された JSON を SUMMIT_STORE['json'] に貼り付け。")
"""),
        code("""\
pairs = parse_summit_pairs(SUMMIT_STORE["json"]) if SUMMIT_STORE.get("json") else []
DEMO_CLICKS = False
if not pairs and SYN:        # headless demo: clicks synthesised from the TRUE camera with 4 px noise (NOT a human click)
    rng_ = np.random.default_rng(1); DEMO_CLICKS = True
    for i, p in enumerate(pk_vis):
        u, v, z, ok = project_az_el(TRUE_CAM, p["azimuth_deg"], p["elevation_deg"])
        if bool(ok) and 0 <= u < W_ and 0 <= v < H_ and len(pairs) < 3: pairs.append(dict(x=float(u) + rng_.normal(0, 4), y=float(v) + rng_.normal(0, 4), peak_index=i))
    print("(デモ: 合成写真の真のカメラから作ったクリック。人手のクリックではありません)")
if not pairs:
    print("山頂がクリックされていません。上のツールでクリックして Save してください。"); SUMMIT_FIT = None
else:
    corr = [Correspondence(q["x"], q["y"], pk_vis[q["peak_index"]]["azimuth_deg"], pk_vis[q["peak_index"]]["elevation_deg"], pk_vis[q["peak_index"]]["name_ja"], pk_vis[q["peak_index"]].get("id"), pk_vis[q["peak_index"]]["distance_m"]) for q in pairs]
    SUMMIT_FIT = estimate_pose_from_summits(cam0, corr)
    f = SUMMIT_FIT; a = f.camera.attitude
    print(f"{f.n} 山頂 | 推定: yaw {a.yaw_deg % 360:.2f}°  pitch {a.pitch_deg:.2f}°  roll {a.roll_deg:.2f}°  水平画角 {f.camera.intrinsics.hfov_deg:.2f}° | 推定した量 {f.free}, 初期値のまま {f.fixed}")
    print("初期姿勢からの変化:", {k: round(float(v), 2) for k, v in f.moved.items()}, "| 形式的な標準偏差:", {k: round(v, 3) for k, v in f.param_std.items()})
    display(pd.DataFrame([dict(summit=c.name, clicked_u=c.u, clicked_v=c.v, residual_du=r[0], residual_dv=r[1], residual_px=r[2]) for c, r in zip(corr, f.residual_px)]).round(1))
    for w_ in f.warnings: print("warning:", w_)
    stage_photo("山頂対応で推定した姿勢での重ね合わせ (黄 = DEM, シアン = 検出, 山頂ラベル)", f.camera, dem=True, detected=True, labels=True, banner=f"summit fit ({f.n} summits)")
    m0 = skyline_errors(cam0, az, el, det.masked()); m1 = skyline_errors(f.camera, az, el, det.masked())
    print(f"検出稜線に対する当てはめ残差 (参考。検出自体が誤りうるため精度ではない): 初期 中央値 {m0['px']['median']:.1f} px -> 山頂対応後 {m1['px']['median']:.1f} px")
    ui.summit_cam = f.camera
    print("手動調整 UI に反映するには:  ui.set_camera(SUMMIT_FIT.camera)")
"""),
        md("## 7. (任意) 自動位置合わせ — 複数の方位候補を比較\n`RUN_AUTO = True` で実行。最良候補だけでなく次点以下も並べて見る。"),
        code("""\
auto = PhotoAlignment("not_run", cam0, None, det, None, None, ["automatic alignment not run (RUN_AUTO=False)"], {})
if RUN_AUTO:
    auto = auto_align(photo.image, cam0, az, el, dist_m=dist, detection=det, stage=3, full_circle=True, near_field_sigma_h_m=4.0)
    print("status:", auto.status, "| reasons:", auto.reasons)
    if auto.result is not None:
        rows = [dict(rank=i + 1, yaw=c.params["yaw"] % 360, pitch=c.params["pitch"], roll=c.params["roll"], f_scale=float(np.exp(c.params["logf"])), cost=c.cost, coarse_cost=c.coarse_cost) for i, c in enumerate(auto.result.candidates)]
        display(pd.DataFrame(rows).round(3))
        for i, c in enumerate(auto.result.candidates[:3]): stage_photo(f"⑦ 自動補正の候補 {i + 1} (cost {c.cost:.3f})", c.camera, dem=True, detected=True, banner=f"candidate {i + 1}")
else:
    print("自動位置合わせは実行していません (RUN_AUTO=False)")
"""),
        md("## 8. 手動補正後の状態 (スライダーを動かした後にこのセルを再実行)"),
        code("""\
cam_man = ui.camera
stage_photo(f"⑧ 手動補正後: yaw {cam_man.attitude.yaw_deg % 360:.2f} pitch {cam_man.attitude.pitch_deg:.2f} roll {cam_man.attitude.roll_deg:.2f} 水平画角 {cam_man.intrinsics.hfov_deg:.1f}° (user_adjusted={ui.touched})", cam_man, dem=True, detected=True, labels=True, el_=ui.adjusted()[0], banner="manual")
display(debug_table(cam=cam_man, cam_label="manual", observer=(lat0, lon0), observer_source=obs_src, ground_m=float(res.observer_ground_m), camera_height_m=CAMERA_HEIGHT_M, dem_note="GSI elevation tiles", provenance=prov, meta=None if SYN else meta, auto=auto if RUN_AUTO else None))
m_ = skyline_errors(cam_man, az, ui.adjusted()[0], det.masked()); print(f"検出稜線に対する当てはめ残差 (参考): 中央値 {m_['px']['median']:.1f} px, P95 {m_['px']['p95']:.1f} px  ※ 精度ではない")
if SYN: 
    from mountview.alignment.trials import pose_error
    for nm, c in (("manual", cam_man), ("summit fit", None if SUMMIT_FIT is None else SUMMIT_FIT.camera)):
        if c is not None: e = pose_error(c, TRUE_CAM); print(f"[synthetic truth] {nm}: yaw {e['yaw']:+.2f}, pitch {e['pitch']:+.2f}, roll {e['roll']:+.2f} deg, fov {e['fov_frac']:+.1%}")
"""),
        md("## 9. 最終画像 (デバッグ表示と分離) と記録の保存"),
        code("""\
FINAL_SOURCE = "summit" if SUMMIT_FIT is not None else "manual"          # "manual" | "summit" | "auto"
cam_final = {"manual": cam_man, "summit": None if SUMMIT_FIT is None else SUMMIT_FIT.camera, "auto": auto.estimated_camera}[FINAL_SOURCE] or cam_man
path = export_final_image(photo.image, cam_final, az, el, peaks, OUT / "final_clean.png", dh_m=ui.dh.value if FINAL_SOURCE == "manual" else 0.0, dist=dist)
display(HTML(f"<h4>最終画像 ({FINAL_SOURCE}) — 細い稜線と控えめなラベルのみ。検出線・デバッグ表示は含まない</h4>")); display(IPImage(filename=str(path), width=min(900, W_)))
from mountview.evaluation.photo_report import build_photo_report, save_report
rep = build_photo_report(photo_id=PHOTO_ID, image=photo.image, exif_values={} if SYN else meta.values, exif_sources={} if SYN else meta.source,
                         user_specified=dict(OBSERVER=OBSERVER, HEADING_DEG=HEADING_DEG, MAGNETIC_DECLINATION_DEG=MAGNETIC_DECLINATION_DEG, F35_MM=F35_MM, HFOV_DEG=HFOV_DEG, RUN_AUTO=RUN_AUTO, manual_state=ui.state()),
                         estimated_info=[list(map(str, r_)) for r_ in prov], cam_initial=cam0, alignment=auto, cam_manual=cam_man if ui.touched else None, seconds=dict(terrain=t_ter), observer=(lat0, lon0), observer_source=obs_src,
                         extra=dict(synthetic=SYN, scenario=DEMO_SCENARIO if SYN else None, file_name=FILENAME, final_source=FINAL_SOURCE, summit_fit=None if SUMMIT_FIT is None else dict(n=SUMMIT_FIT.n, rms_px=SUMMIT_FIT.rms_px, free=SUMMIT_FIT.free, warnings=SUMMIT_FIT.warnings, demo_clicks=DEMO_CLICKS),
                                    heading_report=hr, geometry_selfcheck_all_ok=all(ok for _, ok, _ in sc)))
save_report(rep, OUT / "evaluation_record.json"); print("保存:", OUT, sorted(p_.name for p_ in OUT.iterdir())); print("精度:", rep["accuracy"]["note"])
"""),
        md("""## 考察・次の一手
* **黄線が写真の稜線に手動で重なる** → カメラ投影・地形は概ね正しい。ずれの原因は初期姿勢(方位=EXIF のコンパス誤差・磁北/真北, 画角の推定)。自動補正の探索範囲・検出器を改善する。
* **手動でもどうしても重ならない**(山の形・高さが合わない) → 観測地点(GPS 誤差)、観測高度、DEM、地形計算を疑う。山頂対応の残差が大きい山があれば対応の取り違えか、その山の位置・標高の誤り。
* 画像の稜線を検出した結果が電線・霞・樹木に引かれていないか、⑤⑥のシアンで確認する。"""),
    ])


BUILDERS = {"06": ("06_camera_projection.ipynb", nb06), "07": ("07_photo_overlay.ipynb", nb07), "11": ("11_peak_underestimation.ipynb", nb11), "05b": ("05b_visibility_boundary_cases.ipynb", nb05b), "08": ("08_skyline_detection.ipynb", nb08), "08b": ("08b_segformer_comparison.ipynb", nb08b), "09": ("09_automatic_alignment.ipynb", nb09), "09b": ("09b_confidence_calibration_holdout.ipynb", nb09b), "14": ("14_photo_alignment_demo.ipynb", nb14), "15": ("15_manual_and_summit_alignment.ipynb", nb15)}


def main(argv):
    execute = "--execute" in argv
    which = [a for a in argv if not a.startswith("--")] or list(BUILDERS)
    for key in which:
        fname, fn = BUILDERS[key]
        n = fn()
        path = HERE / fname
        if execute:
            from nbclient import NotebookClient
            NotebookClient(n, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbf.write(n, path)
        print("wrote", path.name, "(executed)" if execute else "")


if __name__ == "__main__":
    main(sys.argv[1:])
