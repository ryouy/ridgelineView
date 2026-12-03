"""Interactive widgets for notebooks: fast manual alignment with a large always-visible overlay.

``ManualAligner`` re-projects the DEM skyline (and summit labels) on every slider event in tens of milliseconds, without touching
the DEM or the 360-degree panorama. The observer-height control is a first-order approximation (far terrain's elevation angle
changes by -dh/D); an exact change needs the terrain to be recomputed.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .projection import Attitude, BrownConrady, Camera, Intrinsics
from .rendering.fast_overlay import FastOverlay


class ManualAligner:
    def __init__(self, photo, cam0: Camera, az, el, dist, peaks, *, detection=None, auto_cam: Camera | None = None, summit_cam: Camera | None = None,
                 max_px: int = 1100, width_css: str = "100%"):
        import ipywidgets as W
        self.W = W
        self.photo, self.cam0, self.az, self.el, self.dist, self.peaks = photo, cam0, az, el, dist, [p for p in peaks if p.get("status") in ("visible", "undetermined")]
        self.auto_cam, self.summit_cam = auto_cam, summit_cam
        self.fo = FastOverlay(photo, max_px=max_px)
        self.Wp, self.Hp = photo.size
        self.detected = None
        if detection is not None:
            ok = detection.valid & np.isfinite(detection.y)
            self.detected = (np.arange(detection.width, dtype=float)[ok], detection.y[ok])
        st = dict(continuous_update=True, layout=W.Layout(width="460px"), style={"description_width": "92px"})
        a = cam0.attitude

        def sl(name, v, lo, hi, step):
            s = W.FloatSlider(value=v, min=lo, max=hi, step=step, description=name, readout_format=".2f", **st)
            t = W.BoundedFloatText(value=v, min=lo, max=hi, step=step, layout=W.Layout(width="90px"))
            W.link((s, "value"), (t, "value"))
            return s, t

        self.yaw, yt = sl("方位 yaw [°]", a.yaw_deg % 360, 0, 360, 0.05)
        self.pitch, pt = sl("仰角 pitch [°]", a.pitch_deg, -40, 60, 0.05)
        self.roll, rt = sl("ロール roll [°]", a.roll_deg, -45, 45, 0.05)
        self.hfov, ht = sl("水平画角 [°]", round(cam0.intrinsics.hfov_deg, 2), 5, 140, 0.05)
        self.f35, ft = sl("焦点距離 f35 [mm]", round(cam0.intrinsics.focal_35mm_equiv(), 2), 8, 400, 0.1)
        self.dh, dt = sl("観測高度 +[m] (概算)", 0.0, -30, 80, 0.5)
        self.k1, _ = sl("歪み k1", 0.0, -0.3, 0.3, 0.002)
        self.k2, _ = sl("歪み k2", 0.0, -0.2, 0.2, 0.002)
        self.alpha, _ = sl("稜線の透明度", 0.95, 0.1, 1.0, 0.05)
        self.thick, _ = sl("稜線の太さ", 1.6, 0.5, 6.0, 0.1)
        self.show_dem = W.Checkbox(value=True, description="DEM の稜線 (黄)")
        self.show_det = W.Checkbox(value=detection is not None, description="検出した稜線 (シアン)")
        self.show_names, self.show_elev, self.show_dist = W.Checkbox(value=True, description="山名"), W.Checkbox(value=True, description="標高"), W.Checkbox(value=True, description="距離")
        self.status = W.HTML()
        self.img = W.Image(format="jpeg", layout=W.Layout(width=width_css, max_width="100%"))
        self._lock = False
        self._f_busy = False
        # hfov <-> f35 stay consistent (both describe the same lens)
        self.hfov.observe(self._from_hfov, names="value"); self.f35.observe(self._from_f35, names="value")
        for w in (self.yaw, self.pitch, self.roll, self.hfov, self.f35, self.dh, self.k1, self.k2, self.alpha, self.thick, self.show_dem, self.show_det, self.show_names, self.show_elev, self.show_dist):
            w.observe(self.redraw, names="value")
        btns = []
        reset = W.Button(description="初期姿勢に戻す"); reset.on_click(lambda _: self.set_camera(self.cam0))
        btns.append(reset)
        if auto_cam is not None:
            b = W.Button(description="自動補正の結果を適用", button_style="info"); b.on_click(lambda _: self.set_camera(self.auto_cam)); btns.append(b)
        if summit_cam is not None:
            b = W.Button(description="山頂対応の結果を適用", button_style="info"); b.on_click(lambda _: self.set_camera(self.summit_cam)); btns.append(b)
        nud = []
        for name, wdg in (("yaw", self.yaw), ("pitch", self.pitch), ("roll", self.roll)):
            row = [W.Label(name, layout=W.Layout(width="42px"))]
            for d in (-1, -0.1, 0.1, 1):
                b = W.Button(description=f"{d:+g}", layout=W.Layout(width="50px")); b.on_click(lambda _, w=wdg, d=d: setattr(w, "value", w.value + d)); row.append(b)
            nud.append(W.HBox(row))
        sliders = W.VBox([W.HBox([self.yaw, yt]), W.HBox([self.pitch, pt]), W.HBox([self.roll, rt]), W.HBox([self.hfov, ht]), W.HBox([self.f35, ft]), W.HBox([self.dh, dt])])
        more = W.VBox([W.HBox([self.alpha]), W.HBox([self.thick]), W.HBox([self.k1]), W.HBox([self.k2]), W.HBox([self.show_dem, self.show_det]), W.HBox([self.show_names, self.show_elev, self.show_dist])])
        self.ui = W.VBox([W.HBox([sliders, W.VBox(nud + [W.HBox(btns)]), more]), self.status, self.img])
        self.touched = False
        self.redraw(user=False)

    # ------------------------------------------------------------ camera <-> widgets
    def _from_hfov(self, *_):
        if self._f_busy:
            return
        self._f_busy = True
        try:
            self.f35.value = round(Intrinsics.from_hfov(self.Wp, self.Hp, self.hfov.value).focal_35mm_equiv(), 2)
        finally:
            self._f_busy = False

    def _from_f35(self, *_):
        if self._f_busy:
            return
        self._f_busy = True
        try:
            self.hfov.value = round(Intrinsics.from_focal_35mm(self.Wp, self.Hp, self.f35.value).hfov_deg, 2)
        finally:
            self._f_busy = False

    def set_camera(self, cam: Camera):
        self._lock = True
        try:
            self.yaw.value = cam.attitude.yaw_deg % 360; self.pitch.value = cam.attitude.pitch_deg; self.roll.value = cam.attitude.roll_deg
            self.hfov.value = round(cam.intrinsics.hfov_deg, 2)
        finally:
            self._lock = False
        self.redraw()

    @property
    def camera(self) -> Camera:
        K = Intrinsics.from_hfov(self.Wp, self.Hp, self.hfov.value)
        d = None if not (self.k1.value or self.k2.value) else BrownConrady(self.k1.value, self.k2.value)
        return Camera(K, Attitude(self.yaw.value, self.pitch.value, self.roll.value), d)

    def adjusted(self):
        dh = self.dh.value
        if not dh:
            return self.el, self.peaks
        el2 = self.el - np.degrees(dh / np.maximum(self.dist, 100.0))
        pk = [dict(p, elevation_deg=p["elevation_deg"] - math.degrees(dh / max(p["distance_m"], 100.0))) for p in self.peaks]
        return el2, pk

    def state(self) -> dict:
        c = self.camera
        return dict(yaw_deg=self.yaw.value % 360, pitch_deg=self.pitch.value, roll_deg=self.roll.value, hfov_deg=c.intrinsics.hfov_deg, vfov_deg=c.intrinsics.vfov_deg,
                    focal_35mm_equiv=c.intrinsics.focal_35mm_equiv(), observer_height_offset_m=self.dh.value, observer_height_is_first_order_approx=True,
                    k1=self.k1.value, k2=self.k2.value, user_adjusted=self.touched)

    def render_bytes(self, **kw):
        el2, pk = self.adjusted()
        return self.fo.render(self.camera, az=self.az if self.show_dem.value else None, el=el2, detected=self.detected if self.show_det.value else None, peaks=pk,
                              show_names=self.show_names.value, show_elev=self.show_elev.value, show_dist=self.show_dist.value, alpha=self.alpha.value, line_px=self.thick.value, **kw)

    def redraw(self, *_, user=True):
        if self._lock:
            return
        if user:
            self.touched = True
        c = self.camera
        t = time.perf_counter()
        self.img.value = self.render_bytes()
        self.status.value = (f"<b>yaw {self.yaw.value % 360:.2f}° pitch {self.pitch.value:.2f}° roll {self.roll.value:.2f}°</b> | 水平画角 {c.intrinsics.hfov_deg:.1f}° 垂直画角 {c.intrinsics.vfov_deg:.1f}° | "
                             f"f35 {c.intrinsics.focal_35mm_equiv():.1f} mm | 観測高度 {self.dh.value:+.1f} m (一次近似) | 描画 {1000 * (time.perf_counter() - t):.0f} ms (地形は再計算していません)"
                             f"<br><span style='color:#a60'>黄 = DEM から計算した稜線、シアン = 写真から検出した稜線。写真の稜線と黄線が重なれば合っている。</span>")

    def display(self):
        from IPython.display import display
        display(self.ui)
