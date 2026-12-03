# カメラ投影モデル

実装: `research/src/mountview/projection/`（`camera_model.py` / `lens_distortion.py` / `projection.py` / `reference.py`）。
検証: `research/tests/test_camera.py`（OpenCV との数値一致を含む）、`research/notebooks/06_camera_projection.ipynb`。
**OpenCV・Python・将来の ARKit/Swift で混同しないよう、座標系と回転方向をここで固定する。**

## 1. 座標系と規約

| 項目 | 定義 |
|---|---|
| ワールド | ENU。x=東, y=北, z=上（右手系）。観測者（カメラ中心）が原点 |
| 方位 az | 真北から**時計回り**、度。仰角 el は上が正 |
| 方向ベクトル | `d = (sin az·cos el, cos az·cos el, sin el)` |
| カメラ | OpenCV 規約。x=画像右, y=画像下, z=前方（光軸）。右手系 |
| 画素 (u, v) | u 右、v 下。**画素中心が整数座標**（OpenCV）。主点の既定 = ((W-1)/2, (H-1)/2)。画像の外縁は -0.5 と W-0.5 |
| Yaw | 光軸の方位（北から時計回り） |
| Pitch | 光軸の仰角（上が正） |
| Roll | 光軸まわりの回転。**正のロール = カメラの右側が下がる**（画面上で世界が反時計回りに回る。画面右側の景色が上がる） |
| 順序 | まず (yaw, pitch) で光軸を向け、次に光軸まわりに roll |
| 回転行列 | `R_cam_from_enu`: `x_cam = R · v_enu`。行 = カメラの右・下・前方軸の ENU 表現 |
| 逆変換 | `v_enu = Rᵀ x_cam`（行ベクトルなら `x_cam @ R`） |

`R` の構成（`rotation_enu_to_cam`）: `fwd = (sin y cos p, cos y cos p, sin p)`, `right0 = (cos y, -sin y, 0)`, `down0 = fwd × right0`。
roll ρ: `right = right0 cos ρ + down0 sin ρ`, `down = down0 cos ρ − right0 sin ρ`。

### ARKit / Swift との対応（移植時の注意）
* 画素原点: ARKit の内部パラメータは画像**隅**基準。`cx_arkit = cx + 0.5`, `cy_arkit = cy + 0.5`。
* ARKit/CoreMotion のカメラ座標は x 右, y 上, z 後方（光軸が -z）のことがある。OpenCV 規約へは `y → -y, z → -z`（x 軸まわり 180° 回転）。**実機で必ず検証すること。**
* 端末の姿勢（重力基準）は ENU の「上」軸と数 10⁻² 度以内で一致（鉛直線偏差は無視）。磁北と真北の差（偏角）は別に補正が必要。
* Swift 比較用の基準データ: `benchmarks/reference/camera_projection_reference.json`（7 ケース: 入力方向、内部パラメータ、姿勢、回転行列、クォータニオン、投影後の画素、歪み）。許容差: 画素 1e-6、単位量 1e-9。

## 2. 内部パラメータ（`Intrinsics`）
`fx, fy, cx, cy, image_width, image_height` を個別に保持。

* 画角から: `fx = (W/2) / tan(hfov/2)`。
* **35mm 換算から**: `diagonal`（既定）= 画像対角が 35mm 判対角 43.27 mm に対応 → `f_px = f35·√(W²+H²)/43.27`。`long_side` = 長辺が 36 mm に対応 → `f_px = f35·max(W,H)/36`。3:2 では一致、**4:3 では約 4% 異なる**。機種がどちらを使うかは EXIF から分からないため、EXIF 由来の画角は**推定**として扱い、最終値は位置合わせで画像から求める。
* デジタルズーム `zoomed(k)`（焦点距離 ×k, 画像サイズ不変）、クロップ `cropped(x0,y0,w,h)`（主点が移動, 焦点距離不変）、縮小 `resized(w,h)`（画角不変）。
* 縦向き: `rotated90(clockwise)` と、roll の ∓90°（時計回りに画像を回すなら roll −90°）の組が、画像を回したものと厳密に一致（単体テストで検証）。EXIF の向きは写真読込時に適用済み（`photo.load_image`）なので、通常は不要。
* アスペクト比を変えても hfov は不変、vfov が変わる。

### 縦向き写真・EXIF Orientation・方位の基準（実写真の不一致調査で確認した点）
* スマホは 4032×3024 の画素と `Orientation=6`（時計回り 90° 回転して表示）を保存する。`photo.load_image` が向きを適用し、以降の座標・内部パラメータは**向き補正後（3024×4032）**の画像のもの。35mm 換算（対角換算）の焦点距離は向きに依存せず、`fx = fy` は同じ値になる。**縦向きでは水平画角が小さく（26mm 換算で約 53°）、垂直画角が大きい（約 67°）**。
* 縮小読み込み（`max_pixels`）でも画角は変わらない（`fx` が画素数に比例して小さくなるだけ）。
* **撮影方向（EXIF GPSImgDirection）の基準**: 真北（T）か磁北（M）か不明なことがある。磁北のとき、日本では真北との差（偏角）は西偏 約 6〜9°（会津周辺は約 7〜8°。国土地理院の地磁気値図で確認）。これにスマホのコンパス誤差（数°〜十数°）が加わる。`debug_view.heading_report` が基準を表示し、偏角を与えれば真北へ換算する（偏角を与えない場合は換算しない）。**実写真の稜線の大きなずれ（10° 以上）は、この方位の誤差で説明できることが多い**。
* 自己点検 `debug_view.geometry_selfcheck`（11 項目）が、光軸・画角とアスペクトの関係・縦横・往復・方位/仰角/ロールの正負・方位の 0/360 境界・リサイズ・ズーム・クロップを、そのカメラについて確認する。

## 3. 投影
1. ENU ベクトル → カメラ座標 `pc = R v`。
2. `z ≤ 0`（カメラの後方）は投影しない（`valid=False`, u=v=NaN）。
3. 正規化座標 `x=pc.x/pc.z, y=pc.y/pc.z` →（任意で歪み）→ `u = fx·x + cx, v = fy·y + cy`。
4. 画像外は `clip_to_image` で除外可能。

地形点は**方向**として投影する（カメラは観測点 = ENU 原点）。曲率・屈折は地形計算側（仰角）に含まれ、投影側で二重に適用しない。
直線は透視投影で直線のまま（ピッチがあっても地平線は直線。曲がって見えるのはレンズ歪みがあるときのみ）。

## 4. レンズ歪み（`lens_distortion.py`）
* `BrownConrady(k1,k2,p1,p2,k3)`: OpenCV の 5 係数（放射 + 接線）。正規化座標に適用。**単調な半径（`valid_radius`）を超える点は折り返すため投影しない**（k1=-0.2 では約 1.29）。
* `KannalaBrandt(k1..k4)`: 等距離射影の魚眼（OpenCV `fisheye`）。
* 参考の理想射影（比較用）: 等距離・立体射影・等立体角（`06` の図）。
* 逆変換 `undistort`: Brown は固定点反復、KB は Newton 法。往復誤差 ~1e-14（正規化座標）。

### 二重補正の回避
**実際の iPhone 画像が魚眼投影だと仮定しない。** 超広角でも端末側で幾何歪み補正済みのことが多い。写真の既定は `distortion=None`。係数を推定対象にするのは自動位置合わせの第4段階のみ（残差が歪みパターンを示す場合）。

## 5. 検証
| 内容 | 結果 |
|---|---|
| OpenCV `projectPoints`（歪みなし）との差 | 画像内 ≤ 1e-11 画素 |
| OpenCV Brown-Conrady との差 | 画像内 ≤ 1e-11 画素 |
| OpenCV `fisheye.projectPoints` との差 | ≤ 1e-11 画素 |
| `undistort` の往復 | 正規化座標 ~1e-14 |
| 姿勢 ↔ 回転行列 ↔ クォータニオン往復 | 1e-9 以内（200 ランダム姿勢）|

注意: 光軸から約 90° の極端な斜め入射（u~1e15 画素）では歪み多項式が桁違いに増幅され、浮動小数点の演算順序差で OpenCV と食い違う。実用範囲（画像の外 2000 画素以内）では一致する。ジンバルロック（pitch=±90°）では yaw と roll が分離できず roll=0 を返す。

これは**数式の検証**であり、**実カメラとの一致精度の検証ではない**（実写真は未評価）。

## 6. iOS 移植メモ
独立した関数・値型のみで構成（NumPy 以外のライブラリ依存は `rotvec_from_matrix` の OpenCV のみで、テスト/比較用）。Swift では `simd_float3x3` と `simd_quatf` で等価。`reference.py` の基準データで一致を確認する。
