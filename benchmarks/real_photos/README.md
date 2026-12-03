# 実景写真による評価データ（まだ空）

**現時点で実際の風景写真は1枚も登録されていない。** 人工地形・合成画像の結果は実景での精度として報告しない。

## 追加手順
1. 写真を `benchmarks/real_photos/images/`（Git管理外推奨。位置情報を含むため）に置く。
2. 撮影記録を作る:
   ```python
   from mountview.evaluation import new_record_from_photo, save_record
   rec = new_record_from_photo("IMG_0001.jpg", location_id="aizu-tsuruga-01", camera_height_m=1.5, weather="clear")
   save_record(rec, "benchmarks/real_photos/records/IMG_0001.json")
   ```
   EXIFにない値は `None` のまま残す（推測しない）。ひな形: `data/samples/photo_record.template.json`
3. 正解アノテーション(JSON)を人手で作る: `mountview.evaluation.SkylineAnnotation`
   * 画像座標: 向きを補正した画像の左上原点、x右、y下（ピクセル）。
   * `skyline`: 空と非空の境界の折れ線。雲・霞・樹木で見えない区間は `uncertain_x_ranges`。
   * `peaks`: 山名・位置(x,y)・`visibility`（clear / partly_hidden / hidden_by_cloud / unsure）。
4. 検証: `validate_annotation(...)`。評価: `skyline_pixel_errors`, `peak_position_errors`, `recognition_prf`（ピクセル誤差→角度は `f_px` を使用）。

## データ分割
`split_by_location` は **location_id 単位** で dev/test を分ける（同一地点の写真が両方に入らない）。最終評価用(test)は調整に使わない（仕様 §22.3）。

## 第3段階: 実写真の評価を始める手順（Colab）
前提: 最初は会津若松周辺で撮影した写真。**個人写真・GPS はコミットしない**（`data/user_photos/`・`research/results/user/` は .gitignore 済み）。

1. **07 `07_photo_overlay.ipynb`**: 写真をアップロード → EXIF（GPS・撮影方向・35mm換算焦点距離）の取得 → 手動で稜線を重ねる。値の出所（exif / estimated / assumed / user）が表示される。調整結果は `adjustment.json` に保存される。**手動調整後の姿勢を真値として扱わない**（DEM・観測点・高度・歪みの誤差を吸収する）。
2. **08 `08_skyline_detection.ipynb`**: 同じ写真に稜線検出器を適用し、注釈ツールで人手の正解稜線（雲・建物等で隠れた範囲は不確実範囲）を作る。検出と注釈の比較（MAE/RMSE/P95・検出率・誤検出率）。
3. **09 / 14**: 注釈の `ANNOTATION_PATH` を与えて自動位置合わせの採否・誤補正・拒否を評価。撮影方向が不明な写真は 360° 探索で評価。
4. 評価項目（地形形状の再現性・投影の正確性・手動/自動調整後の稜線誤差・山頂位置誤差・山名の表示率・自動補正の成功率/誤補正率/拒否率・処理時間）は `docs/BENCHMARKS.md` の表に追記する。
5. 誤差要因の切り分け: 実写真で各要因を単独で変えられないため、(a) 06 で投影を数式検証済み (b) 09 の合成実験で要因ごとの影響を把握済み (c) 実写真では残差を滑らかな成分（姿勢で吸収されうる）と細かい成分（地形・検出由来）に分解（`decompose_residual`）して報告する。分離しきれない要因は未解決として明記する。

実写真での精度評価は**未実施**。実施するまで、合成結果を実景の精度として報告しない。
