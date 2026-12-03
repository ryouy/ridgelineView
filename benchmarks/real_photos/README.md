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
