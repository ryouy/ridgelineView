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
前提: 最初は会津若松周辺で撮影した写真。**個人写真・GPS はコミットしない**（`data/user_photos/`・`research/results/user/` は .gitignore 済み。Colab ではアップロードした写真はランタイムのメモリ上のみ）。

### 基本: `14_photo_alignment_demo.ipynb`（1 枚ずつ）
1. Colab で開き（README の Open in Colab）、「ランタイム → すべてのセルを実行」。
2. 手順1: 「ファイルを選択」で写真をアップロード → 手順2: EXIF を自動取得（値の出所を表示）。
3. 手順3: 表示された撮影地点と国土地理院地図リンクで場所を確認。違えば `OBSERVER = (緯度, 経度)` を指定して再実行（GPS が無い写真では必須）。
4. 手順4–6: 地形取得 → 稜線抽出 → 自動位置合わせ（信頼度で採否）。拒否された場合は理由が表示され、初期姿勢のまま。
5. 手順7: ①〜⑦の画像（オリジナル／検出した稜線／DEM の地形／補正前／補正後／手動調整後／山名入り）。補正前後は色分けした線・拡大・ワイプで比較。
6. 手順8: スライダー（方位・仰角・ロール・画角・焦点距離・観測高度・歪み・稜線の透明度/太さ・山名の表示）で手動調整。**地形は再計算しない**。「結果を保存」。
7. **正解注釈**（精度を知るには必須）: 注釈ツールで稜線をクリックし、雲・樹木・建物などで隠れた範囲は種別を選んで範囲指定 → Save。注釈があると、補正前・自動補正後・手動調整後の稜線誤差（px・度）が評価記録に入る。
8. 出力: `research/results/user/<photo_id>/`（`evaluation_record.json`, `final_labeled.png`, `adjustment.json` ほか）と集計 `research/results/user/photo_reports.csv`。

### 評価記録（写真ごと, `evaluation_record.json`）
写真の情報（画素は保存しない、ハッシュのみ）、EXIF 値と出所、推定値、手動指定値、補正前後のパラメータ（初期／最適化結果／採用された自動補正／手動調整後）、稜線の検出率、マッチングの当てはめ指標（点数・コスト・インライア率・RMS）、補正の信頼度、処理時間、採用・拒否の理由、DEM の欠損方位、近傍で重みが下がった方位、**正解注釈に対する誤差（注釈がある場合のみ）**。
**正解注釈が無い写真では、重ね合わせの精度は「不明」と記録される。マッチング残差は認識精度ではない。**

### 検出器の比較: `08b_segformer_comparison.ipynb`（複数枚・注釈付き）
古典手法 5 種と SegFormer を同じ写真・同じ指標で比較（精度・雲/樹木/建物での誤検出・有効稜線の割合・処理時間・モデル容量・ライセンス・移植性）。注釈が無い項目は数値を出さない。**SegFormer（NVIDIA）のライセンスは非商用限定**のため、商用アプリでの採用は別途ライセンス確認が必要。

### 評価の進め方
* 評価項目（地形形状の再現性・投影の正確性・手動/自動調整後の稜線誤差・山頂位置誤差・山名の表示率・自動補正の成功率/誤補正率/拒否率・処理時間）は `docs/BENCHMARKS.md` の表に追記する。
* **信頼度しきい値の再較正は、新しい較正セットで決め、別の最終評価セット（ホールドアウト）で一度だけ評価する**（`09b` と同じ手順）。評価に使った写真で閾値を調整しない。location_id 単位の dev/test 分割（下記）を使う。
* 誤差要因の切り分け: 実写真で各要因を単独で変えられないため、(a) 06 で投影を数式検証済み (b) 09 の合成実験で要因ごとの影響を把握済み (c) 実写真では残差を滑らかな成分（姿勢で吸収されうる）と細かい成分（地形・検出由来）に分解（`decompose_residual`）して報告する。分離しきれない要因は未解決として明記する。

実写真での精度評価は**未実施**。実施するまで、合成結果を実景の精度として報告しない。
