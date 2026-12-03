# データ提供元

| データ | 提供元 | URL | 状態 |
|---|---|---|---|
| 標高タイル `dem_png` (z≤14, 約10m) | 国土地理院 | `https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png` | 使用中 |
| 標高タイル `dem5a_png` (z15, 約5m, 提供範囲限定) | 国土地理院 | 同上 `dem5a_png` | 使用中（未提供タイルは `dem_png` へフォールバック） |
| DEM1A / DEM5B / DEM5C / DEMGM 等 | 国土地理院 | 未確認 | 未使用。配信形式・ズーム・範囲は公式仕様を要確認 |
| 日本の主な山岳標高（1003山） | 国土地理院 | 未確認 | 未使用（山岳DB構築時に確認） |

PNG仕様: https://maps.gsi.go.jp/development/demtile.html （2026-11-30 に確認、実装はこの式に従う）。
取得日時・データバージョンは各実験の `research/results/*.json` に記録される。

## 山岳データ
| データ | 提供元 | 取得元 | 状態 |
|---|---|---|---|
| 日本の主な山岳標高（1003山）CSV, 2026-03-31版 | 国土地理院 | `https://www.gsi.go.jp/KOKUJYOHO/MOUNTAIN/1003zan20260331.csv`（ページ: kihonjohochousa41139.html） | 使用中。1059行(複数峰を含む)。項目: 山名＜山頂名＞・よみ・標高・種別・都道府県・緯度・経度。**山脈・山域・英語名は含まれない（null）** |
| OpenStreetMap `natural=peak` | OSM contributors | Overpass API（`data/scripts/fetch_osm_peaks.py`） | 未使用。公開Overpassは混雑のため取得できず（2026-11-30）。取得しても**GSIデータとは別テーブルで管理**し統合しない |
| ジオイド高 GSIGEO2011 | 国土地理院（PROJ配布のグリッド） | pyproj/PROJ ネットワークグリッド | 実験・検証に使用（アプリ既定では不使用） |

加工後のDB: `data/peaks/peaks_gsi1003.{csv,json,sqlite}`、品質レポート: `data/peaks/quality_report.json`、DEM照合: `data/peaks/dem_check.json`。
