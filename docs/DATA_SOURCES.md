# データ提供元

| データ | 提供元 | URL | 状態 |
|---|---|---|---|
| 標高タイル `dem_png` (z≤14, 約10m) | 国土地理院 | `https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png` | 使用中 |
| 標高タイル `dem5a_png` (z15, 約5m, 提供範囲限定) | 国土地理院 | 同上 `dem5a_png` | 使用中（未提供タイルは `dem_png` へフォールバック） |
| DEM1A / DEM5B / DEM5C / DEMGM 等 | 国土地理院 | 未確認 | 未使用。配信形式・ズーム・範囲は公式仕様を要確認 |
| 日本の主な山岳標高（1003山） | 国土地理院 | 未確認 | 未使用（山岳DB構築時に確認） |

PNG仕様: https://maps.gsi.go.jp/development/demtile.html （2026-11-30 に確認、実装はこの式に従う）。
取得日時・データバージョンは各実験の `research/results/*.json` に記録される。
