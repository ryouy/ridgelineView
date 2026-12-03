# MountViewAR

iPhoneのカメラを山に向けるだけで、稜線・山名・標高・距離を重ねて表示する山岳ARアプリ（開発中）。
現在は **Phase 0/1: 地形計算の研究・検証段階** です。iOSアプリは未着手です。

## ドキュメント
| 内容 | 場所 |
|---|---|
| 開発仕様書 | [docs/SPECIFICATION.md](docs/SPECIFICATION.md) |
| 開発ロードマップ | [docs/ROADMAP.md](docs/ROADMAP.md)（仕様書 §30 の現状） |
| 開発履歴・未解決事項 | [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) |
| データ提供元 / ライセンス | [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) / [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) |
| 測地・座標の規約 | [docs/GEODESY.md](docs/GEODESY.md) |
| 実験結果（JSON/CSV/図） | [research/results/](research/results/) |
| 山岳データベース（CSV/JSON/SQLite） | [data/peaks/](data/peaks/) |
| 実景評価の準備（撮影記録・アノテーション） | [benchmarks/real_photos/README.md](benchmarks/real_photos/README.md) |

## 技術検証ノートブック
Colab上での実行は未検証です。

| # | ノートブック | Colab |
|---|---|---|
| 01 | [DEM取得](research/notebooks/01_dem_acquisition.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/01_dem_acquisition.ipynb) |
| 02 | [測地座標変換](research/notebooks/02_geodesy_and_coordinates.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/02_geodesy_and_coordinates.ipynb) |
| 03 | [360度パノラマ生成](research/notebooks/03_panorama_generation.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/03_panorama_generation.ipynb) |

| 04 | [地形解像度ベンチマーク](research/notebooks/04_terrain_resolution_benchmark.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/04_terrain_resolution_benchmark.ipynb) |
| 05 | [山頂の可視性判定](research/notebooks/05_peak_visibility.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/05_peak_visibility.ipynb) |
| 13 | [山名付き360度パノラマ](research/notebooks/13_labeled_panorama_demo.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/13_labeled_panorama_demo.ipynb) |

06〜12 は未作成。04/05/13 のColab実行は未検証（01〜03 はColabで動作確認済み）。

## ローカルでの実行
```bash
python3 -m venv .venv && .venv/bin/pip install -r research/requirements.txt
cd research && ../.venv/bin/python -m pytest          # 単体テスト（人工地形を使用、ネットワーク不要）
../.venv/bin/python notebooks/_build.py --execute      # 01-03 の再生成・実行（GSIタイルを取得）
../.venv/bin/python notebooks/_build_phase2.py --execute 04 05 13   # 04/05/13（04は数分〜、タイル約数百MB）
```
タイルは `research/.cache/gsi/` にキャッシュされます（Git管理外）。

## 構成
`research/src/mountview/` が参照実装: `dem`, `geodesy`, `terrain`, `peaks`（山岳DB）, `visibility`（山頂ごとの視線判定）, `rendering`, `evaluation`（実景評価基盤）, `benchmark`。`projection`/`alignment` は未実装のプレースホルダ。`ios/` は未着手。

山岳DBの再構築: `python data/scripts/build_peak_db.py`

出典: 国土地理院 標高タイル・日本の主な山岳標高（1003山）。加工して利用しています（詳細は docs/DATA_LICENSES.md）。
