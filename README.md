# MountViewAR

iPhoneのカメラを山に向けるだけで、稜線・山名・標高・距離を重ねて表示する山岳ARアプリ（開発中）。
現在は **Phase 0/1: 地形計算の研究・検証段階** です。iOSアプリは未着手です。

## ドキュメント
| 内容 | 場所 |
|---|---|
| 開発仕様書 | [docs/SPECIFICATION.md](docs/SPECIFICATION.md) |
| 開発ロードマップ | 仕様書 §30（`docs/ROADMAP.md` は未作成） |
| 開発履歴・未解決事項 | [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) |
| データ提供元 / ライセンス | [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) / [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) |
| 測地・座標の規約 | [docs/GEODESY.md](docs/GEODESY.md) |
| 実験結果（JSON） | [research/results/](research/results/) |

## 技術検証ノートブック
Colab上での実行は未検証です。

| # | ノートブック | Colab |
|---|---|---|
| 01 | [DEM取得](research/notebooks/01_dem_acquisition.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/01_dem_acquisition.ipynb) |
| 02 | [測地座標変換](research/notebooks/02_geodesy_and_coordinates.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/02_geodesy_and_coordinates.ipynb) |
| 03 | [360度パノラマ生成](research/notebooks/03_panorama_generation.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/03_panorama_generation.ipynb) |

04〜12 は未作成。

## ローカルでの実行
```bash
python3 -m venv .venv && .venv/bin/pip install -r research/requirements.txt pandas
cd research && ../.venv/bin/python -m pytest          # 単体テスト（人工地形を使用、ネットワーク不要）
../.venv/bin/python notebooks/_build.py --execute      # ノートブックの再生成・実行（GSIタイルを取得）
```
タイルは `research/.cache/gsi/` にキャッシュされます（Git管理外）。

## 構成
`research/src/mountview/` が地形計算の参照実装（`dem`, `geodesy`, `terrain`, `rendering`）。`visibility`/`projection`/`alignment` は未実装のプレースホルダ。`ios/` は未着手。

出典: 国土地理院 標高タイル。加工して利用しています（詳細は docs/DATA_LICENSES.md）。
