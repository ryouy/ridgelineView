# MountViewAR

iPhoneのカメラを山に向けるだけで、稜線・山名・標高・距離を重ねて表示する山岳ARアプリ（開発中）。
現在は **研究・検証段階（地形計算 → カメラ投影・写真との重ね合わせ・自動位置合わせ）** です。iOSアプリは未着手です。

## ドキュメント
| 内容 | 場所 |
|---|---|
| 開発仕様書 | [docs/SPECIFICATION.md](docs/SPECIFICATION.md) |
| 開発ロードマップ | [docs/ROADMAP.md](docs/ROADMAP.md)（仕様書 §30 の現状） |
| 開発履歴・未解決事項 | [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) |
| データ提供元 / ライセンス | [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) / [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) |
| 測地・座標の規約 | [docs/GEODESY.md](docs/GEODESY.md) |
| カメラ投影モデル（座標系・回転方向・歪み） | [docs/CAMERA_MODEL.md](docs/CAMERA_MODEL.md) |
| 自動位置合わせ（手法・信頼度・評価） | [docs/ALIGNMENT.md](docs/ALIGNMENT.md) |
| 実験・ベンチマークの要約 | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| Swift 比較用の基準データ | [benchmarks/reference/](benchmarks/reference/) |
| 実験結果（JSON/CSV/図） | [research/results/](research/results/) |
| 山岳データベース（CSV/JSON/SQLite） | [data/peaks/](data/peaks/) |
| 実景評価の準備（撮影記録・アノテーション） | [benchmarks/real_photos/README.md](benchmarks/real_photos/README.md) |

## 技術検証ノートブック
Colab での動作: **01〜05 と 13 は開発者が Colab 上で正常動作を確認済み**（報告）。05b・06〜09・09b・08b・11・14・15 は Colab 上では**未確認**（ローカルで実行確認。08b の SegFormer はローカルでも実行確認したが、Colab では未確認）。

| # | ノートブック | Colab |
|---|---|---|
| 01 | [DEM取得](research/notebooks/01_dem_acquisition.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/01_dem_acquisition.ipynb) |
| 02 | [測地座標変換](research/notebooks/02_geodesy_and_coordinates.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/02_geodesy_and_coordinates.ipynb) |
| 03 | [360度パノラマ生成](research/notebooks/03_panorama_generation.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/03_panorama_generation.ipynb) |
| 04 | [地形解像度ベンチマーク](research/notebooks/04_terrain_resolution_benchmark.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/04_terrain_resolution_benchmark.ipynb) |
| 05 | [山頂の可視性判定](research/notebooks/05_peak_visibility.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/05_peak_visibility.ipynb) |
| 05b | [可視性の境界例・観測点近傍](research/notebooks/05b_visibility_boundary_cases.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/05b_visibility_boundary_cases.ipynb) |
| 06 | [カメラ投影モデル](research/notebooks/06_camera_projection.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/06_camera_projection.ipynb) |
| 07 | [実写真との重ね合わせ（手動）](research/notebooks/07_photo_overlay.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/07_photo_overlay.ipynb) |
| 08 | [画像からの稜線抽出](research/notebooks/08_skyline_detection.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/08_skyline_detection.ipynb) |
| 08b | [SegFormer と古典手法の比較（実写真用）](research/notebooks/08b_segformer_comparison.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/08b_segformer_comparison.ipynb) |
| 09 | [自動位置合わせ](research/notebooks/09_automatic_alignment.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/09_automatic_alignment.ipynb) |
| 09b | [信頼度しきい値: 較正データと最終評価データ](research/notebooks/09b_confidence_calibration_holdout.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/09b_confidence_calibration_holdout.ipynb) |
| 11 | [山頂の過小評価と対策（人工地形）](research/notebooks/11_peak_underestimation.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/11_peak_underestimation.ipynb) |
| 13 | [山名付き360度パノラマ](research/notebooks/13_labeled_panorama_demo.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/13_labeled_panorama_demo.ipynb) |
| 14 | [写真解析の統合デモ](research/notebooks/14_photo_alignment_demo.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/14_photo_alignment_demo.ipynb) |
| 15 | [実写真のデバッグ: 中間結果・手動位置合わせ・山頂対応](research/notebooks/15_manual_and_summit_alignment.ipynb) | [Open in Colab](https://colab.research.google.com/github/ryouy/ridgelineView/blob/main/research/notebooks/15_manual_and_summit_alignment.ipynb) |

10・12 は未作成（大気屈折の実験、ほか）。07・14 は写真をアップロードして使う。**実写真は未評価**で、08/09/09b/14 の数値は合成画像（人工）によるアルゴリズム確認です。**実写真で稜線が一致しないときは 15 で原因を調べる**（デバッグ情報・中間結果・手動合わせ・山頂対応）。通常の検証は 14（手順は [benchmarks/real_photos/README.md](benchmarks/real_photos/README.md)）。

## ローカルでの実行
```bash
python3 -m venv .venv && .venv/bin/pip install -r research/requirements.txt
cd research && ../.venv/bin/python -m pytest          # 単体テスト（人工地形を使用、ネットワーク不要）
../.venv/bin/python notebooks/_build.py --execute      # 01-03 の再生成・実行（GSIタイルを取得）
../.venv/bin/python notebooks/_build_phase2.py --execute 04 05 13   # 04/05/13（04は数分〜、タイル約数百MB）
../.venv/bin/python notebooks/_build_phase3.py --execute 06 07 08 09 11 14 05b   # 第3段階（09は数分）
../.venv/bin/python notebooks/_build_phase3.py --execute 09b   # 較正/ホールドアウト（約10分）。08b は torch・transformers が必要
```
タイルは `research/.cache/gsi/` にキャッシュされます（Git管理外）。

## 構成
`research/src/mountview/` が参照実装: `dem`, `geodesy`, `terrain`, `peaks`（山岳DB）, `visibility`（山頂ごとの視線判定）, `rendering`, `evaluation`（実景評価基盤）, `benchmark`。`projection`（カメラ投影・歪み）, `photo`（読込・EXIF・調整保存・合成写真）, `skyline`（稜線検出）, `alignment`（マッチング・最適化・信頼度）, `photo_alignment`（検出→位置合わせ→採否の統合）。`ios/` は未着手。

**個人写真・GPS はコミットしないこと**（`data/user_photos/`・`research/results/user/` は .gitignore 済み）。

山岳DBの再構築: `python data/scripts/build_peak_db.py`

出典: 国土地理院 標高タイル・日本の主な山岳標高（1003山）。加工して利用しています（詳細は docs/DATA_LICENSES.md）。
