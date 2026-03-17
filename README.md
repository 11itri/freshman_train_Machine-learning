# 手書き数字の機械学習分類

手書き数字の画像を前処理し、ロジスティック回帰を用いて分類学習を行うプロジェクトです。

## 概要

このプロジェクトは、自作の手書き数字画像（0〜9）を機械学習モデルが扱える形式に変換（前処理）し、それらのデータを用いて数字を分類するモデルを学習させる一連のパイプラインを提供します。

## ディレクトリ構成

```text
number/
├── number_learn.py            # 学習および評価を行うメインスクリプト
├── all_processed_numbers.npy  # 全ての数字データをまとめたNumPyファイル
├── imagetolearn/              # 学習に使用される前処理済み画像（28x28, Lモード）
│   ├── processed_0.png
│   └── ...
└── img_change/                # 前処理に関連するスクリプト群
    ├── pingchange.py          # 画像前処理のコアロジック
    ├── run_preprocess.py      # 単一画像のテスト用前処理スクリプト
    ├── process_all_numbers.py  # 全画像を処理して .npy ファイルを作成
    ├── save_processed_images.py # 前処理後の画像を可視化用に保存
    └── naumber/               # 元の手書き画像（入力データ）
        ├── 0.png
        └── ...
```

## 各スクリプトの役割と実行フロー

### 1. 前処理フェーズ (`number/img_change/`)
- **[`pingchange.py`](img_change/pingchange.py)**: 画像を 28x28 ピクセルにリサイズし、グレースケール変換、正規化（0.0-1.0）を行う基本モジュールです。
- **[`process_all_numbers.py`](img_change/process_all_numbers.py)**: `naumber/` 内の 0.png 〜 9.png を一括処理し、一つの NumPy 配列 (`all_processed_numbers.npy`) にまとめます。
- **[`save_processed_images.py`](img_change/save_processed_images.py)**: 学習に適した形式に変換された画像が正しく処理されているか確認するため、`processed_i.png` として画像を書き出します。

### 2. 学習・分類フェーズ (`number/`)
- **[`number_learn.py`](number_learn.py)**: 
    1. `imagetolearn/` ディレクトリから前処理済みの画像を読み込みます。
    2. Scikit-learn の `LogisticRegression` を使用して、画像を 0〜9 のラベルに分類するモデルを学習させます。
    3. 学習済みモデルを用いて各画像が正しく分類できるかを確認し、精度（Accuracy）を表示します。

## 依存関係

このプロジェクトを実行するには、以下のライブラリが必要です。

- **scikit-learn**: ロジスティック回帰モデルの構築と学習に使用。
- **numpy**: 画像データの行列演算、`.npy` ファイルの保存・読み込みに使用。
- **Pillow (PIL)**: 画像ファイルの読み込み、リサイズ、グレースケール変換に使用。

インストール例:
```bash
pip install scikit-learn numpy Pillow
```

## 今後の課題（TODO）

- **学習データを増やす**: 現在は 0-9 各1枚の計10枚のみであるため、より多くのバリエーションのデータを収集し、モデルの汎化性能を向上させる。
- **推論スクリプトの作成**: 学習済みモデルを使用して、新しい画像（例：自分で書いた別の数字）を認識させるための独立した「推論スクリプト」を作成する。
