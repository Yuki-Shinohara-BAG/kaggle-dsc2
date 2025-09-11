# 小説家になろうブクマ数予測コンペ Part2
## "伸びる"タイトルとは？

日本最大級の小説投稿サイト「小説家になろう」のデータを用いて、各小説のブックマーク数を予測する機械学習コンペティションのプロジェクトです。

## 📊 コンペ概要

### 背景
小説などの書籍の実際の売行きを予測することは非常に難しいとされていますが、小説投稿サイトであれば関連するデータがオープンになっているため、様々な特徴量を駆使して読者数やファンの数を精度高く予測することが可能です。

このコンペは2021年にNishika株式会社で開催された「小説家になろうブクマ数予測コンペ」を参考に作成され、2025年の最新データで刷新されています。従来のBERTやLightGBMなどの手法に加え、最新のLLMを活用した自然言語処理タスクへのアプローチも検討できます。

### タスク
- **予測タスク**: ブックマーク数の5段階クラス分類
  - クラス0: 極少（ブックマーク数が非常に少ない作品）
  - クラス1: 少（少数のブックマーク）
  - クラス2: 中（平均的なブックマーク数）
  - クラス3: 多（人気作品）
  - クラス4: 極多（大ヒット作品）

- **評価指標**: Multi-class Log Loss
- **提出形式**: 各クラスの予測確率を含むCSVファイル

## 📁 データセット

### train.csv（訓練データ）
- `ncode`: Nコード（作品識別子）
- `title`: 作品名
- `writer`: 作者名
- `biggenre`: 大ジャンル（恋愛、ファンタジー、文芸、SF、その他など）
- `genre`: 詳細ジャンル（異世界恋愛、ハイファンタジー、純文学など）
- `story`: 作品のあらすじ
- `noveltype`: 連載(1) or 短編(2)
- `general_lastup`: 最終掲載日
- `keyword`: キーワード
- `length`: 作品文字数
- `fav_novel_cnt_bin`: **ターゲット変数**（5段階）

### test.csv（テストデータ）
訓練データと同じ特徴量（ターゲット変数を除く）

### sample_submission.csv
提出ファイルのフォーマット例

## 🚀 環境構築

### 前提条件
- Docker & Docker Compose
- NVIDIA Container Toolkit（GPU使用時）

### セットアップ手順

```bash
# 1. 環境変数の設定
cp .env.example .env

# 2. Dockerコンテナの起動
docker compose up -d

# 3. コンテナにアクセス
docker compose exec app bash

# 4. Jupyter Labの起動（必要に応じて）
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

## 📂 ディレクトリ構造

```
.
├── Dockerfile            # Docker設定ファイル
├── README.md            # このファイル
├── docker-compose.yml   # Docker Compose設定
├── notebooks/           # 実験用Jupyter Notebook
│   ├── 01_eda.ipynb    # 探索的データ分析
│   ├── 02_baseline.ipynb # ベースラインモデル
│   └── 03_advanced.ipynb # 高度なモデル実験
├── src/                 # ソースコード
│   ├── data/           # データ処理モジュール
│   ├── features/       # 特徴量エンジニアリング
│   ├── models/         # モデル定義
│   └── utils/          # ユーティリティ関数
├── inputs/             # 入力データ
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── outputs/            # 出力結果
│   ├── submissions/    # 提出ファイル
│   └── models/        # 学習済みモデル
├── pyproject.toml      # Python依存関係
├── uv.lock            # 依存関係ロックファイル
└── Makefile           # 便利なコマンド集
```

## 🛠️ 使用方法

### パッケージ管理（uv使用）

```bash
# パッケージ追加
uv add pandas scikit-learn

# 開発用パッケージ追加
uv add --dev pytest black

# 依存関係の同期
uv sync
```

### Makeコマンド

```bash
# 利用可能なコマンド一覧
make help

# コードのフォーマット
make format

# Lintチェック
make lint

# GPU動作確認
make gpu-check

# 一時ファイルの削除
make clean
```

## 📈 評価指標

Multi-class Log Lossで評価：

$$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{C} y_{ij} \log(p_{ij})$$

- N: サンプル数
- C: クラス数（5）
- $y_{ij}$: サンプルiがクラスjに属するかのバイナリ値
- $p_{ij}$: サンプルiがクラスjに属する予測確率

## 📝 Logs

### 2025-09-08

**環境構築完了**
- Dockerテンプレートのセットアップ完了
- データセット（train.csv, test.csv, sample_submission.csv）をinputsディレクトリに配置
- README.mdをコンペ用に更新

**first_EDA.ipynbの作成・提出**
- 簡単なEDAを行いLightGBMで学習・予測するノートブックを作成
- trainデータ全体に対するスコア：0.5535