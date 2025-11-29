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

### 過去コンペとの比較（inputs/narou_competition/）
- `past_competition_solutions_report.md`: 2021年コンペの上位解法の詳細分析
- `competition_comparison_and_insights.md`: 2021年と2025年のコンペデータセットの比較

#### 主な差異
- **削除された特徴量**: `userid`（過去コンペで最重要特徴）, `general_firstup`, `end`, `istensei`など
- **追加された特徴量**: `general_lastup`, `length`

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
├── CLAUDE.md           # Claude Code向けガイダンス
├── docker-compose.yml   # Docker Compose設定
├── notebooks/           # 実験用Jupyter Notebook
│   ├── first_EDA.ipynb  # 初期探索的データ分析とLightGBM
│   ├── EDA_experiments.ipynb # 追加の実験とデータ分析
│   ├── LLM_sample.ipynb # LLMを用いたサンプル実装
│   └── check_gpu.ipynb  # GPU動作確認用
├── src/                 # ソースコード
│   ├── data/           # データ処理モジュール
│   ├── features/       # 特徴量エンジニアリング
│   ├── models/         # モデル定義
│   └── utils/          # ユーティリティ関数
├── inputs/             # 入力データ
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── narou_competition/ # 過去コンペの情報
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

### 目標スコア
- ベースライン超え: <1.05
- 中間目標: <0.85
- 最終目標: <0.75

## 📝 Logs

### 2025-09-08

**環境構築完了**
- Dockerテンプレートのセットアップ完了
- データセット（train.csv, test.csv, sample_submission.csv）をinputsディレクトリに配置
- README.mdをコンペ用に更新

**first_EDA.ipynbの作成・提出**
- 簡単なEDAを行いLightGBMで学習・予測するノートブックを作成
- trainデータ全体に対するスコア：0.5535

### 2025-09-11

**過去事例調査**
- 過去のコンペの上位解法を分析（inputs/narou_competition/）
- 2021年と2025年のデータセット比較を行い、今回のコンペに適した戦略を検討
- CLAUDE.mdに過去解法の知見を追加

**注目すべき重要知見**
- 過去コンペでは`userid`が最重要特徴量だったが、今回のコンペでは削除されている
- genre 101（異世界恋愛）と201（ハイファンタジー）に対する専用モデルが有効
- BERT埋め込み（cl-tohoku/bert-base-japanese-v2）と従来の特徴量の組み合わせが効果的
- 新たに追加された`length`特徴量の活用法を検討

**EDA_experiments.ipynbの作成**
- 追加のEDAを行うための新しいノートブックを作成
- 時系列分析を実施し、trainとtestデータセット間の時間関係を調査

**時系列分析の結果**
- trainとtestデータの間に時系列的な区切りは存在しない
- testデータセットはtrainデータセットからランダムに抽出されたことが判明
- 検証戦略としては時系列分割よりもランダムなk-foldクロスバリデーションが適切

### 2025-09-12

**writer（作者）分析の実施**
- train内での作者別作品数分布を分析：多くの作者が1作品のみ、一部の作者が多数作品を投稿
- train/test間のwriter重複率を調査：多くの作者がデータセット間で重複している
- 作者ごとの作品クオリティのばらつきを分析：一定の傾向を持つ作者と多様な品質の作品を持つ作者の存在を確認
- 複数作品を持つ作者の特徴（ジャンル集中度、更新頻度など）を調査

**length（作品長）とブックマーククラスの関係分析**
- 作品長はブックマーククラスと正の相関（相関係数: 約0.4）
- 長い作品ほど高ブックマーククラスに分類される傾向が強い
- 作品長だけでもある程度の予測が可能（Log Loss: 約1.06）
- 連載作品は短編作品より平均して長く、高ブックマーク率も高い

**genre（ジャンル）とブックマーククラスの関係分析**
- genre 101（異世界恋愛）は特に高いブックマーク率を示す
- genre 201（ハイファンタジー）も平均より高いブックマーク率
- ジャンルのみの予測でもある程度の精度が得られる（Log Loss: 約1.1）
- ジャンルと作品長を組み合わせると予測精度が向上（Log Loss: 約0.9）