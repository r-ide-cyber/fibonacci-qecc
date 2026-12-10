# fibonacci_sequence_features

有限1次元Fibonacci-QECCの局所・長距離・多点統計と既存の訂正性能を比較する、実行結果付きNotebook一式です。

## 開き方

ZIP全体を展開し、展開した `fibonacci_sequence_features` フォルダでJupyterLabを開いてください。

```bash
python -m pip install -r requirements.txt
jupyter lab fibonacci_sequence_features.ipynb
```

冒頭の「ここはユーザーが手動入力する」セルを編集し、Run Allします。Notebookだけを別フォルダに移すと補助モジュールをimportできません。

## 2つのNotebook

|ファイル|設定・目的|
|---|---|
|fibonacci_sequence_features.ipynb|指定例のseed長6、K0=K1=3、auto、n=4–8。N=39,63,102,165,267を自動計算。|
|fibonacci_sequence_features_example.ipynb|既存の7pair、seed長8、K0=K1=4、manual、n=0,1,2。過去のperformance CSVを利用した相関分析例。|

seed長6の条件に合うpairは1組だけです。seed長8のautoでは全27組が得られます。同梱された7pairの過去性能値はその部分集合なので、残り20組に性能を補完することはありません。例のlong-range閾値は小さいringに合わせて3に設定しています。mainの閾値は指定例の10です。

両Notebookの全24コードセルを順番にIPythonで実行し、エラーがないことを確認しました。検証環境ではsocket使用が制限されているため、Jupyter kernel通信は使わず同一プロセスのIPythonで実行しています。18項目のunit test、旧関数との定義照合も通っています。`validation_tests.txt` と `artifact_validation.json` に記録があります。

## 内容

- `sequence_core.py`：pair生成、inflation、density、ring run、substring、C2/C3/高次、pattern TV、FFT、benchmark。
- `sequence_integration.py`：CSVのseed同定、n/N整合確認、結合、固定stratumのPearson/Spearman。
- `sequence_reporting.py`：既存結果との接続、図、ランキング、強弱分類、CSV出力。
- `test_sequence_features.py`：手計算、全短bit列、巡回不変性、周期軌道、Fourier関係、moment復元、CSV事故防止、高次抽出と予算スキップ。
- `reference/`：過去の実際のCSVと設定、旧関数、出所とSHA256。再計算した性能値はありません。
- `results/`, `figures/`：指定例の実行結果。
- `example_results/`, `example_figures/`：7pair実行例の結果。
- `research_notes.md`：今回の数値結果と解釈上の制限。

## 既存CSVの指定

mainは同梱済みの `reference/finite_size_summary.csv`、`reference/logical_leakage_summary.csv` 等を初期値にしています。ご自身の結果なら手動セルで `results/finite_size_summary.csv` 等へ変更してください。ファイルがない場合は警告して特徴量だけを計算します。KL・漏洩・collision geometryの再計算を開始する経路はありません。

全CSVに `seed_0, seed_1, inflation_n, N` が必要です。seedの先頭0を保存してください。`pair_id`単独では結合しません。seedは巡回同値とlogicalラベル交換を同一視して同定しますが、反転・0/1交換は同一視しません。nとNは実際にinflateした長さで照合します。

KL summaryは以下のいずれかです。

1. wide：`erasure_size, R_KL_contiguous, R_KL_arbitrary`。
2. long：`erasure_size, erasure_type, R_KL` または `KL_success_rate`。`erasure_type`は`contiguous`/`arbitrary`。

`domain_mode`（または`erasure_domain_mode`）、`window_size`、`window_start`、`calculation_mode`も保持します。同じキーに複数プロトコルがあるlong CSVは、一方を明示的に選んでから入力してください。サンプリングseed・試行数・信頼区間などの原情報はreferenceのCSVにも残っています。`CSV_COLUMN_MAPS`で列名だけを明示的に変換できます。例：`{"kl": {"n": "inflation_n"}}`。

漏洩は `mean_I_RE, max_I_RE, mean_D_Z, mean_D_X`、collisionは `d_cross, ell_cross_min, low_weight_pair_fraction` 等に対応します。expected collisionは消失数・領域が一致した場合のみKL表へ結合します。消失pattern CSVはJSON配列の `erasure_positions` と `erasure_size` を使います。mだけでpattern同士を結合しません。

## 解釈

`Delta_pattern=0`は計算基底の分布一致です。各logical状態の環境密度行列内部のcoherenceも一致する必要があるため、KL diagonalを保証しません。さらに完全KLにはlogical間のoff-diagonal条件が必要です。

同密度のm=2では `Delta_pattern=Delta_C2/2` が厳密に成立します。m=3ではC3だけでなく1点・全2点momentも必要です。structure factorは全距離C2のFourier表現で、高次情報を独立に追加する量ではありません。

統計はn・N・seed組成・m・領域・sampling方式を固定します。共通seedによる依存があるのでiidのp値は出しません。Spearmanでは機械精度による偽の順位を防ぐため12桁丸めで同順位を判定します。3pair未満または一定値はNAです。個別距離の探索より事前定義aggregateを優先し、順位表は探索的候補として扱ってください。

固定距離上限でNを増やすと、ringの相対的に短い距離しか調べなくなります。局所統計の差が消えても、任意消失の訂正率が1に近づく証拠にはなりません。

## 追加計算と保存

q≥4は `MAX_CORRELATION_ORDER` を変更した場合だけ実行します。指定距離の形状から再現可能な無作為抽出を行い、benchmark予算超過はスキップします。高次のsumは評価済み形状の和です。未評価部分を0とは扱いません。

`SAVE_RESULTS=False` / `SAVE_FIGURES=False`で各保存を無効化できます。空の表にもCSVヘッダを残します。図は選択したn/mを表示し、heatmapは最大8pair、scatterは最大4プロトコル群を表示します。全結果はCSVに保存されます。

テストだけを実行するには：

```bash
python -m unittest -v test_sequence_features
```

元論文：[Li–Boyle, Appendix E](https://arxiv.org/html/2311.13040v2#A5)。既存コードの周期境界・置換・logical orbit定義を引き継ぎ、論文の自己巡回同値類への隣接交換も明示的に確認しています。
