# fingerspelling-experiment-tracker

指文字認識研究の**実験記録Webアプリ**。実験ごとに「行（クラス・モデルなど）× 列（正認識/誤認識/未検出などの条件）」の表を記録し、認識率を自動計算、TSV/Markdownでコピーできる。

## 構成

- `app.py` — Flaskアプリ本体（SQLiteに実験データを保存）。初回起動時に研究で行うべき実験7件を自動登録
- `templates/index.html` — 実験一覧・編集UI
- `singlechar.py`, `templates/single.html` — 動画を見ながら実験する画面（1. 手型、2. 動作、4. 単体認識）
- `data/single_char_labels.csv` — 単体文字動画の正解（動画を見て入力したもの）
- `data/experiments.db` — 実験データ（SQLite）。本リポジトリには現時点の記録を同梱

## 主な機能

- **実験一覧（左サイドバー）**: カテゴリ別に表示、状態（予定/実施中/完了）をバッジ表示
- **条件（列）を自由に設定**: チップUIで列の追加・削除・名前変更が可能。各列に「✓ 認識率の分母に含める」を個別設定でき、例えば「未検出」を分母に含めるかどうかを実験ごとに選べる
- **認識率の自動計算**: 「正認識」列があれば行ごと・合計の認識率を自動算出
- **コピペ可能な表**: TSV（Excel/スプレッドシート用）、Markdown（GitHub/論文メモ用）の2形式でクリップボードにコピー
- **全項目を後から編集可能**: タイトル・カテゴリ・状態・クラス数・説明・条件列・結果セル・メモをいつでも再編集→保存

## 動画を見ながら実験 — `/video/<実験>`

単体文字の動画を見ながら、モデルが正しく分類できているかを確かめる画面。実験記録の左下「🎬 動画を見ながら実験」か、
各実験の「🎬 この実験を動画を見ながら行う」から開く。画面の上で実験を切り替えられる。

| 実験 | 画面 | 見る動画 | モデル | 正解 |
|---|---|---|---|---|
| 1. 手型モデル（7クラスSVM） | `/video/handshape` | 静止指文字 | fingerspelling-handshape の `best_skeleton_7class_svm_model.pkl` | 手型クラス0〜6（かなから自動。fingerspelling-handshape の対応表） |
| 2. 動作モデル（Transformer vs 1D-CNN） | `/video/motion` | 動作指文字 | fingerspelling-motion の `transformer_<特徴量>.pt` と `cnn_<特徴量>.pt` | 動きクラス（かなから自動。「手の動き 5クラス分類/クラスN/かな」のフォルダ構成） |
| 4. 単体認識（静止/動作/統一モデル） | `/video/unit` | すべて | fingerspelling-character の静止SVM・動作Transformer・統一モデル | かな |

- 動画・正解の文字（かな）・右手の骨格は3つの実験で共通。正解を一度入れれば、どの実験でも使われる
- 1. 手型は静止指文字、2. 動作は動作指文字だけが対象。それ以外は「対象外」（一覧の「対象の動画」で絞り込める）
- 手型モデルは学習と同じ32次元特徴量を手が取れたフレームごとに計算し、連続10フレームずつSVMに入れた確率の平均で動画を分類する
  （手が取れたフレームが10未満なら等間隔に選び直して10フレームにする）
- 動作モデルは fingerspelling-motion の recognize_video.py と同じく、動画全体の特徴量を標準化して1回で分類する
- 「表に反映」で書き込む内容
  - 1. 手型：行＝正解の手型クラス（クラス0〜6）に サンプル数・正認識・誤認識・未検出
  - 2. 動作：行＝Transformer / 1D-CNN に Accuracy・Precision・Recall・F1（%。Precision/Recall/F1 はクラスの平均）と件数
  - 4. 単体：行＝静止状態モデル / 動作状態モデル / 統一モデル に サンプル数・正認識・誤認識・未検出

### 使い方（どの実験も同じ）

1. 動画を選ぶと、右手の骨格を取ってその実験のモデルで認識する（結果は保存され、もう一度開いても計算し直さない）
2. 右手が1フレームも取れない動画は **未検出**。自動再生しない（「もう一度再生」で見られる）
3. 動画を見て **正解の文字** をボタンか直接入力で入れる → `data/single_char_labels.csv` に保存され、次回も使われる
4. 認識結果は動画を1回見終わってから表示（正解の入力が結果に引きずられないように。設定で「すぐに表示」にもできる）
5. 正解と比べて自動で判定。おかしければ 正認識／誤認識／未検出／対象外 のボタンで直せる（「自動」で元に戻る）
   - 4. 単体認識で「正認識」を押すと、そのモデルが認識した文字が正解になる（ほかのモデルもその正解で判定し直す）。
     正解を自分で入れるのは、どのモデルも間違えたときだけでよい（手型・動作はクラスしか出さないので正解は変えない）
6. 「📥 表に反映」で、その実験の表に集計を書き込む
7. 「📄 動画ごとの結果をCSVで保存」で、動画ごとの正解・認識結果・判定を書き出す

- **対象外**：その実験で見ない文字。サンプル数に数えない
- **サンプル数** = 正認識 + 誤認識 + 未検出（正解が未入力の動画は数えない。ただし未検出は数える）
- キー操作：Space=もう一度再生、← →=前・次の動画、1〜3=1〜3番目のモデルの判定を自動に戻す
- `/single`（以前の画面）は `/video/unit` に移動する

### 複数のフォルダをまとめる

設定で単体文字フォルダを複数登録できる（人ごと・撮影日ごとのフォルダなど）。

- 一覧の上でフォルダを選ぶと、そのフォルダだけを表示・集計する（「すべてのフォルダ」で合計）
- 集計の下に、フォルダごとの認識率も出る
- 「表に反映」は、登録したすべてのフォルダを合わせた結果を書き込む
- 動画は「フォルダの呼び名/フォルダからの相対パス」で記録する（正解CSV・認識結果とも）。一度付けた呼び名は変えない
- 以前の形式（フォルダ1つ・相対パスのみ）の記録は、最初の起動時に「呼び名/相対パス」に自動で移す
- 動画が見つからない記録は、画面を開いたときと設定を保存したときに、同じ相対パスの動画がある登録フォルダへ自動で付け直す
  （複数のフォルダに同じ相対パスがある場合と、付け直し先にすでに記録がある場合は変えない）

### 設定（画面左下の ⚙）

フォルダとモデルの場所を指定する（`data/single_char_settings.json` に保存。パスが正しいと ✓ が付く）。

| 項目 | 既定値 |
|---|---|
| fingerspelling-character | このアプリのフォルダから上へ4階層まで探す（`fingerspelling-character` か `Fingerspelling-repos/fingerspelling-character`） |
| 単体文字フォルダ（複数可） | fingerspelling-character の2つ上の `Fingerspelling/Video/単語分割/単体文字` |
| 静止・動作・統一モデル | `fingerspelling-character/results/models/` の `svm_H3+O.joblib`、`dynamic_transformer_H3+O+M.pt`、`unified_transformer_S+H3+O+M.pt` |
| 手型モデル | 上へ4階層まで `fingerspelling-handshape/手型モデル` か `手型モデル` を探す。`skeleton_models/` の SVM と scaler |
| 動作モデル | 上へ4階層まで `fingerspelling-motion` か `動作モデル` を探す。`results/models/transformer_base+A.pt`、`cnn_base+A.pt` |
| 手の動き 5クラス分類 | fingerspelling-character の2つ上の `Fingerspelling/Video/transformer訓練/手の動き 5クラス分類` |

### 起動（fingerspelling-character と同じ環境で）

```bash
source ../../Fingerspelling/venv_hand/bin/activate   # mediapipe・torch・scikit-learn が入っている環境
pip install flask
python app.py        # http://127.0.0.1:5002/single
```

OpenCV の `VideoWriter`（fourcc `mp4v`）で書き出した動画は MPEG-4 Part 2 という形式で、ブラウザでは再生できない。
その場合はアプリが自動で H.264 に変換して再生する（`data/single_char_playback/` に保存。元の動画は変えず、認識には元の動画を使う）。
変換には ffmpeg を使うので、入っていなければ `pip install imageio-ffmpeg` を実行する。
iPhone の HEVC 動画は Chrome で再生できないことがあるので、そのときは Safari で開く。

## 初期登録されている実験

1. 手型モデル精度（7クラスSVM）
2. 動作モデル比較（Transformer vs 1D-CNN）
3. 指文字単語分割（3クラス: 静止/動作/遷移）
4. 指文字単語分割（2クラス: 文字区間/遷移区間）
5. 指文字単体認識精度（静止/動作/統一モデル）
6. 骨格保存導入後の比較実験
7. 手話文章中の指文字単語判別

## 起動方法

```bash
pip install flask
python app.py
```

ブラウザで `http://127.0.0.1:5002` を開く。

## 必要ライブラリ
`flask`（単体文字動画の認識には、加えて fingerspelling-character と同じ `mediapipe`・`torch`・`scikit-learn`・`opencv-python`）
