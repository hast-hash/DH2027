# 英詩・劇の影響分析のプログラム

BERT 軸(SBERT による本文の埋め込み)、GPT 軸(gpt-oss が書いた4観点の記述の埋め込み)、語の軸(TF-IDF・文字 n-gram・まれな語)を組み合わせて、文学テクストどうしの影響を調べるプログラム。

- 詩:コールリッジ「クブラ・カーン」×ミルトン『失楽園』第4巻(評価データ KublaPL)
- 劇:ワーズワス『辺境者たち』×コールリッジ『オソーリオ』(50行ごとのチャンク、1728組)

採用した影響の得点:

```
影響の得点 = min(G, max(B, T, C, R))     (= G AND (B OR T OR C OR R))
  G = GPT 軸(gpt-oss の4観点の記述の近さ、複数回の生成の平均)
  B = BERT 軸(SBERT ベース paraphrase-mpnet-base-v2 @6cc9279c、学習なし)
  T = TF-IDF(2022年の方法)、C = 文字 n-gram、R = まれな語の一致(P = R + 固有名詞の綴りの近さ)
```

各指標は比べる組の中の百分位に直してから計算する。

## フォルダの構成

```
scripts/                 解析のスクリプト(互いに読み込むので、すべて同じフォルダに置く)
ref_corpus_tools/        参照コーパス(17〜18世紀の英詩)を取得・整形するスクリプト
data/                    入力を各自で置く場所(data/README.md を参照)。数値だけの派生データを1つ同梱
95_confidence_intervals/ KublaPL での検証の95%信頼区間(補足資料。下の「検証の95%信頼区間」)
LICENSES/                第三者のコードのライセンス本文
THIRD_PARTY_NOTICES.md   第三者のコードの表示
```

リポジトリに含めないもの(`.gitignore` で除外):

- 『オソーリオ』『辺境者たち』の本文(校訂版に基づくため著作権のある編集を含む)→ 各自で `texts/` に置く
- 評価データ(KublaPL、influenceFTv3)→ `data/` に置く
- 生成・分析の結果(`runs/`)。**本文や本文の冒頭の行を含むファイルがある**(下の「公開しないもの」)
- 参照コーパスの本文(`ref_corpus_tools` で作り直せる)、学習済みモデル

## スクリプト

### 共通・詩(KublaPL)

| ファイル | 役割 |
| --- | --- |
| `gpt_aspect_influence.py` | GPT の4観点の記述の生成(generate)と、BERT 軸 × GPT 軸の4象限の分析(analyze)。ほかのスクリプトが関数を読み込む |
| `persona_reading.py` | 6つの読者像による記述と、読みの幅・生成の揺れ(揺れの3回は GPT 軸の平均にも使う) |
| `visualize_influence.py` | 4象限、一節ごとの4象限、影響度ごとの平均百分位などの図 |
| `combine_kublapl.py` | T・C・R・P・B・G の計算と、組み合わせの探索(交差検証つき)。`axes_936.csv` を出す |
| `rule_g_and_any.py` | 学習しない規則(採用した G AND (B OR T OR C OR R) を含む)の評価。`axes_936.csv` を読む |
| `validate_kublapl.py` | 付録2の検証の表。SBERT のみ・LLM のみ・TF-IDF のみ・採用した得点を、P@k・R@k・MRR・nDCG@10・AUC で比べる(95%信頼区間つき)。`axes_936.csv` を読み、`validation_metrics.csv` と `appendix_table.md` を出す |
| `porter_stem.py` | NLTK の Porter ステマーを同梱したもの(nltk の無い環境用。Apache 2.0) |
| `safety.py` | 公開用に加えた安全のための関数(Ollama の URL の確認、HTML に埋め込む JSON の処理、Chart.js のタグ) |

### 劇(『辺境者たち』×『オソーリオ』)

組は辺境者たち-オソーリオの順、チャンクは0始まり(50行ごと)。CSV の列名は a = オソーリオ、b = 辺境者たち。

| スクリプト | 役割 | 読むもの | 主な出力 |
|---|---|---|---|
| `drama_quadrant.py` | generate:gpt-oss の4観点の記述(t0 と s1〜s5 の6回、作品の特定)。analyze:BERT 軸・GPT 軸・4象限・ハブ・HTML | 2つのテキスト | `pairs_1728.csv`、`summary.json`、`reading_list.csv`、図、`drama_quadrants.html` |
| `compare_three.py` | 指定した組を BERT のみ・GPT のみ・4象限で比べる | `pairs_1728.csv` | `figs/three_methods_heatmaps.png`、`figs/three_pairs.csv` |
| `cosine_similarities_2022_50lines.py` | 2022年の方法(all-mpnet-base-v2、2022年の前処理)で50行ごとの類似度 | 2つのテキスト | `heatmap_2022method_50lines.png`、`sim_2022method_50lines.csv` |
| `cosine_similarities_tfidf_2022_50lines.py` | 2022年の TF-IDF の方法で50行ごとの類似度と共通語 | 2つのテキスト | `heatmap_tfidf2022_50lines.png`、`sim_tfidf2022_50lines.csv` |
| `combine_three_axes.py` | TF-IDF・BERT・GPT の8区画と候補(`--basis dc` でハブの補正後) | `pairs_1728.csv`、TF-IDF の csv | `three_axes/`、`three_axes_dc/` |
| `rule_drama.py` | G・B・T・R・C(`--lex P` で P)の学習しない規則を1728組に当てる。スクリプト内の「主の規則」は R OR (G AND (B OR T OR C)) | `pairs_1728.csv`、TF-IDF の csv、参照コーパス | `rule_drama_df02/`(`rule_pairs.csv` ほか) |
| `rule_inner.py` | R を内側に置いた規則 G AND (B OR T OR C OR R) を読む | `rule_pairs.csv` | `inner_top_raw.csv`、`inner_top_dc.csv` |
| `influence_score.py` | 採用した影響の得点 min(G, max(B, T, C, R)) の表と図(`--basis dc/raw`、`--mark`、`--title-prefix`) | `rule_pairs.csv` | `influence_score/` |

`data/derived/sim_tfidf2022_50lines.csv` は `cosine_similarities_tfidf_2022_50lines.py` の出力(縦 = 辺境者たち48、横 = オソーリオ36、数値のみ)。

## 準備

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

- 基本:numpy、pandas、scipy、sentence-transformers、matplotlib(`requirements.txt`)。
  ここまでの環境では nltk と scikit-learn は不要(`combine_kublapl.py` が `porter_stem.py` と同梱の停止語を使う)
- 2022年の方法の2つのスクリプト(`cosine_similarities_*_2022_50lines.py`)だけは nltk・scikit-learn・seaborn が必要
  (`requirements-2022.txt`)。TF-IDF の方は nltk の `punkt` のデータも要る
- GPT の記述の生成には Ollama(gpt-oss:120b)が必要。URL は `--ollama-url` か環境変数 `OLLAMA_URL` で指定する
  (既定 `http://ollama:11434`。Docker の同じネットワークの Ollama を想定)
- まれな語(R、P)には参照コーパスが必要。インターネットにつながる環境で作る(beautifulsoup4 が必要、`requirements-corpus.txt`):

```
pip install -r requirements-corpus.txt
cd ref_corpus_tools
REF_CORPUS_UA="influence-ref-corpus/1.0 (mailto:you@example.org)" python fetch.py
python build.py
mv ref_corpus ../ref_corpus
cd ..
```

  取得は Project Gutenberg のミラー(mirrors.xmission.com)と Wikisource に限り、https だけを使う。
  User-Agent には連絡先を含めることを推奨する。

## 実行の順序

以下はリポジトリの最上位で実行する例。入力は `data/` と `texts/` に、結果は `runs/` に置く。

### 詩(KublaPL)

```
python scripts/gpt_aspect_influence.py generate --kubla data/STSdataset_KublaPL_3_936.csv \
  --ftv3 data/influenceFTv3.csv --out runs/gpt_aspect --ollama-url http://ollama:11434
python scripts/persona_reading.py generate --kubla data/STSdataset_KublaPL_3_936.csv --out runs/persona \
  --ollama-url http://ollama:11434
python scripts/gpt_aspect_influence.py analyze --kubla data/STSdataset_KublaPL_3_936.csv \
  --ftv3 data/influenceFTv3.csv --out runs/gpt_aspect
python scripts/persona_reading.py analyze --kubla data/STSdataset_KublaPL_3_936.csv --out runs/persona \
  --baseline runs/gpt_aspect/aspects.jsonl
python scripts/combine_kublapl.py --kubla data/STSdataset_KublaPL_3_936.csv \
  --aspects runs/gpt_aspect/aspects.jsonl --persona runs/persona/persona_aspects.jsonl \
  --ref-corpus ref_corpus --rare-max-df 0.02 --out runs/combine_kublapl_df02
python scripts/rule_g_and_any.py --kubla data/STSdataset_KublaPL_3_936.csv \
  --axes runs/combine_kublapl_df02/axes_936.csv --lex P --out runs/rule_g_and_any_df02_P
python scripts/visualize_influence.py --run runs/gpt_aspect --persona runs/persona --passages 14 11 18
python scripts/validate_kublapl.py --kubla data/STSdataset_KublaPL_3_936.csv \
  --axes runs/combine_kublapl_df02/axes_936.csv --out runs/validate_kublapl
python 95_confidence_intervals/plot_validation_ci.py runs/validate_kublapl/validation_metrics.csv \
  --out 95_confidence_intervals
```

### 劇(『辺境者たち』×『オソーリオ』)

```
python scripts/drama_quadrant.py generate --a texts/Osorio_1797_Princeton.txt \
  --b texts/Borderers_1797-99_Cornell.txt --out runs/drama --ollama-url http://ollama:11434
python scripts/drama_quadrant.py analyze --a texts/Osorio_1797_Princeton.txt \
  --b texts/Borderers_1797-99_Cornell.txt --out runs/drama
python scripts/compare_three.py --run runs/drama
python scripts/combine_three_axes.py --run runs/drama --tfidf data/derived/sim_tfidf2022_50lines.csv
python scripts/rule_drama.py --run runs/drama --tfidf data/derived/sim_tfidf2022_50lines.csv \
  --b texts/Borderers_1797-99_Cornell.txt --a texts/Osorio_1797_Princeton.txt --ref ref_corpus
python scripts/rule_inner.py --dir runs/drama/rule_drama_df02
python scripts/influence_score.py --dir runs/drama/rule_drama_df02 \
  --mark "18-27, 43-34, 46-32" --title-prefix "Figure 2:"
```

2022年の方法のスクリプトは、テキストのフォルダを `--dir` で渡す(ファイル名は固定):

```
python scripts/cosine_similarities_tfidf_2022_50lines.py --dir texts --out runs/drama_2022
python scripts/cosine_similarities_2022_50lines.py --dir texts --out runs/drama_2022
```

Docker のコンテナで実行するときは、各コマンドの前に `docker exec <コンテナ名>` を付け、パスをコンテナ内のものに読み替える。

## 検証の95%信頼区間(補足資料)

付録2(KublaPL での検証)の注で示した補足資料。`95_confidence_intervals/` に置く。

| ファイル | 内容 |
| --- | --- |
| [`validation_ci.pdf`](95_confidence_intervals/validation_ci.pdf)・`validation_ci.png` | 指標ごとの値と95%信頼区間の図(素の百分位とハブの補正後) |
| `validation_ci_table.md` | 全指標の「値 [下限, 上限]」の表と注 |
| `validation_metrics.csv` | `validate_kublapl.py` の出力(数値のみ) |
| `plot_validation_ci.py` | 上の CSV から表と図を作り直すスクリプト |

図:<https://github.com/hast-hash/DH2027/blob/main/95_confidence_intervals/validation_ci.pdf>

- 対象:「クブラ・カーン」×『失楽園』第4巻の684組(問い18 × 候補38)。関連 = 人が付けた影響度 3 以上(123組)、
  関連なし = 影響度 2
- P@1・P@3・P@5・R@5・R@10・MRR・nDCG@10 は、関連する組を1つ以上持つ14の問いの平均。区間は問いを
  ブートストラップした百分位区間(2000回、seed 0)
- AUC(影響度 3 以上 対 2)と Spearman の順位相関(影響度との)は684組全体で計算し、区間は付けていない
- 問いが14しかないため区間は広く、多くの指標で手法どうしの区間が重なる

## 注意

- KublaPL 専用の部分がある:列 Column1・textA・textB・valueA・PLll を前提にし、`persona_reading.py` の zone14 は
  KublaPL の第14の一節の範囲分け。別のテクストでは手直しが要る
- まれな語の基準(2%)と固有名詞の閾値(0.35)は、KublaPL の結果を見た後で決めた値
- 初期のパイロット用の `influence_bert_gpt.py` は、影響度を判定できない v1 の BERT と、水増しされる influenceFTv1 の
  test を使っていたため含めていない
- `gpt_aspect_influence.py` が書き出す予測の形式は `eval_kublapl.py` 用だが、`eval_kublapl.py` はこのリポジトリに含めない

## 公開しないもの(著作権)

次の出力には本文やその一部が入るので、`runs/` ごと公開しないこと(`.gitignore` で除外している):

- `drama_quadrant.py`:`drama_quadrants.html`(各チャンクの本文全体)、`reading_list.csv`(各チャンクの冒頭4行)
- `combine_three_axes.py`(`--a`/`--b` を渡したとき):`candidates.csv` の冒頭の行
- `gpt_aspect_influence.py` / `persona_reading.py`:`aspects.jsonl`・`probe.jsonl`・`persona_aspects.jsonl`(本文)、
  `level3_reading.csv`、`kublapl_684_scores.csv`、`breadth_by_passage.csv`
- `visualize_influence.py`:`influence_quadrants.html`、`passage_<k>.png`(一節の冒頭)

公開の前に、次で追跡されているファイルを確かめる:

```
git ls-files
git status --ignored
```

## セキュリティ

- 生成した HTML は、本文や生成した記述を `<script>` に埋め込む前に `<`・`>`・`&` を逃がし、
  Content-Security-Policy を付け、Chart.js 4.4.1(MIT)を cdnjs から改ざん検知のハッシュ(SRI)付きで読み込む
- Ollama の URL は http / https だけを受け付ける。ローカル以外のホストへ http で送るときは警告を出す
  (本文が暗号化されずに送られるため。外部のサーバーには https を使う)。記録には利用者名・パスワードを除いた URL を残す
- 参照コーパスの取得は、許可した2つのホストへの https に限り(リダイレクト先も https)、大きさに上限を設けている
- モデルは版(revision)を固定して読み込み、`trust_remote_code` は使わない
- API キーやパスワードは使わない。`.env` などはコミットしない(`.gitignore` で除外)

## ライセンス

- このリポジトリのコードのライセンスは未定(公開前に `LICENSE` を追加する)
- `scripts/porter_stem.py` は NLTK(Apache License 2.0)のコードを元にしている。`THIRD_PARTY_NOTICES.md` と
  `LICENSES/Apache-2.0.txt` を参照
- 生成した図の HTML は Chart.js 4.4.1(MIT)を cdnjs から読み込む(リポジトリには含めない)
