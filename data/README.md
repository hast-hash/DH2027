# data/

このフォルダには、リポジトリに含めない入力を各自で置く(`.gitignore` で除外している)。

| ファイル | 内容 | 入手先 |
| --- | --- | --- |
| `STSdataset_KublaPL_3_936.csv` | KublaPL の評価データ(936組。列 Column1・textA・textB・valueA・valueB・kublall・PLll など) | https://github.com/hast-hash/English-Poetry-Dataset の STSdataset_KublaPL_3.csv をこの名前で置く |
| `influenceFTv3.csv` | influenceFTv3(列 sentence1・sentence2・label・group_s1) | 作成者の手元のデータ(このリポジトリには含めない) |
| `osorio_borderers_criteria.csv` | (任意)drama_quadrant.py の --criteria に渡す対応表 | 各自で作成 |

## 含めているもの

- `derived/sim_tfidf2022_50lines.csv` — `scripts/cosine_similarities_tfidf_2022_50lines.py` の出力。
  『辺境者たち』(縦48)×『オソーリオ』(横36)の50行ごとのチャンクの TF-IDF コサイン類似度で、数値だけを含み本文は含まない。
  `scripts/rule_drama.py` と `scripts/combine_three_axes.py` の `--tfidf` に渡す(scikit-learn・nltk の無い環境でも使えるように同梱)。

## 本文(texts/)

『オソーリオ』と『辺境者たち』の本文は、校訂版(Princeton の Collected Works、Cornell Wordsworth)から作ったもので
著作権のある編集を含むため、リポジトリには含めない。リポジトリの最上位に `texts/` を作って各自で置く
(ファイル名 `Osorio_1797_Princeton.txt`、`Borderers_1797-99_Cornell.txt`、UTF-8、1行 = 詩の1行)。
