# -*- coding: utf-8 -*-
"""
cosine_similarities_tfidf_2022_50lines.py — 2022年のスクリプト(cosine_similarities_1.5tfidf_wsc2022.py)の
TF-IDF の方法で、50行ごとのチャンクの類似度ヒートマップと、指定した組の値・共通語を出す

2022年版から変えたのは次の点だけ:
  - ファイルの場所と出力先を引数で指定できるように
  - get_feature_names() を get_feature_names_out() に(scikit-learn 1.2 以降で必要)
  - 指定した組(辺境者たち-オソーリオ、0始まり)に印を付け、順位と共通語(2022年版の scanterm と同じ判定)を出す
前処理(text_preprocessing、ステミング)、分け方、TfidfVectorizer の設定(smooth_idf=False、
stop_words='english'、両作品のチャンクを合わせて学習)は2022年版のまま。

  python cosine_similarities_tfidf_2022_50lines.py --dir <テキストのフォルダ> --out <出力フォルダ>
"""
import argparse, os, re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

filename1 = 'Borderers_1797-99_Cornell.txt'
filename2 = 'Osorio_1797_Princeton.txt'
number_of_lines = 50
targetdataencoding = "utf_8"
porter = PorterStemmer()
text1_label = "The Borderers"
text2_label = "Osorio"

#preprocessing
def text_preprocessing(text):
    pattern_change = [[' tis ',' it is '],
                      [' twas ', ' it was '],
                      [' twill ', ' it will '],
                      [' \'tis ',' it is '],
                      [' \'twas ', ' it was '],
                      [' \'twill ', ' it will '],
                      [' was ', ' is '],
                      [' were ', ' is '],
                      [' tho\' ', ' though '],
                      [' thro\' ', ' through '],
                      [' i\'th\'', ' in the'],
                      ['says\'t', 'say\'st'],
                      ['twere', 'it were'],
                      ['twon\'t', 'it will not'],
                      ['twould', 'it would'],
                      ['can\'t', 'can not'],
                      ['don\'t', 'do not'],
                      [' it\'s ', ' it is '],
                      [' that\'s ', ' that is '],
                      [' there\'s ', ' there is '],
                      [' there\'re ', ' there are '],
                      [' \'til ', ' till '],
                      [' i\'d ', ' I would '],
                      [' you\'d ', ' you would '],
                      [' shou\'d ', ' should '],
                      [' try\'d ', ' tried '],
                      [' o\'er', ' over'],
                      ['e\'er ', 'ever '],
                      [' ne\'er', ' never '],
                      [' heav\'n', ' heaven'],
                      ['\'ring ', 'ering '],
                      ['\'ning ', 'ening '],
                      ['\'ve ', ' have '],
                      [' murd\'rer', ' murderer'],
                      ['\'re ', ' are '],
                      [' \'he ', ' the '],
                      ['\'ee ', ' thee '],
                      [' \'mid ', ' amid '],
                      [' \'twixt ', ' betwixt '],
                      [' \'tendence ', ' atendence '],
                      ['\'t ', ' it '],
                      ['\'d ', 'ed ']]
    pattern_cut = ['ll', 'st', 'er', 'has', 'did', 'hath', 
                   'art', 'hast', 'dost', 've']
#   pattern_keep = his, this, thy    
    text = text.lower()
    #dashs are cut, i.e. double ephiset would be one single word 
    text = text.replace('-','')
#    text = re.sub(r'¥W',' ', text)
    text = re.sub(r'[\[\]\,\.\:\;\?\!\“\”\(\)]',' ', text)
    for i in pattern_change:
        text = re.sub(i[0], i[1], text)
#    text = text.replace('\n','')
    text = re.sub(r'¥s+',' ', text)
    text = re.sub(r'\'',' ', text)
    for i in pattern_cut:
        text = re.sub(" "+i+" ", ' ', text)
    return text

def text_preprocessing_stemming(text):
    tokenized_text = word_tokenize(text)
    porter_text = [porter.stem(word) for word in tokenized_text]
    text = ' '.join(porter_text)
    return text

#splitting a text into texts of specific number of lines
def divide_text_into_blocks(text, number_of_lines=number_of_lines):
    doc = []
    k = text.split('\n')
    temp = []
    n = 0
    for i in k:
        temp.append(i)
        n += 1
        if n == number_of_lines:
            doc.append(' '.join(temp))
            n = 0
            temp = []
    if n != 0:
        doc.append(' '.join(temp))
    return doc


def read_text(filename):
    with open(filename, "r", encoding=targetdataencoding) as f:
        text = f.read().replace("\r", "")
        text_orig = divide_text_into_blocks(text, number_of_lines)
        text_preprocessed = []
        for i in text_orig:
            i = text_preprocessing(i)
            i = text_preprocessing_stemming(i)
            text_preprocessed.append(i)
    return text, text_orig, text_preprocessed


def get_tfidf(alltexts):
    nptexts = np.array(alltexts)
#    vectorizer = TfidfVectorizer(norm=None, smooth_idf=False)
#    vectorizer = TfidfVectorizer(smooth_idf=False)
#    vectorizer = TfidfVectorizer(smooth_idf=False, ngram_range=(1,2))
    vectorizer = TfidfVectorizer(smooth_idf=False, stop_words='english')
#    vectorizer = TfidfVectorizer(smooth_idf=False, stop_words='english',
#                                 ngram_range=(1,2))
    vecs = vectorizer.fit_transform(nptexts)
    #tfidf
    tfidfs = vecs.toarray()
    terms = vectorizer.get_feature_names_out()  # 2022年版の get_feature_names() は scikit-learn 1.2 で廃止
    return tfidfs, terms


# 2022年版の「for 50」の表(0始まり)
Table_text1 = [[0, '1.1.'], [5, '1.2.'], [6, '1.3.'], [10, '2.1.'], [13, '2.2.'], [14, '2.3.'], [22, '3.2.'],
               [25, '3.3.'], [28, '3.4.'], [29, '3.5.'], [32, '4.1.'], [33, '4.2.'], [37, '4.3.'], [39, '5.1.'],
               [40, '5.2.'], [42, '5.3.']]
Table_text2 = [[0, '1.1.'], [7, '2.1.'], [10, '2.2.'], [14, '3.1.'], [19, '3.2.'], [20, '4.1.'], [23, '4.2.'],
               [26, '4.3.'], [28, '5.1.'], [30, '5.2.']]


def act_check(table, value):
    act = ''
    for i in table:
        if value >= i[0]:
            act = i[1]
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--out", default=".")
    ap.add_argument("--mark", default="18-27, 43-34, 46-32", help="辺境者たち-オソーリオ(0始まり)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    _, orig1, text1 = read_text(os.path.join(a.dir, filename1))
    _, orig2, text2 = read_text(os.path.join(a.dir, filename2))
    blocks1 = len(text1)
    tfidfs, terms = get_tfidf(text1 + text2)
    sim = cosine_similarity(tfidfs[:blocks1], tfidfs[blocks1:])        # 縦 = 辺境者たち、横 = オソーリオ
    print(f"{text1_label}: {blocks1} チャンク、{text2_label}: {len(text2)} チャンク、語彙 {len(terms)}")

    marks = [tuple(map(int, re.split(r"\s*[-:x×*]\s*", t))) for t in re.findall(r"\d+\s*[-:x×*]\s*\d+", a.mark)]

    fig, ax = plt.subplots(figsize=(14, 13))
    sns.heatmap(sim, cmap='Blues', linewidths=0.5, ax=ax, cbar_kws={"label": "cosine similarity (TF-IDF)"})
    ax.set(xlabel="$" + text2_label + "$ (50-line chunk, 0-based)", ylabel="$" + text1_label + "$ (50-line chunk, 0-based)")
    ax.set_xticks(np.arange(sim.shape[1]) + 0.5); ax.set_xticklabels(range(sim.shape[1]), fontsize=7, rotation=0)
    ax.set_yticks(np.arange(sim.shape[0]) + 0.5); ax.set_yticklabels(range(sim.shape[0]), fontsize=7)
    for k, (b, o) in enumerate(marks, 1):
        ax.add_patch(plt.Rectangle((o, b), 1, 1, fill=False, ec="red", lw=2.2))
        ax.annotate(f"{k}. B{b}xO{o}", (o, b + 0.5), fontsize=9, color="red", fontweight="bold",
                    xytext=(-6, 0), textcoords="offset points", ha="right", va="center")
    ax.set_title("The Borderers x Osorio, 50-line chunks: TF-IDF with the 2022 preprocessing", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "heatmap_tfidf2022_50lines.png"), dpi=150); plt.close(fig)
    pd.DataFrame(sim).to_csv(os.path.join(a.out, "sim_tfidf2022_50lines.csv"), encoding=targetdataencoding)

    flat = pd.Series(sim.ravel())
    rank = flat.rank(ascending=False, method="min").values.reshape(sim.shape).astype(int)
    rows = []
    for k, (b, o) in enumerate(marks, 1):
        v1, v2 = tfidfs[b], tfidfs[blocks1 + o]
        shared = [(terms[i], v1[i] * v2[i]) for i in np.where((v1 * v2) > 0)[0]]   # 2022年版の scanterm と同じ判定
        shared.sort(key=lambda t: -t[1])
        rows.append({"組": f"{k}. B{b}×O{o}", "幕・場(B × O)": f"{act_check(Table_text1, b)} × {act_check(Table_text2, o)}",
                     "cos": round(float(sim[b, o]), 4), "百分位": round(float((flat < sim[b, o]).mean() + (flat == sim[b, o]).mean() / 2), 3),
                     f"順位/{sim.size}": int(rank[b, o]),
                     f"B内/{sim.shape[1]}": int((sim[b] > sim[b, o]).sum() + 1),
                     f"O内/{sim.shape[0]}": int((sim[:, o] > sim[b, o]).sum() + 1),
                     "共通語の数": len(shared),
                     "共通語(寄与の大きい順、上位15)": " ".join(t for t, _ in shared[:15])})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "marked_pairs_tfidf2022_50lines.csv"), index=False, encoding=targetdataencoding)
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(T.to_string(index=False))
    i = np.unravel_index(sim.argmax(), sim.shape)
    print(f"類似度の範囲 {sim.min():.3f}〜{sim.max():.3f}、最大 B{i[0]}×O{i[1]}")
    print("平均の高い辺境者たち:", list(np.argsort(-sim.mean(1))[:5]), " オソーリオ:", list(np.argsort(-sim.mean(0))[:5]))


if __name__ == "__main__":
    main()
