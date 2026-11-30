# -*- coding: utf-8 -*-
"""
cosine_similarities_2022_50lines.py — 2022年のスクリプト(cosine_similarities_BERT_1.6sbert_wsc2022.py)の方法で、
50行ごとのチャンクの類似度ヒートマップを作る

2022年版から変えたのは次の点だけ:
  - number_of_lines を 8 から 50 に
  - ファイルの場所と出力先を引数で指定できるように
  - モデルの版を固定(--revision)し、384トークンを超えるチャンクの数を表示
  - ヒートマップの大きさと目盛りを50行用に。指定した組(辺境者たち-オソーリオ、0始まり)に印
前処理(text_preprocessing、clean_lines)と分け方(divide_text_into_blocks)は2022年版のまま(コメントの
食い違いや '¥s+' もそのまま残している)。空行も1行として数えるが、両テキストの空行は末尾の2行だけなので、
チャンクの区切りは drama_quadrant.py(空行を除いて50行ごと)と同じになる。

  python cosine_similarities_2022_50lines.py --dir <テキストのフォルダ> --out <出力フォルダ>
"""
import argparse, os, re, string, unicodedata
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

filename1 = 'Borderers_1797-99_Cornell.txt'
filename2 = 'Osorio_1797_Princeton.txt'
number_of_lines = 50
targetdataencoding = "utf_8"
text1_label = "The Borderers"
text2_label = "Osorio"
MODEL = "sentence-transformers/all-mpnet-base-v2"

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

#cleaning Denis Rothman p.107
def clean_lines(lines):
    cleaned = list()
    re_print = re.compile('[^%s]' % re.escape(string.printable))
    table = str.maketrans('', '', string.punctuation)
    for line in lines:
        line = text_preprocessing(line)
        line = unicodedata.normalize('NFD', line).encode('ascii', 'ignore')
        line = line.decode('UTF-8')
        line = line.split()
        line = [word.lower() for word in line]
        line = [word.translate(table) for word in line]
        line = [re_print.sub('', w) for w in line]
        line = [word for word in line if word.isalpha()]
        cleaned.append(' '.join(line))
    return cleaned

#splitting a text into texts of specific number of lines
def divide_text_into_blocks(text, number_of_lines=number_of_lines):
    text_blocks = []
    k = text.split('\n')
    temp = []
    n = 0
    for i in k:
        temp.append(i)
        n += 1
        if n == number_of_lines:
            text_blocks.append(' '.join(temp))
            n = 0
            temp = []
    if n != 0:
        text_blocks.append(' '.join(temp))
    return text_blocks


def read_text(filename):
    with open(filename, "r", encoding=targetdataencoding) as f:
        text = f.read().replace("\r", "")
        text_blocks = divide_text_into_blocks(text, number_of_lines)
        text_blocks_cleaned = clean_lines(text_blocks)
    return text, text_blocks, text_blocks_cleaned


# 幕・場の始まるチャンク(2022年版の「for 50」の表は1始まりなので、0始まりに直した)
ACTS_B = [[0, '1.1'], [4, '1.2'], [6, '1.3'], [9, '2.1'], [12, '2.2'], [13, '2.3'], [22, '3.2'], [24, '3.3'],
          [27, '3.4'], [28, '3.5'], [32, '4.1'], [33, '4.2'], [36, '4.3'], [39, '5.1'], [40, '5.2'], [41, '5.3']]
ACTS_O = [[0, '1.1'], [7, '2.1'], [10, '2.2'], [13, '3.1'], [18, '3.2'], [19, '4.1'], [22, '4.2'], [26, '4.3'],
          [28, '5.1'], [30, '5.2']]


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
    ap.add_argument("--revision", default="12e86a3c702fc3c50205a8db88f0ec7c0b6b94a0")
    ap.add_argument("--mark", default="18-27, 43-34, 46-32", help="辺境者たち-オソーリオ(0始まり)")
    ap.add_argument("--vmin", type=float, default=0.5, help="2022年版と同じ 0.5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = SentenceTransformer(MODEL, revision=a.revision)
    print(f"モデル {MODEL} @{a.revision}、上限 {model.max_seq_length} トークン")

    _, blocks1, sentences1 = read_text(os.path.join(a.dir, filename1))
    _, blocks2, sentences2 = read_text(os.path.join(a.dir, filename2))
    for lab, s in ((text1_label, sentences1), (text2_label, sentences2)):
        n = [len(model.tokenizer(x)["input_ids"]) for x in s]
        print(f"{lab}: {len(s)} チャンク、トークン数 中央値 {int(np.median(n))}、最大 {max(n)}、"
              f"上限超え {sum(x > model.max_seq_length for x in n)}")

    emb1 = model.encode(sentences1, show_progress_bar=False)
    emb2 = model.encode(sentences2, show_progress_bar=False)
    sim = cos_sim(emb1, emb2).numpy()                       # 縦 = 辺境者たち、横 = オソーリオ

    marks = [tuple(map(int, re.split(r"\s*[-:x×*]\s*", t))) for t in re.findall(r"\d+\s*[-:x×*]\s*\d+", a.mark)]

    fig, ax = plt.subplots(figsize=(14, 13))
    sns.heatmap(sim, cmap='Blues', vmin=a.vmin, ax=ax, cbar_kws={"label": "cosine similarity"})
    ax.set(xlabel="$" + text2_label + "$ (50-line chunk, 0-based)", ylabel="$" + text1_label + "$ (50-line chunk, 0-based)")
    ax.set_xticks(np.arange(sim.shape[1]) + 0.5); ax.set_xticklabels(range(sim.shape[1]), fontsize=7, rotation=0)
    ax.set_yticks(np.arange(sim.shape[0]) + 0.5); ax.set_yticklabels(range(sim.shape[0]), fontsize=7)
    for k, (b, o) in enumerate(marks, 1):
        ax.add_patch(plt.Rectangle((o, b), 1, 1, fill=False, ec="red", lw=2.2))
        ax.annotate(f"{k}. B{b}xO{o}", (o, b + 0.5), fontsize=9, color="red", fontweight="bold",
                    xytext=(-6, 0), textcoords="offset points", ha="right", va="center")
    ax.set_title("The Borderers x Osorio, 50-line chunks: all-mpnet-base-v2 with the 2022 preprocessing", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "heatmap_2022method_50lines.png"), dpi=150); plt.close(fig)

    pd.DataFrame(sim).to_csv(os.path.join(a.out, "sim_2022method_50lines.csv"), encoding=targetdataencoding)
    flat = pd.Series(sim.ravel())
    rank = flat.rank(ascending=False, method="min").values.reshape(sim.shape).astype(int)
    rows = []
    for k, (b, o) in enumerate(marks, 1):
        rows.append({"組": f"{k}. B{b}×O{o}", "幕・場(B × O)": f"{act_check(ACTS_B, b)} × {act_check(ACTS_O, o)}",
                     "cos": round(float(sim[b, o]), 4), "百分位": round(float((flat < sim[b, o]).mean() + (flat == sim[b, o]).mean() / 2), 3),
                     f"順位/{sim.size}": int(rank[b, o]),
                     f"B内/{sim.shape[1]}": int((sim[b] > sim[b, o]).sum() + 1),
                     f"O内/{sim.shape[0]}": int((sim[:, o] > sim[b, o]).sum() + 1)})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "marked_pairs_2022method_50lines.csv"), index=False, encoding=targetdataencoding)
    print(T.to_string(index=False))
    print(f"類似度の範囲 {sim.min():.3f}〜{sim.max():.3f}")


if __name__ == "__main__":
    main()
