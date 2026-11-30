#!/usr/bin/env python3
"""
combine_three_axes.py — TF-IDF(語の一致)・BERT 軸(本文の埋め込み)・GPT 軸(読みの記述の埋め込み)を組み合わせる

読むだけ(元の結果のファイルは変えない)。組は『辺境者たち』-『オソーリオ』の順、0始まり。

  python scripts/combine_three_axes.py --run runs/drama --tfidf data/derived/sim_tfidf2022_50lines.csv \
      [--b texts/Borderers_1797-99_Cornell.txt --a texts/Osorio_1797_Princeton.txt] [--mark "18-27, 43-34, 46-32"]

入力
  --run    drama_quadrant.py analyze の出力フォルダ(pairs_1728.csv の bert、gpt、n_III を使う)
  --tfidf  cosine_similarities_tfidf_2022_50lines.py の sim_tfidf2022_50lines.csv(縦 = 辺境者たち48、横 = オソーリオ36)
  --b/--a  (任意)本文。候補の一覧にチャンクの冒頭の行を添える

方法
  1. 三つの軸を、それぞれ1728組の中の百分位に直す(値の水準が違うため)
  2. ハブの補正:各軸の 48 × 36 の行列から行と列の平均を引いた値(二重中心化)も百分位にする
  3. 8つの区画:各軸を中央値(百分位 0.5)で高い(+)・低い(-)に分け、T±B±G± の8区画に振り分ける。
     元の値と二重中心化の値の両方で行う
  4. 候補(和集合):次のどれかを満たす組を集め、満たした条件を reasons に記す
       top1   どれかの軸で1728組の上位1%(--top-pct)
       mutual どれかの軸で、両方のチャンクから見て互いに上位3位以内(--mutual)
       dc     どれかの軸の二重中心化の値で上位1%
  5. 図:三つの軸の百分位を並べたヒートマップと、8区画の図(元の値、二重中心化)
  --basis dc を付けると、三つの軸すべてを最初から二重中心化した値(ハブの効果を除いた値)に置き換えて、
  1〜5 をすべてその値で行う(候補の条件は top1 と mutual。dc は top1 と同じになるので使わない)。
  既定の出力先は <run>/three_axes_dc

出力(--out、既定は <run>/three_axes)
  pairs_three_axes.csv   1728組すべての値・百分位・チャンク内の順位・区画
  octant_counts.csv      区画ごとの組の数(元の値、二重中心化)
  candidates.csv         候補の一覧(区画、満たした条件、値、冒頭の行)
  three_axes_heatmaps.png  三つの軸の百分位(縦 = 辺境者たち、横 = オソーリオ)
  octants_heatmaps.png     8区画(左:元の値、右:二重中心化)
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

AXES = [("tfidf", "T", "TF-IDF"), ("bert", "B", "BERT"), ("gpt", "G", "GPT")]
# 区画の名前(仮)と色。順は T B G の +/-
OCTANTS = {
    "T+B+G+": ("語・話題・状況がすべて近い", "#1baf7a"),
    "T+B+G-": ("語と話題は近いが、状況は違う", "#7ea7d8"),
    "T+B-G+": ("語と状況は近いが、話題は違う", "#b07cc6"),
    "T+B-G-": ("語の反響だけ", "#2a78d6"),
    "T-B+G+": ("話題と状況は近いが、語は違う", "#f2b134"),
    "T-B+G-": ("話題だけ近い", "#a6a49b"),
    "T-B-G+": ("状況だけ近い(語も話題も違う)", "#eb6834"),
    "T-B-G-": ("どれも遠い", "#ecebe6"),
}
OCT_EN = {"T+B+G+": "all three high", "T+B+G-": "words + topic", "T+B-G+": "words + situation",
          "T+B-G-": "words only (verbal echo)", "T-B+G+": "topic + situation", "T-B+G-": "topic only",
          "T-B-G+": "situation only", "T-B-G-": "all low"}
OCT_ORDER = list(OCTANTS)


def pct(x):
    return pd.Series(np.asarray(x, dtype=float)).rank(pct=True).values


def double_center(M):
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def chunk_heads(path):
    if not path:
        return None
    L = [l.rstrip() for l in open(path, encoding="utf-8-sig").read().replace("\r", "").split("\n") if l.strip()]
    return [L[i] for i in range(0, len(L), 50)]


def parse_marks(text):
    return [tuple(map(int, re.split(r"\s*[-:x×*]\s*", t))) for t in re.findall(r"\d+\s*[-:x×*]\s*\d+", text or "")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/drama")
    ap.add_argument("--tfidf", required=True)
    ap.add_argument("--b", help="Borderers_1797-99_Cornell.txt(任意)")
    ap.add_argument("--a", help="Osorio_1797_Princeton.txt(任意)")
    ap.add_argument("--mark", default="18-27, 43-34, 46-32", help="辺境者たち-オソーリオ(0始まり)")
    ap.add_argument("--top-pct", type=float, default=0.01)
    ap.add_argument("--mutual", type=int, default=3)
    ap.add_argument("--basis", choices=["raw", "dc"], default="raw",
                    help="raw = 元の類似度(既定)、dc = 三つの軸すべてをハブの効果を除いた値に置き換えて計算")
    ap.add_argument("--out")
    a = ap.parse_args()
    DC = a.basis == "dc"
    out = a.out or os.path.join(a.run, "three_axes_dc" if DC else "three_axes"); os.makedirs(out, exist_ok=True)

    P = pd.read_csv(os.path.join(a.run, "pairs_1728.csv")).sort_values(["b", "a"]).reset_index(drop=True)
    nB, nA = int(P.b.max()) + 1, int(P.a.max()) + 1             # b = 辺境者たち(縦)、a = オソーリオ(横)
    Tm = pd.read_csv(a.tfidf, index_col=0).values.astype(float)
    if Tm.shape != (nB, nA):
        sys.exit(f"TF-IDF の行列の形 {Tm.shape} が、辺境者たち {nB} × オソーリオ {nA} と合いません")
    D = P[["b", "a", "b_lines", "a_lines"]].copy()
    D["tfidf"] = Tm.ravel()                                      # 行優先 = b, a の順(P と同じ並び)
    D["bert"], D["gpt"] = P.bert.values, P.gpt.values
    D["n_III"] = P.n_III.values if "n_III" in P else np.nan
    D["quadrant_BG"] = P.quadrant.values if "quadrant" in P else ""
    if DC:                                                       # 三つの軸を、ハブの効果を除いた値に置き換える
        for k, _, _ in AXES:
            D[k] = double_center(D[k].values.reshape(nB, nA)).ravel()
        D["quadrant_BG"] = P.quadrant_dc.values if "quadrant_dc" in P else ""

    for k, s, _ in AXES:
        M = D[k].values.reshape(nB, nA)
        D[f"pct_{k}"] = pct(D[k])
        D[f"dc_{k}"] = double_center(M).ravel()
        D[f"pct_dc_{k}"] = pct(D[f"dc_{k}"])
        D[f"rank_{k}"] = D[k].rank(ascending=False, method="min").astype(int)
        D[f"rank_{k}_inB"] = D.groupby("b")[k].rank(ascending=False, method="min").astype(int)   # 辺境者たちの1チャンクに対するオソーリオの中
        D[f"rank_{k}_inA"] = D.groupby("a")[k].rank(ascending=False, method="min").astype(int)   # オソーリオの1チャンクに対する辺境者たちの中
    code = lambda pref: ["".join(f"{s}{'+' if r[f'{pref}{k}'] >= 0.5 else '-'}" for k, s, _ in AXES) for _, r in D.iterrows()]
    D["octant"], D["octant_dc"] = code("pct_"), code("pct_dc_")
    D["octant_name"] = D.octant.map(lambda c: OCTANTS[c][0])
    D["octant_dc_name"] = D.octant_dc.map(lambda c: OCTANTS[c][0])

    # 候補(和集合)
    ntop = max(1, int(round(len(D) * a.top_pct)))
    reasons = [[] for _ in range(len(D))]
    for k, s, _ in AXES:
        for i in np.where(D[f"rank_{k}"] <= ntop)[0]:
            reasons[i].append(f"top1:{s}")
        for i in np.where((D[f"rank_{k}_inB"] <= a.mutual) & (D[f"rank_{k}_inA"] <= a.mutual))[0]:
            reasons[i].append(f"mutual:{s}")
        if not DC:
            for i in np.where(D[f"pct_dc_{k}"].rank(ascending=False, method="min") <= ntop)[0]:
                reasons[i].append(f"dc:{s}")
    D["reasons"] = [" ".join(r) for r in reasons]
    D["pair"] = [f"B{b}×O{x}" for b, x in zip(D.b, D.a)]
    D["marked"] = [(b, x) in set(parse_marks(a.mark)) for b, x in zip(D.b, D.a)]
    hb, ha = chunk_heads(a.b), chunk_heads(a.a)

    cols = ["pair", "b", "a", "b_lines", "a_lines", "octant", "octant_name", "octant_dc", "octant_dc_name", "reasons",
            "pct_tfidf", "pct_bert", "pct_gpt", "pct_dc_tfidf", "pct_dc_bert", "pct_dc_gpt",
            "rank_tfidf", "rank_bert", "rank_gpt", "rank_tfidf_inB", "rank_tfidf_inA", "rank_bert_inB", "rank_bert_inA",
            "rank_gpt_inB", "rank_gpt_inA", "n_III", "quadrant_BG", "tfidf", "bert", "gpt", "marked"]
    D[cols].to_csv(os.path.join(out, "pairs_three_axes.csv"), index=False)

    C = D[(D.reasons != "") | D.marked].copy()
    C["n_reasons"] = C.reasons.str.split().map(len)
    C["axes_hit"] = C.reasons.map(lambda r: "".join(s for _, s, _ in AXES if f":{s}" in r))
    if hb and ha:
        C["B_head"] = [hb[b] for b in C.b]; C["O_head"] = [ha[x] for x in C.a]
    C = C.sort_values(["n_reasons", "pct_tfidf"], ascending=False)
    C[["pair", "b_lines", "a_lines", "octant", "octant_name", "octant_dc", "axes_hit", "reasons", "marked",
       "pct_tfidf", "pct_bert", "pct_gpt", "rank_tfidf", "rank_bert", "rank_gpt", "n_III"]
      + (["B_head", "O_head"] if hb and ha else [])].to_csv(os.path.join(out, "candidates.csv"), index=False)

    cnt = pd.DataFrame({"name": [OCTANTS[o][0] for o in OCT_ORDER],
                        "pairs": [int((D.octant == o).sum()) for o in OCT_ORDER],
                        "pairs_dc": [int((D.octant_dc == o).sum()) for o in OCT_ORDER],
                        "candidates": [int((C.octant == o).sum()) for o in OCT_ORDER]}, index=OCT_ORDER)
    cnt.to_csv(os.path.join(out, "octant_counts.csv"))

    # 表示
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 60):
        print("== 区画ごとの組の数(元の値 / 二重中心化 / 候補)")
        print(cnt.to_string())
        print("== 基準:" + ("三つの軸すべてをハブの効果を除いた値(二重中心化)で計算" if DC else "元の類似度"))
        print(f"\n== 候補 {len(C)} 組(上位1% = {ntop}組、互いに上位{a.mutual}位以内"
              + ("" if DC else "、二重中心化の上位1%") + " のどれか)")
        print("満たした軸の内訳:", C.axes_hit.value_counts().to_dict())
        print("\n== 指定した組")
        M = D[D.marked]
        print(M[["pair", "b_lines", "a_lines", "octant", "octant_name", "octant_dc", "reasons",
                 "pct_tfidf", "pct_bert", "pct_gpt", "rank_tfidf", "rank_bert", "rank_gpt"]].to_string(index=False))
        print("\n== 候補の上位20(満たした条件の多い順)")
        print(C.head(20)[["pair", "b_lines", "a_lines", "octant", "axes_hit", "reasons",
                          "pct_tfidf", "pct_bert", "pct_gpt"]].to_string(index=False))

    # 図
    marks = parse_marks(a.mark)
    ext = (-0.5, nA - 0.5, nB - 0.5, -0.5)

    def mark(ax):
        for i, (b, x) in enumerate(marks, 1):
            ax.plot(x, b, marker="o", mfc="none", mec="red", ms=12, mew=2)
            ax.annotate(str(i), (x, b), fontsize=10, fontweight="bold", color="red", xytext=(-12, -4),
                        textcoords="offset points", ha="right")
        ax.set_xlabel("Osorio 50-line chunk (0-based)"); ax.set_ylabel("Borderers 50-line chunk (0-based)")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.3))
    for ax, (k, s, name) in zip(axes, AXES):
        im = ax.imshow(D[f"pct_{k}"].values.reshape(nB, nA), aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=ext)
        fig.colorbar(im, ax=ax, fraction=0.046, label="percentile among 1728 pairs")
        ax.set_title(f"{name} ({s})", fontsize=11); mark(ax)
    fig.suptitle("Borderers (y) x Osorio (x): three axes as percentiles" + (" of hub-corrected (double-centred) values" if DC else "")
                 + "  (red circles: "
                 + ", ".join(f"{i}. B{b}xO{x}" for i, (b, x) in enumerate(marks, 1)) + ")", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "three_axes_heatmaps.png"), dpi=150); plt.close(fig)

    cmap = ListedColormap([OCTANTS[o][1] for o in OCT_ORDER])
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for ax, col, t in [(axes[0], "octant", "8 octants (" + ("hub-corrected values" if DC else "raw values") + ", split at the medians)"),
                       (axes[1], "octant_dc", "8 octants (double-centred: hub effects removed)")]:
        Z = D[col].map(OCT_ORDER.index).values.reshape(nB, nA)
        ax.imshow(Z, aspect="auto", cmap=cmap, vmin=-0.5, vmax=7.5, extent=ext, interpolation="nearest")
        ax.set_title(t, fontsize=11); mark(ax)
    axes[1].legend(handles=[Patch(color=OCTANTS[o][1], label=f"{o}  {OCT_EN[o]}") for o in OCT_ORDER],
                   fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Borderers (y) x Osorio (x): T = TF-IDF, B = BERT, G = GPT;  + = above the median", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "octants_heatmaps.png"), dpi=150); plt.close(fig)
    print("\n出力:", out, "(pairs_three_axes.csv, octant_counts.csv, candidates.csv, three_axes_heatmaps.png, octants_heatmaps.png)")


if __name__ == "__main__":
    main()
