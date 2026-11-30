#!/usr/bin/env python3
"""
compare_three.py — 指定した組が、BERT のみ・GPT のみ・4象限(BERT + GPT)でどう現れるかを比べる

drama_quadrant.py analyze の出力(pairs_1728.csv)を読むだけで、結果のファイルは変えない。
組は『辺境者たち』-『オソーリオ』の順、0始まり。

  python scripts/compare_three.py --run runs/drama [--pairs "18-27, 43-34, 46-32"]

出力(--run の下の figs/)
  three_methods_heatmaps.png  3枚並びのヒートマップ(縦 = 辺境者たち、横 = オソーリオ)
                              左:BERT のみ(コサイン)、中央:GPT のみ(コサイン、5回平均)、
                              右:4象限(BERT + GPT。1728組の中央値で分けた象限を色で示す)
  three_pairs.csv             各組の値と順位
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

QCOL = {"I": "#1baf7a", "II": "#7ea7d8", "III": "#eb6834", "IV": "#e1e0d9"}
QORD = ["I", "II", "III", "IV"]


def parse(text):
    out = []
    for t in re.findall(r"\d+\s*[-:x×*]\s*\d+", text):
        b, a = map(int, re.split(r"\s*[-:x×*]\s*", t))
        out.append((b, a))
    return out


def rank_desc(s):
    return s.rank(ascending=False, method="min").astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/drama")
    ap.add_argument("--pairs", default="18-27, 43-34, 46-32", help="辺境者たち-オソーリオ(0始まり)")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "figs"); os.makedirs(out, exist_ok=True)
    P = pd.read_csv(os.path.join(a.run, "pairs_1728.csv"))
    nA, nB = P.a.max() + 1, P.b.max() + 1                       # a = オソーリオ、b = 辺境者たち
    pairs = parse(a.pairs)
    for b, x in pairs:
        if b >= nB or x >= nA:
            sys.exit(f"組 {b}-{x} が範囲外です(辺境者たち 0〜{nB - 1}、オソーリオ 0〜{nA - 1})")

    # 順位:1728組の中、同じ辺境者たちのチャンクの36組の中、同じオソーリオのチャンクの48組の中(1 = 最も近い)
    for k in ("bert", "gpt"):
        P[f"rank_{k}"] = rank_desc(P[k])
        P[f"rank_{k}_inB"] = P.groupby("b")[k].transform(rank_desc)
        P[f"rank_{k}_inA"] = P.groupby("a")[k].transform(rank_desc)

    rows = []
    for i, (b, x) in enumerate(pairs, 1):
        r = P[(P.b == b) & (P.a == x)].iloc[0]
        rows.append({"no": i, "pair": f"B{b}×O{x}", "borderers_lines": r.b_lines, "osorio_lines": r.a_lines,
                     "bert": round(r.bert, 4), "pct_bert": round(r.pct_bert, 3), "rank_bert_1728": int(r.rank_bert),
                     f"rank_bert_in_B{b}(/{nA})": int(r.rank_bert_inB), f"rank_bert_in_O{x}(/{nB})": int(r.rank_bert_inA),
                     "gpt": round(r.gpt, 4), "pct_gpt": round(r.pct_gpt, 3), "rank_gpt_1728": int(r.rank_gpt),
                     f"rank_gpt_in_B{b}(/{nA})": int(r.rank_gpt_inB), f"rank_gpt_in_O{x}(/{nB})": int(r.rank_gpt_inA),
                     "quadrant": r.quadrant, "n_III(/5)": int(r.n_III), "quadrant_dc": r.quadrant_dc})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "three_pairs.csv"), index=False)

    # 表示用の短い表(列名を揃える)
    show = pd.DataFrame([{
        "組": f"{r['no']}. B{b}×O{x}", "行(B × O)": f"{r['borderers_lines']} × {r['osorio_lines']}",
        "BERT cos": r["bert"], "BERT 百分位": r["pct_bert"], "BERT 順位/1728": r["rank_bert_1728"],
        "BERT B内/36": r[f"rank_bert_in_B{b}(/{nA})"], "BERT O内/48": r[f"rank_bert_in_O{x}(/{nB})"],
        "GPT cos": r["gpt"], "GPT 百分位": r["pct_gpt"], "GPT 順位/1728": r["rank_gpt_1728"],
        "GPT B内/36": r[f"rank_gpt_in_B{b}(/{nA})"], "GPT O内/48": r[f"rank_gpt_in_O{x}(/{nB})"],
        "象限": r["quadrant"], "第III象限の回数": f"{r['n_III(/5)']}/5", "二重中心化の象限": r["quadrant_dc"]}
        for r, (b, x) in zip(rows, pairs)])
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(show.to_string(index=False))

    # ヒートマップ
    S = P.sort_values(["b", "a"])
    grid = lambda col: np.asarray(S[col].to_numpy(dtype=object if S[col].dtype == object or str(S[col].dtype).startswith("str") else float)).reshape(nB, nA)   # 縦 = 辺境者たち、横 = オソーリオ
    ext = (-0.5, nA - 0.5, nB - 0.5, -0.5)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    for ax, k, t in [(axes[0], "bert", "BERT only: cosine of passages (two half-chunk embeddings)"),
                     (axes[1], "gpt", "GPT only: cosine of aspect descriptions (mean of 5 samples)")]:
        Z = grid(k)
        im = ax.imshow(Z, aspect="auto", cmap="viridis", vmin=float(Z.min()), vmax=float(Z.max()), extent=ext)
        fig.colorbar(im, ax=ax, fraction=0.046, label="cosine similarity")
        ax.set_title(t, fontsize=10)
    Q = np.vectorize(QORD.index)(grid("quadrant"))
    axes[2].imshow(Q, aspect="auto", cmap=ListedColormap([QCOL[q] for q in QORD]), vmin=-0.5, vmax=3.5,
                   extent=ext, interpolation="nearest")
    axes[2].set_title("BERT + GPT: quadrants (split at the medians of 1728 pairs)", fontsize=10)
    axes[2].legend(handles=[Patch(color=QCOL["I"], label="I  both high"),
                            Patch(color=QCOL["II"], label="II  BERT high, GPT low"),
                            Patch(color=QCOL["III"], label="III  BERT low, GPT high"),
                            Patch(color=QCOL["IV"], label="IV  both low")],
                   fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in axes:
        ax.set_xlabel("Osorio 50-line chunk (0-based)"); ax.set_ylabel("Borderers 50-line chunk (0-based)")
        for i, (b, x) in enumerate(pairs, 1):
            ax.plot(x, b, marker="o", mfc="none", mec="red", ms=13, mew=2.2)
            ax.annotate(f"{i}", (x, b), fontsize=11, fontweight="bold", color="red",
                        xytext=(-16, -4), textcoords="offset points", ha="right")
    fig.suptitle("Borderers (y) x Osorio (x): where the three pairs appear under each method  "
                 "(red circles: " + ", ".join(f"{i}. B{b}xO{x}" for i, (b, x) in enumerate(pairs, 1)) + ")",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "three_methods_heatmaps.png"), dpi=150); plt.close(fig)
    print("出力:", os.path.join(out, "three_methods_heatmaps.png"), ",", os.path.join(out, "three_pairs.csv"))


if __name__ == "__main__":
    main()
