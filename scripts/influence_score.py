#!/usr/bin/env python3
"""
influence_score.py — 採用した影響の得点 = min(G, max(B, T, C, R)) を1728組に当てる

rule_drama.py の rule_pairs.csv(各軸の百分位)を読むだけ。書き込むのは --out の下だけ。
各軸は1728組の中の百分位。元の値(R が0の組は百分位0)と、ハブの補正(二重中心化)後の値の両方で計算する。
組は『辺境者たち』-『オソーリオ』の順、0始まり。

  python scripts/influence_score.py --dir runs/drama/rule_drama_df02 [--basis dc|raw] [--top 30] [--mark "18-27, 43-34, 46-32"] [--title-prefix "Figure 2:"]

出力(--out、既定 <dir>/influence_score)
  influence_score_1728.csv   全組の得点・順位(元の値、補正後)、各軸の百分位、OR を決めた軸、得点を決めた側、共有したまれな語
  influence_top.csv          補正後・元の値それぞれの上位 --top 組(両方に入ったかの印つき)
  influence_score_heatmap_dc.png(または _raw.png)  得点のヒートマップ1枚(縦 = 辺境者たち、横 = オソーリオ)。
                             --basis で値を選ぶ(既定 dc = ハブの補正あり、raw = 補正なし)。上位10組に赤い丸と番号、
                             --mark で指定した組に青い四角と組の名前・順位(指定しなければ印は付けない)
"""
import argparse, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AX = ["B", "T", "C", "R"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs/drama/rule_drama_df02")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--basis", choices=["dc", "raw"], default="dc",
                    help="図に使う値:dc = ハブの補正あり(既定)、raw = 補正なし")
    ap.add_argument("--title-prefix", default="", help='図のタイトルの冒頭に入れる文字(例:"Figure 2:")')
    ap.add_argument("--mark", default="", help="図に示す組(辺境者たち-オソーリオ、0始まり、カンマ区切り)。既定は無し")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.dir, "influence_score"); os.makedirs(out, exist_ok=True)
    D = pd.read_csv(os.path.join(a.dir, "rule_pairs.csv"))
    D["b"] = D.pair.str.extract(r"B(\d+)")[0].astype(int); D["a"] = D.pair.str.extract(r"O(\d+)")[0].astype(int)
    D = D.sort_values(["b", "a"]).reset_index(drop=True)
    nB, nA = D.b.max() + 1, D.a.max() + 1

    for basis, pre in (("raw", "pct_"), ("dc", "pct_dc_")):
        G = D[f"{pre}G"].values
        O = D[[f"{pre}{k}" for k in AX]].values
        D[f"score_{basis}"] = np.minimum(G, O.max(1))
        D[f"rank_{basis}"] = D[f"score_{basis}"].rank(ascending=False, method="min").astype(int)
        D[f"or_axis_{basis}"] = np.array(AX)[O.argmax(1)]
        D[f"limit_{basis}"] = np.where(G <= O.max(1), "G", "本文")
    keep = ["pair", "b", "a", "b_lines", "a_lines", "score_dc", "rank_dc", "or_axis_dc", "limit_dc",
            "score_raw", "rank_raw", "or_axis_raw", "limit_raw"] \
        + [f"pct_dc_{k}" for k in "GBTCR"] + [f"pct_{k}" for k in "GBTCR"] + ["rare_shared"]
    D[keep].sort_values("rank_dc").to_csv(os.path.join(out, "influence_score_1728.csv"), index=False)

    td, tr = set(D.nsmallest(a.top, "rank_dc").pair), set(D.nsmallest(a.top, "rank_raw").pair)
    T = pd.concat([D.nsmallest(a.top, "rank_dc").assign(list="補正後"), D.nsmallest(a.top, "rank_raw").assign(list="元の値")])
    T["両方の上位"] = T.pair.isin(td & tr)
    T[["list", "pair", "b_lines", "a_lines", "rank_dc", "rank_raw", "score_dc", "score_raw", "or_axis_dc", "or_axis_raw",
       "両方の上位", "rare_shared"]].to_csv(os.path.join(out, "influence_top.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
    for basis, name in (("dc", "ハブの補正後"), ("raw", "元の値")):
        t = D.nsmallest(20, f"rank_{basis}")
        pre = "pct_dc_" if basis == "dc" else "pct_"
        print(f"\n== 影響の得点 min(G, max(B, T, C, R)) の上位20({name})")
        print(pd.DataFrame({"順位": t[f"rank_{basis}"], "組": t.pair, "行(B × O)": t.b_lines + " × " + t.a_lines,
                            "得点": t[f"score_{basis}"].round(3), **{k: t[f"{pre}{k}"].round(2) for k in "GBTCR"},
                            "OR の軸": t[f"or_axis_{basis}"], "低い方": t[f"limit_{basis}"],
                            "両方": t.pair.isin(td & tr).map({True: "○", False: ""}),
                            "まれな語": t.rare_shared.fillna("").str.slice(0, 35)}).to_string(index=False))
    print(f"\n上位{a.top}の重なり(補正後と元の値): {len(td & tr)} 組 → {', '.join(sorted(td & tr))}")
    marks = [tuple(map(int, re.split(r"\s*[-:x×*]\s*", t))) for t in re.findall(r"\d+\s*[-:x×*]\s*\d+", a.mark)]
    if marks:
        print("\n== 指定した組")
        for i, (b, x) in enumerate(marks, 1):
            r = D[(D.b == b) & (D.a == x)].iloc[0]
            print(f"   {i}. B{b}×O{x}  補正後 {int(r.rank_dc)}位(得点 {r.score_dc:.3f}、OR {r.or_axis_dc})  "
                  f"元の値 {int(r.rank_raw)}位(得点 {r.score_raw:.3f}、OR {r.or_axis_raw})")

    ext = (-0.5, nA - 0.5, nB - 0.5, -0.5)
    basis = a.basis
    title = "hub-corrected (double-centred) percentiles" if basis == "dc" else "raw percentiles (no hub correction)"
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    im = ax.imshow(D[f"score_{basis}"].values.reshape(nB, nA), aspect="auto", cmap="viridis", vmin=0, vmax=1,
                   extent=ext, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, label="influence score")
    for i, r in enumerate(D.nsmallest(10, f"rank_{basis}").itertuples(), 1):
        ax.plot(r.a, r.b, marker="o", mfc="none", mec="red", ms=10, mew=1.6)
        ax.annotate(str(i), (r.a, r.b), fontsize=8, fontweight="bold", color="red", xytext=(6, -8), textcoords="offset points")
    for i, (b, x) in enumerate(marks, 1):
        r = D[(D.b == b) & (D.a == x)].iloc[0]
        ax.plot(x, b, marker="s", mfc="none", mec="#2a78d6", ms=12, mew=2.2)
        ax.annotate(f"{i}. B{b}xO{x} (#{int(r[f'rank_{basis}'])})", (x, b), fontsize=8, fontweight="bold",
                    color="#2a78d6", xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xlabel("Osorio 50-line chunk (0-based)"); ax.set_ylabel("Borderers 50-line chunk (0-based)")
    prefix = (a.title_prefix.rstrip() + " ") if a.title_prefix else ""
    ax.set_title(f"{prefix}Borderers x Osorio: min(G, max(B, T, C, R)), {title}\n(red circles = top 10"
                 + ("; blue squares = marked pairs, #rank)" if marks else ")"), fontsize=10)
    fig.tight_layout()
    figpath = os.path.join(out, f"influence_score_heatmap_{basis}.png")
    fig.savefig(figpath, dpi=150); plt.close(fig)
    print("\n図:", figpath)
    print("\n出力:", out)


if __name__ == "__main__":
    main()
