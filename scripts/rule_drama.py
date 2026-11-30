#!/usr/bin/env python3
"""
rule_drama.py — 『辺境者たち』×『オソーリオ』(50行のチャンク、1728組)を G・B・T・R・C の学習しない規則で並べる

KublaPL と同じ定義にするため、語の軸(C・R・P)は combine_kublapl.py の関数を、規則は rule_g_and_any.py の
RULES と百分位の付け方をそのまま使う(どちらも同じフォルダ scripts/ に置く)。読むだけで、書き込むのは --out の下だけ。
nltk・scikit-learn が無くても動く(combine_kublapl.py が porter_stem.py を使う)。

  python scripts/rule_drama.py --run runs/drama --tfidf data/derived/sim_tfidf2022_50lines.csv \\
      --b texts/Borderers_1797-99_Cornell.txt --a texts/Osorio_1797_Princeton.txt \\
      --ref ref_corpus [--rare 0.02] [--lex R|P] [--top 30]

軸(1728組)
  G  GPT 軸:drama_quadrant.py の5回の生成(s1〜s5)の平均(pairs_1728.csv の gpt)。KublaPL は4回の平均
  B  BERT 軸:SBERT ベース、前半25行と後半を分けて埋め込んだ値(pairs_1728.csv の bert)
  T  TF-IDF:既定はこのドキュメントの結果の7〜9と同じ2022年の方法(--tfidf の csv)。
     --t-kublapl を付けると combine_kublapl.tfidf_cos(KublaPL の T と同じ計算)で84チャンクから計算する
  R  combine_kublapl.rare_overlap:共有する「まれな語」(参照コーパスを50行ずつの文書に分け、文書の --rare 以下に
     しか現れない語幹)の IDF の和を、両方の内容語の数の幾何平均で割った値。参照コーパスは .txt のファイルだけを読む
  C  combine_kublapl.char_cos_matrix:単語の中の3〜5文字の TF-IDF(sublinear_tf)のコサイン。84チャンクで学習
  P  (--lex P のとき R の代わりに使う)combine_kublapl.rare_proper_overlap:R に固有名詞の綴りの近さを加えたもの

規則と百分位(rule_g_and_any.py と同じ)
  AND = 2つの百分位の小さいほう、OR = 大きいほう。元の値では R が0の組を百分位0に置く
  ハブの補正:各軸の 48 × 36 の行列から行と列の平均を引いた値(二重中心化)の百分位で同じ規則を計算する
  主の規則:R OR (G AND (B OR T OR C))

出力(--out、既定 <run>/rule_drama_df02 など)
  rule_pairs.csv         1728組の各軸の値・百分位(元の値、補正後)・規則の得点と順位・共有したまれな語
  rule_top_raw.csv / rule_top_dc.csv  主の規則の上位 --top 組(どの道筋で得点したか、共有したまれな語)
  rule_compare.json      規則どうし・元の値と補正後の比較(上位の重なり、順位相関、注目する組の順位)
  rule_heatmaps.png      主の規則の得点(元の値、補正後)
  axes5_heatmaps.png     5つの軸の百分位(元の値、補正後)
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combine_kublapl as CK      # noqa: E402  語の軸(KublaPL と同じ実装)
import rule_g_and_any as RG       # noqa: E402  規則(KublaPL と同じもの)

WATCH = {"18-27": "3組の1", "43-34": "3組の2", "46-32": "3組の3(howl)", "18-9": "候補(TBG)", "40-22": "候補(補正後B1位)",
         "24-19": "候補(補正後TBG)", "9-3": "候補(補正後TBG)", "42-23": "2026b の組", "18-23": "第III象限(補正後)",
         "38-27": "第III象限"}



def read_lines(path):
    return [l.rstrip() for l in open(path, encoding="utf-8-sig", errors="replace").read().replace("\r", "").split("\n")
            if l.strip()]


def chunks(path, n=50):
    L = read_lines(path)
    return ["\n".join(L[i:i + n]) for i in range(0, len(L), n)], [L[i] for i in range(0, len(L), n)]


def dc(M):
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def percentiles(M, basis):
    """rule_g_and_any.percentiles と同じ付け方(行列版)"""
    P = pd.DataFrame({c: RG.pct((M[c] if basis == "raw" else dc(M[c])).ravel()) for c in ["T", "C", "R", "B", "G"]})
    if basis == "raw":
        P.loc[M["R"].ravel() <= 1e-12, "R"] = 0.0
    return P


MAIN = [n for n in RG.RULES if n.startswith("R OR (G AND (B OR T OR C))")][0]


def route(p, i):
    """主の規則で、どの道筋が得点を決めたか(p は列 G・B・T・R・C の百分位。p.T は転置になるので p["T"] で読む)"""
    v = {c: float(p[c].values[i]) for c in ["G", "B", "T", "R", "C"]}
    inner = max(("B", v["B"]), ("T", v["T"]), ("C", v["C"]), key=lambda t: t[1])
    g_and = min(v["G"], inner[1])
    if v["R"] >= g_and:
        return f"R({v['R']:.2f})"
    lim = "G" if v["G"] <= inner[1] else inner[0]
    return f"G AND {inner[0]}(G {v['G']:.2f}, {inner[0]} {inner[1]:.2f}; 低い方 {lim})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/drama")
    ap.add_argument("--tfidf", required=True)
    ap.add_argument("--b", required=True, help="Borderers_1797-99_Cornell.txt")
    ap.add_argument("--a", required=True, help="Osorio_1797_Princeton.txt")
    ap.add_argument("--ref", default="ref_corpus")
    ap.add_argument("--rare", type=float, default=0.02, help="まれな語の基準(参照コーパスの文書の割合)")
    ap.add_argument("--lex", choices=["R", "P"], default="R", help="規則の R の位置に使う語の軸")
    ap.add_argument("--t-kublapl", action="store_true", help="T を combine_kublapl.tfidf_cos で計算する")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    if not os.path.isdir(a.ref):
        sys.exit(f"参照コーパスのフォルダが見つかりません: {a.ref}(ref_corpus_tools で作り、--ref で指定してください)")
    tag = f"df{int(round(a.rare * 100)):02d}" + ("_P" if a.lex == "P" else "") + ("_Tk" if a.t_kublapl else "")
    out = a.out or os.path.join(a.run, f"rule_drama_{tag}"); os.makedirs(out, exist_ok=True)

    P = pd.read_csv(os.path.join(a.run, "pairs_1728.csv")).sort_values(["b", "a"]).reset_index(drop=True)
    nB, nA = int(P.b.max()) + 1, int(P.a.max()) + 1
    cb, hb = chunks(a.b); ca, ha = chunks(a.a)
    if (len(cb), len(ca)) != (nB, nA):
        sys.exit(f"チャンクの数 {len(cb)} × {len(ca)} が pairs_1728.csv({nB} × {nA})と合いません")
    texts = cb + ca                                              # 0〜47 = 辺境者たち、48〜83 = オソーリオ
    ia, ib = np.repeat(np.arange(nB), nA), nB + np.tile(np.arange(nA), nB)   # 行優先(b, a の順)= pairs_1728 の並び
    cos = lambda X: (X[ia] * X[ib]).sum(1).reshape(nB, nA)
    if a.t_kublapl:
        T = cos(CK.tfidf_cos(texts)); tsrc = "combine_kublapl.tfidf_cos"
    else:
        T = pd.read_csv(a.tfidf, index_col=0).values.astype(float); tsrc = a.tfidf
    C = cos(CK.char_cos_matrix(texts))
    if a.lex == "R":
        r, words, rsrc = CK.rare_overlap(texts, ia, ib, a.ref, a.rare)
    else:
        r, words = CK.rare_proper_overlap(texts, ia, ib, a.ref, a.rare)
        rsrc = f"{a.ref}(P)"
    R = np.asarray(r, float).reshape(nB, nA)
    M = {"G": P.gpt.values.reshape(nB, nA), "B": P.bert.values.reshape(nB, nA), "T": T, "R": R, "C": C}
    rinfo = {"source": rsrc, "lex": a.lex, "rare_max_df": a.rare, "pairs_nonzero": int((R > 0).sum()),
             "share_nonzero": round(float((R > 0).mean()), 3), "T": tsrc}
    print(f"語の軸: {rinfo}")

    D = P[["b", "a", "b_lines", "a_lines"]].copy()
    D["pair"] = [f"B{b}×O{x}" for b, x in zip(D.b, D.a)]
    pr, pd_ = percentiles(M, "raw"), percentiles(M, "dc")
    keys = ["G", "B", "T", "R", "C"]
    for k in keys:
        D[k] = M[k].ravel(); D[f"dc_{k}"] = dc(M[k]).ravel()
        D[f"pct_{k}"] = pr[k].values; D[f"pct_dc_{k}"] = pd_[k].values
    D["rare_shared"] = list(words)
    res = {"lexical": rinfo, "axis_spearman_raw": {}, "rules": {}}
    res["axis_spearman_raw"] = {f"{x}-{y}": round(float(pd.Series(M[x].ravel()).corr(pd.Series(M[y].ravel()), method="spearman")), 3)
                                for i, x in enumerate(keys) for y in keys[i + 1:]}
    for basis, p in (("raw", pr), ("dc", pd_)):
        for name, f in RG.RULES.items():
            s = np.asarray(f(p), float)
            D[f"{basis}|{name}"] = s
            D[f"{basis}|{name}|rank"] = pd.Series(s).rank(ascending=False, method="min").astype(int).values
        D[f"route_{basis}"] = [route(p, i) for i in range(len(D))]
        D[f"path_{basis}"] = [r.split("(")[0] for r in D[f"route_{basis}"]]

    # 比較
    top = lambda basis, name, n=a.top: set(D.nsmallest(n, f"{basis}|{name}|rank").pair)
    for basis in ("raw", "dc"):
        res["rules"][basis] = {name: {"top_overlap_with_main": len(top(basis, name) & top(basis, MAIN)),
                                      "spearman_with_main": round(float(pd.Series(D[f"{basis}|{name}"]).corr(
                                          pd.Series(D[f"{basis}|{MAIN}"]), method="spearman")), 3)}
                               for name in RG.RULES}
    res["main_raw_vs_dc"] = {"top_overlap": len(top("raw", MAIN) & top("dc", MAIN)), "top_n": a.top,
                             "spearman": round(float(pd.Series(D[f"raw|{MAIN}"]).corr(pd.Series(D[f"dc|{MAIN}"]),
                                                                                      method="spearman")), 3),
                             "both": sorted(top("raw", MAIN) & top("dc", MAIN))}
    watch = []
    for key, label in WATCH.items():
        b, x = map(int, key.split("-"))
        r = D[(D.b == b) & (D.a == x)].iloc[0]
        watch.append({"pair": r.pair, "label": label,
                      **{f"pct_{k}": round(float(r[f"pct_{k}"]), 3) for k in keys},
                      "main_rank_raw": int(r[f"raw|{MAIN}|rank"]), "main_rank_dc": int(r[f"dc|{MAIN}|rank"]),
                      "G_rank_raw": int(r["raw|G 単独|rank"]), "route_raw": r.route_raw, "rare_shared": r.rare_shared})
    res["watch"] = watch
    json.dump(res, open(os.path.join(out, "rule_compare.json"), "w"), ensure_ascii=False, indent=1)

    cols = ["pair", "b_lines", "a_lines"] + keys + [f"pct_{k}" for k in keys] + [f"pct_dc_{k}" for k in keys] \
        + [c for c in D.columns if "|" in c] + ["route_raw", "route_dc", "rare_shared"]
    D[cols].to_csv(os.path.join(out, "rule_pairs.csv"), index=False)
    for basis in ("raw", "dc"):
        t = D.nsmallest(a.top, f"{basis}|{MAIN}|rank").copy()
        t["B_head"] = [hb[b] for b in t.b]; t["O_head"] = [ha[x] for x in t.a]
        t["in_other_top"] = t.pair.isin(top("dc" if basis == "raw" else "raw", MAIN))
        t[["pair", "b_lines", "a_lines", f"{basis}|{MAIN}|rank", f"{basis}|{MAIN}", f"route_{basis}", "in_other_top"]
          + [f"pct_{k}" if basis == "raw" else f"pct_dc_{k}" for k in keys] + ["rare_shared", "B_head", "O_head"]] \
            .to_csv(os.path.join(out, f"rule_top_{basis}.csv"), index=False)

    # 表示
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 70):
        print(f"\n== 軸どうしの順位相関(元の値): {res['axis_spearman_raw']}")
        print(f"== 主の規則 {MAIN}:元の値と補正後の上位{a.top}の重なり {res['main_raw_vs_dc']['top_overlap']}、"
              f"順位相関 {res['main_raw_vs_dc']['spearman']}")
        print("   両方の上位に入った組:", ", ".join(res["main_raw_vs_dc"]["both"]))
        for basis in ("raw", "dc"):
            print(f"\n== 規則の比較({'元の値' if basis == 'raw' else 'ハブの補正後'}、主の規則との上位{a.top}の重なり / 順位相関)")
            for name, v in res["rules"][basis].items():
                print(f"   {name:34s} {v['top_overlap_with_main']:3d} / {v['spearman_with_main']}")
        print("\n== 注目する組(主の規則の順位:元の値 / 補正後、G 単独の順位)")
        print(pd.DataFrame(watch)[["pair", "label", "pct_G", "pct_B", "pct_T", "pct_R", "pct_C",
                                   "main_rank_raw", "main_rank_dc", "G_rank_raw", "rare_shared"]].to_string(index=False))
        for basis in ("raw", "dc"):
            t = D.nsmallest(20, f"{basis}|{MAIN}|rank")
            print(f"\n== 主の規則の上位20({'元の値' if basis == 'raw' else 'ハブの補正後'})")
            print(pd.DataFrame({"pair": t.pair, "行(B × O)": t.b_lines + " × " + t.a_lines,
                                "得点": t[f"{basis}|{MAIN}"].round(3), "道筋": t[f"route_{basis}"],
                                "まれな語": t.rare_shared.str.slice(0, 50)}).to_string(index=False))

    # 図
    ext = (-0.5, nA - 0.5, nB - 0.5, -0.5)
    marks = [tuple(map(int, k.split("-"))) for k in ("18-27", "43-34", "46-32")]

    def mark(ax):
        for i, (b, x) in enumerate(marks, 1):
            ax.plot(x, b, marker="o", mfc="none", mec="red", ms=11, mew=1.8)
            ax.annotate(str(i), (x, b), fontsize=9, fontweight="bold", color="red", xytext=(-10, -4),
                        textcoords="offset points", ha="right")
        ax.set_xlabel("Osorio 50-line chunk (0-based)"); ax.set_ylabel("Borderers 50-line chunk (0-based)")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, basis, t in [(axes[0], "raw", "raw values"), (axes[1], "dc", "hub-corrected (double-centred)")]:
        im = ax.imshow(D[f"{basis}|{MAIN}"].values.reshape(nB, nA), aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=ext,
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, label="rule score (percentile scale)")
        ax.set_title(f"R OR (G AND (B OR T OR C)): {t}", fontsize=10); mark(ax)
    fig.suptitle("Borderers (y) x Osorio (x): AND = min, OR = max of percentiles  (red: 1. B18xO27, 2. B43xO34, 3. B46xO32)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rule_heatmaps.png"), dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(26, 10.5))
    for r, (pp, t) in enumerate(((pr, "raw"), (pd_, "hub-corrected"))):
        for c, k in enumerate(keys):
            ax = axes[r, c]
            im = ax.imshow(pp[k].values.reshape(nB, nA), aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=ext,
                           interpolation="nearest")
            ax.set_title(f"{k} ({t})", fontsize=10); mark(ax)
        fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.012, label="percentile")
    fig.suptitle("Borderers (y) x Osorio (x): the five axes as percentiles (G GPT, B BERT, T TF-IDF, R rare words, C char n-gram)")
    fig.savefig(os.path.join(out, "axes5_heatmaps.png"), dpi=120); plt.close(fig)
    print("\n出力:", out)


if __name__ == "__main__":
    main()
