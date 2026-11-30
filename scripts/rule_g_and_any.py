#!/usr/bin/env python3
"""
rule_g_and_any.py — 「GPT 軸 AND(BERT 軸 OR 語の軸)」型の規則を KublaPL で評価する

combine_kublapl.py の出力 axes_936.csv(T・C・R・B・G の値)を読むだけ。埋め込みも生成もしないので数秒で終わる。
規則はどれも学習しない(KublaPL の影響度を使わずに得点を決める)ので、交差検証は不要。
G 単独との差を、『失楽園』の一節(textB)単位のブートストラップ 2000回で出す。

  AND = 2つの百分位の小さいほう(min)、OR = 大きいほう(max)
  各規則を、元の値と、ハブの補正(二重中心化)後の値の両方で計算する

使い方
  python scripts/rule_g_and_any.py --kubla data/STSdataset_KublaPL_3_936.csv \
      --axes runs/combine_kublapl_df02/axes_936.csv --out runs/rule_g_and_any_df02
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpt_aspect_influence as G   # noqa: E402

RULES = {
    "G 単独":                         lambda P: P["G"],
    "G AND (B OR T OR C OR R)【提案】": lambda P: np.minimum(P["G"], P[["B", "T", "C", "R"]].max(axis=1)),
    "G AND (B OR R)":                 lambda P: np.minimum(P["G"], P[["B", "R"]].max(axis=1)),
    "G AND B":                        lambda P: np.minimum(P["G"], P["B"]),
    "G OR R(まれな語を優先)":          lambda P: np.maximum(P["G"], P["R"]),
    "R OR (G AND B)":                 lambda P: np.maximum(np.minimum(P["G"], P["B"]), P["R"]),
    "G AND (B OR T OR C)":            lambda P: np.minimum(P["G"], P[["B", "T", "C"]].max(axis=1)),
    "R OR (G AND (B OR T OR C))【提案2】": lambda P: np.maximum(P["R"], np.minimum(P["G"], P[["B", "T", "C"]].max(axis=1))),
}


def pct(x):
    return pd.Series(x).rank(pct=True).values


def dc(D, col):
    x = D[col]
    return (x - D.groupby("ka")[col].transform("mean") - D.groupby("kb")[col].transform("mean") + x.mean()).values


def percentiles(D, basis):
    P = pd.DataFrame(index=D.index)
    for c in ["T", "C", "R", "B", "G"]:
        v = D[c].values if basis == "raw" else dc(D, c)
        P[c] = pct(v)
    # R はほとんど0なので、0の組を百分位 0 に置く(0どうしの同順位が中位 0.5 前後に来て OR を乱さないように)
    if basis == "raw":
        P.loc[D["R"].values <= 1e-12, "R"] = 0.0
    return P


def group_rhos(D, s):
    """クブラ・カーンの一節ごとの順位相関(within_A はこの平均)"""
    out = []
    for _, ix in D.groupby("ka").indices.items():
        y = D.valueA.values[ix]
        if len(ix) >= 3 and len(set(y)) > 1 and len(set(s[ix])) > 1:
            out.append(spearmanr(s[ix], y)[0])
        else:
            out.append(np.nan)
    return np.array(out)


def boot_within_diff(D, s, sg, n=2000, seed=0):
    """within_A の差を、クブラ・カーンの一節を単位にブートストラップ(一節ごとの値を引き直すだけなので速い)"""
    d = group_rhos(D, s) - group_rhos(D, sg)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return G.ci(np.array(b))


def metrics(D, s):
    y = D.valueA.values; s = np.asarray(s, float)
    m23, m245 = np.isin(y, [2, 3]), np.isin(y, [2, 4, 5])
    return {"spearman": float(spearmanr(s, y)[0]),
            "within_A": float(G.within(s, y, D.ka.values)[0]),
            "auc3v2": float(G.auc(s[m23], y[m23] == 3)),
            "auc45v2": float(G.auc(s[m245], y[m245] >= 4))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kubla", required=True)
    ap.add_argument("--axes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lex", default="R", choices=["R", "P"], help="規則の R の位置に使う語の軸(P は固有名詞の綴りの近さを加えたもの)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    K = G.load_kubla(a.kubla)
    X = pd.read_csv(a.axes)
    if a.lex == "P":
        X["R"] = X["P"]                     # 規則の中の R を P に置き換える
    X = X[["Column1", "T", "C", "R", "B", "G"]]
    print(f"語の軸: {a.lex}")
    D = K[K.pl].merge(X, on="Column1").reset_index(drop=True)
    D["ka"], D["kb"] = D.textA.map(G.key), D.textB.map(G.key)
    print(f"684組: {len(D)}、R が0でない組: {(D.R > 0).sum()}")

    rows = []
    base = {}
    for basis in ("raw", "dc"):
        P = percentiles(D, basis)
        base[basis] = RULES["G 単独"](P).values
        for name, f in RULES.items():
            s = np.asarray(f(P), float)
            m = metrics(D, s)
            sg = base["raw"]                     # 比べる相手はいつも元の値の G 単独
            d = G.boot(D.kb.values, lambda ix: spearmanr(s[ix], D.valueA.values[ix])[0]
                       - spearmanr(sg[ix], D.valueA.values[ix])[0])
            dw = boot_within_diff(D, s, sg)
            rows.append({"basis": "元の値" if basis == "raw" else "ハブ補正", "rule": name,
                         **{k: round(v, 3) for k, v in m.items()},
                         "spearman_vs_G_ci95": G.ci(d), "within_A_vs_G_ci95": dw})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "rules_684.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
    print(T.to_string(index=False))
    print(f"\n出力: {a.out}/rules_684.csv")


if __name__ == "__main__":
    main()
