#!/usr/bin/env python3
"""
rule_inner.py — rule_drama.py の結果から、R を内側に置いた規則「G AND (B OR T OR C OR R)」を読む

rule_pairs.csv を読むだけ(書き込むのは --dir の下の inner_*.csv だけ)。計算し直しはしない。
組は『辺境者たち』-『オソーリオ』の順、0始まり。

  python scripts/rule_inner.py --dir runs/drama/rule_drama_df02 [--top 30]

出すもの(元の値とハブの補正後の両方)
  - 主の規則 R OR (G AND (B OR T OR C)) と G 単独との比較(上位の重なり、順位相関)
  - 上位 --top 組の内訳:OR で最も高かった軸(B・T・C・R)と、AND で得点を決めた側(G か OR の側か)
  - 注目する組の順位
  - 上位20の一覧
出力:inner_top_raw.csv、inner_top_dc.csv
"""
import argparse, os
import numpy as np
import pandas as pd

INNER = "G AND (B OR T OR C OR R)"
WATCH = {"18-27": "3組の1", "43-34": "3組の2", "46-32": "3組の3(howl)", "18-9": "候補(TBG)", "40-22": "候補(補正後B1位)",
         "24-19": "候補(補正後TBG)", "9-3": "候補(補正後TBG)", "42-23": "2026b の組", "18-23": "第III象限(補正後)",
         "38-27": "第III象限"}


def col(D, basis, start):
    c = [x for x in D.columns if x.startswith(f"{basis}|{start}") and not x.endswith("|rank")]
    if len(c) != 1:
        raise SystemExit(f"rule_pairs.csv に「{basis}|{start}」の列が見つかりません: {c}")
    return c[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs/drama/rule_drama_df02")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    D = pd.read_csv(os.path.join(a.dir, "rule_pairs.csv"))
    D["b"] = D.pair.str.extract(r"B(\d+)").astype(int); D["a"] = D.pair.str.extract(r"O(\d+)").astype(int)
    sp = lambda x, y: round(float(pd.Series(x).corr(pd.Series(y), method="spearman")), 3)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    tops = {}
    for basis, pre in (("raw", "pct_"), ("dc", "pct_dc_")):
        ci, cm, cg = col(D, basis, INNER), col(D, basis, "R OR (G AND (B OR T OR C))"), col(D, basis, "G 単独")
        D[f"{basis}_inner"] = D[ci]
        D[f"{basis}_inner_rank"] = D[ci].rank(ascending=False, method="min").astype(int)
        D[f"{basis}_main_rank"] = D[cm].rank(ascending=False, method="min").astype(int)
        D[f"{basis}_G_rank"] = D[cg].rank(ascending=False, method="min").astype(int)
        P = D[[f"{pre}{k}" for k in "GBTCR"]].values
        orv = P[:, 1:]; arg = orv.argmax(1)
        D[f"{basis}_or_axis"] = np.array(list("BTCR"))[arg]
        D[f"{basis}_limit"] = np.where(P[:, 0] <= orv.max(1), "G", "OR")
        top = lambda r: set(D.nsmallest(a.top, r).pair)
        tops[basis] = top(f"{basis}_inner_rank")
        T = D.nsmallest(a.top, f"{basis}_inner_rank")
        name = "元の値" if basis == "raw" else "ハブの補正後"
        print(f"\n===== {name}")
        print(f"順位相関:主の規則と {sp(D[ci], D[cm])}、G 単独と {sp(D[ci], D[cg])}")
        print(f"上位{a.top}の重なり:主の規則と {len(tops[basis] & top(f'{basis}_main_rank'))}、"
              f"G 単独と {len(tops[basis] & top(f'{basis}_G_rank'))}")
        print(f"上位{a.top}の内訳:OR で最も高い軸 {T[f'{basis}_or_axis'].value_counts().to_dict()}、"
              f"得点を決めた側(低い方) {T[f'{basis}_limit'].value_counts().to_dict()}")
        print(f"\n上位20({name})")
        t = T.head(20)
        print(pd.DataFrame({"pair": t.pair, "行(B × O)": t.b_lines + " × " + t.a_lines, "得点": t[ci].round(3),
                            "G": t[f"{pre}G"].round(2), "B": t[f"{pre}B"].round(2), "T": t[f"{pre}T"].round(2),
                            "C": t[f"{pre}C"].round(2), "R": t[f"{pre}R"].round(2),
                            "OR の軸": t[f"{basis}_or_axis"], "低い方": t[f"{basis}_limit"],
                            "主の規則の順位": t[f"{basis}_main_rank"], "G 単独の順位": t[f"{basis}_G_rank"],
                            "まれな語": t.rare_shared.fillna("").str.slice(0, 40)}).to_string(index=False))
        T[["pair", "b_lines", "a_lines", f"{basis}_inner_rank", ci, f"{pre}G", f"{pre}B", f"{pre}T", f"{pre}C", f"{pre}R",
           f"{basis}_or_axis", f"{basis}_limit", f"{basis}_main_rank", f"{basis}_G_rank", "rare_shared"]] \
            .to_csv(os.path.join(a.dir, f"inner_top_{basis}.csv"), index=False)

    print(f"\n===== 元の値と補正後:上位{a.top}の重なり {len(tops['raw'] & tops['dc'])}、"
          f"順位相関 {sp(D.raw_inner, D.dc_inner)}")
    print("   両方の上位に入った組:", ", ".join(sorted(tops["raw"] & tops["dc"])))
    rows = []
    for key, label in WATCH.items():
        b, x = map(int, key.split("-"))
        r = D[(D.b == b) & (D.a == x)].iloc[0]
        rows.append({"pair": r.pair, "label": label,
                     "内側R(元)": int(r.raw_inner_rank), "内側R(補正後)": int(r.dc_inner_rank),
                     "主の規則(元)": int(r.raw_main_rank), "主の規則(補正後)": int(r.dc_main_rank),
                     "G 単独(元)": int(r.raw_G_rank), "OR の軸(元)": r.raw_or_axis, "低い方(元)": r.raw_limit})
    print("\n===== 注目する組の順位(1728組の中)")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n出力: {a.dir}/inner_top_raw.csv, inner_top_dc.csv")


if __name__ == "__main__":
    main()
