#!/usr/bin/env python3
"""
plot_validation_ci.py: table and figure of the KublaPL validation metrics with 95% CIs

Reads validation_metrics.csv (written by validate_kublapl.py) and writes, next to it or under --out:
  validation_ci_table.md    Markdown table: value [95% CI] for each metric
  validation_ci.png / .pdf  dot-and-interval plot (raw and hub-corrected)

  python plot_validation_ci.py validation_metrics.csv [--out DIR]
"""
import argparse, ast, os
import pandas as pd

METRICS = ["P@1", "P@3", "P@5", "R@5", "R@10", "MRR", "nDCG@10"]
SHORT = {"SBERT only (B)": "SBERT (B)", "LLM only (G)": "LLM (G)", "TF-IDF only (T)": "TF-IDF (T)",
         "Proposed: min(G, max(B, T, C, R))": "Proposed"}
COL = {"raw": "#257de0", "hub-corrected": "#f47230"}
MK = {"raw": "o", "hub-corrected": "s"}


def load(path):
    D = pd.read_csv(path)
    for m in METRICS:
        D[m + " CI"] = D[m + " CI"].map(ast.literal_eval)
    return D


def table(D):
    head = "| Values | Method | " + " | ".join(METRICS) + " | AUC | Spearman |"
    rows = [head, "|" + "---|" * (len(METRICS) + 4)]
    for _, r in D.iterrows():
        cells = [f"{r[m]:.3f} [{r[m + ' CI'][0]:.3f}, {r[m + ' CI'][1]:.3f}]" for m in METRICS]
        rows.append(f"| {r['values']} | {r['method']} | " + " | ".join(cells) + f" | {r.AUC:.3f} | {r.Spearman:.3f} |")
    note = ("\n\nKublaPL dataset: 684 Kubla Khan × Paradise Lost IV pairs (18 query passages × 38 candidates). "
            "Relevant = human-annotated influence level ≥ 3 (123 pairs); non-relevant = level 2. "
            "P@k, R@k, MRR and nDCG@10 are means over the 14 queries with at least one relevant pair; "
            "95% confidence intervals in brackets are percentile bootstrap intervals over queries (2,000 resamples, seed 0). "
            "AUC (level ≥ 3 vs level 2) and Spearman's ρ (with the influence level) are computed over all 684 pairs, without intervals. "
            "Hub-corrected: similarities double-centred before percentile ranking.\n")
    return "\n".join(rows) + note


def figure(D, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#898781", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    methods = list(dict.fromkeys(D.method))
    panels = METRICS + ["AUC"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharey=True)
    for ax, m in zip(axes.flat, panels):
        for vi, (v, off) in enumerate([("raw", -0.15), ("hub-corrected", 0.15)]):
            S = D[D["values"] == v].set_index("method").loc[methods]
            y = [i + off for i in range(len(methods))]
            if m == "AUC":
                ax.plot(S[m], y, MK[v], color=COL[v], ms=6, mec="white", mew=1, label=v)
            else:
                lo = [c[0] for c in S[m + " CI"]]; hi = [c[1] for c in S[m + " CI"]]
                ax.hlines(y, lo, hi, color=COL[v], lw=2)
                ax.plot(S[m], y, MK[v], color=COL[v], ms=6, mec="white", mew=1, label=v)
        ax.set_title(m + (" (no CI)" if m == "AUC" else ""), fontsize=10, color="#0b0b0b")
        ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
        ax.grid(axis="x", color="#e4e3df", lw=.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_yticks(range(len(methods))); ax.set_yticklabels([SHORT.get(x, x) for x in methods])
        ax.set_ylim(len(methods) - .5, -.5)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, ["raw percentiles", "hub-corrected"], loc="upper right", ncol=2, frameon=False)
    fig.suptitle("KublaPL validation: metric values with 95% bootstrap CIs (14 queries)", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, "Bars: 95% percentile bootstrap intervals over queries (2,000 resamples). "
             "AUC is computed over all 684 pairs, without an interval. Proposed = min(G, max(B, T, C, R)).",
             fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"validation_ci.{ext}"), dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv"); ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.csv)); os.makedirs(out, exist_ok=True)
    D = load(a.csv)
    open(os.path.join(out, "validation_ci_table.md"), "w", encoding="utf-8").write(table(D))
    figure(D, out)
    print(f"Output: {out}/validation_ci_table.md, validation_ci.png, validation_ci.pdf")


if __name__ == "__main__":
    main()
