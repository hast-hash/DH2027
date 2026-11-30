#!/usr/bin/env python3
"""
visualize_influence.py — gpt_aspect_influence.py / persona_reading.py の結果を図にする

読むだけ(結果のファイルは変えない)。図は --out(既定 <run>/figs)に書き出す。
PNG の文字は英語(サーバーに日本語フォントが無くても崩れないように)。HTML は日本語。

  python scripts/visualize_influence.py --run runs/gpt_aspect [--persona runs/persona] [--passages 14 11]

出力
  quadrant_684.png           684組の4象限(両軸とも684組の中の百分位。0.5 が中央値 = 象限の境界)
  quadrant_by_passage.png    クブラ・カーンの18の一節ごとの4象限
  passage_<k>.png            指定した一節の4象限(影響度3以上に Column1 を付記)
  category_percentiles.png   影響度ごとの平均百分位(BERT 軸、GPT 軸、連結、4観点)
  persona_A14_zones.png      読者像ごとの、第14の一節の範囲別の平均百分位(--persona があり、結果がある場合)
  influence_quadrants.html   操作できる散布図(一節と縦軸を選び、点に本文を表示)。ブラウザで開く。本文を含むので公開しない
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safety import CHART_JS_TAG, CSP_META, json_for_script   # noqa: E402

LEVEL_STYLE = {2: ("#b4b2a9", "o", 14, 0.45), 3: ("#eb6834", "D", 40, 0.95),
               4: ("#1baf7a", "s", 36, 0.95), 5: ("#2a78d6", "^", 44, 0.95)}
ASPECTS = ["imagery", "figure", "emotion", "reception"]


def pct(s):
    return pd.Series(s).rank(pct=True).values


def load(run):
    d = pd.read_csv(os.path.join(run, "kublapl_684_scores.csv"))
    concat = sorted(c for c in d.columns if c.startswith("concat_a") and c != "concat_a0.50")
    axes = {"BERT axis": "bert_base", "GPT axis": "gpt_aspect"}
    if concat:
        axes[f"concat ({concat[0].replace('concat_a', 'alpha=')})"] = concat[0]
    axes.update({f"GPT {s}": f"gpt_{s}" for s in ASPECTS if f"gpt_{s}" in d.columns})
    for col in axes.values():
        d[f"P_{col}"] = pct(d[col])
    d["kublall"] = d.kublall.astype(int)
    return d, axes


def scatter(ax, s, xcol, ycol, label_ge3=False, size=1.0):
    for v, (c, m, sz, al) in LEVEL_STYLE.items():
        t = s[s.valueA == v]
        ax.scatter(t[xcol], t[ycol], c=c, marker=m, s=sz * size, alpha=al, edgecolors="white",
                   linewidths=0.4, label=f"level {v} (n={len(t)})", zorder=3 if v > 2 else 2)
        if label_ge3 and v >= 3:
            for _, r in t.iterrows():
                ax.annotate(str(int(r.Column1)), (r[xcol], r[ycol]), fontsize=7, xytext=(3, 3),
                            textcoords="offset points", color="#444")
    ax.axvline(0.5, ls="--", c="gray", lw=0.8); ax.axhline(0.5, ls="--", c="gray", lw=0.8)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    for x, y, t in [(.02, .98, "III"), (.98, .98, "I"), (.02, .02, "IV"), (.98, .02, "II")]:
        ax.text(x, y, t, transform=ax.transAxes, ha="left" if x < .5 else "right",
                va="top" if y > .5 else "bottom", color="gray", fontsize=10 * size ** .5)


def fig_quadrant_684(d, out):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    scatter(ax, d, "P_bert_base", "P_gpt_aspect")
    ax.set_xlabel("BERT axis: passage similarity (percentile among 684 pairs)")
    ax.set_ylabel("GPT axis: similarity of aspect descriptions (percentile)")
    ax.set_title("KublaPL, Paradise Lost 684 pairs: quadrants split at the medians")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(os.path.join(out, "quadrant_684.png"), dpi=150); plt.close(fig)


def fig_by_passage(d, out):
    ks = sorted(d.kublall.unique())
    fig, axes = plt.subplots(3, 6, figsize=(18, 9.5), sharex=True, sharey=True)
    for ax, k in zip(axes.flat, ks):
        s = d[d.kublall == k]
        scatter(ax, s, "P_bert_base", "P_gpt_aspect", size=0.6)
        n = s.valueA.value_counts()
        rec = " *" if "recog_A" in s and s.recog_A.fillna(0).max() > 0 else ""
        ax.set_title(f"Kubla {k}{rec}  3/4/5: {n.get(3, 0)}/{n.get(4, 0)}/{n.get(5, 0)}", fontsize=9)
    for ax in axes[-1]: ax.set_xlabel("BERT pct", fontsize=8)
    for ax in axes[:, 0]: ax.set_ylabel("GPT pct", fontsize=8)
    fig.suptitle("Quadrants for each Kubla Khan passage (38 Paradise Lost passages each; * = work identified by the model)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "quadrant_by_passage.png"), dpi=130); plt.close(fig)


def fig_passage(d, k, out):
    s = d[d.kublall == k]
    if s.empty:
        print(f"一節 {k} はありません"); return
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    scatter(ax, s, "P_bert_base", "P_gpt_aspect", label_ge3=True, size=1.4)
    ax.set_xlabel("BERT axis (percentile among 684 pairs)"); ax.set_ylabel("GPT axis (percentile)")
    ax.set_title(f"Kubla passage {k}: " + s.textA.iloc[0][:70] + "...", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(os.path.join(out, f"passage_{k}.png"), dpi=150); plt.close(fig)


def fig_categories(d, axes, out):
    rows = {name: d.groupby("valueA")[f"P_{col}"].mean() for name, col in axes.items()}
    T = pd.DataFrame(rows).T
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.2
    for i, v in enumerate([2, 3, 4, 5]):
        if v in T.columns:
            ax.bar(np.arange(len(T)) + (i - 1.5) * w, T[v], w, color=LEVEL_STYLE[v][0], label=f"level {v}")
    ax.axhline(0.5, ls="--", c="gray", lw=0.8)
    ax.set_xticks(np.arange(len(T))); ax.set_xticklabels(T.index, rotation=20, ha="right")
    ax.set_ylabel("mean percentile among 684 pairs"); ax.set_ylim(0, 1)
    ax.set_title("Where each influence level is ranked by each axis (higher = ranked closer)")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(out, "category_percentiles.png"), dpi=150); plt.close(fig)
    T.round(3).to_csv(os.path.join(out, "category_percentiles.csv"))


def fig_persona(persona, out):
    p = os.path.join(persona, "persona_results.json")
    if not os.path.exists(p):
        print("読者像の結果(persona_results.json)がまだ無いので、読者像の図は省略"); return
    per = json.load(open(p))["per_persona_kublapl"]
    zones = ["satan", "far_east_4_5", "garden_3", "enna_2", "amara_5"]
    T = pd.DataFrame({c: v["A14_zone_pct"] for c, v in per.items()}).T.reindex(columns=zones)
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.8 / len(zones); cols = ["#b4b2a9", "#2a78d6", "#eb6834", "#888780", "#1baf7a"]
    for i, z in enumerate(zones):
        ax.bar(np.arange(len(T)) + (i - (len(zones) - 1) / 2) * w, T[z], w, label=z, color=cols[i])
    ax.axhline(0.5, ls="--", c="gray", lw=0.8)
    ax.set_xticks(np.arange(len(T))); ax.set_xticklabels(T.index, rotation=20, ha="right")
    ax.set_ylabel("mean percentile within passage 14's 38 pairs"); ax.set_ylim(0, 1)
    ax.set_title("Kubla passage 14 (Mount Abora): how each reader persona ranks each zone of Paradise Lost IV")
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "persona_A14_zones.png"), dpi=150); plt.close(fig)


HTML = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
__CSP__
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>影響の4象限(KublaPL 684組)</title>
<style>
:root{--bg:#fcfcfb;--fg:#0b0b0b;--mu:#52514e;--gr:#e1e0d9;--bd:#c3c2b7;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#151515;--fg:#f0efec;--mu:#c3c2b7;--gr:#2c2c2a;--bd:#383835;--card:#1f1f1f}}
body{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;margin:24px;max-width:1100px}
select{font-size:14px;padding:4px 8px;margin-right:16px}
#wrap{position:relative;height:560px;margin-top:12px}
#detail{margin-top:16px;padding:12px 16px;border:1px solid var(--bd);border-radius:8px;background:var(--card);font-size:14px;line-height:1.6;min-height:60px}
.mu{color:var(--mu)} .lg span{display:inline-flex;align-items:center;gap:4px;margin-right:14px;font-size:13px;color:var(--mu)}
</style></head><body>
<h2 style="font-weight:500">影響の4象限(KublaPL『失楽園』684組)</h2>
<p class="mu">両軸とも684組の中の百分位。破線(0.5)が中央値 = 象限の境界。点を押すと本文と記述が下に出る。</p>
<label>クブラ・カーンの一節 <select id="pas"></select></label>
<label>縦軸 <select id="yax"></select></label>
<div class="lg" style="margin-top:10px"><span>● 影響度2</span><span style="color:#eb6834">◆ 影響度3</span><span style="color:#1baf7a">■ 影響度4</span><span style="color:#2a78d6">▲ 影響度5</span></div>
<div id="wrap"><canvas id="cv"></canvas></div>
<div id="detail" class="mu">点を押してください。</div>
__CHARTJS__
<script>
const D=__DATA__, AX=__AXES__;
const sty={2:['#b4b2a9','circle',3],3:['#eb6834','rectRot',6],4:['#1baf7a','rect',6],5:['#2a78d6','triangle',7]};
const dark=matchMedia('(prefers-color-scheme: dark)').matches, mu=dark?'#898781':'#898781', gr=dark?'#2c2c2a':'#e1e0d9';
const pas=document.getElementById('pas'), yax=document.getElementById('yax');
pas.add(new Option('すべて(684組)','all'));
[...new Set(D.map(r=>r.k))].sort((a,b)=>a-b).forEach(k=>{const r=D.find(x=>x.k===k);pas.add(new Option(k+':'+r.a.slice(0,40)+'…',k))});
Object.keys(AX).filter(n=>n!=='BERT axis').forEach(n=>yax.add(new Option(n,AX[n])));
const quad={id:'q',afterDraw(c){const {ctx,scales:{x,y}}=c;ctx.save();ctx.strokeStyle=mu;ctx.setLineDash([5,4]);ctx.beginPath();
ctx.moveTo(x.getPixelForValue(.5),y.top);ctx.lineTo(x.getPixelForValue(.5),y.bottom);ctx.moveTo(x.left,y.getPixelForValue(.5));ctx.lineTo(x.right,y.getPixelForValue(.5));ctx.stroke();
ctx.setLineDash([]);ctx.fillStyle=mu;ctx.font='13px sans-serif';ctx.fillText('III',x.left+6,y.top+16);ctx.fillText('I',x.right-14,y.top+16);ctx.fillText('IV',x.left+6,y.bottom-6);ctx.fillText('II',x.right-18,y.bottom-6);ctx.restore();}};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let ch;
function draw(){const k=pas.value, yc=yax.value, rows=D.filter(r=>k==='all'||r.k==+k);
 const ds=[2,3,4,5].map(v=>({label:'影響度'+v,data:rows.filter(r=>r.v===v).map(r=>({x:r.p.bert_base,y:r.p[yc],r:r})),backgroundColor:sty[v][0],pointStyle:sty[v][1],pointRadius:sty[v][2]*(k==='all'?1:1.4),borderWidth:0}));
 if(ch) ch.destroy();
 ch=new Chart(document.getElementById('cv'),{type:'scatter',data:{datasets:ds},plugins:[quad],options:{responsive:true,maintainAspectRatio:false,animation:false,
  plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>`Column1 ${c.raw.r.c}  影響度 ${c.raw.r.v}(B ${c.raw.r.vb})  BERT ${c.raw.x.toFixed(2)} / 縦 ${c.raw.y.toFixed(2)}`}}},
  onClick:(e,els)=>{if(!els.length)return;const r=ch.data.datasets[els[0].datasetIndex].data[els[0].index].r;
   document.getElementById('detail').innerHTML=`<b>Column1 ${esc(r.c)}</b> 影響度 ${esc(r.v)}(valueB ${esc(r.vb)})・象限 ${esc(r.q)}・BERT ${r.p.bert_base.toFixed(2)}・GPT ${r.p.gpt_aspect.toFixed(2)}<br><span class="mu">クブラ・カーン ${r.k}:</span> ${esc(r.a)}<br><span class="mu">『失楽園』:</span> ${esc(r.b)}`;},
  scales:{x:{min:-.03,max:1.03,title:{display:true,text:'BERT 軸(百分位)',color:mu},ticks:{color:mu,stepSize:.25},grid:{color:gr}},
          y:{min:-.03,max:1.03,title:{display:true,text:yax.options[yax.selectedIndex].text+'(百分位)',color:mu},ticks:{color:mu,stepSize:.25},grid:{color:gr}}}}});}
pas.onchange=draw; yax.onchange=draw; draw();
</script></body></html>"""


def html(d, axes, out):
    recs = [{"c": int(r.Column1), "k": int(r.kublall), "v": int(r.valueA), "vb": int(r.valueB),
             "q": r.quadrant, "a": r.textA, "b": r.textB,
             "p": {col: round(float(r[f"P_{col}"]), 3) for col in axes.values()}} for _, r in d.iterrows()]
    # 本文に </script> などが含まれても HTML が壊れないよう、<script> 用に逃がした JSON を埋め込む
    page = (HTML.replace("__CSP__", CSP_META).replace("__CHARTJS__", CHART_JS_TAG)
            .replace("__DATA__", json_for_script(recs, ensure_ascii=False)).replace("__AXES__", json_for_script(axes)))
    with open(os.path.join(out, "influence_quadrants.html"), "w", encoding="utf-8") as fh:   # 本文を含むので公開しない
        fh.write(page)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/gpt_aspect")
    ap.add_argument("--persona", default="runs/persona")
    ap.add_argument("--passages", type=int, nargs="*", default=[14, 11])
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "figs"); os.makedirs(out, exist_ok=True)
    d, axes = load(a.run)
    fig_quadrant_684(d, out)
    fig_by_passage(d, out)
    for k in a.passages:
        fig_passage(d, k, out)
    fig_categories(d, axes, out)
    if a.persona:
        fig_persona(a.persona, out)
    html(d, axes, out)
    print("出力:", ", ".join(sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "*")))))


if __name__ == "__main__":
    main()
