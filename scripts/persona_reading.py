#!/usr/bin/env python3
"""
persona_reading.py — 読者像(解釈共同体)ごとの観点別の読みと、その「読みの幅」

gpt_aspect_influence.py と同じフォルダ(scripts/)に置いて使う(関数を再利用する)。
対象は KublaPL の70の一節(クブラ・カーン18、比較相手52)。

  generate : 6つの読者像それぞれで、4観点の記述を gpt-oss に書かせる(temperature 0)。
             対照として、既定の読者像(gpt_aspect_influence.py の指示:精読する批評家、reception のみ
             18世紀末の読者)を temperature 0.7・seed 1〜3 で3回生成する
             (生成の揺れの下限。読者像による違いがこれを超えるかを見る)
  analyze  : 読みの幅(同じ一節・同じ観点について、読者像どうしの記述の平均コサイン距離)、
             読者像どうしの近さの行列、読者像ごとの KublaPL での結果を出す

事前に決めたこと(analyze を実行する前に留意点メモへ転記すること)
  読者像 : 下の PERSONAS の6つ。どの読者像でも作者・作品名の推測は禁じ、記述は英語で書かせる
  対照   : 既定の読者像(runs/gpt_aspect/aspects.jsonl、temperature 0)を baseline として並べる。
           「読者像なし」ではない。1790年代の知識人が baseline に最も近く出ると予想する(記述的な確認)
  読みの幅 : 一節 p・観点 a について、6つの読者像の記述(SBERT ベース @6cc9279c)の
             対ごとの (1 − cos) の平均。生成の揺れは、3回の生成どうしの同じ量
  P0 : 読みの幅 > 生成の揺れ(70の一節で4観点を平均した値の対の差。一節単位のブートストラップ
       2000回の95%区間の下端 > 0)
  P1 : 読みの幅は reception が imagery より大きい(同じく対の差の95%区間の下端 > 0)
  記述的な比較(検定しない。組数が少ないため)
    - 13章の結果の安定性:揺れの3回(既定の読者像、temperature 0.7)それぞれで、GPT 軸・figure・reception の
      AUC(3 対 2)と第14の一節の AUC を出し、temperature 0 の結果と並べる(2026-11-27 追加、結果を見た後)
    - 読者像ごとの GPT 軸の AUC(影響度3 対 2、684組、textB 単位の95%区間)
    - 第14の一節(Mount Abora)の38組の中での、範囲ごとの平均百分位
      (サタンの侵入、東方の地名 505〜509、庭の描写、エンナの野、Mount Amara)と AUC(3 対 2)。
      特に、ポストコロニアル批評の読者像が東方の地名(影響度4・5)を基準より上に置くか

使い方(リポジトリの最上位で)
  python scripts/persona_reading.py generate --kubla data/STSdataset_KublaPL_3_936.csv --out runs/persona
  python scripts/persona_reading.py analyze  --kubla data/STSdataset_KublaPL_3_936.csv --out runs/persona \
      --baseline runs/gpt_aspect/aspects.jsonl
"""
import argparse, json, os, sys, time, urllib.request
from datetime import datetime, timezone
from itertools import combinations
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpt_aspect_influence as G   # noqa: E402  同じフォルダの既存スクリプト
from safety import check_ollama_url   # noqa: E402

ASPECTS = G.ASPECTS
COMMON = ("Never name or guess the author or the work, and do not mention literary history "
          "beyond what this reader would know. Write in English.")
PERSONAS = {
    "intellectual_1790s": (
        "You are an educated English reader in the 1790s. You had a classical schooling, know the Bible, "
        "Milton, Thomson and Gray, and read the reviews and contemporary travel writing about Africa and the East. "
        "You value the sublime and the picturesque, moral seriousness and correctness of taste, and your views "
        "are shaped by the debates over the French Revolution."),
    "source_critic_1920s": (
        "You are a literary scholar of the early twentieth century working in the tradition of philological "
        "source study. You read a poem by asking which earlier reading it remembers: travel narratives, classical "
        "and biblical texts, and earlier poetry. You attend to how remembered images and phrases fuse "
        "in the poet's imagination."),
    "new_critic_1960s": (
        "You are an American New Critic in the 1960s. You read the poem as an autonomous verbal object. "
        "You attend to irony, paradox, ambiguity, tension and the organic unity of images, and you exclude "
        "the author's biography, intentions and historical context."),
    "postcolonial_critic": (
        "You are a postcolonial critic writing after Edward Said's Orientalism (1978). You attend to how texts "
        "imagine the East, Africa and other distant places; to exoticism, empire and trade; to the European "
        "writer's gaze on other cultures and peoples; and to names of places and peoples as signs of cultural fantasy."),
    "japanese_scholar_2026": (
        "You are a Japanese scholar of English literature in 2026, trained in close reading in Japan. "
        "You read English poetry as a non-native reader attentive to rhythm, diction and cultural difference, "
        "and you bring comparative perspectives between the English and Japanese literary traditions."),
    "general_reader": (
        "You are an educated general reader today without specialist training in literature. You read for "
        "enjoyment and meaning and respond to vivid images, mood and story. You do not use critical "
        "terminology or knowledge of literary history."),
}
PERSONA_PROMPT = """Read the passage as the reader described above, and describe it along four aspects, one or two sentences each, in your own words (do not quote more than three words):
- imagery: the concrete images it evokes for you
- figure: its figurative structure as you see it (what is compared to or stands for what)
- emotion: its emotional tone and the strength of its impression on you
- reception: how you, as this reader, respond to it and what you notice most
Return only JSON with the keys "imagery", "figure", "emotion", "reception".

Passage:
\"\"\"{text}\"\"\""""
NOISE_SEEDS = [1, 2, 3]
NOISE_TEMP = 0.7


def chat(url, model, system, user, think, temperature, seed, timeout=900):
    body = {"model": model, "stream": False, "options": {"temperature": temperature, "seed": seed},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if think:
        body["think"] = think
    req = urllib.request.Request(check_ollama_url(url) + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=timeout))["message"]
    return msg.get("content", ""), msg.get("thinking", "")


def jobs_for(texts):
    """(条件名, system, prompt, temperature, seed) の一覧"""
    jobs = [(p, d + " " + COMMON, PERSONA_PROMPT, 0, G.SEED) for p, d in PERSONAS.items()]
    jobs += [(f"noise_s{s}", G.SYSTEM, G.ASPECT_PROMPT, NOISE_TEMP, s) for s in NOISE_SEEDS]
    return jobs


def cmd_generate(a):
    os.makedirs(a.out, exist_ok=True)
    kub = G.load_kubla(a.kubla)
    texts = {}
    for t in pd.concat([kub.textA, kub.textB]):
        texts.setdefault(G.key(t), G.norm(t))
    meta = {"model": a.model, "digest": G.ollama_digest(a.ollama_url, a.model), "think": a.think,
            "personas": PERSONAS, "common": COMMON, "persona_prompt": PERSONA_PROMPT,
            "noise": {"system": G.SYSTEM, "prompt": G.ASPECT_PROMPT, "temperature": NOISE_TEMP, "seeds": NOISE_SEEDS},
            "started": datetime.now(timezone.utc).isoformat()}
    json.dump(meta, open(os.path.join(a.out, "persona_meta.json"), "w"), ensure_ascii=False, indent=1)
    print(f"一節 {len(texts)}、{a.model} digest {meta['digest']}", flush=True)

    path = os.path.join(a.out, "persona_aspects.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line); done.add((r["cond"], r["key"]))
    todo = [(j, k) for j in jobs_for(texts) for k in texts if (j[0], k) not in done]
    print(f"済 {len(done)} / 残り {len(todo)}", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for i, ((cond, system, prompt, temp, seed), k) in enumerate(todo, 1):
            rec = {"cond": cond, "key": k, "text": texts[k], "temperature": temp, "seed": seed}
            for attempt in (1, 2):
                t0 = time.time()
                try:
                    raw, thinking = chat(a.ollama_url, a.model, system, prompt.format(text=texts[k]),
                                         a.think, temp, seed + (attempt - 1) * 100)
                except Exception as e:
                    raw, thinking = "", f"ERROR {type(e).__name__}: {e}"
                rec.update(attempts=attempt, raw=raw, thinking=thinking, seconds=round(time.time() - t0, 1))
                parsed = G.parse_json(raw, ASPECTS)
                if parsed:
                    rec["parsed"] = parsed
                    break
            rec["ok"] = "parsed" in rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"{i}/{len(todo)} {cond} ok={rec['ok']} {rec['seconds']}s", flush=True)
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    json.dump(meta, open(os.path.join(a.out, "persona_meta.json"), "w"), ensure_ascii=False, indent=1)


def zone14(c1):
    """第14の一節(Column1 494〜531)の範囲"""
    if c1 <= 504: return "satan"
    if c1 <= 509: return "far_east_4_5"
    if c1 in (526, 527): return "enna_2"
    if c1 == 530: return "amara_5"
    return "garden_3"


def cmd_analyze(a):
    from sentence_transformers import SentenceTransformer
    out = a.out
    kub = G.load_kubla(a.kubla)
    keys = sorted({G.key(t) for t in pd.concat([kub.textA, kub.textB])})
    side = {}
    for t in kub.textA: side[G.key(t)] = "kubla"
    for t, pl in zip(kub.textB, kub.pl): side.setdefault(G.key(t), "pl" if pl else "added")

    rows = [json.loads(l) for l in open(os.path.join(out, "persona_aspects.jsonl"), encoding="utf-8")]
    if a.baseline and os.path.exists(a.baseline):
        base = G.read_jsonl(a.baseline)
        rows += [{"cond": "baseline", "key": k, "ok": base[k]["ok"], "parsed": base[k].get("parsed"),
                  "raw": base[k].get("raw")} for k in keys if k in base]
    R = {(r["cond"], r["key"]): r for r in rows}
    conds = list(PERSONAS) + [f"noise_s{s}" for s in NOISE_SEEDS] + (["baseline"] if a.baseline else [])
    missing = [(c, k) for c in conds for k in keys if (c, k) not in R]
    if missing:
        sys.exit(f"記述が無い組が {len(missing)} あります(例 {missing[:3]})。generate を完了させてください")
    failed = {c: sum(not R[(c, k)]["ok"] for k in keys) for c in conds}
    print("JSON を読めず生の出力で代用:", failed)

    def desc(c, k, asp):
        r = R[(c, k)]
        return str(r["parsed"][asp]) if r["ok"] else (r.get("raw") or "")

    m = SentenceTransformer(G.BERT_NAME, revision=G.BERT_REV)
    E = {}   # (cond, aspect) -> 行列 [len(keys), dim]
    for c in conds:
        for asp in ASPECTS:
            E[(c, asp)] = m.encode([desc(c, k, asp) for k in keys], normalize_embeddings=True,
                                   batch_size=32, show_progress_bar=False)

    # --- 読みの幅と生成の揺れ
    def spread(cs, asp):
        return np.mean([1 - (E[(x, asp)] * E[(y, asp)]).sum(1) for x, y in combinations(cs, 2)], 0)
    P, N = list(PERSONAS), [f"noise_s{s}" for s in NOISE_SEEDS]
    B = pd.DataFrame({"key": keys, "side": [side[k] for k in keys]})
    for asp in ASPECTS:
        B[f"breadth_{asp}"] = spread(P, asp).astype(float)
        B[f"noise_{asp}"] = spread(N, asp).astype(float)
    B["breadth_mean"] = B[[f"breadth_{s}" for s in ASPECTS]].mean(axis=1).astype(float)
    B["noise_mean"] = B[[f"noise_{s}" for s in ASPECTS]].mean(axis=1).astype(float)
    B["text"] = [R[(P[0], k)]["text"][:120] for k in keys]
    B.to_csv(os.path.join(out, "breadth_by_passage.csv"), index=False)

    units = np.arange(len(B))
    def pdiff(x, y):
        d = G.boot(units, lambda ix: float(np.mean(x[ix] - y[ix])))
        return {"diff": round(float(np.mean(x - y)), 4), "ci95": G.ci(d)}
    res = {"failed": failed}
    p0 = pdiff(B.breadth_mean.values, B.noise_mean.values)
    res["P0"] = {"desc": "読みの幅 − 生成の揺れ(4観点の平均、70の一節)", **p0,
                 "breadth": round(float(B.breadth_mean.mean()), 4), "noise": round(float(B.noise_mean.mean()), 4),
                 "supported": bool(p0["ci95"][0] > 0)}
    p1 = pdiff(B.breadth_reception.values, B.breadth_imagery.values)
    res["P1"] = {"desc": "読みの幅 reception − imagery", **p1, "supported": bool(p1["ci95"][0] > 0)}
    res["breadth_by_aspect"] = {s: {"breadth": round(float(B[f"breadth_{s}"].mean()), 4),
                                    "noise": round(float(B[f"noise_{s}"].mean()), 4)} for s in ASPECTS}
    res["breadth_by_side"] = B.groupby("side")[["breadth_mean", "noise_mean"]].mean().round(4).to_dict(orient="index")

    # --- 読者像どうしの近さ(観点ごと、70の一節の平均コサイン)と、合意からの距離
    show = P + (["baseline"] if a.baseline else [])
    sim = {}
    for asp in ASPECTS + ["mean"]:
        M = pd.DataFrame(index=show, columns=show, dtype=float)
        for x in show:
            for y in show:
                if asp == "mean":
                    M.loc[x, y] = np.mean([(E[(x, s)] * E[(y, s)]).sum(1).mean() for s in ASPECTS])
                else:
                    M.loc[x, y] = (E[(x, asp)] * E[(y, asp)]).sum(1).mean()
        sim[asp] = M.round(3)
        M.round(4).to_csv(os.path.join(out, f"persona_similarity_{asp}.csv"))
    cons = {}
    for x in P:
        d = []
        for asp in ASPECTS:
            cen = np.mean([E[(y, asp)] for y in P], 0)
            cen /= np.linalg.norm(cen, axis=1, keepdims=True)
            d.append(1 - (E[(x, asp)] * cen).sum(1))
        cons[x] = round(float(np.mean(d)), 4)
    res["distance_to_consensus"] = cons

    # --- 読者像ごとの KublaPL(684組)での結果
    P684 = kub[kub.pl].reset_index(drop=True)
    ia = np.array([keys.index(G.key(t)) for t in P684.textA]); ib = np.array([keys.index(G.key(t)) for t in P684.textB])
    tb = P684.textB.map(G.key).values
    per = {}
    kconds = show + N                    # 揺れの3回も、13章の結果の安定性を見るために評価する
    for c in kconds:
        cos = {s: (E[(c, s)][ia] * E[(c, s)][ib]).sum(1) for s in ASPECTS}
        g = np.mean(list(cos.values()), 0)
        d = P684.assign(g=g, pct=G.pct(g))
        def auc32(ix, col="g", dd=d):
            s = dd.iloc[ix]; s = s[s.valueA.isin([2, 3])]
            return G.auc(s[col].values, s.valueA.values == 3)
        allix = np.arange(len(d))
        s14 = d[d.kublall == 14].copy()
        s14["p14"] = G.pct(s14.g)
        s14["zone"] = s14.Column1.map(zone14)
        per[c] = {"auc3v2_684": round(float(auc32(allix)), 4), "ci95": G.ci(G.boot(tb, auc32)),
                  "within_A": round(G.within(g, P684.valueA.values, P684.textA.map(G.key).values)[0], 4),
                  "aspect_auc3v2": {s: round(float(G.auc(cos[s][P684.valueA.isin([2, 3])],
                                                          P684.valueA[P684.valueA.isin([2, 3])].values == 3)), 4)
                                    for s in ASPECTS},
                  "A14_auc3v2": round(float(G.auc(s14[s14.valueA.isin([2, 3])].g,
                                                  s14[s14.valueA.isin([2, 3])].valueA.values == 3)), 4),
                  "A14_zone_pct": s14.groupby("zone").p14.mean().round(3).to_dict()}
    res["per_persona_kublapl"] = per
    # 13章の結果(既定の読者像、temperature 0)が、同じ指示の揺れの3回でも保たれるか
    stab = {}
    for c in (["baseline"] if a.baseline else []) + N:
        v = per[c]
        stab[c] = {"auc_gpt": v["auc3v2_684"], "ci95": v["ci95"], "auc_figure": v["aspect_auc3v2"]["figure"],
                   "auc_reception": v["aspect_auc3v2"]["reception"], "A14_auc": v["A14_auc3v2"],
                   "A14_far_east": v["A14_zone_pct"].get("far_east_4_5"), "A14_garden": v["A14_zone_pct"].get("garden_3")}
    ns = pd.DataFrame({c: stab[c] for c in N}).T
    res["stability"] = {"by_condition": stab,
                        "noise_range": {k: [round(float(ns[k].min()), 4), round(float(ns[k].max()), 4)]
                                        for k in ["auc_gpt", "auc_figure", "auc_reception", "A14_auc"]}}
    json.dump(res, open(os.path.join(out, "persona_results.json"), "w"), ensure_ascii=False, indent=1)

    print(json.dumps({k: res[k] for k in ("P0", "P1", "breadth_by_aspect", "breadth_by_side",
                                          "distance_to_consensus")}, ensure_ascii=False, indent=1))
    print("\n読者像どうしの近さ(4観点の平均コサイン)\n", sim["mean"].to_string())
    T = pd.DataFrame({c: {"AUC3v2": v["auc3v2_684"], "CI": v["ci95"], "within_A": v["within_A"],
                          **{f"AUC_{s[:3]}": v["aspect_auc3v2"][s] for s in ASPECTS},
                          "A14_AUC": v["A14_auc3v2"], **{f"A14_{z}": v["A14_zone_pct"].get(z) for z in
                          ["satan", "far_east_4_5", "garden_3", "enna_2", "amara_5"]}} for c, v in per.items()}).T
    print("\n読者像ごとの KublaPL(684組、第14の一節は38組の中の百分位)\n", T.to_string())
    T.to_csv(os.path.join(out, "per_persona_kublapl.csv"))
    print("\n13章の結果の安定性(baseline = temperature 0、noise_s1〜s3 = 同じ指示を temperature 0.7 で3回)\n",
          pd.DataFrame(stab).T.to_string())
    print("揺れの3回の範囲:", res["stability"]["noise_range"])

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        ax = axes[0]
        data = [B[f"breadth_{s}"] for s in ASPECTS] + [B[f"noise_{s}"] for s in ASPECTS]
        pos = [1, 2, 3, 4, 6, 7, 8, 9]
        ax.boxplot(data, positions=pos, widths=0.6)
        ax.set_xticks(pos); ax.set_xticklabels(ASPECTS + ASPECTS, rotation=30)
        ax.set_title("Breadth across personas (left) vs sampling noise (right)")
        ax.set_ylabel("mean pairwise cosine distance")
        ax = axes[1]
        M = sim["mean"].astype(float)
        im = ax.imshow(M.values, cmap="viridis")
        ax.set_xticks(range(len(M))); ax.set_xticklabels(M.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=8)
        for i in range(len(M)):
            for j in range(len(M)):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
        ax.set_title("Similarity between readings (mean cosine, 4 aspects)")
        fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
        fig.savefig(os.path.join(out, "persona_breadth.png"), dpi=150)
    except ImportError:
        print("matplotlib が無いため図は省略")
    print(f"\n出力: {out}/persona_results.json, breadth_by_passage.csv, persona_similarity_*.csv, "
          f"per_persona_kublapl.csv, persona_breadth.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--kubla", required=True); g.add_argument("--out", required=True)
    g.add_argument("--model", default="gpt-oss:120b"); g.add_argument("--think", default="medium")
    g.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://ollama:11434"))
    z = sub.add_parser("analyze")
    z.add_argument("--kubla", required=True); z.add_argument("--out", required=True)
    z.add_argument("--baseline", default="runs/gpt_aspect/aspects.jsonl")
    a = ap.parse_args()
    cmd_generate(a) if a.cmd == "generate" else cmd_analyze(a)


if __name__ == "__main__":
    main()
