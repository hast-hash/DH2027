#!/usr/bin/env python3
"""
drama_quadrant.py — 『辺境者たち』×『オソーリオ』の BERT 軸 × GPT 軸 4象限分析

gpt_aspect_influence.py と同じフォルダ(scripts/)に置いて使う(関数・指示文を再利用する)。
橋本(2026b)と同じく、両テクストを空行を除いて50行ごとに分け、全組(36 × 48 = 1728組)を比べる。
チャンクは0始まりで呼ぶ(2026b 図1の軸と同じ。2026-11-29 に1始まりから変更)。
組は『辺境者たち』×『オソーリオ』の順で示す(B18×O27 = 辺境者たち第18 × オソーリオ第27。2026-11-29 に変更)。
内部の列名は a = オソーリオ、b = 辺境者たちのまま(生成の記録と揃えるため)。

  generate : 各チャンク(84)について gpt-oss に4観点の記述を書かせる。
             t0(temperature 0、seed 0。13章と同じ条件)と s1〜s5(temperature 0.7、seed 1〜5)の6回。
             作品の特定(probe)も各チャンク1回。1件ごとに保存するので、止まっても再開できる
  analyze  : BERT 軸・GPT 軸・観点別の類似度、4象限、生成の揺れ、橋本(2026b)の組の位置、
             (あれば)批評家の対応表による判定を出す

事前に決めること(analyze の前に留意点メモへ転記し、日付を残す)
  BERT 軸 : SBERT ベース(paraphrase-mpnet-base-v2 @6cc9279c、学習なし)。50行チャンクは大半が
            512トークンを超えて末尾が切り捨てられるため、前半25行と後半を別々に埋め込み、
            平均して正規化したベクトルのコサインを主とする。チャンク全体を1回で埋め込んだ値
            (切り捨てあり、2026b と同じ条件)は bert_trunc として参考に出す
  GPT 軸  : 13章と同じ指示(G.SYSTEM、G.ASPECT_PROMPT)。観点ごとのコサインの平均を1回の値とし、
            s1〜s5 の5回の平均を主とする(14章の教訓)。t0 は13章との比較用
  象限    : 1728組の中央値で分ける(I: 両方高い、II: BERT 高・GPT 低、III: BERT 低・GPT 高、IV: 両方低い)
  揺れ    : 5回それぞれで象限を出し、第III象限に4回以上入った組を「安定した第III象限」とする
  補助    : 行(オソーリオ)・列(辺境者たち)の平均を引いた二重中心化の象限も出す(探索的)。
            どの相手とも近く出る「ハブ」のチャンク(2026b の第24の列)の影響を除くため
  位置づけ: モデルの検証は KublaPL などの評価データで済んでいる(留意点メモ12〜14章)。
            本スクリプトは、その性質が分かったモデルを別の作品の組に当てる応用の分析であり、正解との照合はしない。
            KublaPL で分かった性質(BERT 軸は話題と語の近さ、GPT 軸は場面の性格を捉え、個別の典拠は
            どちらも捉えない)を前提に、各象限の組を精読する
  (任意) --criteria で対応表を与えると AUC と象限ごとの割合も出す。通常の分析では使わない

使い方(リポジトリの最上位で。テキストは texts/ に各自で用意する。リポジトリには含めない)
  python scripts/drama_quadrant.py generate --a texts/Osorio_1797_Princeton.txt \\
      --b texts/Borderers_1797-99_Cornell.txt --out runs/drama
  python scripts/drama_quadrant.py analyze  --a texts/Osorio_1797_Princeton.txt \\
      --b texts/Borderers_1797-99_Cornell.txt --out runs/drama [--criteria data/osorio_borderers_criteria.csv]
  analyze の出力(reading_list.csv、drama_quadrants.html)には本文が入るので、公開しないこと

対応表(--criteria)の列: a_start, a_end, b_start, b_end(各テクストの空行を除いた行番号、1始まり、両端を含む)、
  level(1〜5 など、正の数を「対応あり」とする)、topic、source(批評家と頁)
"""
import argparse, json, os, re, sys, time, urllib.request
from datetime import datetime, timezone
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpt_aspect_influence as G   # noqa: E402
from safety import check_ollama_url, CHART_JS_TAG, CSP_META, json_for_script   # noqa: E402

ASPECTS = G.ASPECTS
CHUNK = 50
HALF = 25
CONDS = [("t0", 0.0, 0)] + [(f"s{s}", 0.7, s) for s in range(1, 6)]
SAMPLES = [c for c, _, _ in CONDS if c != "t0"]
NAMES = {"A": "Osorio", "B": "Borderers"}
RECOG = {"A": ("coleridge", "osorio", "remorse"), "B": ("wordsworth", "borderers")}
# 橋本(2026b)4章の『オソーリオ』第24 ×『辺境者たち』第43, 24, 46, 27 は、本文の内容から1始まりの数え方と判断した。
# 本スクリプトはチャンクを0始まり(2026b 図1の軸と同じ)で呼ぶので、0始まりでは次の組になる
PAPER_PAIRS = {"A": 23, "B": [42, 23, 45, 26]}


# ------------------------------------------------------------------ 共通
def chunks(path, size=CHUNK):
    lines = [l.rstrip() for l in open(path, encoding="utf-8-sig").read().replace("\r", "").split("\n") if l.strip()]
    out = []
    for i in range(0, len(lines), size):
        part = lines[i:i + size]
        out.append({"idx": len(out), "start": i + 1, "end": i + len(part), "lines": part, "text": "\n".join(part)})
    return out


def chat(url, model, system, user, think, temperature, seed, timeout=1800):
    body = {"model": model, "stream": False, "options": {"temperature": temperature, "seed": seed},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if think:
        body["think"] = think
    req = urllib.request.Request(check_ollama_url(url) + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=timeout))["message"]
    return msg.get("content", ""), msg.get("thinking", "")


def load_chunks(a):
    return {"A": chunks(a.a), "B": chunks(a.b)}


# ------------------------------------------------------------------ generate
def cmd_generate(a):
    os.makedirs(a.out, exist_ok=True)
    C = load_chunks(a)
    for s in "AB":
        print(f"{NAMES[s]}: {sum(len(c['lines']) for c in C[s])} 行、{len(C[s])} チャンク", flush=True)
    meta = {"model": a.model, "digest": G.ollama_digest(a.ollama_url, a.model), "think": a.think,
            "conds": CONDS, "chunk": CHUNK, "system": G.SYSTEM, "aspect_prompt": G.ASPECT_PROMPT,
            "probe_prompt": G.PROBE_PROMPT, "texts": {"A": a.a, "B": a.b},
            "started": datetime.now(timezone.utc).isoformat()}
    json.dump(meta, open(os.path.join(a.out, "gen_meta.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{a.model} digest {meta['digest']}", flush=True)

    jobs = [("aspects.jsonl", c, G.SYSTEM, G.ASPECT_PROMPT, ASPECTS, t, sd) for c, t, sd in CONDS]
    jobs.append(("probe.jsonl", "probe", G.PROBE_SYSTEM, G.PROBE_PROMPT, ["author", "work"], 0.0, 0))
    for fname in ("aspects.jsonl", "probe.jsonl"):
        path = os.path.join(a.out, fname)
        done = set()
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                r = json.loads(line); done.add((r["cond"], r["side"], r["idx"]))
        todo = [(j, s, c) for j in jobs if j[0] == fname for s in "AB" for c in C[s]
                if (j[1], s, c["idx"]) not in done]
        print(f"{fname}: 済 {len(done)} / 残り {len(todo)}", flush=True)
        with open(path, "a", encoding="utf-8") as f:
            for i, ((_, cond, system, prompt, keys, temp, seed), s, c) in enumerate(todo, 1):
                rec = {"cond": cond, "side": s, "idx": c["idx"], "start": c["start"], "end": c["end"],
                       "key": G.key(c["text"]), "temperature": temp, "seed": seed}
                for attempt in (1, 2):
                    t0 = time.time()
                    try:
                        raw, thinking = chat(a.ollama_url, a.model, system, prompt.format(text=c["text"]),
                                             a.think, temp, seed + (attempt - 1) * 100)
                    except Exception as e:
                        raw, thinking = "", f"ERROR {type(e).__name__}: {e}"
                    rec.update(attempts=attempt, raw=raw, thinking=thinking, seconds=round(time.time() - t0, 1))
                    parsed = G.parse_json(raw, keys)
                    if parsed:
                        rec["parsed"] = parsed
                        break
                rec["ok"] = "parsed" in rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(f"{fname} {i}/{len(todo)} {cond} {NAMES[s]}{c['idx']} ok={rec['ok']} {rec['seconds']}s",
                      flush=True)
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    json.dump(meta, open(os.path.join(a.out, "gen_meta.json"), "w"), ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ analyze
def quadrant(x, y, mx=None, my=None):
    mx = np.median(x) if mx is None else mx
    my = np.median(y) if my is None else my
    return np.select([(x >= mx) & (y >= my), (x >= mx) & (y < my), (x < mx) & (y >= my)], ["I", "II", "III"], "IV")


def double_center(M):
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def cmd_analyze(a):
    from sentence_transformers import SentenceTransformer
    out = a.out
    C = load_chunks(a)
    nA, nB = len(C["A"]), len(C["B"])
    R = {}
    for line in open(os.path.join(out, "aspects.jsonl"), encoding="utf-8"):
        r = json.loads(line); R[(r["cond"], r["side"], r["idx"])] = r
    for s in "AB":                                    # 本文が生成時と同じか確かめる
        for c in C[s]:
            r = R.get(("t0", s, c["idx"]))
            if r and r["key"] != G.key(c["text"]):
                sys.exit(f"{NAMES[s]} 第{c['idx']}チャンクの本文が生成時と違います。--a/--b と行の分け方を確認してください")
    conds = [c for c, _, _ in CONDS]
    missing = [(c, s, x["idx"]) for c in conds for s in "AB" for x in C[s] if (c, s, x["idx"]) not in R]
    if missing:
        sys.exit(f"記述が無いものが {len(missing)} あります(例 {missing[:3]})。generate を完了させてください")
    failed = {c: sum(not R[(c, s, x["idx"])]["ok"] for s in "AB" for x in C[s]) for c in conds}
    print("JSON を読めず生の出力で代用:", failed)

    def desc(c, s, i, asp):
        r = R[(c, s, i)]
        return str(r["parsed"][asp]) if r["ok"] else (r.get("raw") or "")

    m = SentenceTransformer(G.BERT_NAME, revision=G.BERT_REV)
    enc = lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    tok = m.tokenizer
    ntok = {s: [len(tok(c["text"].replace("\n", " "))["input_ids"]) for c in C[s]] for s in "AB"}
    limit = m.max_seq_length
    trunc_info = {NAMES[s]: {"over_limit": int(sum(n > limit for n in ntok[s])), "n": len(ntok[s]),
                             "median_tokens": int(np.median(ntok[s])), "max_tokens": int(max(ntok[s]))} for s in "AB"}
    print(f"SBERT の上限 {limit} トークン。超えるチャンク:", trunc_info)

    def bert_vecs(s):
        full = enc([G.norm(c["text"]) for c in C[s]])
        h1 = enc([G.norm(" ".join(c["lines"][:HALF])) for c in C[s]])
        h2 = enc([G.norm(" ".join(c["lines"][HALF:])) if len(c["lines"]) > HALF else G.norm(" ".join(c["lines"]))
                  for c in C[s]])
        hv = h1 + h2
        return full, hv / np.linalg.norm(hv, axis=1, keepdims=True)
    fA, hA = bert_vecs("A"); fB, hB = bert_vecs("B")
    M = {"bert": hA @ hB.T, "bert_trunc": fA @ fB.T}

    E = {(c, s, asp): enc([desc(c, s, x["idx"], asp) for x in C[s]]) for c in conds for s in "AB" for asp in ASPECTS}
    for c in conds:
        for asp in ASPECTS:
            M[f"{c}_{asp}"] = E[(c, "A", asp)] @ E[(c, "B", asp)].T
        M[f"gpt_{c}"] = np.mean([M[f"{c}_{asp}"] for asp in ASPECTS], 0)
    M["gpt"] = np.mean([M[f"gpt_{c}"] for c in SAMPLES], 0)                         # 主の GPT 軸
    for asp in ASPECTS:
        M[f"gpt_{asp}"] = np.mean([M[f"{c}_{asp}"] for c in SAMPLES], 0)
    M["bert_dc"], M["gpt_dc"] = double_center(M["bert"]), double_center(M["gpt"])

    ia, ib = np.meshgrid(np.arange(nA), np.arange(nB), indexing="ij")
    P = pd.DataFrame({"a": ia.ravel(), "b": ib.ravel()})                              # 0始まり(2026b 図1の軸と同じ)
    P["a_lines"] = [f"{C['A'][i]['start']}-{C['A'][i]['end']}" for i in ia.ravel()]
    P["b_lines"] = [f"{C['B'][j]['start']}-{C['B'][j]['end']}" for j in ib.ravel()]
    keep = ["bert", "bert_trunc", "gpt", "gpt_t0"] + [f"gpt_{c}" for c in SAMPLES] + [f"gpt_{s}" for s in ASPECTS] \
        + ["bert_dc", "gpt_dc"]
    for k in keep:
        P[k] = M[k].ravel()
    for k in ["bert", "bert_trunc", "gpt", "gpt_t0", "bert_dc", "gpt_dc"]:
        P[f"pct_{k}"] = G.pct(P[k])
    P["quadrant"] = quadrant(P.bert.values, P.gpt.values)
    P["quadrant_dc"] = quadrant(P.bert_dc.values, P.gpt_dc.values)
    P["quadrant_t0"] = quadrant(P.bert.values, P.gpt_t0.values)
    for c in SAMPLES:
        P[f"q_{c}"] = quadrant(P.bert.values, P[f"gpt_{c}"].values)
    P["n_III"] = sum((P[f"q_{c}"] == "III").astype(int) for c in SAMPLES)
    P["n_II"] = sum((P[f"q_{c}"] == "II").astype(int) for c in SAMPLES)
    P["gap"] = P.pct_gpt - P.pct_bert                                                 # 正 = GPT 軸だけが近いとみる

    res = {"chunks": {NAMES[s]: len(C[s]) for s in "AB"}, "pairs": len(P), "json_failed": failed,
           "bert_truncation": trunc_info}
    # --- 作品の特定(記憶の統制)
    pr = os.path.join(out, "probe.jsonl")
    if os.path.exists(pr):
        rec = {s: [] for s in "AB"}
        for line in open(pr, encoding="utf-8"):
            r = json.loads(line)
            if r.get("ok"):
                g = (str(r["parsed"].get("author", "")) + " " + str(r["parsed"].get("work", ""))).lower()
                if any(w in g for w in RECOG[r["side"]]):
                    rec[r["side"]].append(r["idx"])
        res["probe_recognized"] = {NAMES[s]: sorted(rec[s]) for s in "AB"}
        P["recog_any"] = P.a.isin(rec["A"]) | P.b.isin(rec["B"])
    # --- 軸どうしの関係と、生成の揺れ
    res["axis_spearman"] = {"bert_vs_gpt": round(float(spearmanr(P.bert, P.gpt)[0]), 4),
                            "bert_vs_bert_trunc": round(float(spearmanr(P.bert, P.bert_trunc)[0]), 4),
                            "gpt_vs_gpt_t0": round(float(spearmanr(P.gpt, P.gpt_t0)[0]), 4)}
    sp = [spearmanr(P[f"gpt_{x}"], P[f"gpt_{y}"])[0] for x, y in combinations(SAMPLES, 2)]
    top = lambda col, n=50: set(P.nlargest(n, col).index)
    ov = [len(top(f"gpt_{x}") & top(f"gpt_{y}")) / 50 for x, y in combinations(SAMPLES, 2)]
    res["sampling_stability"] = {
        "spearman_between_samples": [round(float(min(sp)), 4), round(float(np.mean(sp)), 4), round(float(max(sp)), 4)],
        "top50_overlap_between_samples": [round(min(ov), 3), round(float(np.mean(ov)), 3), round(max(ov), 3)],
        "quadrant_III_mean_axis": int((P.quadrant == "III").sum()),
        "quadrant_III_stable_ge4of5": int((P.n_III >= 4).sum()),
        "quadrant_II_stable_ge4of5": int((P.n_II >= 4).sum())}
    # --- ハブ(どの相手とも近く出るチャンク)
    rowm = {k: pd.Series(M[k].mean(1), index=range(nA)) for k in ("bert", "bert_trunc", "gpt")}
    colm = {k: pd.Series(M[k].mean(0), index=range(nB)) for k in ("bert", "bert_trunc", "gpt")}
    res["hubs"] = {f"{NAMES['B']}_top5": {k: [int(i) for i in v.nlargest(5).index] for k, v in colm.items()},
                   f"{NAMES['A']}_top5": {k: [int(i) for i in v.nlargest(5).index] for k, v in rowm.items()}}
    # --- 橋本(2026b)の組
    pa, pbs = PAPER_PAIRS["A"], PAPER_PAIRS["B"]
    chk = {}
    for shift, label in ((0, "本文の内容から採用(論文の辺境者たち第43, 24, 46, 27 × オソーリオ第24)"),
                         (1, "論文の数字をそのまま0始まりとした場合(参考)")):
        ai = pa + shift
        rows = []
        for b in pbs:
            bi = b + shift
            r = P[(P.a == ai) & (P.b == bi)].iloc[0]
            rows.append({"pair": f"{NAMES['B']}{bi}×{NAMES['A']}{ai}", "lines": f"{r.b_lines} × {r.a_lines}",
                         **{k: round(float(r[f"pct_{k}"]), 3) for k in ("bert", "bert_trunc", "gpt", "bert_dc", "gpt_dc")},
                         "quadrant": r.quadrant, "quadrant_dc": r.quadrant_dc, "n_III": int(r.n_III)})
        chk[label] = rows
    res["paper_2026b_pairs"] = chk
    # --- 批評家の対応表(あれば)
    if a.criteria:
        res["criteria"] = criteria_eval(a.criteria, C, P)

    # --- 精読用の一覧:各象限で、軸のずれが大きい組と、両軸とも高い組
    def row_out(r):
        d = {k: r[k] for k in ["b", "a", "b_lines", "a_lines", "quadrant", "quadrant_dc", "n_III", "n_II",
                               "pct_bert", "pct_gpt", "pct_bert_trunc", "pct_gpt_dc", "pct_bert_dc", "gap"]}
        if "crit_level" in P:
            d.update(crit_level=r.crit_level, crit_topic=r.crit_topic)
        d["B_head"] = " / ".join(C["B"][int(r.b)]["lines"][:4])
        d["A_head"] = " / ".join(C["A"][int(r.a)]["lines"][:4])
        for asp in ASPECTS:
            d[f"B_{asp}"] = desc("t0", "B", int(r.b), asp)
            d[f"A_{asp}"] = desc("t0", "A", int(r.a), asp)
        return d
    pick = pd.concat([P[P.quadrant == "III"].nlargest(a.top, "gap").assign(list="III_gap"),
                      P[P.quadrant == "II"].nsmallest(a.top, "gap").assign(list="II_gap"),
                      P.assign(s=P.pct_bert + P.pct_gpt).nlargest(a.top, "s").assign(list="I_both"),
                      P[P.quadrant_dc == "III"].assign(g=P.pct_gpt_dc - P.pct_bert_dc).nlargest(a.top, "g")
                      .assign(list="III_dc")])
    pd.DataFrame([{"list": r.list, **row_out(r)} for _, r in pick.iterrows()]).to_csv(
        os.path.join(out, "reading_list.csv"), index=False)
    P[["b", "a", "b_lines", "a_lines"] + [c for c in P.columns if c not in ("a", "b", "a_lines", "b_lines")]].to_csv(
        os.path.join(out, "pairs_1728.csv"), index=False)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

    marks = parse_marks(a.mark, nA, nB)
    figures(P, M, C, nA, nB, out, marks)
    html(P, C, R, out, marks)
    print(f"出力: {out}/summary.json, pairs_1728.csv, reading_list.csv, heatmaps.png, similarity_heatmaps.png, quadrant_1728.png, "
          f"drama_quadrants.html")


def criteria_eval(path, C, P):
    """対応表の行範囲を、重なるチャンクの組に割り当てる(組ごとに最大の level)"""
    T = pd.read_csv(path)
    need = {"a_start", "a_end", "b_start", "b_end", "level"}
    if need - set(T.columns):
        sys.exit(f"対応表に列がありません: {sorted(need - set(T.columns))}")
    lev, topic = {}, {}
    for _, t in T.iterrows():
        As = [c["idx"] for c in C["A"] if c["start"] <= t.a_end and c["end"] >= t.a_start]
        Bs = [c["idx"] for c in C["B"] if c["start"] <= t.b_end and c["end"] >= t.b_start]
        for x in As:
            for y in Bs:
                if t.level > lev.get((x, y), 0):
                    lev[(x, y)] = float(t.level); topic[(x, y)] = str(t.get("topic", ""))
    P["crit_level"] = [lev.get((x, y), 0.0) for x, y in zip(P.a, P.b)]
    P["crit_topic"] = [topic.get((x, y), "") for x, y in zip(P.a, P.b)]
    pos = P.crit_level > 0
    out = {"rows": len(T), "pairs_with_correspondence": int(pos.sum())}
    for k in ("bert", "bert_trunc", "gpt", "gpt_t0", "bert_dc", "gpt_dc") + tuple(f"gpt_{s}" for s in ASPECTS):
        val = G.auc(P[k].values, pos.values)
        bs = G.boot(P.a.values, lambda ix, k=k: G.auc(P[k].values[ix], pos.values[ix]))
        out[f"auc_{k}"] = {"auc": round(float(val), 4), "ci95_by_osorio_chunk": G.ci(bs)}
    out["by_quadrant"] = P.groupby("quadrant").apply(
        lambda d: {"n": len(d), "share_pos": round(float((d.crit_level > 0).mean()), 4)}).to_dict()
    return out


def figures(P, M, C, nA, nB, out, marks=()):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib が無いため図は省略"); return
    pm = lambda k: P.sort_values(["a", "b"])[f"pct_{k}"].values.reshape(nA, nB).T     # 行 = 辺境者たち
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    for ax, (k, t, cm) in zip(axes, [("bert", "BERT axis (percentile)", "viridis"),
                                     ("gpt", "GPT axis, mean of 5 samples (percentile)", "viridis"),
                                     (None, "GPT pct - BERT pct (red = GPT only)", "RdBu_r")]):
        Z = pm(k) if k else pm("gpt") - pm("bert")
        im = ax.imshow(Z, aspect="auto", cmap=cm, vmin=0 if k else -1, vmax=1,
                       extent=(-0.5, nA - 0.5, nB - 0.5, -0.5))
        ax.set_xlabel("Osorio 50-line chunk (0-based)"); ax.set_ylabel("Borderers 50-line chunk (0-based)")
        ax.set_title(t, fontsize=10); fig.colorbar(im, ax=ax, fraction=0.046)
    pa = PAPER_PAIRS["A"]
    for b in PAPER_PAIRS["B"]:
        for ax in axes:
            ax.plot(pa, b, marker="s", mfc="none", mec="red", ms=8, mew=1.2)
    for a_, b_ in marks:
        for ax in axes:
            ax.plot(a_, b_, marker="o", mfc="none", mec="#2a78d6", ms=10, mew=1.6)
        axes[2].annotate(f"B{b_}xO{a_}", (a_, b_), fontsize=7, color="#2a78d6", xytext=(6, -6), textcoords="offset points")
    fig.suptitle("Borderers x Osorio, 1728 pairs (red squares = Hashimoto 2026b pairs; blue circles = marked pairs)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "heatmaps.png"), dpi=150); plt.close(fig)

    # 類似度(コサインそのもの)のヒートマップ。縦 = 辺境者たち、横 = オソーリオ。色の範囲は各図の最小〜最大
    raw = lambda k: P.sort_values(["a", "b"])[k].values.reshape(nA, nB).T
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    for ax, (k, t) in zip(axes, [("bert", "BERT axis: cosine (two half-chunk embeddings)"),
                                 ("bert_trunc", "BERT axis: cosine, whole chunk truncated at 512 tokens (as in 2026b)"),
                                 ("gpt", "GPT axis: cosine of aspect descriptions (mean of 5 samples)")]):
        Z = raw(k)
        im = ax.imshow(Z, aspect="auto", cmap="viridis", vmin=float(Z.min()), vmax=float(Z.max()),
                       extent=(-0.5, nA - 0.5, nB - 0.5, -0.5))
        ax.set_xlabel("Osorio 50-line chunk (0-based)"); ax.set_ylabel("Borderers 50-line chunk (0-based)")
        ax.set_title(t, fontsize=9); fig.colorbar(im, ax=ax, fraction=0.046, label="cosine similarity")
        for b in PAPER_PAIRS["B"]:
            ax.plot(pa, b, marker="s", mfc="none", mec="red", ms=8, mew=1.2)
        for a_, b_ in marks:
            ax.plot(a_, b_, marker="o", mfc="none", mec="#2a78d6", ms=10, mew=1.6)
            ax.annotate(f"B{b_}xO{a_}", (a_, b_), fontsize=7, color="#2a78d6", xytext=(6, -6), textcoords="offset points")
    fig.suptitle("Borderers (y) x Osorio (x): cosine similarity, 1728 pairs (colour range = min to max of each panel; "
                 "red squares = 2026b pairs; blue circles = marked pairs)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "similarity_heatmaps.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6.8))
    st = P.n_III >= 4
    ax.scatter(P.pct_bert[~st], P.pct_gpt[~st], s=8, c="#b4b2a9", alpha=0.5, label="other pairs")
    ax.scatter(P.pct_bert[st], P.pct_gpt[st], s=26, c="#eb6834", marker="D", label="quadrant III in >=4 of 5 samples")
    if "crit_level" in P:
        cp = P.crit_level > 0
        ax.scatter(P.pct_bert[cp], P.pct_gpt[cp], s=60, facecolors="none", edgecolors="#2a78d6",
                   linewidths=1.3, label="critics' correspondence")
    for b in PAPER_PAIRS["B"]:
        r = P[(P.a == PAPER_PAIRS["A"]) & (P.b == b)].iloc[0]
        ax.scatter(r.pct_bert, r.pct_gpt, s=70, marker="s", facecolors="none", edgecolors="red", linewidths=1.4)
        ax.annotate(f"B{r.b}xO{r.a}", (r.pct_bert, r.pct_gpt), fontsize=7, xytext=(4, 3), textcoords="offset points")
    for i, (a_, b_) in enumerate(marks):
        r = P[(P.a == a_) & (P.b == b_)].iloc[0]
        ax.scatter(r.pct_bert, r.pct_gpt, s=90, facecolors="none", edgecolors="#2a78d6", linewidths=1.8,
                   label="marked pairs" if i == 0 else None)
        ax.annotate(f"B{b_}xO{a_}", (r.pct_bert, r.pct_gpt), fontsize=8, color="#2a78d6", xytext=(5, -9),
                    textcoords="offset points")
    ax.axvline(0.5, ls="--", c="gray", lw=0.8); ax.axhline(0.5, ls="--", c="gray", lw=0.8)
    for x, y, t in [(.02, .98, "III"), (.98, .98, "I"), (.02, .02, "IV"), (.98, .02, "II")]:
        ax.text(x, y, t, transform=ax.transAxes, ha="left" if x < .5 else "right",
                va="top" if y > .5 else "bottom", color="gray", fontsize=12)
    ax.set_xlabel("BERT axis (percentile among 1728 pairs; mean of two half-chunk embeddings)")
    ax.set_ylabel("GPT axis (percentile; mean of 5 samples)")
    ax.set_title("Borderers x Osorio: quadrants at the medians (red squares = 2026b pairs; blue circles = marked)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(os.path.join(out, "quadrant_1728.png"), dpi=150); plt.close(fig)


HTML = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
__CSP__
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>『辺境者たち』×『オソーリオ』の4象限</title>
<style>
:root{--bg:#fcfcfb;--fg:#0b0b0b;--mu:#52514e;--bd:#c3c2b7;--card:#fff;--mk:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#151515;--fg:#f0efec;--mu:#c3c2b7;--bd:#383835;--card:#1f1f1f;--mk:#6aa6ec}}
body{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;margin:24px;max-width:1150px}
select,input,button{font-size:14px;padding:4px 8px;margin-right:12px;background:var(--card);color:var(--fg);border:1px solid var(--bd);border-radius:6px}
button{cursor:pointer}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:6px 0;margin:8px 0}
#mk{width:300px}
#mlist button{margin:4px 6px 0 0;border-color:var(--mk);color:var(--mk)}
#wrap{position:relative;height:540px;margin-top:12px}
#vals{margin-top:16px;font-size:13px;overflow-x:auto}
#vals table{border-collapse:collapse}#vals td,#vals th{border:1px solid var(--bd);padding:3px 8px;text-align:right}#vals th{font-weight:500}
#detail{margin-top:12px;display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:760px){#detail{grid-template-columns:1fr}}
.box{padding:12px 16px;border:1px solid var(--bd);border-radius:8px;background:var(--card);font-size:13px;line-height:1.55;white-space:pre-wrap;max-height:520px;overflow:auto}
.mu{color:var(--mu)}
</style></head><body>
<h2 style="font-weight:500">『辺境者たち』×『オソーリオ』の4象限(50行ごと、1728組)</h2>
<p class="mu">チャンクは0始まりで、組は B(辺境者たち)× O(オソーリオ)の順。両軸とも1728組の中の百分位。破線(0.5)が象限の境界。橙は5回の生成のうち4回以上で第III象限に入った組、赤い四角は 2026b の組、青い丸は指定した組。点か指定した組のボタンを押すと、値と両方の本文・記述(t0)が下に出る。</p>
<div class="row">
<label>『辺境者たち』 <select id="rb"></select></label>
<label>『オソーリオ』 <select id="ra"></select></label>
<label>軸 <select id="ax"><option value="m">BERT × GPT(5回平均)</option><option value="dc">二重中心化(探索的)</option></select></label>
</div>
<div class="row"><label>指定した組(辺境者たち-オソーリオ、カンマ区切り) <input id="mk" value="__MARK__"></label><button id="mkb">示す</button></div>
<div id="mlist"></div>
<div id="wrap"><canvas id="cv"></canvas></div>
<div id="vals"></div>
<div id="detail"><div class="box mu" id="da">点を押すか、両方のチャンクを選んでください。</div><div class="box" id="db"></div></div>
__CHARTJS__
<script>
const P=__PAIRS__, CA=__CA__, CB=__CB__, NB=CB.length;
const $=id=>document.getElementById(id), ra=$('ra'), rb=$('rb'), ax=$('ax'), mu='#898781';
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
ra.add(new Option('すべて','all')); CA.forEach((c,i)=>ra.add(new Option(i+'('+c.l+'):'+c.h.slice(0,36)+'…',i)));
rb.add(new Option('すべて','all')); CB.forEach((c,i)=>rb.add(new Option(i+'('+c.l+'):'+c.h.slice(0,36)+'…',i)));
const get=(a,b)=>P[a*NB+b];
let marks=[];
function parseMarks(){marks=[];($('mk').value.match(/\\d+\\s*[-:×x*]\\s*\\d+/g)||[]).forEach(t=>{const [b,a]=t.split(/\\s*[-:×x*]\\s*/).map(Number);
  if(a<CA.length&&b<NB&&!marks.some(m=>m.a===a&&m.b===b)) marks.push({a,b});});
  $('mlist').innerHTML=''; marks.forEach(m=>{const bt=document.createElement('button');bt.textContent=`B${m.b} × O${m.a}`;bt.onclick=()=>show(get(m.a,m.b));$('mlist').appendChild(bt);});}
const quad={id:'q',afterDraw(c){const {ctx,scales:{x,y}}=c;ctx.save();ctx.strokeStyle=mu;ctx.setLineDash([5,4]);ctx.beginPath();
ctx.moveTo(x.getPixelForValue(.5),y.top);ctx.lineTo(x.getPixelForValue(.5),y.bottom);ctx.moveTo(x.left,y.getPixelForValue(.5));ctx.lineTo(x.right,y.getPixelForValue(.5));ctx.stroke();
ctx.setLineDash([]);ctx.fillStyle=mu;ctx.font='13px sans-serif';ctx.fillText('III',x.left+6,y.top+16);ctx.fillText('I',x.right-14,y.top+16);ctx.fillText('IV',x.left+6,y.bottom-6);ctx.fillText('II',x.right-18,y.bottom-6);
const ds=c.data.datasets.find(d=>d.mark);if(ds){ctx.fillStyle=css('--mk');ctx.font='12px sans-serif';ds.data.forEach(p=>ctx.fillText(`B${p.r.b}×O${p.r.a}`,x.getPixelForValue(p.x)+9,y.getPixelForValue(p.y)-7));}
ctx.restore();}};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const box=(t,c,n)=>`<b>${t} ${n}</b>(${c.l}行)\\n<span class="mu">imagery:</span> ${esc(c.d.imagery)}\\n<span class="mu">figure:</span> ${esc(c.d.figure)}\\n<span class="mu">emotion:</span> ${esc(c.d.emotion)}\\n<span class="mu">reception:</span> ${esc(c.d.reception)}\\n\\n${esc(c.t)}`;
const f=v=>v.toFixed(2);
function show(r){
 $('vals').innerHTML=`<table><tr><th>組</th><th>BERT 軸</th><th>GPT 軸</th><th>象限</th><th>第III象限の回数</th><th>二重中心化 BERT</th><th>二重中心化 GPT</th><th>二重中心化の象限</th><th>imagery</th><th>figure</th><th>emotion</th><th>reception</th></tr>
 <tr><td>B${r.b} × O${r.a}</td><td>${f(r.x)}</td><td>${f(r.y)}</td><td>${r.q}</td><td>${r.n}/5</td><td>${f(r.xd)}</td><td>${f(r.yd)}</td><td>${r.qd}</td>${r.s.map(v=>`<td>${f(v)}</td>`).join('')}</tr></table>
 <span class="mu">値は1728組の中の百分位。imagery〜reception は GPT 軸の観点別(5回平均)。</span>`;
 $('da').classList.remove('mu'); $('da').innerHTML=box('辺境者たち',CB[r.b],r.b); $('db').innerHTML=box('オソーリオ',CA[r.a],r.a);}
let ch;
function draw(){const ka=ra.value, kb=rb.value, dc=ax.value==='dc', all=ka==='all'&&kb==='all';
 const rows=P.filter(r=>(ka==='all'||r.a==+ka)&&(kb==='all'||r.b==+kb));
 const pt=r=>({x:dc?r.xd:r.x,y:dc?r.yd:r.y,r:r});
 const ds=[{label:'他',data:rows.filter(r=>r.n<4).map(pt),backgroundColor:'#b4b2a9',pointRadius:all?2:4},
           {label:'安定した第III象限',data:rows.filter(r=>r.n>=4).map(pt),backgroundColor:'#eb6834',pointStyle:'rectRot',pointRadius:all?4:7},
           {label:'2026b の組',data:rows.filter(r=>r.p).map(pt),backgroundColor:'rgba(0,0,0,0)',borderColor:'#e0302a',borderWidth:2,pointStyle:'rect',pointRadius:9},
           {label:'指定した組',mark:true,data:marks.map(m=>pt(get(m.a,m.b))),backgroundColor:'rgba(0,0,0,0)',borderColor:css('--mk'),borderWidth:2.5,pointRadius:8}];
 if(ch) ch.destroy();
 ch=new Chart($('cv'),{type:'scatter',data:{datasets:ds},plugins:[quad],options:{responsive:true,maintainAspectRatio:false,animation:false,
  plugins:{legend:{labels:{color:mu}},tooltip:{callbacks:{label:c=>`B${c.raw.r.b} × O${c.raw.r.a}  BERT ${f(c.raw.x)} / GPT ${f(c.raw.y)}  III ${c.raw.r.n}/5`}}},
  onClick:(e,els)=>{if(els.length) show(ch.data.datasets[els[0].datasetIndex].data[els[0].index].r);},
  scales:{x:{min:-.03,max:1.03,title:{display:true,text:dc?'BERT 軸(二重中心化、百分位)':'BERT 軸(百分位)',color:mu},ticks:{color:mu,stepSize:.25}},
          y:{min:-.03,max:1.03,title:{display:true,text:dc?'GPT 軸(二重中心化、百分位)':'GPT 軸(百分位)',color:mu},ticks:{color:mu,stepSize:.25}}}}});
 if(ka!=='all'&&kb!=='all') show(get(+ka,+kb));}
ra.onchange=draw; rb.onchange=draw; ax.onchange=draw;
$('mkb').onclick=()=>{parseMarks();draw();}; $('mk').onkeydown=e=>{if(e.key==='Enter'){parseMarks();draw();}};
parseMarks(); draw();
</script></body></html>"""


def html(P, C, R, out, marks):
    pp = {(PAPER_PAIRS["A"], b) for b in PAPER_PAIRS["B"]}
    asp = {s: G.pct(P[f"gpt_{s}"]) for s in ASPECTS}
    P = P.sort_values(["a", "b"]).reset_index(drop=True)           # P[a*48+b] で引けるように
    pairs = [{"a": int(r.a), "b": int(r.b), "x": round(float(r.pct_bert), 3), "y": round(float(r.pct_gpt), 3),
              "xd": round(float(r.pct_bert_dc), 3), "yd": round(float(r.pct_gpt_dc), 3), "n": int(r.n_III),
              "q": r.quadrant, "qd": r.quadrant_dc, "s": [round(float(asp[s][i]), 3) for s in ASPECTS],
              "p": (int(r.a), int(r.b)) in pp} for i, r in P.iterrows()]
    def cinfo(s):
        res = []
        for c in C[s]:
            r = R[("t0", s, c["idx"])]
            d = r["parsed"] if r["ok"] else {k: r.get("raw", "") for k in ASPECTS}
            res.append({"l": f"{c['start']}-{c['end']}", "h": c["lines"][0], "t": c["text"], "d": d})
        return res
    # 本文や生成した記述に </script> などが含まれても HTML が壊れないよう、<script> 用に逃がした JSON を埋め込む
    page = (HTML.replace("__CSP__", CSP_META).replace("__CHARTJS__", CHART_JS_TAG)
            .replace("__PAIRS__", json_for_script(pairs))
            .replace("__CA__", json_for_script(cinfo("A"), ensure_ascii=False))
            .replace("__CB__", json_for_script(cinfo("B"), ensure_ascii=False))
            .replace("__MARK__", ", ".join(f"{int(b)}-{int(a)}" for a, b in marks)))
    with open(os.path.join(out, "drama_quadrants.html"), "w", encoding="utf-8") as fh:   # 本文を含むので公開しない
        fh.write(page)


def parse_marks(text, nA, nB):
    """辺境者たち-オソーリオの順:'18-27, 43-34' → 内部の (オソーリオ, 辺境者たち) = [(27, 18), (34, 43)](0始まり)"""
    out = []
    for t in re.findall(r"\d+\s*[-:x×*]\s*\d+", text or ""):
        b, a = map(int, re.split(r"\s*[-:x×*]\s*", t))
        if a >= nA or b >= nB:
            sys.exit(f"--mark の組 {b}-{a} が範囲外です(辺境者たち 0〜{nB - 1}、オソーリオ 0〜{nA - 1})")
        if (a, b) not in out:
            out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--a", required=True, help="Osorio_1797_Princeton.txt")
        p.add_argument("--b", required=True, help="Borderers_1797-99_Cornell.txt")
        p.add_argument("--out", required=True)
        if name == "generate":
            p.add_argument("--model", default="gpt-oss:120b"); p.add_argument("--think", default="medium")
            p.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://ollama:11434"))
        else:
            p.add_argument("--criteria"); p.add_argument("--top", type=int, default=15)
            p.add_argument("--mark", default="18-27, 43-34, 46-32",
                           help="図と HTML で示す組(0始まり、辺境者たち-オソーリオ、カンマ区切り)。HTML でも変えられる")
    a = ap.parse_args()
    np.random.seed(G.SEED)
    cmd_generate(a) if a.cmd == "generate" else cmd_analyze(a)


if __name__ == "__main__":
    main()
