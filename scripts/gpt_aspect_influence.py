#!/usr/bin/env python3
"""
gpt_aspect_influence.py — BERT 軸(文の似かた)× GPT 軸(観点別の読みの似かた)による影響分析

二段階で使う。
  generate : gpt-oss(Ollama)が各一節について4観点の記述と「作品の特定」を書き、キャッシュする
  analyze  : SBERT ベースで原文と記述を埋め込み、BERT 軸・GPT 軸・連結の類似度を出す。
             換算(0〜5、p_ge3)と連結の重み α は influenceFTv3 だけで決め、KublaPL には触れない。
             KublaPL の予測を eval_kublapl.py(このリポジトリには含まない)の --preds 形式で書き出し、
             事前に決めた H1〜H3 を判定する

事前に決めたこと(KublaPL を見る前。変更する場合は理由と日付を記録すること)
  BERT 軸 : sentence-transformers/paraphrase-mpnet-base-v2 @6cc9279c(学習なし)
  GPT 軸  : gpt-oss:120b の4観点の記述(imagery / figure / emotion / reception)を同じ SBERT で埋め込み、
            観点ごとのコサインの平均(= 正規化した観点ベクトルを連結したもののコサイン)
  連結    : cos = α·cos_BERT + (1−α)·cos_GPT。α は influenceFTv3 の spearman 最大で決める(0〜1、0.05 刻み)。
            比較用に α = 0.5 固定も出す
  換算    : influenceFTv3 の481件で等長回帰(score:影響度 0〜5、p_ge3:影響度 3〜5 である確率)
  生成失敗: 2回試して JSON が読めない一節は、本文の代わりに生の出力を全観点に使い、件数を報告する
  H1 : 『失楽園』684組で、GPT 軸が影響度3を影響度2より上に順位付ける
       (AUC[3 対 2] の95%区間 [textB 単位のブートストラップ 2000回] の下端 > 0.5)
       ※「影響度3の平均百分位が BERT より高い」は判定に使わない。BERT 軸は 3 を 2 より下に置いているので
         (AUC < 0.5)、ただ雑音の多い軸でも 0.5 に近づき「改善」して見えるため。BERT との差は参考に出す
  H2 : 684組を中央値で4象限に分けたとき、第III象限(BERT 低・GPT 高)の影響度3〜4の割合が全体より高い
       (割合の比の95%区間が 1 を含まない)
  H3 : 684組の within_A が 連結(α は influenceFTv3 で決定)> BERT 軸(差の95%区間 [textA 単位] が 0 を含まない)
  確認 : 影響度5の平均百分位が、連結で BERT 軸より下がらないこと(差の95%区間の上端 ≥ 0)
  記憶 : 作品を特定できた一節を含む組とそれ以外で H1 の値を分けて報告する

使い方(リポジトリの最上位で。data/ と runs/ は公開しない)
  python scripts/gpt_aspect_influence.py generate --kubla data/STSdataset_KublaPL_3_936.csv \
      --ftv3 data/influenceFTv3.csv --out runs/gpt_aspect
  python scripts/gpt_aspect_influence.py analyze --kubla data/STSdataset_KublaPL_3_936.csv \
      --ftv3 data/influenceFTv3.csv --out runs/gpt_aspect
"""
import argparse, hashlib, json, os, re, sys, time, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safety import check_ollama_url, redact_url   # noqa: E402

ASPECTS = ["imagery", "figure", "emotion", "reception"]
BERT_NAME = "sentence-transformers/paraphrase-mpnet-base-v2"
BERT_REV = "6cc9279c672dc57f94445ef259b28a1b736fec8f"
SEED = 0
N_BOOT = 2000

SYSTEM = ("You are a literary critic doing close reading of English poetry and prose. "
          "Never name or guess the author or the work.")
ASPECT_PROMPT = """Read the passage and describe it along four aspects, one or two sentences each, in your own words (do not quote more than three words):
- imagery: the concrete images it evokes
- figure: its figurative structure (what is compared to or stands for what)
- emotion: its emotional tone and the strength of its impression
- reception: how a late-eighteenth-century English reader would respond to it
Return only JSON with the keys "imagery", "figure", "emotion", "reception".

Passage:
\"\"\"{text}\"\"\""""
PROBE_SYSTEM = "You are an expert in English literature."
PROBE_PROMPT = """Identify the author and the work of the following passage if you can.
If you are not reasonably sure, answer "unknown". Return only JSON with the keys "author", "work", "confidence" (0 to 1).

Passage:
\"\"\"{text}\"\"\""""


# ------------------------------------------------------------------ 共通
def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def key(t):
    return hashlib.sha256(norm(t).encode("utf-8")).hexdigest()[:16]


def load_kubla(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    need = {"Column1", "textA", "textB", "valueA", "PLll"}
    miss = need - set(d.columns)
    if miss:
        sys.exit(f"KublaPL に列がありません: {sorted(miss)}")
    if not d.Column1.is_unique:
        sys.exit("KublaPL の Column1 が重複しています")
    d["pl"] = d.PLll.notna()            # 『失楽園』684組(追加252組は PLll が空)
    return d


def load_ftv3(path):
    d = pd.read_csv(path)
    need = {"sentence1", "sentence2", "label", "group_s1"}
    miss = need - set(d.columns)
    if miss:
        sys.exit(f"influenceFTv3 に列がありません: {sorted(miss)}(列: {list(d.columns)})")
    return d


def read_jsonl(path):
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            out[r["key"]] = r
    return out


def parse_json(raw, keys):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if all(k in d and str(d[k]).strip() for k in keys) else None


# ------------------------------------------------------------------ generate
def ollama_chat(url, model, system, user, think, timeout=900):
    body = {"model": model, "stream": False, "options": {"temperature": 0, "seed": SEED},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if think:
        body["think"] = think
    req = urllib.request.Request(check_ollama_url(url) + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=timeout))["message"]
    return msg.get("content", ""), msg.get("thinking", "")


def ollama_digest(url, model):
    try:
        tags = json.load(urllib.request.urlopen(check_ollama_url(url) + "/api/tags", timeout=10))
        for m in tags.get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return m.get("digest")
    except Exception as e:
        return f"取得失敗: {type(e).__name__}"
    return "見つからない"


def cmd_generate(a):
    os.makedirs(a.out, exist_ok=True)
    kub = load_kubla(a.kubla)
    texts = {}                                           # key -> (本文, 出典)
    for t in pd.concat([kub.textA, kub.textB]):
        texts.setdefault(key(t), (norm(t), "kublapl"))
    probe_keys = set(texts)                              # 作品の特定は KublaPL の一節だけ
    if a.ftv3:
        ft = load_ftv3(a.ftv3)
        for t in pd.concat([ft.sentence1, ft.sentence2]):
            texts.setdefault(key(t), (norm(t), "ftv3"))
    print(f"一節: {len(texts)}(KublaPL {len(probe_keys)})", flush=True)

    meta = {"model": a.model, "digest": ollama_digest(a.ollama_url, a.model), "think": a.think,
            "temperature": 0, "seed": SEED, "ollama_url": redact_url(a.ollama_url),
            "started": datetime.now(timezone.utc).isoformat(), "system": SYSTEM,
            "aspect_prompt": ASPECT_PROMPT, "probe_prompt": PROBE_PROMPT}
    json.dump(meta, open(os.path.join(a.out, "gen_meta.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{a.model} digest {meta['digest']}", flush=True)

    jobs = [("aspects.jsonl", SYSTEM, ASPECT_PROMPT, ASPECTS, list(texts)),
            ("probe.jsonl", PROBE_SYSTEM, PROBE_PROMPT, ["author", "work"], sorted(probe_keys))]
    for fname, system, prompt, keys, todo_keys in jobs:
        path = os.path.join(a.out, fname)
        done = read_jsonl(path)
        todo = [k for k in todo_keys if k not in done]
        print(f"{fname}: 済 {len(done)} / 残り {len(todo)}", flush=True)
        with open(path, "a", encoding="utf-8") as f:
            for i, k in enumerate(todo, 1):
                text = texts[k][0]
                rec = {"key": k, "source": texts[k][1], "text": text, "attempts": 0}
                for attempt in (1, 2):
                    t0 = time.time()
                    try:
                        raw, thinking = ollama_chat(a.ollama_url, a.model, system,
                                                    prompt.format(text=text), a.think)
                    except Exception as e:
                        raw, thinking = "", f"ERROR {type(e).__name__}: {e}"
                    rec.update(attempts=attempt, raw=raw, thinking=thinking,
                               seconds=round(time.time() - t0, 1))
                    parsed = parse_json(raw, keys)
                    if parsed:
                        rec["parsed"] = parsed
                        break
                rec["ok"] = "parsed" in rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(f"{fname} {i}/{len(todo)} ok={rec['ok']} {rec['seconds']}s", flush=True)
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    json.dump(meta, open(os.path.join(a.out, "gen_meta.json"), "w"), ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ analyze の部品
def pav(x, y, increasing=True):
    """等長回帰(PAV)。x で並べた y を単調にし、(x の区切り, 値) を返す"""
    o = np.argsort(x, kind="mergesort")
    xs, ys = np.asarray(x, float)[o], np.asarray(y, float)[o]
    if not increasing:
        ys = -ys
    vals, wts, lo = [], [], []
    for i, v in enumerate(ys):
        vals.append(v); wts.append(1.0); lo.append(i)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w; vals.pop(); wts.pop(); lo.pop()
    lo.append(len(ys))
    cx = [(xs[lo[j]] + xs[lo[j + 1] - 1]) / 2 for j in range(len(vals))]   # 各区間の中点
    v = np.array(vals) if increasing else -np.array(vals)
    return np.array(cx), v


def calib_fit(x, y):
    cx, v = pav(x, y)
    return {"x": cx.tolist(), "y": v.tolist()}


def calib_apply(c, x):
    return np.interp(x, c["x"], c["y"])                 # 範囲外は端の値


def auc(score, pos):
    """pos の組が他方より高く順位付けられる確率 (Mann-Whitney、同点は 0.5)"""
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pct(s):
    return pd.Series(s).rank(pct=True).values


def boot(units, stat, n=N_BOOT, seed=SEED):
    """units(グループの配列)単位で組を引き直し、stat(index 配列) の分布を返す"""
    rng = np.random.default_rng(seed)
    u = pd.Series(units)
    groups = [np.flatnonzero(u.values == g) for g in u.unique()]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        out.append(stat(idx))
    return np.array(out, float)


def ci(arr):
    a = arr[~np.isnan(arr)]
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]


def within(scores, labels, groups, min_n=3):
    """グループごとの spearman の平均(候補が min_n 以上で影響度が2種類以上のグループのみ)"""
    df = pd.DataFrame({"s": scores, "y": labels, "g": groups})
    r = []
    for _, d in df.groupby("g"):
        if len(d) >= min_n and d.y.nunique() > 1 and d.s.nunique() > 1:
            r.append(spearmanr(d.s, d.y)[0])
    return (float(np.mean(r)) if r else float("nan")), len(r)


# ------------------------------------------------------------------ analyze
def cmd_analyze(a):
    from sentence_transformers import SentenceTransformer
    out = a.out
    kub, ft = load_kubla(a.kubla), load_ftv3(a.ftv3)
    asp = read_jsonl(os.path.join(out, "aspects.jsonl"))
    probe = read_jsonl(os.path.join(out, "probe.jsonl"))

    need = {key(t) for t in pd.concat([kub.textA, kub.textB, ft.sentence1, ft.sentence2])}
    missing = need - set(asp)
    if missing:
        sys.exit(f"観点の記述が無い一節が {len(missing)} あります。generate を先に完了させてください")
    failed = [k for k in need if not asp[k]["ok"]]
    print(f"観点の記述: {len(need)} 一節、JSON を読めず生の出力で代用 {len(failed)}")

    texts = sorted(need)
    idx = {k: i for i, k in enumerate(texts)}
    aspect_text = {k: (asp[k]["parsed"] if asp[k]["ok"] else {s: asp[k]["raw"] or asp[k]["text"] for s in ASPECTS})
                   for k in texts}

    m = SentenceTransformer(BERT_NAME, revision=BERT_REV)
    enc = lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    U = enc([asp[k]["text"] for k in texts])                                    # 原文
    A = np.stack([enc([str(aspect_text[k][s]) for k in texts]) for s in ASPECTS], 1)   # 観点

    def sims(t1, t2):
        i = np.array([idx[key(t)] for t in t1]); j = np.array([idx[key(t)] for t in t2])
        r = {"cos_bert": (U[i] * U[j]).sum(1)}
        for n, s in enumerate(ASPECTS):
            r[f"cos_{s}"] = (A[i, n] * A[j, n]).sum(1)
        r["cos_gpt"] = np.mean([r[f"cos_{s}"] for s in ASPECTS], 0)
        return pd.DataFrame(r)

    F = pd.concat([ft.reset_index(drop=True), sims(ft.sentence1, ft.sentence2)], axis=1)
    K = pd.concat([kub.reset_index(drop=True), sims(kub.textA, kub.textB)], axis=1)

    # --- α と換算は influenceFTv3 だけで決める
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    rho_a = [spearmanr(al * F.cos_bert + (1 - al) * F.cos_gpt, F.label)[0] for al in grid]
    alpha = float(grid[int(np.nanargmax(rho_a))])
    conds = {"bert_base": ("cos_bert", None), "gpt_aspect": ("cos_gpt", None),
             f"concat_a{alpha:.2f}": (None, alpha), "concat_a0.50": (None, 0.5)}
    conds.update({f"gpt_{s}": (f"cos_{s}", None) for s in ASPECTS})
    for D in (F, K):
        for name, (col, al) in conds.items():
            D[name] = D[col] if col else al * D.cos_bert + (1 - al) * D.cos_gpt

    calibs, internal = {}, {}
    for name in conds:
        c_score = calib_fit(F[name], F.label)
        c_ge3 = calib_fit(F[name], (F.label >= 3).astype(float))
        calibs[name] = {"score": c_score, "p_ge3": c_ge3}
        rho = spearmanr(F[name], F.label)[0]
        w, nw = within(F[name], F.label, F.group_s1)
        internal[name] = {"spearman": round(float(rho), 4),
                          "ci95_group_s1": ci(boot(F.group_s1.values, lambda ix: spearmanr(F[name].values[ix], F.label.values[ix])[0])),
                          "within_s1": round(w, 4), "within_s1_n": nw}
    json.dump({"alpha_grid": dict(zip(map(float, grid), map(lambda v: round(float(v), 4), rho_a))),
               "alpha_selected": alpha, "conditions": internal, "calibrators": calibs},
              open(os.path.join(out, "internal_ftv3.json"), "w"), ensure_ascii=False, indent=1)
    print(f"α(influenceFTv3 で決定)= {alpha}")
    print(pd.DataFrame(internal).T[["spearman", "ci95_group_s1", "within_s1", "within_s1_n"]].to_string())

    # --- KublaPL の予測(eval_kublapl.py --preds の形式)
    pdir = os.path.join(out, "preds"); os.makedirs(pdir, exist_ok=True)
    for name in conds:
        P = pd.DataFrame({"Column1": K.Column1,
                          "score": np.clip(calib_apply(calibs[name]["score"], K[name]), 0, 5),
                          "p_ge3": np.clip(calib_apply(calibs[name]["p_ge3"], K[name]), 0, 1),
                          "raw_cos": K[name]})
        assert len(P) == 936 and P.Column1.is_unique
        P.to_csv(os.path.join(pdir, f"{name}.csv"), index=False)

    # --- 作品の特定(記憶の統制)
    def recognized(t, is_a, pl):
        r = probe.get(key(t))
        if not r or not r.get("ok"):
            return np.nan
        g = (str(r["parsed"].get("author", "")) + " " + str(r["parsed"].get("work", ""))).lower()
        if is_a:
            return float("coleridge" in g or "kubla" in g)
        if pl:
            return float("milton" in g or "paradise" in g)
        return float("wordsworth" in g)          # 追加の一節(ワーズワース・18世紀の軽い詩)
    K["recog_A"] = [recognized(t, True, p) for t, p in zip(K.textA, K.pl)]
    K["recog_B"] = [recognized(t, False, p) for t, p in zip(K.textB, K.pl)]
    K["recog_any"] = (K.recog_A.fillna(0) + K.recog_B.fillna(0)) > 0

    # --- 事前に決めた判定(『失楽園』684組)
    P684 = K[K.pl].reset_index(drop=True)
    cB, cG, cC = "bert_base", "gpt_aspect", f"concat_a{alpha:.2f}"
    for c in (cB, cG, cC):
        P684[f"pct_{c}"] = pct(P684[c])
    y = P684.valueA.values
    tb, ta = P684.textB.map(key).values, P684.textA.map(key).values

    def mean_pct(c, lab, ix):
        sub = P684.iloc[ix]
        sub = sub[sub.valueA == lab]
        return sub[f"pct_{c}"].mean() if len(sub) else np.nan

    res = {}
    def auc32(c, ix):
        sb = P684.iloc[ix]; sb = sb[sb.valueA.isin([2, 3])]
        return auc(sb[c].values, sb.valueA.values == 3)
    allix = np.arange(len(P684))
    aG, aB = boot(tb, lambda ix: auc32(cG, ix)), boot(tb, lambda ix: auc32(cB, ix))
    dGB = boot(tb, lambda ix: auc32(cG, ix) - auc32(cB, ix))
    res["H1"] = {"desc": "AUC(影響度3 対 2、684組)。0.5 より上なら 3 を 2 より上に順位付けている",
                 "gpt_auc": round(auc32(cG, allix), 4), "gpt_ci95": ci(aG),
                 "bert_auc": round(auc32(cB, allix), 4), "bert_ci95": ci(aB),
                 "gpt_minus_bert_ci95(参考)": ci(dGB),
                 "mean_pct_level3(参考)": {"gpt": round(mean_pct(cG, 3, allix), 4),
                                           "bert": round(mean_pct(cB, 3, allix), 4)},
                 "supported": bool(ci(aG)[0] > 0.5)}
    for flag, nm in ((True, "特定あり"), (False, "特定なし")):
        sel = np.flatnonzero(P684.recog_any.values == flag)
        g, b = auc32(cG, sel), auc32(cB, sel)
        res["H1"][nm] = {"n_level3": int(((P684.valueA == 3) & (P684.recog_any == flag)).sum()),
                         "gpt_auc": None if np.isnan(g) else round(float(g), 4),
                         "bert_auc": None if np.isnan(b) else round(float(b), 4)}
    for s_ in ASPECTS:
        res["H1"].setdefault("aspect_auc(参考)", {})[s_] = round(float(auc32(f"gpt_{s_}", allix)), 4)

    mB, mG = P684[cB].median(), P684[cG].median()
    P684["quadrant"] = np.select([(P684[cB] >= mB) & (P684[cG] >= mG), (P684[cB] >= mB) & (P684[cG] < mG),
                                  (P684[cB] < mB) & (P684[cG] >= mG)], ["I", "II", "III"], "IV")

    def ratio_III(ix):
        s = P684.iloc[ix]; hit = s.valueA.isin([3, 4])
        q = s.quadrant == "III"
        return (hit[q].mean() / hit.mean()) if q.any() and hit.mean() > 0 else np.nan
    r = boot(tb, ratio_III)
    res["H2"] = {"desc": "第III象限の影響度3〜4の割合 / 全体の割合(684組)",
                 "ratio": round(ratio_III(np.arange(len(P684))), 4), "ci95": ci(r),
                 "supported": bool(ci(r)[0] > 1),
                 "by_quadrant": P684.groupby("quadrant").valueA.agg(
                     n="count", share_3_4=lambda v: round(float(v.isin([3, 4]).mean()), 4),
                     mean_label="mean").round(3).to_dict(orient="index")}

    def wA(c, ix):
        s = P684.iloc[ix]
        return within(s[c].values, s.valueA.values, s.textA.map(key).values)[0]
    d3 = boot(ta, lambda ix: wA(cC, ix) - wA(cB, ix))
    res["H3"] = {"desc": f"within_A {cC} − {cB}(684組)", "concat": round(wA(cC, np.arange(len(P684))), 4),
                 "bert": round(wA(cB, np.arange(len(P684))), 4), "diff_ci95": ci(d3),
                 "supported": bool(ci(d3)[0] > 0)}
    d5 = boot(tb, lambda ix: mean_pct(cC, 5, ix) - mean_pct(cB, 5, ix))
    res["check_level5"] = {"desc": f"影響度5の平均百分位 {cC} − {cB}", "diff_ci95": ci(d5),
                           "ok": bool(ci(d5)[1] >= 0)}

    # 区分ごとの平均百分位(936組の中、留意点メモ12章の診断と同じ方法)
    K["category"] = np.where(K.pl, "PL " + K.valueA.astype(str), "追加 " + K.valueA.astype(str))
    diag = {c: K.assign(p=pct(K[c])).groupby("category").p.mean().round(3).to_dict()
            for c in [cB, cG, cC] + [f"gpt_{s}" for s in ASPECTS]}
    res["diagnosis_pct936"] = diag
    res["generation"] = {"passages": len(need), "aspect_json_failed": len(failed),
                         "probe_recognized_A": float(np.nanmean(K.drop_duplicates("textA").recog_A)),
                         "probe_recognized_B_PL": float(np.nanmean(K[K.pl].drop_duplicates("textB").recog_B))}
    json.dump(res, open(os.path.join(out, "hypotheses.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("H", "check"))}, ensure_ascii=False, indent=1))

    # 影響度3の21組(精読用)と、684組の全スコア
    L3 = P684[P684.valueA == 3].copy()
    for s in ASPECTS:
        L3[f"A_{s}"] = [aspect_text[key(t)][s] for t in L3.textA]
        L3[f"B_{s}"] = [aspect_text[key(t)][s] for t in L3.textB]
    cols = ["Column1", "kublall", "PLll", "valueA", "valueB", "quadrant", f"pct_{cB}", f"pct_{cG}", f"pct_{cC}",
            "recog_A", "recog_B", "textA", "textB"] + [f"{p}_{s}" for s in ASPECTS for p in ("A", "B")]
    L3[cols].sort_values(f"pct_{cG}", ascending=False).to_csv(os.path.join(out, "level3_reading.csv"), index=False)
    P684.drop(columns=["textA_image", "cat_and", "cat1", "cat2"], errors="ignore").to_csv(
        os.path.join(out, "kublapl_684_scores.csv"), index=False)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 6.5))
        for lab, mk in zip([2, 3, 4, 5], ["o", "D", "s", "^"]):
            s = P684[P684.valueA == lab]
            ax.scatter(s[cB], s[cG], s=14 if lab == 2 else 38, marker=mk, alpha=0.35 if lab == 2 else 0.9,
                       label=f"valueA {lab} (n={len(s)})")
        ax.axvline(mB, ls="--", c="gray"); ax.axhline(mG, ls="--", c="gray")
        for x, yy, t in [(.98, .98, "I"), (.98, .02, "II"), (.02, .98, "III"), (.02, .02, "IV")]:
            ax.text(x, yy, t, transform=ax.transAxes, ha="right" if x > .5 else "left",
                    va="top" if yy > .5 else "bottom", fontsize=14, color="gray")
        ax.set_xlabel("BERT axis: cosine of passages (paraphrase-mpnet-base-v2)")
        ax.set_ylabel("GPT axis: mean cosine of aspect descriptions")
        ax.set_title("KublaPL, Paradise Lost 684 pairs (valueA)"); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.tight_layout(); fig.savefig(os.path.join(out, "quadrant_684.png"), dpi=150)
    except ImportError:
        print("matplotlib が無いため散布図は省略")
    print(f"出力: {out}/preds/*.csv, internal_ftv3.json, hypotheses.json, level3_reading.csv, quadrant_684.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--kubla", required=True); g.add_argument("--ftv3")
    g.add_argument("--out", required=True)
    g.add_argument("--model", default="gpt-oss:120b"); g.add_argument("--think", default="medium")
    g.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://ollama:11434"))
    z = sub.add_parser("analyze")
    z.add_argument("--kubla", required=True); z.add_argument("--ftv3", required=True)
    z.add_argument("--out", required=True)
    a = ap.parse_args()
    np.random.seed(SEED)
    cmd_generate(a) if a.cmd == "generate" else cmd_analyze(a)


if __name__ == "__main__":
    main()
