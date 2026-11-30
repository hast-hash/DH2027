#!/usr/bin/env python3
"""
combine_kublapl.py — KublaPL で TF-IDF(T)・BERT 軸(B)・GPT 軸(G)の組み合わせを探す

gpt_aspect_influence.py と同じフォルダ(scripts/)に置く。読むだけで、書き込むのは --out の下だけ。
nltk が無い環境では、同じフォルダの porter_stem.py(nltk の Porter ステマーを同梱したもの)を使う。
TF-IDF と回帰は numpy・scipy による実装で、scikit-learn と同じ結果になることを確かめてある。

  語の軸(三つを並べ、それぞれを B・G と組み合わせて探す)
  T : 2022年の TF-IDF の方法(小文字化・句読点除去・Porter ステミング、stop_words='english'、
      smooth_idf=False、KublaPL の70の一節を合わせて学習)のコサイン。--archaic で古い代名詞も除く版を足す
  C : 文字 n-gram(単語の中の3〜5文字、sublinear_tf)の TF-IDF のコサイン。古い綴りや語形の揺れに強く、
      短い一節でも0になりにくい
  R : まれな語の一致。両方に現れる「まれな語」(ステミング後の内容語)の IDF の和を、両方の内容語の数の
      幾何平均で割った値。IDF は --ref-corpus のコーパス(.txt を50行ずつ1文書とする)から計算し、
      文書の --rare-max-df(既定 1%)以下にしか現れない語を「まれ」とする。コーパスを渡さない場合は
      70の一節から計算し、3つ以下の一節にしか現れない語を「まれ」とする(参考)。
      対象の作品そのもの(クブラ・カーン、失楽園)はコーパスに入れないこと
  P : R に、固有名詞どうしの綴りの近さを加えたもの。固有名詞は「大文字で始まり、参照コーパスで小文字では
      一度も現れない語」(行頭の語は、参照コーパスで大文字の形が現れる場合だけ)。固有名詞どうしは、
      文字 2〜4-gram のコサインが --proper-sim(既定 0.35)以上なら一致とみなす(例:Abyssinian〜Abassin)。
      ふつうの珍しい語は R と同じく語幹の完全一致だけを数える(綴りの近さで結ぶと、chasm〜cham、
      miles〜tiles のような偶然の一致が多くなるため)
  B : SBERT ベース(paraphrase-mpnet-base-v2 @6cc9279c、学習なし)の原文のコサイン
  G : gpt-oss の4観点の記述を同じ SBERT で埋め込んだ観点平均のコサイン。
      既定の読者像の4回の生成(t0 = aspects.jsonl、s1〜s3 = persona_aspects.jsonl の noise_s1〜s3)の平均。
      t0 だけの値(G_t0)も参考に出す

探すもの(どれも「影響度の高い組ほど高い値」になるかで比べる)
  単独    : 語の軸(T、C、R のどれか)、B、G
  重み付き和: 百分位の w_T·T + w_B·B + w_G·G(重みは 0.1 刻みの66通り)。元の値と、ハブの補正(二重中心化)後の値
  規則    : 最大(どれかが高い)、最小(すべてが高い)、幾何平均、中央値を超えた軸の数(8区画の数え方)
  学習    : 8区画を訓練データの平均影響度で並べる順位、ロジスティック回帰(影響度3以上)、
            交互作用つきのリッジ回帰(影響度)

評価(KublaPL を調整に使うので、交差検証の値を主に読む)
  主指標  : 『失楽園』684組での valueA とのスピアマン相関
  ほか    : 936組のスピアマン、within_A(クブラ・カーンの一節ごとの順位相関の平均)、
            AUC(影響度3 対 2)、AUC(影響度4・5 対 2)
  交差検証: クブラ・カーンの一節ごとに抜く(18回)と、『失楽園』の一節ごとに抜く(38回)の2通り。
            訓練側で重みや規則を選び、抜いた側を予測して、予測をまとめてから指標を出す
  全データでの最良 : 684組すべてで選んだもの。楽観的な値なので参考

使い方(リポジトリの最上位で)
  python scripts/combine_kublapl.py --kubla data/STSdataset_KublaPL_3_936.csv \
      --aspects runs/gpt_aspect/aspects.jsonl --persona runs/persona/persona_aspects.jsonl \
      --ref-corpus ref_corpus --out runs/combine_kublapl
  結果は語の軸ごと(T、C、R)に出る。表の列 lex がどの語の軸と組み合わせたかを示す
"""
import argparse, json, os, re, sys, itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpt_aspect_influence as G   # noqa: E402

AX = ["T", "B", "G"]
STOP_WORDS = frozenset([  # scikit-learn の ENGLISH_STOP_WORDS と同じ318語(scikit-learn が無い環境のため同梱)
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all", "almost", "alone",
    "along", "already", "also", "although", "always", "am", "among", "amongst", "amoungst", "amount", "an",
    "and", "another", "any", "anyhow", "anyone", "anything", "anyway", "anywhere", "are", "around", "as",
    "at", "back", "be", "became", "because", "become", "becomes", "becoming", "been", "before", "beforehand",
    "behind", "being", "below", "beside", "besides", "between", "beyond", "bill", "both", "bottom", "but",
    "by", "call", "can", "cannot", "cant", "co", "con", "could", "couldnt", "cry", "de", "describe",
    "detail", "do", "done", "down", "due", "during", "each", "eg", "eight", "either", "eleven", "else",
    "elsewhere", "empty", "enough", "etc", "even", "ever", "every", "everyone", "everything", "everywhere",
    "except", "few", "fifteen", "fifty", "fill", "find", "fire", "first", "five", "for", "former",
    "formerly", "forty", "found", "four", "from", "front", "full", "further", "get", "give", "go", "had",
    "has", "hasnt", "have", "he", "hence", "her", "here", "hereafter", "hereby", "herein", "hereupon",
    "hers", "herself", "him", "himself", "his", "how", "however", "hundred", "i", "ie", "if", "in", "inc",
    "indeed", "interest", "into", "is", "it", "its", "itself", "keep", "last", "latter", "latterly", "least",
    "less", "ltd", "made", "many", "may", "me", "meanwhile", "might", "mill", "mine", "more", "moreover",
    "most", "mostly", "move", "much", "must", "my", "myself", "name", "namely", "neither", "never",
    "nevertheless", "next", "nine", "no", "nobody", "none", "noone", "nor", "not", "nothing", "now",
    "nowhere", "of", "off", "often", "on", "once", "one", "only", "onto", "or", "other", "others",
    "otherwise", "our", "ours", "ourselves", "out", "over", "own", "part", "per", "perhaps", "please", "put",
    "rather", "re", "same", "see", "seem", "seemed", "seeming", "seems", "serious", "several", "she",
    "should", "show", "side", "since", "sincere", "six", "sixty", "so", "some", "somehow", "someone",
    "something", "sometime", "sometimes", "somewhere", "still", "such", "system", "take", "ten", "than",
    "that", "the", "their", "them", "themselves", "then", "thence", "there", "thereafter", "thereby",
    "therefore", "therein", "thereupon", "these", "they", "thick", "thin", "third", "this", "those",
    "though", "three", "through", "throughout", "thru", "thus", "to", "together", "too", "top", "toward",
    "towards", "twelve", "twenty", "two", "un", "under", "until", "up", "upon", "us", "very", "via", "was",
    "we", "well", "were", "what", "whatever", "when", "whence", "whenever", "where", "whereafter", "whereas",
    "whereby", "wherein", "whereupon", "wherever", "whether", "which", "while", "whither", "who", "whoever",
    "whole", "whom", "whose", "why", "will", "with", "within", "without", "would", "yet", "you", "your",
    "yours", "yourself", "yourselves",
])


# ------------------------------------------------------------------ 依存の少ない実装(nltk・scikit-learn が無くても動く)
try:
    from nltk.stem import PorterStemmer
except ImportError:                       # 同じフォルダの porter_stem.py(nltk の実装を同梱したもの)
    from porter_stem import PorterStemmer
_PS = PorterStemmer()


def _char_wb(doc, lo, hi):
    """scikit-learn の analyzer='char_wb' と同じ切り出し"""
    out = []
    for w in re.sub(r"\s\s+", " ", doc.lower()).split():
        w = " " + w + " "
        for n in range(lo, hi + 1):
            off = 0
            out.append(w[off:off + n])
            while off + n < len(w):
                off += 1
                out.append(w[off:off + n])
            if off == 0:
                break
    return out


def tfidf_matrix(docs, analyzer="word", ngram=(3, 5), stop=None, smooth_idf=True, sublinear=False):
    """scikit-learn の TfidfVectorizer と同じ計算(L2 正規化した行列を返す)"""
    from collections import Counter
    toks = []
    for d in docs:
        if analyzer == "word":
            t = re.findall(r"(?u)\b\w\w+\b", d.lower())
            toks.append([w for w in t if not stop or w not in stop])
        else:
            toks.append(_char_wb(d, *ngram))
    vocab = sorted({w for t in toks for w in t}); vi = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((len(docs), len(vocab)))
    for r, t in enumerate(toks):
        for w, c in Counter(t).items():
            M[r, vi[w]] = c
    if sublinear:
        M[M > 0] = 1 + np.log(M[M > 0])
    n, df = len(docs), (M > 0).sum(0)
    idf = (np.log((1 + n) / (1 + df)) if smooth_idf else np.log(n / df)) + 1
    M = M * idf
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)


def ridge_fit(X, y, alpha=1.0):
    mx, my = X.mean(0), y.mean()
    Xc = X - mx
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - my))
    return w, my - mx @ w


def logit_fit(X, y, C=1.0):
    """L2 正則化のロジスティック回帰(切片は罰則なし)。scikit-learn の LogisticRegression(C=1) に相当"""
    from scipy.optimize import minimize
    s = 2 * y - 1
    def f(p):
        w, b = p[:-1], p[-1]
        z = s * (X @ w + b)
        loss = np.logaddexp(0, -z).sum() + 0.5 / C * (w @ w)
        g = -s / (1 + np.exp(z))
        return loss, np.append(X.T @ g + w / C, g.sum())
    r = minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B")
    return r.x[:-1], r.x[-1]
ARCHAIC = ["thou", "thee", "thy", "thine", "thi", "hath", "doth", "art", "ye", "hi", "ha", "wa", "thu", "tis", "oer", "ne"]


# ------------------------------------------------------------------ 軸の計算
def tfidf_cos(texts, archaic=False):
    prep = lambda t: " ".join(_PS.stem(w) for w in re.sub(r"[^\w\s]", " ", t.lower()).split())
    stop = STOP_WORDS | (set(ARCHAIC) if archaic else set())
    return tfidf_matrix([prep(t) for t in texts], stop=stop, smooth_idf=False)


def char_cos_matrix(texts):
    return tfidf_matrix([t.lower() for t in texts], analyzer="char_wb", ngram=(3, 5), sublinear=True)


def content_stems(t, stop):
    out = []
    for w in re.findall(r"[a-z]+", t.lower()):
        if len(w) < 3 or w in stop:
            continue
        st = _PS.stem(w)
        if st not in stop:
            out.append(st)
    return out


def rare_overlap(texts, ia, ib, ref_dir=None, max_df=0.01):
    """まれな語の一致の値と、共有したまれな語(IDF の高い順)を返す"""
    from collections import Counter
    stop = set(STOP_WORDS) | set(ARCHAIC)
    toks = [content_stems(t, stop) for t in texts]
    df, N, src = Counter(), 0, "passages"
    if ref_dir and os.path.isdir(ref_dir):
        for root, _, files in os.walk(ref_dir):
            for fn in sorted(files):
                if not fn.endswith(".txt"):
                    continue
                lines = [l for l in open(os.path.join(root, fn), encoding="utf-8", errors="ignore") if l.strip()]
                for i in range(0, len(lines), 50):
                    df.update(set(content_stems(" ".join(lines[i:i + 50]), stop))); N += 1
        src = f"{ref_dir}({N} 文書)"
    if N == 0:
        for tk in toks:
            df.update(set(tk))
        N, rare_ok = len(texts), (lambda w: df[w] <= 3)
    else:
        rare_ok = lambda w: df[w] / N <= max_df
    idf = lambda w: np.log((N + 1) / (df[w] + 1)) + 1
    sets = [set(w for w in tk if rare_ok(w)) for tk in toks]
    val, words = [], []
    for i, j in zip(ia, ib):
        sh = sorted(sets[i] & sets[j], key=idf, reverse=True)
        val.append(sum(idf(w) for w in sh) / np.sqrt(max(len(toks[i]), 1) * max(len(toks[j]), 1)))
        words.append(", ".join(sh))
    return np.array(val), words, src


def _grams(w, lo=2, hi=4):
    from collections import Counter
    w = " " + w + " "
    return Counter(w[i:i + n] for n in range(lo, hi + 1) for i in range(len(w) - n + 1))


def char_sim(a, b):
    ga, gb = _grams(a), _grams(b)
    num = sum(ga[g] * gb[g] for g in ga)
    return num / np.sqrt(sum(v * v for v in ga.values()) * sum(v * v for v in gb.values()))


def rare_proper_overlap(raw_texts, ia, ib, ref_dir, max_df=0.01, proper_sim=0.35):
    """P の値と、一致した語(固有名詞の綴りの近さは a~b と書く)を返す。参照コーパスが必要"""
    from collections import Counter
    stop = set(STOP_WORDS) | set(ARCHAIC)
    df, low, cap, N = Counter(), Counter(), Counter(), 0
    for root, _, files in os.walk(ref_dir):
        for fn in sorted(files):
            if not fn.endswith(".txt"):
                continue
            lines = [l for l in open(os.path.join(root, fn), encoding="utf-8", errors="ignore") if l.strip()]
            for i in range(0, len(lines), 50):
                chunk = " ".join(lines[i:i + 50]); N += 1
                df.update(set(content_stems(chunk, stop)))
                low.update(re.findall(r"\b[a-z][a-z]+\b", chunk))
                cap.update(re.findall(r"\b[A-Z][a-z]+\b", chunk))
    if N == 0:
        raise SystemExit("P には参照コーパス(--ref-corpus)が必要です")
    idf = lambda st: np.log((N + 1) / (df[st] + 1)) + 1
    rare, prop, ntok = [], [], []
    for t in raw_texts:
        r, pr = set(), {}
        for line in t.splitlines() or [t]:
            for k, w in enumerate(re.findall(r"[A-Za-z]+", line)):
                lw = w.lower()
                if len(lw) < 3 or lw in stop:
                    continue
                st = _PS.stem(lw)
                if w[0].isupper() and low[lw] == 0 and (k > 0 or cap[w] > 0):
                    pr[lw] = st
                elif df[st] / N <= max_df:
                    r.add(st)
        rare.append(r); prop.append(pr); ntok.append(max(len(content_stems(t, stop)), 1))
    val, words, cache = [], [], {}
    for i, j in zip(ia, ib):
        if (i, j) not in cache:
            sh = sorted(rare[i] & rare[j], key=idf, reverse=True)
            sc = sum(idf(w) for w in sh)
            mt = list(sh)
            for a, sa in prop[i].items():
                best = max(((char_sim(a, b), b) for b in prop[j]), default=(0, None))
                if best[0] >= proper_sim:
                    sc += best[0] * min(idf(sa), idf(prop[j][best[1]]))
                    mt.append(a if a == best[1] else f"{a}~{best[1]}")
            cache[(i, j)] = (sc / np.sqrt(ntok[i] * ntok[j]), ", ".join(mt))
        val.append(cache[(i, j)][0]); words.append(cache[(i, j)][1])
    return np.array(val), words


def gpt_vectors(m, keys, recs):
    """recs: key -> parsed dict。観点ごとに正規化して連結(コサインは観点平均になる)"""
    A = []
    for s in G.ASPECTS:
        A.append(m.encode([str(recs[k][s]) for k in keys], normalize_embeddings=True, batch_size=32,
                          show_progress_bar=False))
    A = np.concatenate(A, axis=1)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def build_axes(a):
    from sentence_transformers import SentenceTransformer
    K = G.load_kubla(a.kubla)
    texts = sorted({G.norm(t) for t in pd.concat([K.textA, K.textB])})
    keys = [G.key(t) for t in texts]
    idx = {t: i for i, t in enumerate(texts)}
    ia = np.array([idx[G.norm(t)] for t in K.textA]); ib = np.array([idx[G.norm(t)] for t in K.textB])
    cos = lambda M: (M[ia] * M[ib]).sum(1)

    K["T"] = cos(tfidf_cos(texts))
    if a.archaic:
        K["T_archaic"] = cos(tfidf_cos(texts, archaic=True))
    K["C"] = cos(char_cos_matrix(texts))
    K["R"], K["R_words"], rare_src = rare_overlap(texts, ia, ib, a.ref_corpus, a.rare_max_df)
    print(f"まれな語の IDF: {rare_src}")
    if a.ref_corpus and os.path.isdir(a.ref_corpus):
        raw = {}
        for t in pd.concat([K.textA, K.textB]):
            raw.setdefault(G.norm(t), str(t))
        K["P"], K["P_words"] = rare_proper_overlap([raw[t] for t in texts], ia, ib, a.ref_corpus,
                                                   a.rare_max_df, a.proper_sim)
    m = SentenceTransformer(G.BERT_NAME, revision=G.BERT_REV)
    K["B"] = cos(m.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False))

    gens = {}
    base = G.read_jsonl(a.aspects)
    gens["t0"] = {k: (base[k]["parsed"] if base[k]["ok"] else {s: base[k]["raw"] for s in G.ASPECTS}) for k in keys}
    if a.persona and os.path.exists(a.persona):
        for line in open(a.persona, encoding="utf-8"):
            r = json.loads(line)
            if r["cond"].startswith("noise_"):
                gens.setdefault(r["cond"], {})[r["key"]] = r["parsed"] if r["ok"] else {s: r.get("raw", "") for s in G.ASPECTS}
    gens = {g: d for g, d in gens.items() if all(k in d for k in keys)}
    per = {g: cos(gpt_vectors(m, keys, d)) for g, d in gens.items()}
    K["G"] = np.mean(list(per.values()), 0)
    K["G_t0"] = per["t0"]
    for g, v in per.items():
        if g != "t0":
            K[f"G_{g}"] = v
    return K, sorted(per)


# ------------------------------------------------------------------ 組み合わせ
def pct(x):
    return pd.Series(x).rank(pct=True).values


def dc(D, col):
    """二重中心化:組の値 − クブラ・カーンの一節の平均 − 比較相手の一節の平均 + 全体の平均"""
    x = D[col]
    return (x - D.groupby("ka")[col].transform("mean") - D.groupby("kb")[col].transform("mean") + x.mean()).values


def features(D):
    F = pd.DataFrame(index=D.index)
    for c in AX:
        F[c] = pct(D[c].values)
        F[c + "_dc"] = pct(dc(D, c))
    return F


WEIGHTS = [w for w in itertools.product(np.round(np.arange(0, 1.01, 0.1), 1), repeat=3) if abs(sum(w) - 1) < 1e-9]


def wsum(F, w, sfx=""):
    return sum(wi * F[c + sfx].values for wi, c in zip(w, AX))


def rules(F):
    P = F[AX].values
    return {"max": P.max(1) + 1e-3 * P.mean(1), "min": P.min(1) + 1e-3 * P.mean(1),
            "geomean": np.exp(np.log(P + 1e-6).mean(1)), "n_high": (P > 0.5).sum(1) + 1e-3 * P.mean(1)}


def octant(F):
    return ["".join(("+" if v > 0.5 else "-") for v in row) for row in F[AX].values]


def fit_predict(kind, Ftr, ytr, Fte):
    """訓練側で選び/学習し、テスト側の得点を返す。(得点, 選んだ設定)"""
    rho = lambda s: spearmanr(s, ytr)[0]
    if kind in ("wsum", "wsum_dc"):
        sfx = "_dc" if kind == "wsum_dc" else ""
        best = max(WEIGHTS, key=lambda w: rho(wsum(Ftr, w, sfx)))
        return wsum(Fte, best, sfx), {"w": best}
    if kind == "octant_rank":
        o_tr, o_te = octant(Ftr), octant(Fte)
        mean = pd.Series(ytr.values, index=o_tr).groupby(level=0).mean()
        sc = np.array([mean.get(o, ytr.mean()) for o in o_te]) + 1e-3 * Fte[AX].values.mean(1)
        return sc, {"order": mean.sort_values(ascending=False).round(2).to_dict()}
    if kind in ("logit_ge3", "ridge"):
        def X(F):
            P = F[AX].values - 0.5
            return np.column_stack([P, P[:, 0] * P[:, 1], P[:, 0] * P[:, 2], P[:, 1] * P[:, 2]])
        if kind == "logit_ge3":
            yb = (ytr.values >= 3).astype(int)
            if yb.min() == yb.max():
                return Fte[AX].values.mean(1), {"note": "訓練側に影響度3以上が無い"}
            w, b = logit_fit(X(Ftr), yb)
            return X(Fte) @ w + b, {"coef": np.round(w, 3).tolist()}
        w, b = ridge_fit(X(Ftr), ytr.values.astype(float))
        return X(Fte) @ w + b, {"coef": np.round(w, 3).tolist()}
    if kind.startswith("rule_"):
        return rules(Fte)[kind[5:]], {}
    if kind in AX or kind in [c + "_dc" for c in AX]:
        return Fte[kind].values, {}
    if kind == "all_families":           # 訓練側で家族ごとに選び、最も良い家族を採る
        best = None
        for fam in FAMILIES:
            s_tr, cfg = fit_predict(fam, Ftr, ytr, Ftr)
            r = rho(s_tr)
            if best is None or r > best[0]:
                best = (r, fam, cfg)
        s, cfg = fit_predict(best[1], Ftr, ytr, Fte)
        return s, {"family": best[1], **cfg}
    raise ValueError(kind)


FAMILIES = ["T", "B", "G", "wsum", "wsum_dc", "rule_max", "rule_min", "rule_geomean", "rule_n_high",
            "octant_rank", "logit_ge3", "ridge"]


def metrics(D, s):
    y = D.valueA.values
    w = G.within(s, y, D.ka.values)[0]
    m23 = np.isin(y, [2, 3]); m245 = np.isin(y, [2, 4, 5])
    return {"spearman": round(float(spearmanr(s, y)[0]), 4), "within_A": round(float(w), 4),
            "auc3v2": round(float(G.auc(s[m23], y[m23] == 3)), 4) if m23.any() and (y == 3).any() else None,
            "auc45v2": round(float(G.auc(s[m245], y[m245] >= 4)), 4)}


def cross_validate(D, F, kind, group):
    s = np.zeros(len(D)); cfgs = []
    for gv in D[group].unique():
        te = (D[group] == gv).values
        sc, cfg = fit_predict(kind, F[~te], D.valueA[~te], F[te])
        # 抜いた側の得点を、訓練側の得点の分布の中の位置(百分位)にそろえてからまとめる
        tr_sc, _ = fit_predict(kind, F[~te], D.valueA[~te], F[~te])
        s[te] = np.searchsorted(np.sort(tr_sc), sc) / len(tr_sc)
        cfgs.append({"held_out": str(gv), **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}})
    return s, cfgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kubla", required=True)
    ap.add_argument("--aspects", default="runs/gpt_aspect/aspects.jsonl")
    ap.add_argument("--persona", default="runs/persona/persona_aspects.jsonl")
    ap.add_argument("--archaic", action="store_true", help="古い代名詞を除いた TF-IDF も出す")
    ap.add_argument("--ref-corpus", help="まれな語の IDF を計算するコーパスのフォルダ(.txt)。対象の作品は入れない")
    ap.add_argument("--rare-max-df", type=float, default=0.01, help="「まれ」とみなす文書の割合の上限")
    ap.add_argument("--proper-sim", type=float, default=0.35, help="固有名詞どうしを一致とみなす綴りの近さ(P)")
    ap.add_argument("--out", default="runs/combine_kublapl")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    K, gens = build_axes(a)
    K["ka"] = K.textA.map(G.key); K["kb"] = K.textB.map(G.key)
    print(f"GPT 軸の生成: {gens}(平均を G とする)")
    keep = ["Column1", "kublall", "valueA", "pl", "T", "C", "R", "B", "G", "G_t0", "R_words"] + (["P", "P_words"] if "P" in K else []) + [c for c in K.columns if c.startswith(("G_noise", "T_archaic"))]
    K[keep].to_csv(os.path.join(a.out, "axes_936.csv"), index=False)

    res = {"generations": gens, "zero_share_684": {c: round(float((K[K.pl][c] <= 1e-12).mean()), 3) for c in ["T", "C", "R", "P"] if c in K}}
    # 軸どうしの順位相関と、影響度ごとの平均百分位
    D = K[K.pl].reset_index(drop=True)
    extra = ["C", "R", "G_t0"] + (["P"] if "P" in D else []) + (["T_archaic"] if "T_archaic" in D else [])
    res["axis_spearman_684"] = {f"{x}-{y}": round(float(spearmanr(D[x], D[y])[0]), 3)
                                for x, y in itertools.combinations(AX + extra, 2)}
    res["level_mean_pct_684"] = {c: D.assign(p=pct(D[c])).groupby("valueA").p.mean().round(3).to_dict()
                                 for c in AX + extra}
    res["single_axis_spearman"] = {c: {"684": round(float(spearmanr(D[c], D.valueA)[0]), 3),
                                       "936": round(float(spearmanr(K[c], K.valueA)[0]), 3)} for c in AX + extra}

    LEX = ["T", "C", "R"] + (["P"] if "P" in K else []) + (["T_archaic"] if "T_archaic" in K else [])
    summary = []
    for lex in LEX:
        # 語の軸を列 T に置き換えて、同じ探索を行う(関数は T・B・G の3軸を前提にしている)
        KL = K.copy(); KL["T"] = K[lex]
        DL = KL[KL.pl].reset_index(drop=True)
        for name, DD in (("684", DL), ("936", KL.reset_index(drop=True))):
            F = features(DD)
            rows = []
            for kind in FAMILIES + ["all_families"]:
                s_in, cfg = fit_predict(kind, F, DD.valueA, F)
                row = {"lex": lex, "family": kind, "in_sample": metrics(DD, s_in),
                       "in_sample_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}}
                for grp, lab in (("ka", "cv_by_kubla"), ("kb", "cv_by_PL")):
                    s_cv, cfgs = cross_validate(DD, F, kind, grp)
                    row[lab] = metrics(DD, s_cv)
                    if kind in ("wsum", "wsum_dc", "all_families"):
                        row[lab + "_choices"] = pd.Series([json.dumps({k: v for k, v in c.items() if k != "held_out"},
                                                                      ensure_ascii=False) for c in cfgs]).value_counts().head(5).to_dict()
                rows.append(row)
                if name == "684":
                    summary.append({"lex": lex, "family": kind.replace("T", lex) if kind == "T" else kind,
                                    "in_sample": row["in_sample"]["spearman"],
                                    "cv_by_kubla": row["cv_by_kubla"]["spearman"], "cv_by_PL": row["cv_by_PL"]["spearman"],
                                    "within_A(in)": row["in_sample"]["within_A"], "within_A(cv_PL)": row["cv_by_PL"]["within_A"],
                                    "auc3v2(in)": row["in_sample"]["auc3v2"], "auc45v2(in)": row["in_sample"]["auc45v2"],
                                    "cfg(in)": json.dumps(row["in_sample_cfg"], ensure_ascii=False)[:80]})
            res[f"results_{lex}_{name}"] = rows
            grid = []
            for sfx in ("", "_dc"):
                for w in WEIGHTS:
                    grid.append({"basis": "raw" if not sfx else "dc", "w_lex": w[0], "wB": w[1], "wG": w[2],
                                 **metrics(DD, wsum(F, w, sfx))})
            pd.DataFrame(grid).to_csv(os.path.join(a.out, f"weight_grid_{lex}_{name}.csv"), index=False)
        print(f"語の軸 {lex}: 完了", flush=True)

    json.dump(res, open(os.path.join(a.out, "combine_results.json"), "w"), ensure_ascii=False, indent=1)
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(a.out, "summary_684.csv"), index=False)
    pd.set_option("display.width", 200)
    for lex in LEX:
        print(f"\n684組・語の軸 = {lex}(主指標 spearman。in_sample は楽観的な参考値)\n",
              S[S.lex == lex].drop(columns=["lex", "cfg(in)"]).to_string(index=False))
    best = S[~S.family.isin(["B", "G"])].sort_values("cv_by_PL", ascending=False).head(5)
    print("\n交差検証(『失楽園』の一節ごと)で上位の5つ\n", best[["lex", "family", "in_sample", "cv_by_kubla", "cv_by_PL", "cfg(in)"]].to_string(index=False))
    print("\n軸どうしの順位相関(684組):", res["axis_spearman_684"])
    print("影響度ごとの平均百分位(684組):", json.dumps(res["level_mean_pct_684"], ensure_ascii=False))
    print("値が0の組の割合(684組):", res["zero_share_684"])
    print("軸ごとの valueA との順位相関:", res["single_axis_spearman"])
    top = K[K.pl & (K.R > 0)].sort_values("R", ascending=False).head(10)
    print("\nまれな語の一致の上位10組(684組)\n", top[["Column1", "kublall", "valueA", "R", "R_words"]].to_string(index=False))
    if "P" in K:
        fz = K[K.pl & K.P_words.str.contains("~", na=False)]
        print("\n固有名詞の綴りの近さで結んだ組(684組)\n", fz[["Column1", "kublall", "valueA", "P", "P_words"]].to_string(index=False) if len(fz) else "  なし")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(LEX), 2, figsize=(12, 4.6 * len(LEX)))
        for row_ax, lex in zip(np.atleast_2d(axes), LEX):
            Wg = pd.read_csv(os.path.join(a.out, f"weight_grid_{lex}_684.csv"))
            for ax, basis in zip(row_ax, ["raw", "dc"]):
                s = Wg[Wg.basis == basis]
                sc = ax.scatter(s.wB + 0.5 * s.wG, s.wG * np.sqrt(3) / 2, c=s.spearman, s=180, cmap="viridis",
                                marker="h", edgecolors="none")
                for _, r in s.iterrows():
                    ax.text(r.wB + 0.5 * r.wG, r.wG * np.sqrt(3) / 2, f"{r.spearman:.2f}", ha="center",
                            va="center", fontsize=5.5, color="w")
                for (x, y, t) in [(0, -0.06, lex), (1, -0.06, "B"), (0.5, np.sqrt(3) / 2 + 0.04, "G")]:
                    ax.text(x, y, t, ha="center", fontsize=12)
                ax.set_title(f"Spearman with valueA (684), weighted sum [{lex} + B + G, {basis}]", fontsize=10)
                ax.set_axis_off(); fig.colorbar(sc, ax=ax, fraction=0.046)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "weight_triangle_684.png"), dpi=140)
    except ImportError:
        pass
    print(f"\n出力: {a.out}/combine_results.json, summary_684.csv, weight_grid_*.csv, axes_936.csv, weight_triangle_684.png")


if __name__ == "__main__":
    main()
