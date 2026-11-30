"""
build.py — raw/ の Gutenberg のテキストと Wikisource の詩を整形して ref_corpus/ に書き出す(fetch.py の後に実行)
"""
import json, os, re, statistics
from urllib.parse import quote
from netfetch import get
from bs4 import BeautifulSoup
os.makedirs('ref_corpus', exist_ok=True)
EXCL = re.compile(r"Milton|Paradise Lost|Coleridge|Kubla|Wordsworth|Project Gutenberg|gutenberg\.org|Transcriber|\bCf\.|stanza|edition|\bMS\b|\bed\.|underscores|tildes|line numbers|Produced by|Proofreading|pgdp|Distributed|http", re.I)
NOTES = re.compile(r"^(FOOTNOTES?:?|ENDNOTES?( [A-Z])?|VARIATIONS?)\.?$")          # 途中に挟まる注:次の詩の見出しまで飛ばす
TERMINAL = re.compile(r"^(NOTES|APPENDIX( TO NOTES)?|INDEX|ILLUSTRATIONS|LIST OF ILLUSTRATIONS)\.?$")  # 巻末の注など:以降をすべて除く
POEMHEAD = re.compile(r"^(BOOK|CANTO|EPISTLE|NIGHT|ODE|ECLOGUE|HYMN|SATIRE|PART|THE |AN |A |TO |ON |ELEGY)")
def decode(b):
    try: return b.decode('utf-8')
    except UnicodeDecodeError: return b.decode('latin-1')
def is_heading(block):
    return all(re.fullmatch(r"[A-Z0-9 .,'’;:\-—&()!?]+", l.strip()) for l in block if l.strip())
def clean_gutenberg(text):
    L = text.splitlines()
    s = next((i for i, l in enumerate(L) if re.search(r"\*\*\* ?START", l)), -1)
    e = next((i for i, l in enumerate(L) if re.search(r"\*\*\* ?END", l)), len(L))
    blocks, cur = [], []
    for l in L[s + 1:e]:
        if l.strip(): cur.append(l)
        elif cur: blocks.append(cur); cur = []
    if cur: blocks.append(cur)
    out, skip, stats = [], False, {"kept": 0, "prose": 0, "notes": 0, "excluded": 0, "heading": 0}
    for b in blocks:
        if is_heading(b):
            stats["heading"] += 1
            one = " ".join(x.strip() for x in b)
            if len(b) == 1 and TERMINAL.match(one) and stats["kept"] > 20: break
            if len(b) == 1 and NOTES.match(one): skip = True
            elif skip and POEMHEAD.match(one) and not NOTES.match(one): skip = False
            continue
        if skip: stats["notes"] += 1; continue
        if b[0].lstrip().startswith(("[Footnote", "[Illustration", "Footnote", "[Sidenote")) \
           or re.match(r"^\s*(\[\d+\]|\d+(-\d+)?\.\s)", b[0]):
            stats["excluded"] += 1; continue
        if EXCL.search(" ".join(b)):
            if len(b) > 8:      # 長い詩の段落は、該当する行だけを除く
                b = [x for x in b if not EXCL.search(x)]
                stats["excluded_lines"] = stats.get("excluded_lines", 0) + 1
            else:
                stats["excluded"] += 1; continue
        lens = [len(x.strip()) for x in b]
        if statistics.median(lens) > 62:          # 散文(70字前後で折り返した段落)を除く
            stats["prose"] += 1; continue
        lines = []
        for x in b:
            x = re.sub(r"\[\d+\]|\[[A-Z]\]", "", x).strip()
            x = re.sub(r"\s{2,}\d+$", "", x)          # 行末の行番号
            if not x or re.fullmatch(r"[\dIVXLC.\s]+", x): continue
            lines.append(x)
        if lines: out.extend(lines + [""]); stats["kept"] += 1
    return "\n".join(out).strip() + "\n", stats
def wikisource(pages):
    out = []
    for p in pages:
        code, data = get("https://en.wikisource.org/w/api.php?action=parse&page="
                         f"{quote(p, safe='/()')}&prop=text&format=json&formatversion=2", timeout=40)
        if code != 200:
            raise SystemExit(f"Wikisource の取得に失敗しました: {p}(HTTP {code})")
        h = json.loads(data.decode("utf-8"))["parse"]["text"]
        s = BeautifulSoup(h, "html.parser")
        for x in s.select("style, .ws-noexport, .wst-header, sup, .reference, .ws-pagenum, .pagenum, .mw-editsection"): x.decompose()
        for br in s.find_all("br"): br.replace_with("\n")
        for poem in s.select(".poem"):
            for l in poem.get_text("").splitlines():
                l = re.sub(r"\s+", " ", l).strip()
                if not l or re.fullmatch(r"[\dIVXLC.\s]+", l): continue
                l = re.sub(r"\s\d{1,4}$", "", l)        # 行末の行番号
                out.append(l)
            out.append("")
        print("  wikisource", p, "ok")
    return "\n".join(out).strip() + "\n"

GUT = {"dryden_aeneid": 228, "pope_iliad": 6130, "pope_essay_on_man": 2428, "pope_rape_of_lock_etc": 9800,
       "young_night_thoughts": 33156, "cowper_task_etc": 3698, "akenside_poetical_works": 9814,
       "gray_select_poems": 30357, "collins_poetical_works": 29879, "goldsmith_poems": 49723}
report = {}
for name, n in GUT.items():
    txt, st = clean_gutenberg(decode(open(f"raw/{name}.txt", "rb").read()))
    open(f"ref_corpus/{name}.txt", "w", encoding="utf-8").write(txt)
    report[name] = {"source": f"Project Gutenberg #{n}", "lines": sum(1 for l in txt.splitlines() if l.strip()), **st}
ws = {"thomson_seasons": ["The_Seasons_(Thomson)/Spring", "The_Seasons_(Thomson)/Summer", "The_Seasons_(Thomson)/Autumn",
                          "The_Seasons_(Thomson)/Winter", "The_Seasons_(Thomson)/A_Hymn"],
      "thomson_castle_of_indolence": ["The_Castle_of_Indolence/Canto_1", "The_Castle_of_Indolence/Canto_2"]}
for name, pages in ws.items():
    txt = wikisource(pages)
    open(f"ref_corpus/{name}.txt", "w", encoding="utf-8").write(txt)
    report[name] = {"source": "Wikisource: " + ", ".join(pages), "lines": sum(1 for l in txt.splitlines() if l.strip())}
json.dump(report, open("report.json", "w"), ensure_ascii=False, indent=1)
for k, v in report.items(): print(k, v)
print("合計行数:", sum(v["lines"] for v in report.values()))
