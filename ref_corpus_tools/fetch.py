"""
fetch.py — 参照コーパスの元になる Project Gutenberg のテキストを raw/ に取得する(インターネットにつながる環境で実行)

  cd ref_corpus_tools && python fetch.py && python build.py
"""
import os
from netfetch import get

ids={'dryden_aeneid':228,'pope_iliad':6130,'pope_essay_on_man':2428,'pope_rape_of_lock_etc':9800,'young_night_thoughts':33156,
     'cowper_task_etc':3698,'akenside_poetical_works':9814,'gray_select_poems':30357,'collins_poetical_works':29879,'goldsmith_poems':49723}
def path(n):
    s=str(n); d="/".join(s[:-1]) if len(s)>1 else "0"
    return f"https://mirrors.xmission.com/gutenberg/{d}/{s}/"
os.makedirs("raw", exist_ok=True)
for name,n in ids.items():
    out=f"raw/{name}.txt"
    if os.path.exists(out) and os.path.getsize(out)>1000: print(name,'exists'); continue
    for fn in (f"{n}-0.txt", f"{n}-8.txt", f"{n}.txt"):
        code, data = get(path(n)+fn)
        if code==200 and len(data)>1000:
            tmp=out+".part"
            with open(tmp,"wb") as f: f.write(data)
            os.replace(tmp,out)
            print(name,n,fn,len(data)); break
    else: print(name,n,'FAILED')
