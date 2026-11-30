"""
netfetch.py — ref_corpus_tools 用の取得関数(https のみ、リダイレクト先も https のみ、大きさの上限つき)

curl を外部コマンドとして呼ぶ代わりに使う。User-Agent は環境変数 REF_CORPUS_UA で指定できる(連絡先を含めることを推奨)。
"""
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit

UA = os.environ.get("REF_CORPUS_UA", "influence-ref-corpus/1.0 (academic research)")
MAX_BYTES = 50 * 1024 * 1024
ALLOWED_HOSTS = {"mirrors.xmission.com", "en.wikisource.org"}


def _check(url):
    p = urlsplit(url)
    if p.scheme != "https" or p.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"許可していない URL です: {url}")


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_HttpsOnlyRedirect())


def get(url, timeout=60):
    """(HTTP の状態コード, 本文のバイト列) を返す。失敗したときは (コード, b"")"""
    _check(url)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with _opener.open(req, timeout=timeout) as r:
            data = r.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError(f"大きすぎます(上限 {MAX_BYTES} バイト): {url}")
            return r.status, data
    except urllib.error.HTTPError as e:
        return e.code, b""
    except (urllib.error.URLError, TimeoutError) as e:
        print("  取得失敗:", url, type(e).__name__)
        return 0, b""
