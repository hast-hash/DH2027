"""
safety.py — 公開用に加えた安全のための小さな関数(ほかのスクリプトが読み込む)

  check_ollama_url(url) : Ollama の URL を確かめる。http / https 以外(file:// など)は止める。
                          ローカル以外のホストへ http で送る場合は、本文が暗号化されずに送られることを警告する
  redact_url(url)       : 記録に残す URL から利用者名・パスワードを除く
  json_for_script(obj)  : HTML の <script> の中に埋め込める JSON を返す(</script> などで抜け出せないようにする)
  CHART_JS_TAG          : Chart.js 4.4.1 を cdnjs から読み込むタグ(改ざん検知のハッシュ付き)
  CSP_META              : 生成する HTML に付ける Content-Security-Policy
"""
import ipaddress
import json
import sys
from urllib.parse import urlsplit, urlunsplit

_LOCAL_NAMES = {"localhost", "ollama", "host.docker.internal"}
_warned = set()


def _is_local(host):
    if not host:
        return False
    if host in _LOCAL_NAMES or "." not in host:          # docker のサービス名など
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def check_ollama_url(url):
    parts = urlsplit(url or "")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        sys.exit(f"Ollama の URL は http:// か https:// で始めてください: {redact_url(url)}")
    if parts.scheme == "http" and not _is_local(parts.hostname) and parts.hostname not in _warned:
        _warned.add(parts.hostname)
        print(f"注意: {parts.hostname} へ http(暗号化なし)で本文を送ります。外部のサーバーなら https を使ってください",
              file=sys.stderr, flush=True)
    return url.rstrip("/")


def redact_url(url):
    try:
        p = urlsplit(url or "")
    except ValueError:
        return "(読めない URL)"
    if p.username or p.password:
        host = p.hostname or ""
        if p.port:
            host += f":{p.port}"
        p = p._replace(netloc=host)
    return urlunsplit(p)


def json_for_script(obj, **kw):
    s = json.dumps(obj, **kw)
    return (s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


CHART_JS_TAG = ('<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js" '
                'integrity="sha512-ZwR1/gSZM3ai6vCdI+LVF1zSq/5HznD3ZSTk7kajkaj4D292NLuduDCO1c/NT8Id+jE58KYLKT7hXnbtryGmMg==" '
                'crossorigin="anonymous" referrerpolicy="no-referrer"></script>')

CSP_META = ('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            'script-src \'unsafe-inline\' https://cdnjs.cloudflare.com; style-src \'unsafe-inline\'; '
            'img-src data:; base-uri \'none\'; form-action \'none\'">')
