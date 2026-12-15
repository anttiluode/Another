"""Another: paste any Python, change the lens, see what changes.

  python3.13 another.py                    open the paste page (local server, stdlib only)
  python3.13 another.py --source my.py     print all views + pan checks for a file
  python3.13 another.py --source my.py --html out.html   standalone page, no server
  python3.13 fixture_run.py ...            the original verified zoo fixture + Qwen trials

Nothing pasted is ever executed; it is parsed.
"""
import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import lens

HERE = Path(__file__).parent
SAMPLE = (HERE / 'zoo.py').read_text(encoding='utf-8') if (HERE / 'zoo.py').exists() else ''


def run(source, frame):
    if frame not in lens.FRAMES:
        return dict(ok=False, error=f'unknown frame {frame}')
    out = lens.analyse(source, frame)
    if out.get('ok'):
        out['diffs'] = {f'{a}->{b}': lens.diff(out['views'][a], out['views'][b], a, b)
                        for a, b in (('Fine', 'Local'), ('Local', 'Region'), ('Region', 'Orbit'))}
        out['frames'] = list(lens.FRAMES)
        out['frame'] = frame
        out['pan']['diff'] = lens.diff(out['views']['Fine'], out['pan']['code'], 'Fine', 'Pan:' + frame)
    return out


def page(data=None):
    html = (HERE / 'lens.html').read_text(encoding='utf-8')
    boot = json.dumps(dict(sample=SAMPLE, frames=list(lens.FRAMES), preset=data)).replace('</', '<\\/')
    return html.replace('/*BOOT*/', f'window.BOOT={boot};')


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = page().encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        if n > 1_000_000:
            self.send_error(413)
            return
        req = json.loads(self.rfile.read(n) or b'{}')
        body = json.dumps(run(str(req.get('source', '')), str(req.get('frame', 'GPU')))).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source')
    ap.add_argument('--frame', default='GPU', choices=list(lens.FRAMES))
    ap.add_argument('--html')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-open', action='store_true')
    a = ap.parse_args()
    if a.source:
        src = Path(a.source).read_text(encoding='utf-8')
        r = run(src, a.frame)
        if not r['ok']:
            sys.exit('syntax error: ' + r['error'])
        if a.html:
            Path(a.html).write_text(page(dict(source=src, frame=a.frame, result=r)), encoding='utf-8')
            print('wrote', a.html)
            return
        for k, v in r['views'].items():
            print(f'===== {k}\n{v}\n')
        print(f'===== Pan -> {a.frame}\n{r["pan"]["code"]}\n')
        print('checks:', r['pan']['checks'], '| problems:', r['pan']['problems'] or 'none')
        print('\n{:<10}{:>7}{:>7}{:>7}{:>10}{:>16}'.format('view', 'chars', 'lines', 'words', 'distinct', 'author words'))
        for m in r['metrics']:
            print('{:<10}{:>7}{:>7}{:>7}{:>10}{:>11}/{}'.format(m['view'], m['chars'], m['lines'], m['words'],
                                                              m['distinct_words'], m['author_words_left'], m['author_words_total']))
        return
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    url = f'http://127.0.0.1:{a.port}/'
    print('Another running at', url, '(Ctrl+C to stop)')
    if not a.no_open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
