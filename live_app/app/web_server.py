"""Local CyFinX application. Proxies authenticated requests to the active Kaggle FAA.
No inference or fraud labels are loaded locally. Python standard library only.
"""
import argparse, json, re, secrets, threading, urllib.request, urllib.error, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from pathlib import Path

HERE=Path(__file__).resolve().parent
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl): return None

class Remote:
    def __init__(self):
        self.base=None; self.key=None; self.lock=threading.RLock(); self.opener=urllib.request.build_opener(NoRedirect())
    def connect(self, link):
        if not isinstance(link,str): raise ValueError('Paste the complete Kaggle connection URL.')
        u=urlsplit(link.strip())
        if u.scheme!='https' or not re.fullmatch(r'[a-z0-9-]+\.trycloudflare\.com',u.netloc) or u.path not in ('','/') or u.query or not re.fullmatch(r'[A-Za-z0-9_-]{40,64}',u.fragment):
            raise ValueError('Paste the full HTTPS trycloudflare URL including its private # token.')
        base='https://'+u.netloc; key=u.fragment
        cfg=self.request('/api/config', base=base, key=key)
        if not cfg.get('live'): raise ValueError('Kaggle FAA is not initialized.')
        with self.lock: self.base,self.key=base,key
        return cfg
    def request(self, path, body=None, *, base=None, key=None):
        with self.lock: base,key=(base,key) if base else (self.base,self.key)
        if not base: raise ValueError('Connect to Kaggle first.')
        req=urllib.request.Request(base+path, data=None if body is None else json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','Accept':'application/json','User-Agent':'CyFinX-FAA-Live/1.0'},method='GET' if body is None else 'POST')
        try:
            with self.opener.open(req,timeout=25) as r:
                if 'application/json' not in r.headers.get('Content-Type',''): raise ValueError('Tunnel returned a web page, not the FAA API.')
                raw=r.read(24*1024*1024+1)
                if len(raw)>24*1024*1024: raise ValueError('FAA response exceeded the application limit.')
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            try: msg=json.loads(e.read(16384)).get('error')
            except Exception: msg=None
            raise ValueError(msg or f'Kaggle tunnel returned HTTP {e.code}. Check the serving cell.') from None
        except (urllib.error.URLError,TimeoutError,OSError): raise ValueError('Cannot reach Kaggle. Check the connection URL, internet and serving cell.') from None

def make_server(port=8766, remote=None):
    remote=remote or Remote(); token=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send_data(self,status,data,content='application/json; charset=utf-8'):
            raw=data.encode() if isinstance(data,str) else json.dumps(data,default=str).encode()
            self.send_response(status);self.send_header('Content-Type',content);self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY');self.end_headers();self.wfile.write(raw)
        def authorized(self): return secrets.compare_digest(self.headers.get('Authorization',''),'Bearer '+token)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/': return self.send_data(200,(HERE/'web'/'index.html').read_text(encoding='utf-8'),'text/html; charset=utf-8')
            if not self.authorized(): return self.send_data(401,{'error':'Open the private local app URL printed in your terminal.'})
            try:
                if path=='/api/config':
                    return self.send_data(200,remote.request(path) if remote.base else {'live':False,'alerts':[],'archives':[],'active':None})
                if re.fullmatch(r'/api/jobs/[a-f0-9]{16}',path): return self.send_data(200,remote.request(path))
                return self.send_data(404,{'error':'Not found'})
            except (ValueError,TypeError) as e: return self.send_data(502,{'error':str(e)})
        def do_POST(self):
            if not self.authorized(): return self.send_data(401,{'error':'Local application token required.'})
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<=16384: raise ValueError('Invalid request length')
                data=json.loads(self.rfile.read(length));path=urlsplit(self.path).path
                if not isinstance(data,dict): raise ValueError('Invalid request body')
                if path=='/api/connect':
                    # Do not allow switching away from a running case.
                    if remote.base:
                        try: busy=remote.request('/api/config').get('active')
                        except ValueError: busy=None
                        if busy: raise ValueError('An investigation is still active.')
                    return self.send_data(200,remote.connect(data.get('url')))
                if path in ('/api/start','/api/review'): return self.send_data(202 if path=='/api/start' else 200,remote.request(path,data))
                return self.send_data(404,{'error':'Not found'})
            except (ValueError,TypeError) as e: return self.send_data(400,{'error':str(e)})
    srv=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    return srv,token

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8766);p.add_argument('--no-browser',action='store_true');args=p.parse_args()
    srv,token=make_server(args.port);url=f'http://127.0.0.1:{srv.server_port}/#{token}'
    print('CyFinX FAA live application\nOpen: '+url+'\nKeep this terminal running. Ctrl+C stops the local app.',flush=True)
    if not args.no_browser: webbrowser.open(url)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: srv.server_close()
if __name__=='__main__': main()
