"""Optional HTTP adapter for frozen CyFinX RC2. Synthetic data only.
No model or investigation logic is replaced. All inference runs on the notebook thread.
"""
import json, re, time, secrets, sqlite3, queue, threading, subprocess, shutil, urllib.request, platform
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
RESULT_KEYS = {'version','run_id','alert_id','steps','status','case_disposition','needs_human_review','detective_decision','case_context','stop_reason','missing_required_checks','available_remaining_checks','unavailable_checks','coverage','facts','latest_analysis','risk_assessment','evidence_direction','review_reasons','wall_seconds','model_calls','evidence_ledger_record_count','evidence_ledger_raw_record_count','evidence_ledger_derived_fact_count','human_review_reason','failed_stage','planning_overrides'}
SENSITIVE = {'cnic','name','full_name','customer_name','mobile_number','phone_number','phone','email','address','password','pin','mpin','otp','alert_status','case_status','ground_truth','fraud_label','actual','actual_classification'}
def sanitize(x):
    if isinstance(x, dict): return {k:sanitize(v) for k,v in x.items() if str(k).lower() not in SENSITIVE}
    if isinstance(x, list): return [sanitize(v) for v in x]
    return x

def view_result(r):
    return sanitize({k:v for k,v in r.items() if k in RESULT_KEYS})

def read_json(p):
    try: return json.loads(p.read_text(encoding='utf-8'))
    except (OSError,ValueError): return None

def prediction(r):
    if r.get('status') not in ('completed','completed_with_human_review'): return 'inconclusive'
    return {'fraud_supporting':'fraudulent','legitimate_supporting':'legitimate'}.get(r.get('evidence_direction'),'inconclusive')

class Demo:
    def __init__(self, ns=None, root=None):
        self.ns=ns or {}; self.root=Path(root or '/kaggle/working/cyfinx_faa_demo' if ns else root or HERE/'demo_output')
        self.root.mkdir(parents=True,exist_ok=True)
        self.live=all(k in self.ns for k in ('run_faa_v42','model_client','DB_READONLY_URI'))
        self.token=secrets.token_urlsafe(32); self.lock=threading.RLock(); self.tasks=queue.Queue(); self.jobs={}; self.active=None
        self.archive=[]
        self.archives={x['run_id']:x for x in self.archive}
        self.alerts=[]
        if self.live:
            with sqlite3.connect(str(self.ns['DB_READONLY_URI']),uri=True) as db:
                db.row_factory=sqlite3.Row; db.execute('PRAGMA query_only=ON')
                self.alerts=[dict(r) for r in db.execute('SELECT Alert_ID, Alert_type, Criticality_score, Alert_timestamp FROM Fraud_Alerts ORDER BY Alert_ID')]
        self.allowed={a['Alert_ID'] for a in self.alerts}
    def start(self, alert):
        with self.lock:
            if not self.live: raise ValueError('Live FAA is not initialized')
            if alert not in self.allowed: raise ValueError('Alert is not in the operational database')
            if self.active: raise ValueError('An investigation is already running. Reopen it before starting another.')
            jid=secrets.token_hex(8); folder=self.root/'runs'/jid; folder.mkdir(parents=True)
            self.jobs[jid]={'job_id':jid,'alert_id':alert,'state':'queued','started':time.time(),'folder':folder,'metrics_start':0}
            self.active=jid; self.tasks.put(jid); return jid
    def execute(self,jid):
        job=self.jobs[jid]
        with self.lock:
            job['state']='running'; job['metrics_start']=len(getattr(self.ns['model_client'],'call_metrics',[]))
        try:
            r=self.ns['run_faa_v42'](alert_id=job['alert_id'],model_client=self.ns['model_client'],max_steps=18,output_root=str(job['folder']))
            with self.lock: job['result']=view_result(r)
            if 'record_progress' in self.ns:
                try: self.ns['record_progress'](r,prediction(r))
                except Exception as e: job['logging_warning']=str(e)
        except BaseException as e:
            with self.lock: job['state']='failed'; job['error']=str(e) or type(e).__name__
            if isinstance(e,(KeyboardInterrupt,SystemExit)): raise
        finally:
            with self.lock:
                if job['state']!='failed': job['state']='finished'
                job['ended']=time.time(); self.active=None
    def snapshot(self,jid):
        with self.lock:
            j=dict(self.jobs[jid]); state=j['state']
        files=list(j['folder'].glob('*/investigation_result.json')); run_dir=files[0].parent if files else None
        r=j.get('result') or (read_json(files[0]) if files else None) or {'alert_id':j['alert_id'],'steps':[]}
        r=view_result(r); trace=[]
        if run_dir is None:
            dirs=list(j['folder'].glob('*/')); run_dir=dirs[0] if dirs else None
        if run_dir:
            try:
                for line in (run_dir/'investigation_trace.jsonl').read_text().splitlines():
                    try:
                        e=json.loads(line); trace.append({k:e.get(k) for k in ('stage','step_number','check_id','recorded_at_utc','reason')})
                    except ValueError: pass
            except OSError: pass
        if state in ('queued','running'):
            r['model_calls']=sanitize(list(getattr(self.ns.get('model_client'),'call_metrics',[]))[j['metrics_start']:]) if state=='running' else []
        r['trace']=trace
        if state in ('queued','running'): r['status']='running'
        return {'job_id':jid,'state':state,'elapsed':round((j.get('ended') or time.time())-j['started'],1),'result':r,'error':j.get('error'),'logging_warning':j.get('logging_warning')}
    def review(self,run_id,decision,notes):
        if not re.fullmatch(r'[a-f0-9]{12}',str(run_id)): raise ValueError('Invalid run identifier')
        if decision not in ('fraud_confirmed','marked_legitimate','escalated'): raise ValueError('Invalid analyst decision')
        if run_id not in self.archives and not any(j.get('result',{}).get('run_id')==run_id and j['state']=='finished' for j in self.jobs.values()): raise ValueError('Unknown completed run')
        record={'run_id':run_id,'decision':decision,'notes':str(notes)[:4000],'reviewed_at_utc':datetime.now(timezone.utc).isoformat()}
        with self.lock:
            p=self.root/'analyst_reviews.jsonl'
            with p.open('a',encoding='utf-8') as f: f.write(json.dumps(record)+'\n')
        return record
    def server(self,port=0):
        app=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def respond(self,code,obj,html=False):
                data=obj.encode('utf-8') if html else json.dumps(obj,default=str,allow_nan=False).encode('utf-8')
                self.send_response(code);self.send_header('Content-Type','text/html; charset=utf-8' if html else 'application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY');self.end_headers();self.wfile.write(data)
            def auth(self):
                return secrets.compare_digest(self.headers.get('Authorization',''), 'Bearer '+app.token)
            def do_GET(self):
                path=urlsplit(self.path).path
                if path=='/':
                    self.respond(200,{'service':'CyFinX live FAA bridge','authentication':'required for API'}); return
                if not self.auth(): self.respond(401,{'error':'Access token required'});return
                try:
                    if path=='/api/config': self.respond(200,{'live':app.live,'alerts':app.alerts,'archives':app.archive,'active':app.active});return
                    if path.startswith('/api/jobs/'):
                        self.respond(200,app.snapshot(path.split('/')[-1]));return
                    self.respond(404,{'error':'Not found'})
                except KeyError: self.respond(404,{'error':'Unknown job'})
                except Exception: self.respond(500,{'error':'Unable to read investigation status'})
            def do_POST(self):
                if not self.auth(): self.respond(401,{'error':'Access token required'});return
                try:
                    size=int(self.headers.get('Content-Length',0))
                    if not 0<size<=16384: raise ValueError('Invalid request size')
                    body=json.loads(self.rfile.read(size));path=urlsplit(self.path).path
                    if path=='/api/start': self.respond(202,{'job_id':app.start(body.get('alert_id'))});return
                    if path=='/api/review': self.respond(200,app.review(body.get('run_id'),body.get('decision'),body.get('notes','')));return
                    self.respond(404,{'error':'Not found'})
                except (ValueError,TypeError) as e: self.respond(400,{'error':str(e)})
                except Exception: self.respond(500,{'error':'Unable to process request'})
        srv=ThreadingHTTPServer(('127.0.0.1',port),Handler);threading.Thread(target=srv.serve_forever,daemon=True).start();return srv

def open_tunnel(port, root):
    """Explicit opt in; requires outbound internet and an available Quick Tunnel service."""
    exe=shutil.which('cloudflared')
    if not exe:
        if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'): raise RuntimeError('Install cloudflared for your platform first')
        exe=str(root/'cloudflared');p=Path(exe)
        if not p.exists():
            urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',exe)
            p.chmod(0o700)
    log=root/'tunnel.log';f=log.open('w');proc=subprocess.Popen([exe,'tunnel','--no-autoupdate','--url',f'http://127.0.0.1:{port}'],stdout=f,stderr=subprocess.STDOUT);f.close()
    try:
        for _ in range(60):
            m=re.search(r'https://[a-z0-9-]+\.trycloudflare\.com',log.read_text(errors='replace'))
            if m:return proc,m.group(0)
            if proc.poll() is not None:break
            time.sleep(1)
        raise RuntimeError('Quick Tunnel unavailable. See '+str(log)+'; live demo requires a working network tunnel.')
    except BaseException:
        proc.terminate();raise

def launch_demo(namespace=None, *, public=False, root=None, port=0):
    """Run this after Section 10. Stop the cell to close the server and tunnel.
    public=True sends synthetic demo data through a temporary external tunnel.
    Keep the URL fragment private. Do not use with real customer information.
    """
    app=Demo(namespace,root)
    if not app.live: raise RuntimeError('Run the clean notebook Sections 1 through 10 first.')
    server=app.server(port);proc=None
    try:
        address=f'http://127.0.0.1:{server.server_port}'
        if public: proc,address=open_tunnel(server.server_port,app.root)
        print('Copy the entire connection URL into the Windows CyFinX FAA app:',flush=True)
        print(address+'/#'+app.token,flush=True)
        print('Keep this cell running. Start cases from the Windows app, not other Kaggle cells. Interrupt after the demo.',flush=True)
        while True:
            try: jid=app.tasks.get(timeout=0.5)
            except queue.Empty: continue
            app.execute(jid)
    finally:
        if proc: proc.terminate()
        server.shutdown();server.server_close()

# Import and call launch_demo(globals(), public=True) inside Kaggle.
