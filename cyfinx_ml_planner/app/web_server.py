"""Local HTML console for the existing trained CyFinX planner.
Run from the project root: python app/web_server.py
No LLM, internet, retraining, or Streamlit required.
"""
from __future__ import annotations
import argparse, json, math, sys, threading, uuid, time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planner.actions import EVIDENCE_ACTIONS, WORKFLOW_ACTIONS, ALL_ACTIONS
from planner.case_loader import IntakeIndex
from planner.evidence_store import EvidenceStore
from planner.investigation import InvestigationSession
from planner.ml_planner import MLPlanner, load_bundle
from planner.portable import load_portable
from planner.ml_pipeline import attach_fast_encoder
from planner.compliance import compliance_status, policy_mask
from planner.feature_extractor import extract_features
from planner import reference_policy as policy
from planner.outcomes import concluded_case_record

FAMILIES = {'v2': ROOT/'models'/'outcome', 'v1': ROOT/'models'}
MODELS = ['logistic_regression','random_forest','xgboost','lightgbm']
TERMINAL = {'completed','awaiting_human_review','closed'}

def read_json(p): return json.loads(p.read_text(encoding='utf-8'))
def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple,set)): return [clean(v) for v in x]
    if isinstance(x, float): return x if math.isfinite(x) else None
    if hasattr(x,'item'):
        try: return clean(x.item())
        except Exception: pass
    if isinstance(x,(str,int,bool,type(None))): return x
    return str(x)

class Console:
    def __init__(self):
        self.store=EvidenceStore(ROOT/'data'/'raw'); self.intake=IntakeIndex(ROOT/'data'/'raw')
        self.split=read_json(ROOT/'data'/'splits'/'split_manifest.json')
        self.part={c:p for p in ('train','validation','test') for c in self.split[p+'_case_ids']}
        self.configs={f:read_json(d/'model_config.json') for f,d in FAMILIES.items()}
        self.reports={'v2':read_json(ROOT/'reports'/'outcome'/'evaluation_report.json'),'v1':read_json(ROOT/'reports'/'evaluation_report.json')}
        self.models={}; self.sessions=OrderedDict(); self.lock=threading.RLock()
        self.planner('v2','xgboost')
    def planner(self,f,m):
        if f not in FAMILIES or m not in MODELS: raise ValueError('Unknown model or family')
        if (f,m) not in self.models:
            d=FAMILIES[f]
            b=load_portable(d/'portable') if f=='v2' and m=='xgboost' else load_bundle(d/(m+'.joblib'))
            if b.get('fast_encoder') is None: attach_fast_encoder(b)
            self.models[f,m]=MLPlanner(b)
        return self.models[f,m]
    def meta(self):
        cases=[]
        for c in self.intake.case_ids():
            s=self.intake.load(c); i=s.intake_data
            cases.append({'id':c,'partition':self.part.get(c,'unknown'),'source':s.case_source,'type':i.get('alert_type') or i.get('complaint_type') or s.case_source,'priority':i.get('case_priority')})
        return {'cases':cases,'counts':self.split['counts'],'actions':ALL_ACTIONS,'evidence_actions':EVIDENCE_ACTIONS,'models':MODELS,'selected':{f:x['selected_model'] for f,x in self.configs.items()}}
    def start(self,p):
        f=p.get('family','v2'); m=p.get('model','xgboost'); planner=self.planner(f,m)
        c=p.get('case_id'); fail=p.get('failure_action',''); kind=p.get('failure_type','transient')
        if fail and (fail not in EVIDENCE_ACTIONS or kind not in ('transient','persistent')): raise ValueError('Invalid failure simulation')
        plan={fail:kind} if fail else {}; state=self.intake.load(c)
        sid=uuid.uuid4().hex
        r={'session':InvestigationSession(self.store,state,failure_plan=plan),'family':f,'model':m,'plan':plan,'log':[],'rec':None,'last':None,'results':[]}
        self.sessions[sid]=r
        while len(self.sessions)>32: self.sessions.popitem(last=False)
        return self.view(sid,r)
    def predict(self,r):
        if r['session'].state.status in TERMINAL: raise ValueError('Investigation already stopped; reset to continue.')
        r['rec']=self.planner(r['family'],r['model']).recommend(r['session'].state)
    def execute(self,r,action):
        s=r['session'].state
        if s.status in TERMINAL: raise ValueError('Investigation already stopped.')
        if not policy_mask(s).get(action): raise ValueError('Action is blocked by eligibility or compliance rules.')
        rec=r['rec']; t=time.perf_counter(); result=r['session'].execute(action); elapsed=(time.perf_counter()-t)*1000
        matched=rec and rec.get('recommended_action')==action
        r['log'].append({'step':len(r['log'])+1,'action':action,'selection':rec['selection_type'] if matched else 'manual_override','latency_ms':rec.get('latency_ms') if matched else None,'model_score':rec.get('model_score') if matched else None,'execution_ms':round(elapsed,3),'status':result.get('execution_status'),'records':result.get('returned_record_count',0),'new_records':len(result.get('new_record_ids',[]) or []),'scope':result.get('applied_scope') or result.get('requested_scope') or '—'})
        r['last']=result; r['results'].append(result); r['rec']=None
    def view(self,sid,r):
        s=r['session'].state; comp=compliance_status(s); eligible=[a for a,v in policy_mask(s).items() if v]; planner=self.planner(r['family'],r['model'])
        active=s.status not in TERMINAL
        out={'session_id':sid,'family':r['family'],'model':r['model'],'model_version':planner.model_version,'partition':self.part.get(s.case_id),'case_id':s.case_id,'source':s.case_source,'customer_id':s.customer_id,'transaction_id':s.transaction_id,'intake':s.intake_data,'status':s.status,'active':active,'failure_plan':r['plan'],'completed':s.completed_actions,'failed':s.failed_actions,'retries':s.retry_available,'followups':s.followup_available,'queries':s.query_log,'record_count':len(set(s.evidence_record_refs)),'findings':s.findings,'questions':[policy.QUESTIONS.get(q,(q,))[0] for q in s.open_questions],'compliance':comp,'eligible':eligible if active else [],'recommendation':r['rec'],'last_result':r['last'],'results':r['results'],'log':r['log'],'feature_count':len(extract_features(s)), 'features':extract_features(s)}
        if not active:
            out['export']=concluded_case_record(s,r['log'][-1]['action'] if r['log'] else s.status,{'family':r['family'],'model':planner.model_version},final_outcome=None,analyst_verified=False,exclude_from_memory=self.part.get(s.case_id)!='train')
            # Run the original rule policy independently on identical intake and failure settings.
            if 'baseline' not in r:
                ref=self.intake.load(s.case_id); demo=InvestigationSession(self.store,ref,failure_plan=r['plan']); terminal=None
                for _ in range(16):
                    a=policy.select_action(ref,policy_mask(ref))['action']
                    if not a: break
                    demo.execute(a)
                    if a in WORKFLOW_ACTIONS: terminal=a; break
                r['baseline']={'queries':len(ref.query_log),'terminal':terminal}
            out['baseline']=r['baseline']
        return out
    def handle(self,op,p):
        with self.lock:
            if op=='start': return self.start(p)
            sid=p.get('session_id'); r=self.sessions.get(sid)
            if r is None: raise ValueError('Session expired. Start a new investigation.')
            if op=='predict': self.predict(r)
            elif op=='execute': self.execute(r,p.get('action'))
            elif op=='auto':
                for _ in range(16):
                    if r['session'].state.status in TERMINAL: break
                    self.predict(r); a=r['rec']['recommended_action']
                    if a is None: break
                    self.execute(r,a)
            elif op!='state': raise ValueError('Unknown operation')
            return self.view(sid,r)

class Handler(BaseHTTPRequestHandler):
    def send_bytes(self,data,typ,status=200):
        self.send_response(status); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(data)
    def json(self,obj,status=200): self.send_bytes(json.dumps(clean(obj),allow_nan=False).encode(),'application/json; charset=utf-8',status)
    def do_GET(self):
        try:
            path=urlsplit(self.path).path
            if path=='/': self.send_bytes((ROOT/'app/web/index.html').read_bytes(),'text/html; charset=utf-8')
            elif path=='/api/meta': self.json(self.server.console.meta())
            elif path=='/api/reports': self.json(self.server.console.reports)
            elif path=='/api/method': self.json({'report':(ROOT/'REPORT.md').read_text(encoding='utf-8')})
            elif path=='/favicon.ico': self.send_bytes(b'','image/x-icon',204)
            else: self.json({'error':'Not found'},404)
        except Exception as e: self.json({'error':str(e)},500)
    def do_POST(self):
        try:
            path=urlsplit(self.path).path
            if not path.startswith('/api/'): return self.json({'error':'Not found'},404)
            n=int(self.headers.get('Content-Length','0'))
            if n>100000: return self.json({'error':'Request too large'},413)
            p=json.loads(self.rfile.read(n) or b'{}')
            self.json(self.server.console.handle(path[5:],p))
        except (ValueError,KeyError,TypeError) as e: self.json({'error':str(e)},400)
        except Exception as e:
            import traceback; traceback.print_exc(); self.json({'error':str(e)},500)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--port',type=int,default=8765); args=ap.parse_args()
    print('Loading CyFinX operational data and saved XGBoost model...',flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler); server.console=Console()
    print(f'Open http://127.0.0.1:{args.port} in your browser. Ctrl+C to stop.',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=='__main__': main()
