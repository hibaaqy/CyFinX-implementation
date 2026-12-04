import sys, tempfile, threading, sqlite3, json, time, urllib.request, urllib.error
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'app'),str(root/'kaggle')]
from web_server import Remote,make_server
from kaggle_bridge import Demo

def request(base,path,token=None,body=None):
    headers={} if not token else {'Authorization':'Bearer '+token}
    req=urllib.request.Request(base+path,headers={**headers,'Content-Type':'application/json'},data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(req,timeout=5) as r: return json.loads(r.read())

def run():
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); db=tmp/'demo.db'
        with sqlite3.connect(db) as con:
            con.execute('CREATE TABLE Fraud_Alerts (Alert_ID TEXT, Alert_type TEXT, Criticality_score INTEGER, Alert_timestamp TEXT)')
            con.execute("INSERT INTO Fraud_Alerts VALUES ('ALT0000021','unusual_account_access',84,'2026-10-04')")
        calls=[]; logged=[]
        class Model: call_metrics=[]
        def fixture(**kw):
            calls.append(kw); assert threading.current_thread() is threading.main_thread(); assert kw['max_steps']==18
            p=Path(kw['output_root'])/'abcdef012345';p.mkdir()
            r={'run_id':p.name,'alert_id':kw['alert_id'],'status':'completed_with_human_review','case_disposition':'human_review','evidence_direction':'fraud_supporting','steps':[{'step_number':1,'check_id':'customer_sessions','evidence':{}}],'detective_decision':{'decision':'inconclusive','hypotheses':{'fraud':{'support':'moderate'},'benign':{'support':'limited'}}},'model_calls':[{'input_tokens':622,'output_tokens':12,'latency_seconds':1.7}],'wall_seconds':2.0}
            (p/'investigation_result.json').write_text(json.dumps(r));return r
        app=Demo({'run_faa_v42':fixture,'model_client':Model(),'DB_READONLY_URI':db.as_uri()+'?mode=ro','record_progress':lambda r,p:logged.append(p)},tmp/'runs')
        bridge=app.server();remote=Remote();remote.base=f'http://127.0.0.1:{bridge.server_port}';remote.key=app.token
        # Local loopback test bypasses the strict HTTPS tunnel URL parser only in the fixture.
        server,token=make_server(0,remote);threading.Thread(target=server.serve_forever,daemon=True).start();base=f'http://127.0.0.1:{server.server_port}'
        try:
            try: request(base,'/api/config');raise AssertionError('missing local auth accepted')
            except urllib.error.HTTPError as e: assert e.code==401
            cfg=request(base,'/api/config',token);assert cfg['live'] and len(cfg['alerts'])==1
            assert cfg['archives']==[]
            job=request(base,'/api/start',token,{'alert_id':'ALT0000021'})['job_id'];assert request(base,'/api/jobs/'+job,token)['state']=='queued'
            try: request(base,'/api/start',token,{'alert_id':'ALT0000021'});raise AssertionError('parallel job accepted')
            except urllib.error.HTTPError as e: assert e.code==400
            app.execute(app.tasks.get_nowait());r=request(base,'/api/jobs/'+job,token);assert r['state']=='finished' and r['result']['evidence_direction']=='fraud_supporting';assert len(calls)==1 and logged==['fraudulent'];assert r['result']['model_calls'][0]['input_tokens']==622
            rec=request(base,'/api/review',token,{'run_id':'abcdef012345','decision':'escalated','notes':'fixture'});assert rec['decision']=='escalated';assert (app.root/'analyst_reviews.jsonl').exists()
            try: request(base,'/api/connect',token,{'url':'http://localhost/#abc'});raise AssertionError('unsafe URL accepted')
            except urllib.error.HTTPError as e: assert e.code==400
            print('PASS: local API auth, alert discovery, queued job, one inference dispatch, duplicate prevention, original direction, telemetry, logging, analyst review, invalid tunnel rejection')
        finally: server.shutdown();server.server_close();bridge.shutdown();bridge.server_close()
if __name__=='__main__': run()
