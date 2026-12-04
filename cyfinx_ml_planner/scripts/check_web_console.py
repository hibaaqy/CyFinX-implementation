"""Smoke-test the HTML console's backend against existing model and dataset files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.web_server import Console

def main():
    c=Console(); meta=c.meta(); assert len(meta['cases'])==210
    case=next(x['id'] for x in meta['cases'] if x['partition']=='test')
    for family in ('v2','v1'):
        for model in meta['models']:
            s=c.handle('start',{'case_id':case,'family':family,'model':model})
            sid=s['session_id']; s=c.handle('predict',{'session_id':sid}); action=s['recommendation']['recommended_action']
            assert action in s['eligible']
            s=c.handle('execute',{'session_id':sid,'action':action}); assert len(s['queries'])==1
            s=c.handle('auto',{'session_id':sid}); assert not s['active'] and not s['export']['analyst_verified']
            print(family,model,s['status'],len(s['queries']))
    for kind in ('transient','persistent'):
        s=c.handle('start',{'case_id':case,'family':'v2','model':'xgboost','failure_action':'CHECK_AUTHENTICATION_LOGS','failure_type':kind});sid=s['session_id']
        try: c.handle('execute',{'session_id':sid,'action':'RECOMMEND_REPORT_GENERATION'})
        except ValueError: pass
        else: raise AssertionError('Premature report allowed')
        s=c.handle('auto',{'session_id':sid}); assert not s['active']
        assert any(q['execution_status']=='schema_validation_error' for q in s['queries'])
        if kind=='persistent': assert s['status']=='awaiting_human_review'
        print(kind,s['status'],len(s['queries']))
    print('Web console backend smoke checks passed')
if __name__=='__main__':main()
