"""CyFinX FAA v4 research candidate, using v3.3.3 trusted SQLite tools.
No model-generated SQL/Python; no ground-truth access. Alert-sourced cases only.
"""
import json, copy, hashlib
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from app.agents.fraud_analyst_assistant import FraudAnalystAssistant, _case_time_anchor
from app.tools import code_execution_tool as tool
from app.utils.evidence_boundary import BOUNDARY_COLUMNS, normalize_timestamp, require_cutoff, enforce_evidence_boundary
from app.utils.evidence_ledger import EvidenceLedger
from app.utils.evidence_references import TABLE_PRIMARY_KEYS
from app.utils.temporal_validator import validate_temporal_scope
from app.utils.model_output import generate_validated_json

VERSION='4.2-rc2'
# Explicit schema-bound fields; do not expose personal names, CNIC or mobile numbers.
FIELDS={
 'Transactions':'Transaction_ID Customer_ID Session_ID Beneficiary_ID Agent_ID Receiver_ID Timestamp Transaction_Type Amount Currency Channel Transaction_status Sender_balance_before Sender_balance_after',
 'Authentication_Logs':'Auth_event_ID Customer_ID Device_ID Session_ID Event_timestamp Event_type Auth_method Result Failure_reason Attempt_count',
 'Network_Sessions':'Session_ID Customer_ID Device_ID Session_start Session_end IP_address City Network_type',
 'Customer_Device':'Customer_Device_ID Customer_ID Device_ID First_seen Last_seen Link_status',
 'Devices':'Device_ID Device_type Device_OS Device_model Device_first_seen Device_last_seen Device_status',
 'Beneficiaries':'Beneficiary_ID Customer_ID Beneficiary_customer_ID Beneficiary_added_time Beneficiary_type Beneficiary_status',
 'Biometric_Logs':'Biometric_event_ID Customer_ID Transaction_ID Agent_ID Event_Timestamp Biometric_type Biometric_required Attempt_count Failed_attempts Result',
 'KYC_records':'KYC_ID Customer_ID KYC_Reg_Date KYC_status KYC_last_updated_date',
 'customers':'Customer_ID Reg_Date Acc_Status City Customer_segment',
 'Agent_Retailers':'Agent_ID Agent_reg_date Agent_status Agent_type City',
 'Complaints':'Complaint_ID Customer_ID Transaction_ID Complaint_timestamp Complaint_Type Complaint_channel',
}
FIELDS={k:v.split() for k,v in FIELDS.items()}
# Coverage requirements, not verdict rules. Same requirements for all labels within an alert family.
REQUIRED={
 'unusual_account_access_activity': ['customer_auth','customer_sessions','customer_links','beneficiaries','transactions'],
 'credential_recovery_activity': ['customer_auth','customer_sessions','customer_links','identity','transactions'],
 'new_device_activity': ['customer_links','customer_sessions','customer_auth','transactions','beneficiaries'],
 'unusual_authenticated_transaction': ['customer_auth','customer_sessions','customer_links','transactions','beneficiaries'],
 'rapid_multi_account_device_use': ['alert_session','device_links','device_sessions','device_auth','linked_transactions','beneficiaries','biometric','identity'],
 'identity_reverification_required': ['identity','biometric','customer_auth','customer_sessions','transactions'],
 'unusual_cashout_amount': ['transactions','transaction_baseline','biometric','customer_auth','agent'],
 'unusual_cashout_velocity': ['transactions','transaction_baseline','biometric','customer_auth','agent'],
}

def _json(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'),default=str)
def _save(path,x): Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def _ids(rows,k): return list(dict.fromkeys(str(r[k]) for r in rows if r.get(k) not in (None,'')))
def _rows(steps,table):
    seen={}
    for s in steps:
        for p in s['evidence'].values():
            if p['table']==table:
                for r in p['rows']: seen.setdefault(str(r[TABLE_PRIMARY_KEYS[table]]),r)
    return list(seen.values())

def available_checks(case,schemas,steps):
    a,tx=case['alert'],case['transaction']; cust=a['Customer_ID']; shared=a['Alert_type']=='rapid_multi_account_device_use'
    done={s['check_id'] for s in steps}; options={}; unavailable={}
    def add(key,table,col,vals,desc,action,hours=None,offset=0,limit=100):
        if key in done: return
        vals=list(dict.fromkeys(str(v) for v in vals if v not in (None,'')))
        if not vals or len(vals)>100:
            unavailable[key]='No verified identifier or scope exceeds 100 IDs';return
        schema=schemas.get(table,{})
        actual={c['name'] for c in schema.get('columns',[])}
        cols=list(dict.fromkeys(FIELDS[table]+[col,BOUNDARY_COLUMNS[table],TABLE_PRIMARY_KEYS[table]]))
        if not set(cols)<=actual:
            unavailable[key]='Schema mismatch: '+str(sorted(set(cols)-actual));return
        q={'name':key,'operation':'query','table':table,'columns':cols,'filters':[{'column':col,'operator':'=' if len(vals)==1 else 'IN','value':vals[0] if len(vals)==1 else vals}], 'order_by':BOUNDARY_COLUMNS[table],'descending':True,'limit':limit}
        if hours is not None:q['time_window']={'column':BOUNDARY_COLUMNS[table],'anchor':'alert_timestamp','hours_before':hours,'offset_hours':offset}
        if any({k:v for k,v in s['query'].items() if k!='name'}=={k:v for k,v in q.items() if k!='name'} for s in steps):
            unavailable[key]='Equivalent query already completed';return
        options[key]={'description':desc,'action_id':action,'query':q}
    add('alert_session','Network_Sessions','Session_ID',[tx.get('Session_ID')],'Resolve the alerted transaction session and device','session_activity')
    add('customer_sessions','Network_Sessions','Customer_ID',[cust],'Customer sessions during preceding seven days','session_activity',168)
    add('customer_auth','Authentication_Logs','Customer_ID',[cust],'Customer authentication events during preceding 24 hours','authentication_activity',24)
    add('customer_links','Customer_Device','Customer_ID',[cust],'Customer device linkage history','device_linkage')
    add('transactions','Transactions','Customer_ID',[cust],'Customer transactions during preceding 24 hours','transaction_history',24)
    add('transaction_baseline','Transactions','Customer_ID',[cust],'Customer transactions during the previous equal 24 hour period','transaction_history',24,24)
    sessions=_rows(steps,'Network_Sessions')
    match=[r for r in sessions if r.get('Session_ID')==tx.get('Session_ID') and r.get('Customer_ID')==cust]
    devices=_ids(match,'Device_ID')
    if len(devices)!=1: devices=[]
    add('device_profile','Devices','Device_ID',devices,'Inspect verified alert device profile','device_linkage')
    linked=[cust]
    if shared:
        add('device_links','Customer_Device','Device_ID',devices,'Device link history for verified alert device','cross_account_device')
        add('device_sessions','Network_Sessions','Device_ID',devices,'Sessions across accounts on verified device in preceding 24 hours','session_activity',24)
        add('device_auth','Authentication_Logs','Device_ID',devices,'Authentication on verified device in preceding 24 hours','authentication_activity',24)
        verified_links=[r for r in _rows(steps,'Customer_Device') if r.get('Device_ID') in devices]
        linked=list(dict.fromkeys([cust]+_ids(verified_links,'Customer_ID')+_ids([r for r in sessions if r.get('Device_ID') in devices],'Customer_ID')))
        # Freeze cross-account scope until linkage and device sessions have been inspected.
        if {'device_links','device_sessions'}<=done:
            add('linked_transactions','Transactions','Customer_ID',linked,'Transactions of verified linked accounts in preceding 24 hours','cross_account_device',24)
        else: unavailable['linked_transactions']='Requires device links and sessions first'
    txs=[tx]+_rows(steps,'Transactions')
    # For the shared-device family defer dependent lookups until linked transactions are retrieved.
    if (not shared and 'transactions' in done) or (shared and 'linked_transactions' in done):
        add('beneficiaries','Beneficiaries','Beneficiary_ID',_ids(txs,'Beneficiary_ID'),'Beneficiary registration history for retrieved transactions','beneficiary_relationships')
        add('biometric','Biometric_Logs','Transaction_ID',_ids(txs,'Transaction_ID'),'Biometric events for retrieved transactions','authentication_activity')
        add('identity','KYC_records','Customer_ID',linked,'KYC registration and verification context','identity_verification')
        add('customer_profile','customers','Customer_ID',linked,'Account registration and profile context','identity_verification')
    else:
        for key in ('beneficiaries','biometric'): unavailable[key]='Requires transaction history check first'
        if shared:
            for key in ('identity','customer_profile'): unavailable[key]='Requires linked transaction check first'
        else:
            add('identity','KYC_records','Customer_ID',[cust],'KYC registration and verification context','identity_verification')
            add('customer_profile','customers','Customer_ID',[cust],'Account registration and profile context','identity_verification')
    add('agent','Agent_Retailers','Agent_ID',_ids(txs,'Agent_ID'),'Verified transaction agent profile','agent_retailer_activity')
    add('complaints','Complaints','Customer_ID',[cust],'Pre-alert complaint history for alerted customer','complaint_history')
    return options, unavailable


def eligible_checks(options,pending):
    # Required coverage is driven by the alert type, never its label. Permit dependencies.
    deps={'device_links':{'alert_session'},'device_sessions':{'alert_session'},'device_auth':{'alert_session'},'linked_transactions':{'alert_session','device_links','device_sessions'},'beneficiaries':{'transactions','linked_transactions'},'biometric':{'transactions','linked_transactions'},'identity':{'linked_transactions'}}
    wanted=set(pending)
    for key in pending:wanted.update(deps.get(key,set()))
    selected={k:v for k,v in options.items() if k in wanted}
    return selected or options



def resolve_next_check(requested, options, pending, alert_type):
    """Resolve model proposals against current eligible checks, never expand scope."""
    if isinstance(requested, str) and requested in options:
        return requested, None
    if not options:
        raise ValueError('No eligible checks for planning recovery')
    shared = alert_type == 'rapid_multi_account_device_use'
    linked_path = ('alert_session','device_links','device_sessions','linked_transactions')
    paths = {k: ('alert_session',) for k in ('device_links','device_sessions','device_auth','device_profile')}
    paths['linked_transactions'] = linked_path[:-1]
    for k in ('beneficiaries','biometric','identity','customer_profile'):
        if shared:
            paths[k] = linked_path
        elif k in ('beneficiaries','biometric'):
            paths[k] = ('transactions',)
    if isinstance(requested,str):
        for key in paths.get(requested, ()):
            if key in options:
                return key, 'available prerequisite for requested check'
    for key in REQUIRED[alert_type]:
        if key in pending and key in options:
            return key, 'available required check'
        if key in pending:
            for dep in paths.get(key, ()):
                if dep in options:
                    return dep, 'available prerequisite for required check'
    return next(iter(options)), 'available catalogue fallback'


def facts_for(steps):
    """Fact aliases refer to complete, table-qualified sets of trusted source IDs."""
    facts={}; coverage=[]
    def add(kind,obs,refs):
        if refs:
            key=f'F{len(facts)+1:03d}';facts[key]={'kind':kind,'observations':obs,'sources':list(dict.fromkeys(refs))}
    def ref(table,row):return table+':'+str(row[TABLE_PRIMARY_KEYS[table]])
    def span(rows,col):
        times=[normalize_timestamp(r.get(col)) for r in rows]; times=[t for t in times if t is not None]
        return round((max(times)-min(times)).total_seconds()/60,2) if times else None
    def counts(rows,col):return dict(Counter(str(r[col]) for r in rows if r.get(col) not in (None,'')))
    for s in steps:
        for p in s['evidence'].values():
            table=p['table'];rows=p['rows'];q=s['query']; ids=[ref(table,r) for r in rows]
            coverage.append({'check':s['check_id'],'table':table,'count':len(rows),'status':p['execution_status'],'possibly_limited':len(rows)>=q['limit'],'window':q.get('time_window')})
            if not rows:continue
            obs={'records':len(rows),'time_span_minutes':span(rows,BOUNDARY_COLUMNS[table])}
            for col in ('Customer_ID','Device_ID','Receiver_ID','Beneficiary_ID','Agent_ID','Session_ID','IP_address','City','Result','Event_type','Auth_method','Transaction_Type','Transaction_status','Link_status','KYC_status','Biometric_required','Failure_reason','Acc_Status'):
                c=counts(rows,col)
                if c:obs[col]={'distinct':len(c),'top_counts':dict(Counter(c).most_common(4))}
            for col in ('Amount','Failed_attempts','Attempt_count'):
                vals=[Decimal(str(r[col])) for r in rows if r.get(col) is not None]
                if vals and (col!='Amount' or len(_ids(rows,'Currency'))==1):obs[col]={'count':len(vals),'sum':str(sum(vals)),'min':str(min(vals)),'max':str(max(vals))}
            if table=='Transactions':
                obs['amounts_by_currency_and_type']={}
                for currency,kind in sorted({(str(r.get('Currency')),str(r.get('Transaction_Type'))) for r in rows}):
                    subset=[r for r in rows if str(r.get('Currency'))==currency and str(r.get('Transaction_Type'))==kind]
                    obs['amounts_by_currency_and_type'][currency+'/'+kind]={'count':len(subset),'sum':str(sum(Decimal(str(r['Amount'])) for r in subset if r.get('Amount') is not None))}
            # Include selected actual records; full rows are retained in audit files.
            chosen=rows if len(rows)<=3 else [rows[0],rows[len(rows)//2],rows[-1]]
            obs['sample_records']=[{k:v for k,v in r.items() if k in FIELDS[table] and k not in ('Sender_balance_before','Sender_balance_after')} for r in chosen]
            add(s['check_id'],obs,ids)
    # Deduplicate raw records across overlapping query scopes. Join only on verified session AND customer.
    sessions=_rows(steps,'Network_Sessions'); links=_rows(steps,'Customer_Device'); txs=_rows(steps,'Transactions')
    session_map={(r['Session_ID'],r['Customer_ID']):r for r in sessions}
    by=defaultdict(list)
    for r in txs:
        sess=session_map.get((r.get('Session_ID'),r.get('Customer_ID')))
        if sess and sess.get('Device_ID') and r.get('Receiver_ID'):by[(sess['Device_ID'],r['Receiver_ID'],str(r.get('Currency')))].append((r,sess))
    for (d,receiver,currency),pairs in by.items():
        customers={r['Customer_ID'] for r,_ in pairs}
        if len(customers)<2:continue
        rows=[r for r,_ in pairs]
        add('cross_account_common_receiver',{'device':d,'receiver':receiver,'currency':currency,'senders':len(customers),'transactions':len(rows),'beneficiary_records':len(_ids(rows,'Beneficiary_ID')),'span_minutes':span(rows,'Timestamp'),'sum':str(sum(Decimal(str(r['Amount'])) for r in rows if r.get('Amount') is not None))},[ref('Transactions',r) for r in rows]+[ref('Network_Sessions',s) for _,s in pairs])
    for d in _ids(links,'Device_ID'):
        rows=[r for r in links if r['Device_ID']==d]
        if len(_ids(rows,'Customer_ID'))>1:add('shared_device_binding',{'device':d,'accounts':len(_ids(rows,'Customer_ID')),'binding_span_minutes':span(rows,'First_seen')},[ref('Customer_Device',r) for r in rows])
    # Beneficiary age is derived only for a verified matching beneficiary/owner record.
    bens={(r['Beneficiary_ID'],r['Customer_ID']):r for r in _rows(steps,'Beneficiaries')}
    ages=[]; refs=[]
    for t in txs:
        b=bens.get((t.get('Beneficiary_ID'),t.get('Customer_ID')))
        if not b:continue
        ts=normalize_timestamp(t.get('Timestamp'));bs=normalize_timestamp(b.get('Beneficiary_added_time'))
        if ts and bs:
            ages.append(round((ts-bs).total_seconds()/60,2));refs.extend([ref('Transactions',t),ref('Beneficiaries',b)])
    if ages:add('beneficiary_age',{'matched_transactions':len(ages),'min_minutes':min(ages),'max_minutes':max(ages)},refs)
    return facts,coverage


# v4.1 historical profiling: fixed, scoped read-only SQL; no labels or model SQL.
import sqlite3
from datetime import timedelta
from statistics import median, quantiles
from contextlib import closing
from app.database.connection import OPERATIONAL_DB_PATH

HIST_FIELDS={
 'Transactions':'Transaction_ID Customer_ID Session_ID Receiver_ID Beneficiary_ID Agent_ID Timestamp Transaction_Type Amount Currency Transaction_status',
 'Network_Sessions':'Session_ID Customer_ID Device_ID Session_start IP_address City Network_type',
 'Authentication_Logs':'Auth_event_ID Customer_ID Device_ID Session_ID Event_timestamp Event_type Auth_method Result',
 'Customer_Device':'Customer_Device_ID Customer_ID Device_ID First_seen',
 'Beneficiaries':'Beneficiary_ID Customer_ID Beneficiary_customer_ID Beneficiary_added_time',
 'Biometric_Logs':'Biometric_event_ID Customer_ID Transaction_ID Event_Timestamp Result Failed_attempts',
}
HIST_FIELDS={k:v.split() for k,v in HIST_FIELDS.items()}
HIST_SCOPE={'Transactions':{'Customer_ID','Receiver_ID'},'Network_Sessions':{'Customer_ID','Device_ID'},'Authentication_Logs':{'Customer_ID'},'Customer_Device':{'Device_ID'},'Beneficiaries':{'Customer_ID'},'Biometric_Logs':{'Customer_ID'}}
HISTORY_CAP=10000
HISTORY_ENTITY_CAP=12

def historical_read(conn,table,column,ids,cutoff,cap=HISTORY_CAP):
    if table not in HIST_SCOPE or column not in HIST_SCOPE[table]:raise ValueError('Historical scope not allowed')
    ids=list(dict.fromkeys(str(x) for x in ids if x not in (None,'')))
    if not ids or len(ids)>HISTORY_ENTITY_CAP:raise ValueError('Unverified or excessive historical entity scope')
    if not 1<=cap<=HISTORY_CAP:raise ValueError('Invalid historical cap')
    cutoff=require_cutoff(cutoff); stamp=BOUNDARY_COLUMNS[table];pk=TABLE_PRIMARY_KEYS[table];cols=HIST_FIELDS[table]
    actual={r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
    if not set(cols)<=actual:raise ValueError('Historical schema mismatch: '+table)
    # Identifiers come solely from the static allowlist, values are parameterized.
    sql='SELECT '+','.join('"'+c+'"' for c in cols)+f' FROM "{table}" WHERE "{column}" IN ('+','.join('?' for _ in ids)+f') AND julianday("{stamp}") <= julianday(?) ORDER BY julianday("{stamp}") DESC, "{pk}" LIMIT ?'
    params=ids+[cutoff.isoformat(sep=' ',timespec='microseconds'),cap+1]
    fetched=[dict(r) for r in conn.execute(sql,params)]
    capped=len(fetched)>cap;rows=fetched[:cap]
    for r in rows:
        t=normalize_timestamp(r[stamp])
        if t is None or t>cutoff or str(r[column]) not in ids or not r.get(pk):raise ValueError('Historical boundary/scope/source validation failed')
    if len({r[pk] for r in rows})!=len(rows):raise ValueError('Duplicate historical primary key')
    return {'table':table,'scope_column':column,'scope_ids':ids,'cutoff':str(cutoff),'sql':sql,'parameters':params,'rows':rows,'count':len(rows),'possibly_limited':capped,'status':'executed_with_rows' if rows else 'executed_empty','timestamp_policy':'Event time only; unparseable or null times excluded; mutable fields not selected where avoidable.'}

def _hrefs(q,rows):return [q['table']+':'+str(r[TABLE_PRIMARY_KEYS[q['table']]]) for r in rows]
def _hcount(rows,col):return dict(Counter(str(r[col]) for r in rows if r.get(col) not in (None,'')))
def _hset(rows,col):return set(_ids(rows,col))
def _hspan(rows,col):
    ts=[normalize_timestamp(r[col]) for r in rows];return round((max(ts)-min(ts)).total_seconds()/60,2) if ts else None

def _windows(rows,table,cutoff):
    stamp=BOUNDARY_COLUMNS[table];start=cutoff-timedelta(days=1)
    current=[r for r in rows if start<=normalize_timestamp(r[stamp])<=cutoff]
    historical=[r for r in rows if normalize_timestamp(r[stamp])<start]
    return current,historical,{d:[r for r in historical if normalize_timestamp(r[stamp])>=start-timedelta(days=d)] for d in (7,30,90)}

def _amounts(rows):
    vals=sorted(Decimal(str(r['Amount'])) for r in rows if r.get('Amount') is not None)
    if not vals:return {'n':0}
    # nearest-rank percentile; suppress if sample is too sparse for tail estimation
    import math
    return {'n':len(vals),'median':float(median(vals)),'mean':float(sum(vals)/len(vals)),'p95':float(vals[math.ceil(.95*len(vals))-1]) if len(vals)>=20 else None,'max':float(vals[-1])}

def build_behavior(case,steps,out,ledger=None,db_path=None):
    """Use only the alert customer, verified session/device links and observed receiver IDs.
    No labels, post-alert events, model-supplied identifiers, or recursive network expansion.
    """
    cutoff=require_cutoff(case['alert']['Alert_timestamp']);start=cutoff-timedelta(days=1)
    cust=str(case['alert']['Customer_ID']);tx=case['transaction'];shared=case['alert']['Alert_type']=='rapid_multi_account_device_use'
    qmap={};facts={};issues=[];risk=[];mitigation=[]
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    def fact(kind,obs,refs):
        key=f'B{len(facts)+1:03d}';facts[key]={'kind':kind,'observations':obs,'sources':list(dict.fromkeys(refs))};return key
    def signal(group,points,desc,ref,mit=False):
        (mitigation if mit else risk).append({'group':group,'points':points,'reason':desc,'evidence_refs':[ref]})
    with closing(sqlite3.connect(Path(db_path or OPERATIONAL_DB_PATH).resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        conn.row_factory=sqlite3.Row;conn.execute('PRAGMA query_only=ON');conn.execute('BEGIN')
        def read(name,t,c,ids):
            q=historical_read(conn,t,c,ids,cutoff);qmap[name]=q
            if q['possibly_limited']:issues.append(name+': historical cap reached; novelty/rate claims suppressed')
            return q
        # Resolve alert device through the verified alert transaction's own session, not a guessed ID.
        own_sessions=read('alert_customer_sessions','Network_Sessions','Customer_ID',[cust]);matches=[r for r in own_sessions['rows'] if r['Session_ID']==tx.get('Session_ID') and r['Customer_ID']==cust]
        device=str(matches[0]['Device_ID']) if len(matches)==1 and matches[0].get('Device_ID') else None
        linked=[cust];dq=None;lq=None
        if device:
            dq=read('alert_device_sessions','Network_Sessions','Device_ID',[device]);lq=read('alert_device_links','Customer_Device','Device_ID',[device])
            dc,dh,dw=_windows(dq['rows'],'Network_Sessions',cutoff);lc,lh,lw=_windows(lq['rows'],'Customer_Device',cutoff)
            if shared:
                linked=list(dict.fromkeys([cust]+_ids(dc,'Customer_ID')+_ids(lc,'Customer_ID')))
                if len(linked)>HISTORY_ENTITY_CAP:
                    issues.append('Linked customer scope exceeds cap; only alert customer profiled');linked=[cust]
            complete=not (dq['possibly_limited'] or lq['possibly_limited'])
            cur_accounts=_hset(dc,'Customer_ID');old_accounts=_hset(dh,'Customer_ID')
            obs={'device':device,'current_sessions':len(dc),'current_accounts':len(cur_accounts),'historical_sessions_observed':len(dh),'historical_accounts_observed':len(old_accounts),'new_accounts_observed':len(cur_accounts-old_accounts) if complete else None,'current_new_link_records':len(lc),'current_binding_span_minutes':_hspan(lc,'First_seen'),'historical_link_records':len(lh),'historical_session_counts':{str(d):len(w) for d,w in dw.items()},'complete_query':complete}
            k=fact('device_behavior',obs,_hrefs(dq,dq['rows'])+_hrefs(lq,lq['rows']))
            if complete and len(cur_accounts)>=2 and len(_hset(lc,'Customer_ID'))>=2 and obs['current_binding_span_minutes'] is not None and obs['current_binding_span_minutes']<=60:signal('device',3,'Several account bindings within one hour; provisional coordination indicator',k)
            elif complete and len(cur_accounts)>=2 and len(cur_accounts-old_accounts)>=2:signal('device',2,'Multiple newly observed device/account relationships',k)
            if complete and len(cur_accounts)>=2 and cur_accounts<=old_accounts and len(dh)>=5:signal('device',2,'Established device sharing observed in earlier sessions',k,True)
        else:issues.append('Alert device unresolved; device history unavailable')
        # All pre-alert scoped event rows; current and historical periods are disjoint.
        tq=read('scoped_customer_transactions','Transactions','Customer_ID',linked)
        sq=own_sessions if linked==[cust] else read('scoped_customer_sessions','Network_Sessions','Customer_ID',linked)
        aq=read('scoped_customer_auth','Authentication_Logs','Customer_ID',linked)
        bq=read('scoped_beneficiary_history','Beneficiaries','Customer_ID',linked)
        bio=read('scoped_biometric_history','Biometric_Logs','Customer_ID',linked)
        for customer in linked:
            def subset(q):return [r for r in q['rows'] if str(r['Customer_ID'])==customer]
            tr=subset(tq);cur,hist,win=_windows(tr,'Transactions',cutoff);complete=not tq['possibly_limited']
            # Baseline availability: rates are observed counts over requested windows, not assumed full tenure.
            for currency,kind in sorted({(str(r.get('Currency')),str(r.get('Transaction_Type'))) for r in cur}):
                filt=lambda rr:[r for r in rr if str(r.get('Currency'))==currency and str(r.get('Transaction_Type'))==kind and r.get('Transaction_status')=='success']
                cc=filt(cur);old=filt(hist);w={d:filt(v) for d,v in win.items()};stats=_amounts(w[90]);cs=_amounts(cc)
                unfamiliar=_hset(cc,'Receiver_ID')-_hset(old,'Receiver_ID') if complete else set()
                obs={'customer':customer,'currency':currency,'type':kind,'current_attempts':sum(1 for r in cur if str(r.get('Currency'))==currency and str(r.get('Transaction_Type'))==kind),'current_successful':cs,'history_success_counts':{str(d):len(v) for d,v in w.items()},'baseline_90d':stats,'current_1h_success_count':sum(normalize_timestamp(r['Timestamp'])>=cutoff-timedelta(hours=1) for r in cc),'previous_24h_success_count':sum(normalize_timestamp(r['Timestamp'])>=start-timedelta(days=1) for r in old),'new_receiver_count_observed':len(unfamiliar) if complete else None,'current_hour_counts':dict(Counter(str(normalize_timestamp(r['Timestamp']).hour) for r in cc)),'historical_hour_counts':dict(Counter(str(normalize_timestamp(r['Timestamp']).hour) for r in w[90])),'current_agent_count':len(_hset(cc,'Agent_ID')),'new_agent_count_observed':len(_hset(cc,'Agent_ID')-_hset(old,'Agent_ID')) if complete else None,'complete_query':complete,'sufficient_amount_baseline':complete and stats['n']>=5,'earliest_observed_history':min((r['Timestamp'] for r in old),default=None)}
                k=fact('transaction_behavior',obs,_hrefs(tq,cc+old))
                if complete and stats['n']>=5 and cs.get('max') is not None and stats.get('median',0)>0 and cs['max']>3*stats['median'] and cs['max']>stats['max']:signal('transaction',2,'Current successful amount exceeds historical maximum and three times median (same type/currency)',k)
                if complete and len(w[30])>=5 and len(cc)>=3 and len(cc)>3*len(w[30])/30:signal('transaction',2,'Current transaction count exceeds three times observed 30-day daily rate',k)
                if complete and len(w[90])>=5 and cs.get('max') is not None and cs['max']<=stats['max'] and _hset(cc,'Receiver_ID') and not unfamiliar:signal('transaction',1,'Current amounts within observed historical range and recipients previously observed',k,True)
            ss=subset(sq);sc,sh,sw=_windows(ss,'Network_Sessions',cutoff);scmp=not sq['possibly_limited'];known=_hset(sh,'Device_ID');new=_hset(sc,'Device_ID')-known
            obs={'customer':customer,'current_sessions':len(sc),'history_sessions':{str(d):len(v) for d,v in sw.items()},'historical_devices_observed':len(known),'new_devices_observed':len(new) if scmp else None,'new_cities_observed':len(_hset(sc,'City')-_hset(sh,'City')) if scmp else None,'new_ips_observed':len(_hset(sc,'IP_address')-_hset(sh,'IP_address')) if scmp else None,'complete_query':scmp}
            k=fact('customer_access_behavior',obs,_hrefs(sq,ss))
            if scmp and len(sh)>=5 and new:signal('device',1,'Newly observed customer device relative to established session history',k)
            if scmp and len(sh)>=5 and sc and not new:signal('device',1,'Current customer devices observed in historical sessions',k,True)
            aa=subset(aq);ac,ah,aw=_windows(aa,'Authentication_Logs',cutoff);acmp=not aq['possibly_limited'];res=_hcount(ac,'Result');histres=_hcount(aw[90],'Result');events=_hcount(ac,'Event_type')
            obs={'customer':customer,'current_events':len(ac),'current_results':res,'current_event_types':events,'current_methods':_hcount(ac,'Auth_method'),'baseline_90d_results':histres,'baseline_90d_methods':_hcount(aw[90],'Auth_method'),'history_event_counts':{str(d):len(v) for d,v in aw.items()},'new_methods_observed':len(_hset(ac,'Auth_method')-_hset(ah,'Auth_method')) if acmp else None,'complete_query':acmp}
            k=fact('authentication_behavior',obs,_hrefs(aq,aa));fails=sum(v for s,v in res.items() if s.lower() in ('failed','failure','fail'))
            if acmp and fails>=3:signal('authentication',2,'At least three failed authentication events in investigation window',k)
            br=subset(bio);bc,bh,bw=_windows(br,'Biometric_Logs',cutoff);k=fact('biometric_behavior',{'customer':customer,'current_results':_hcount(bc,'Result'),'prior_90d_results':_hcount(bw[90],'Result'),'complete_query':not bio['possibly_limited']},_hrefs(bio,br))
            if not bio['possibly_limited'] and sum(v for s,v in _hcount(bc,'Result').items() if s.lower() in ('failed','failure','fail'))>=2:signal('authentication',2,'Repeated recorded biometric failure events',k)
            bb=subset(bq);bcur,bhist,bwin=_windows(bb,'Beneficiaries',cutoff)
            fact('beneficiary_behavior',{'customer':customer,'current_registrations':len(bcur),'historical_registrations':len(bhist),'complete_query':not bq['possibly_limited']},_hrefs(bq,bb))
        # Alert-specific context; preserve all-type history separately from same-type baseline.
        # Do not assume novelty if history is capped or too sparse. Exact joins, not inferred identity.
        tr=[r for r in tq['rows'] if str(r['Customer_ID'])==cust]
        cur,hist,win=_windows(tr,'Transactions',cutoff)
        target=[r for r in cur if r['Transaction_ID']==tx['Transaction_ID']]
        if len(target)==1:
            t=target[0];tt=normalize_timestamp(t['Timestamp']);receiver=t.get('Receiver_ID')
            prior_success=[r for r in hist if str(r.get('Transaction_status')).lower()=='success']
            same=[r for r in prior_success if r.get('Transaction_Type')==t.get('Transaction_Type') and r.get('Currency')==t.get('Currency')]
            prior_sessions=[r for r in own_sessions['rows'] if normalize_timestamp(r['Session_start'])<start]
            match=matches[0] if len(matches)==1 else None
            city=match.get('City') if match else None
            device_new=bool(device and device not in _hset(prior_sessions,'Device_ID')) if len(prior_sessions)>=5 and not own_sessions['possibly_limited'] else None
            city_new=bool(city and city not in _hset(prior_sessions,'City')) if len([r for r in prior_sessions if r.get('City')])>=5 and not own_sessions['possibly_limited'] and city else None
            reliable_tx=len(prior_success)>=5 and not tq['possibly_limited']
            type_new=not same if reliable_tx else None
            receiver_new=receiver not in _hset(prior_success,'Receiver_ID') if reliable_tx and receiver else None
            bmatch=[r for r in bq['rows'] if r['Customer_ID']==cust and r['Beneficiary_ID']==t.get('Beneficiary_ID') and r.get('Beneficiary_customer_ID')==receiver and normalize_timestamp(r['Beneficiary_added_time'])<=tt]
            b=bmatch[0] if len(bmatch)==1 else None
            age=round((tt-normalize_timestamp(b['Beneficiary_added_time'])).total_seconds()/60,2) if b else None
            context={'customer':cust,'transaction_type':t.get('Transaction_Type'),'currency':t.get('Currency'),'amount':t.get('Amount'),'historical_successful_all_types':len(prior_success),'historical_type_counts':_hcount(prior_success,'Transaction_Type'),'historical_same_type_and_currency':len(same),'historical_session_count':len(prior_sessions),'historical_city_counts':_hcount(prior_sessions,'City'),'alert_city':city,'new_city_observed':city_new,'new_device_observed':device_new,'new_type_currency_combination_observed':type_new,'new_receiver_observed':receiver_new,'matched_beneficiary_age_minutes':age,'scope_complete':not any(q['possibly_limited'] for q in (tq,own_sessions,bq))}
            k=fact('alert_behavior_context',context,_hrefs(tq,[t]+prior_success)+_hrefs(own_sessions,prior_sessions+([match] if match else []))+_hrefs(bq,bmatch))
            if city_new and device_new:signal('device',2,'Alert device and city both unfamiliar relative to observed customer history',k)
            if reliable_tx and receiver_new and age is not None and age<=60 and not bq['possibly_limited']:signal('transaction',2,'Transfer to an unobserved recipient shortly after a verified matching beneficiary registration',k)
            elif reliable_tx and type_new:signal('transaction',1,'Transaction type and currency combination absent from observed successful history',k)
            # Event chain: require exact customer/device for auth, beneficiary owner and receiver for registration.
            # Temporal proximity is an association, not proof of causation or account takeover.
            auth=[r for r in aq['rows'] if r['Customer_ID']==cust and device and r.get('Device_ID')==device and start<=normalize_timestamp(r['Event_timestamp'])<=tt]
            binds=[r for r in auth if r.get('Event_type')=='DEVICE_BINDING_VERIFICATION' and str(r.get('Result')).lower()=='success']
            logs=[r for r in auth if r.get('Event_type')=='LOGIN' and str(r.get('Result')).lower()=='success']
            chain=None
            if b and not any(q['possibly_limited'] for q in (aq,bq,tq,own_sessions)):
                bt=normalize_timestamp(b['Beneficiary_added_time'])
                pairs=[(x,y) for x in binds for y in logs if normalize_timestamp(x['Event_timestamp'])<=normalize_timestamp(y['Event_timestamp'])<=bt<=tt]
                if pairs:
                    x,y=max(pairs,key=lambda pair:normalize_timestamp(pair[0]['Event_timestamp']))
                    elapsed=round((tt-normalize_timestamp(x['Event_timestamp'])).total_seconds()/60,2)
                    chain={'customer':cust,'device':device,'binding_verified_at':x['Event_timestamp'],'login_at':y['Event_timestamp'],'beneficiary_registered_at':b['Beneficiary_added_time'],'transfer_at':t['Timestamp'],'elapsed_minutes':elapsed,'beneficiary_age_minutes':age,'new_device_observed':device_new,'new_city_observed':city_new,'new_receiver_observed':receiver_new,'interpretation_limit':'Chronological association; accepted credentials do not establish consent or compromise.'}
                    ck=fact('verified_access_transfer_sequence',chain,_hrefs(aq,[x,y])+_hrefs(bq,[b])+_hrefs(tq,[t])+_hrefs(own_sessions,[match] if match else []))
                    if device_new and receiver_new and age<=60 and elapsed<=360:signal('device',3,'New observed device followed by verified binding, login, recent matching beneficiary registration and transfer to unfamiliar receiver',ck)
            # Positive benign context requires actual historical overlap, not merely accepted credentials.
            if reliable_tx and receiver_new is False and device_new is False and same and not tq['possibly_limited']:
                signal('transaction',1,'Alert recipient, device and transaction type have observed historical precedents; assess amount and timing separately',k,True)
        allcur,_,_=_windows(tq['rows'],'Transactions',cutoff)
        # Only alert receiver and observed current scoped transaction receivers. No recursive expansion.
        receivers=list(dict.fromkeys([str(tx['Receiver_ID'])] if tx.get('Receiver_ID') else []))+_ids(allcur,'Receiver_ID');receivers=list(dict.fromkeys(receivers))
        if len(receivers)>HISTORY_ENTITY_CAP:issues.append('Receiver scope exceeds cap; only first verified recipients profiled');receivers=receivers[:HISTORY_ENTITY_CAP]
        if receivers:
            rq=read('verified_receiver_transactions','Transactions','Receiver_ID',receivers)
            for receiver in receivers:
                rr=[r for r in rq['rows'] if str(r['Receiver_ID'])==receiver and r.get('Transaction_status')=='success'];rc,rh,rw=_windows(rr,'Transactions',cutoff);cmp=not rq['possibly_limited']
                current_senders=_hset(rc,'Customer_ID');old_senders=_hset(rh,'Customer_ID');scoped=[r for r in rc if str(r['Customer_ID']) in linked];senders=_hset(scoped,'Customer_ID')
                # Verify same-device relation via the exact transaction session and sender.
                verified={(r['Session_ID'],r['Customer_ID']):r['Device_ID'] for r in (dq['rows'] if dq else [])}
                pairs=[r for r in scoped if device and verified.get((r.get('Session_ID'),r.get('Customer_ID')))==device]
                obs={'receiver':receiver,'current_incoming_success_count':len(rc),'current_distinct_senders':len(current_senders),'history_incoming_success_counts':{str(d):len(v) for d,v in rw.items()},'historical_incoming_observed':len(rh),'historical_distinct_senders':len(old_senders),'new_senders_observed':len(current_senders-old_senders) if cmp else None,'scoped_current_senders':len(senders),'scoped_senders_with_prior_relationship':len(senders&old_senders) if cmp else None,'same_verified_device_senders':len(_hset(pairs,'Customer_ID')),'same_verified_device_span_minutes':_hspan(pairs,'Timestamp'),'current_amount_by_currency':{c:str(sum(Decimal(str(r['Amount'])) for r in rc if str(r.get('Currency'))==c and r.get('Amount') is not None)) for c in sorted({str(r.get('Currency')) for r in rc})},'complete_query':cmp}
                k=fact('receiver_behavior',obs,_hrefs(rq,rr)+(_hrefs(dq,[r for r in dq['rows'] if (r['Session_ID'],r['Customer_ID']) in {(t['Session_ID'],t['Customer_ID']) for t in pairs}]) if dq else []))
                if cmp and dq and not dq['possibly_limited'] and len(_hset(pairs,'Customer_ID'))>=2 and obs['same_verified_device_span_minutes']<=120 and len(senders-old_senders)>=2:signal('coordination',3,'Multiple previously unobserved sender/receiver relationships with transfers from the same verified device within two hours',k)
                elif cmp and len(senders)>=2 and len(senders-old_senders)>=2:signal('coordination',2,'Several scoped senders without an observed prior receiver relationship',k)
                if cmp and senders and senders<=old_senders and len(rh)>=5:signal('coordination',2,'Established sender/receiver relationships in historical incoming records',k,True)
        conn.rollback()
    # Only one strongest contribution per correlated family; no cancellation across unrelated risk families.
    groups={}
    for g in sorted({s['group'] for s in risk+mitigation}):
        positives=[s for s in risk if s['group']==g];negatives=[s for s in mitigation if s['group']==g]
        p=max((s['points'] for s in positives),default=0);n=max((s['points'] for s in negatives),default=0)
        groups[g]={'risk':p,'mitigation':n,'net':p}
    score=sum(v['net'] for v in groups.values())-max(0,groups.get('device',{}).get('net',0)+groups.get('coordination',{}).get('net',0)-5);band='elevated' if score>=5 else 'moderate' if score>=2 else 'limited_observed_risk'
    scoring={'policy':'experimental ordinal v2; not a probability or classification threshold; unvalidated weights','score':score,'band':band,'groups':groups,'risk_factors':risk,'mitigating_factors':mitigation,'coverage_issues':issues,'caution':'Low observed score is not proof of legitimacy. Successful authentication, KYC, and missing data do not subtract risk. Risk uses strongest indicator per group, with device plus coordination capped at five points; mitigations are reported separately, not automatically subtracted across different customers.'}
    audit={'cutoff':str(cutoff),'investigation_start':str(start),'baseline_windows_days':[7,30,90],'scope':{'alert_customer':cust,'linked_customers':linked,'verified_device':device,'receivers':receivers},'queries':qmap,'facts':facts,'risk_assessment':scoring}
    _save(out/'historical_evidence.json',audit)
    digest=hashlib.sha256((out/'historical_evidence.json').read_bytes()).hexdigest()
    if ledger:
        for name,q in qmap.items():
            ledger.append_record('historical_query_snapshot',query_name=name,source_table=q['table'],scope_column=q['scope_column'],scope_ids=q['scope_ids'],source_record_ids=[r[TABLE_PRIMARY_KEYS[q['table']]] for r in q['rows']],row_count=q['count'],possibly_limited=q['possibly_limited'],alert_cutoff=str(cutoff),audit_file='historical_evidence.json',audit_sha256=digest)
        for alias,f in facts.items():ledger.append_record('behavioral_fact',fact_id=alias,observations=f['observations'],source_records=f['sources'],audit_sha256=digest)
    cov=[{'check':'history_'+name,'table':q['table'],'count':q['count'],'status':q['status'],'possibly_limited':q['possibly_limited'],'window':'all observed records through cutoff; profile windows exclude latest 24h'} for name,q in qmap.items()]
    return facts,cov,scoring


def _bounded_context(client,contract,case,facts,coverage,extra,budget):
    # Keep all fact aliases; omit samples, then shorten categorical dictionaries if needed.
    slim={k:{'kind':v['kind'],'observations':copy.deepcopy(v['observations']),'source_backed':bool(v.get('sources'))} for k,v in facts.items()}
    for level in range(4):
        if level>=1:
            for v in slim.values():v['observations'].pop('sample_records',None)
        if level>=2:
            for v in slim.values():
                for val in v['observations'].values():
                    if isinstance(val,dict):val.pop('top_counts',None)
        if level>=3:
            for v in slim.values():
                o=v['observations'];
                if not v['kind'].endswith('_behavior'):
                    v['observations']={k:x for k,x in o.items() if not isinstance(x,dict) or k in ('Amount','Result','Receiver_ID','Device_ID','Customer_ID','Transaction_Type')}
        data={'case':case,'facts':slim,'coverage':coverage,'extra':extra,'compaction_level':level}
        prompt=contract+'\nDATA:\n'+_json(data)
        n=client.count_prompt_tokens(prompt);limit=int(getattr(client,'load_metrics',{}).get('max_model_len',8192))
        if n+budget+128<=limit:return prompt,n,level
    raise RuntimeError('Bounded prompt cannot fit; no generation attempted')


def _call(client,stage,contract,case,facts,coverage,extra,budget,validator,out):
    prompt,n,level=_bounded_context(client,contract,case,facts,coverage,extra,budget)
    out.mkdir(parents=True,exist_ok=True);(out/'prompt.txt').write_text(prompt,encoding='utf-8')
    def record(call,stage,raw):(out/f'raw_{call}.txt').write_text(str(raw),encoding='utf-8')
    print(f'{stage}: input={n}, reserve={budget}, compaction={level}',flush=True)
    # No automatic retries with unbounded context: one constrained repair using exact prompt.
    try:
        value,info=generate_validated_json(client,stage,prompt,max_new_tokens=budget,validator=validator,output_contract=contract,max_repair_attempts=0,min_output_tokens=min(256,budget),response_recorder=record)
    except Exception as e:
        # Retry once with the exact evidence and concise validation error; check budget again.
        repair=contract+'\nPrevious output rejected: '+str(e)[:400]+'\nReturn a fresh valid JSON object.'
        p,_,_=_bounded_context(client,repair,case,facts,coverage,extra,budget)
        (out/'repair_prompt.txt').write_text(p,encoding='utf-8')
        def record2(call,stage,raw):(out/f'repair_raw_{call}.txt').write_text(str(raw),encoding='utf-8')
        value,info=generate_validated_json(client,stage+' repair',p,max_new_tokens=budget,validator=validator,output_contract=contract,max_repair_attempts=0,min_output_tokens=min(256,budget),response_recorder=record2)
    _save(out/'accepted.json',value);_save(out/'generation_info.json',{'generation':info,'initial_prompt_tokens':n,'initial_compaction_level':level});return value

COMMON='''You are an analyst investigating a synthetic financial alert. Alert type is a lead, not proof. Use only supplied facts and their exact F aliases. Consider both suspicious and benign explanations. Successful authentication alone is neutral: credential acceptance does not prove owner consent. Distinguish beneficiary record from actual recipient. Unqueried, empty, or capped evidence is not proof of absence; do not claim complete counts from capped results. The retrieved event times are bounded by the alert; mutable status fields may reflect later updates. Do not invent fraud labels or use external case information. Cite only facts whose observations actually support each finding. Return JSON only.'''

def _assess_v42(result,case,steps,facts,coverage,stop,pending,unavailable,model_client,out,ledger,persist):
    result['failed_stage']='historical_behavior'
    print('Building historical behavioral profiles...',flush=True)
    behavior_facts,history_coverage,scoring=build_behavior(case,steps,out,ledger)
    facts.update(behavior_facts);coverage.extend(history_coverage)
    result.update({'facts':facts,'coverage':coverage,'risk_assessment':scoring,'historical_evidence_file':str(out/'historical_evidence.json')})
    _save(out/'facts_and_sources.json',facts);persist()
    print('Experimental risk score:',scoring['score'],'| band:',scoring['band'],flush=True)
    # RGA draft: verified facts and scope, no extra narrative inference or context overflow.
    stage='report';_save(out/'rga_evidence_report.json',{'case':case,'facts':facts,'coverage':coverage,'stop_reason':stop,'missing_required_checks':pending,'risk_assessment':scoring})
    return _finish_assess_v42(result,case,facts,coverage,stop,pending,unavailable,model_client,out,ledger,behavior_facts,scoring)


def _finish_assess_v42(result,case,facts,coverage,stop,pending,unavailable,model_client,out,ledger,behavior_facts,scoring):
    result['failed_stage']='detective'
    if not facts:raise ValueError('No verified facts available for assessment')
    contract="""You are CyFinX Detective. Compare unauthorized/deceptive activity with ordinary authorized activity. Give a provisional opinion, not legal proof. Use only supplied facts. Alert type and experimental risk score are not verdicts. Successful authentication, successful transactions and KYC alone do not establish authorization. Missing biometrics or complaints are not evidence either way. Never require fraud labels or external confirmation to form a provisional opinion.
Evaluate combined behavior, sequence, historical precedents and alternative explanations. Novel behavior alone is not proof of fraud. Distinguish no same-type history from no history. A plausible benign explanation without affirmative evidence is only a possibility. Compare support for both explanations: none, limited, moderate, strong. Only assign positive support when at least one source-backed finding supports that hypothesis. If none exists, use none. Cite evidence ONCE, in findings only. Python derives hypothesis citations from your findings. Use exact fact aliases from DATA, not raw record IDs. Every finding must have at least one alias; directional findings must cite a fact with source_backed=true. Cite only relevant observations. Keep findings short and avoid repeated correlated indicators. Use inconclusive for genuinely uncertain or insufficient evidence, not merely absence of direct proof. Assess sufficiency separately. Identify concrete material gaps that could change the interpretation, not the question of whether fraud occurred. Respect scope, alert cutoff, mutable status and capped data.
Return only JSON in this format (example values are illustrative):
{"hypotheses":{"fraud":{"support":"none|limited|moderate|strong","reason":"short explanation"},"benign":{"support":"none|limited|moderate|strong","reason":"short explanation"}},"decision":"fraudulent|legitimate|inconclusive","confidence":"low|medium|high","evidence_sufficiency":"adequate|limited|insufficient","reasoning":"max 75 words","findings":[{"finding":"max 25 words","direction":"fraud_supporting|legitimate_supporting|neutral_unresolved","evidence_refs":["exact alias from DATA"]}],"unresolved_questions":[],"material_questions":[],"limitations":[]}
Use 1 to 5 findings, at most 3 questions or limitations each. Material questions must also appear in unresolved_questions. Prefer a directional provisional opinion when evidence adequately favors one hypothesis, but never invent support. No additional citation fields in hypotheses."""
    def check(v):
        if not isinstance(v,dict) or v.get('decision') not in ('fraudulent','legitimate','inconclusive') or v.get('confidence') not in ('low','medium','high') or not isinstance(v.get('reasoning'),str) or not v['reasoning'].strip():raise ValueError('Invalid assessment')
        if v.get('evidence_sufficiency') not in ('adequate','limited','insufficient'):raise ValueError('Invalid evidence_sufficiency')
        h=v.get('hypotheses')
        if not isinstance(h,dict) or set(h)!={'fraud','benign'}:raise ValueError('Both competing hypotheses required')
        for name,item in h.items():
            if not isinstance(item,dict) or item.get('support') not in ('none','limited','moderate','strong') or not isinstance(item.get('reason'),str) or not item['reason'].strip():raise ValueError('Invalid hypothesis '+name)
        for k in ('limitations','unresolved_questions'):
            if not isinstance(v.get(k),list) or any(not isinstance(x,str) for x in v[k]):raise ValueError('Invalid '+k)
        material=v.get('material_questions',v['unresolved_questions'])
        if not isinstance(material,list) or any(not isinstance(x,str) or x not in v['unresolved_questions'] for x in material):raise ValueError('material_questions must be a subset of unresolved_questions')
        fs=v.get('findings')
        if not isinstance(fs,list) or not 1<=len(fs)<=5:raise ValueError('1 to 5 findings required')
        for f in fs:
            if not isinstance(f,dict) or not isinstance(f.get('finding'),str) or not f['finding'].strip() or f.get('direction') not in ('fraud_supporting','legitimate_supporting','neutral_unresolved'):raise ValueError('Invalid finding')
            refs=f.get('evidence_refs')
            if not isinstance(refs,list) or not refs or any(not isinstance(x,str) or x not in detective_facts for x in refs):raise ValueError('Invalid finding citations. Use exact aliases: '+','.join(detective_facts))
            if f['direction']!='neutral_unresolved' and not all(detective_facts[x]['sources'] for x in refs):raise ValueError('Directional finding must cite source-backed facts. Allowed: '+','.join(x for x in detective_facts if detective_facts[x]['sources']))
    scoring_refs={ref for s in scoring['risk_factors']+scoring['mitigating_factors'] for ref in s['evidence_refs']} | {k for k,v in behavior_facts.items() if v['kind'] in ('alert_behavior_context','verified_access_transfer_sequence')}
    detective_facts=copy.deepcopy(facts)
    for f in detective_facts.values():f['observations'].pop('sample_records',None)
    # Keep all scoring citations and prefer compact behavioral profiles over raw samples.
    extra={'stop_reason':stop,'missing_required':pending,'unavailable':unavailable,'risk_assessment':scoring,'omitted_facts':[]}
    compact_coverage=[{k:c[k] for k in ('check','count','status','possibly_limited')} for c in coverage]
    while True:
        extra['omitted_facts']=sorted(set(facts)-set(detective_facts))
        try:
            _bounded_context(model_client,contract+'\nPrevious output rejected: '+('x'*400),case,detective_facts,compact_coverage,extra,1700)
            break
        except RuntimeError:
            removable=[k for k in detective_facts if k not in scoring_refs]
            if not removable:raise
            # Drop low-priority base facts before behavioral summaries, record omissions.
            key=next((k for k in removable if k not in behavior_facts),removable[-1])
            del detective_facts[key];extra['omitted_facts'].append(key)
    extra['omitted_facts']=sorted(set(facts)-set(detective_facts))
    result['detective_visible_fact_ids']=list(detective_facts);result['detective_omitted_fact_ids']=extra['omitted_facts']
    decision=_call(model_client,'Detective Assessment',contract,case,detective_facts,compact_coverage,extra,1700,check,out/'detective')
    # One citation path: validated directional findings -> hypothesis source references.
    # Keep the original response, and do not invent evidence or flip a model verdict.
    result['detective_model_output']=copy.deepcopy(decision)
    reasons=[]
    levels=('none','limited','moderate','strong')
    for name,direction_name in [('fraud','fraud_supporting'),('benign','legitimate_supporting')]:
        h=decision['hypotheses'][name]
        refs=list(dict.fromkeys(ref for finding in decision['findings'] if finding['direction']==direction_name for ref in finding['evidence_refs']))
        h['refs']=refs
        h['source_records']=list(dict.fromkeys(r for alias in refs for r in facts[alias]['sources']))
        if h['support']!='none' and not h['source_records']:
            reasons.append(name+' hypothesis support not substantiated by cited directional findings')
        if h['support']=='none' and h['source_records']:
            reasons.append(name+' hypothesis support conflicts with directional findings')
    for f in decision['findings']:f['source_records']=list(dict.fromkeys(r for alias in f['evidence_refs'] for r in facts[alias]['sources']))
    f,b=(levels.index(decision['hypotheses'][x]['support']) for x in ('fraud','benign'))
    proposed=decision['decision'];direction='fraud_supporting' if proposed=='fraudulent' else 'legitimate_supporting'
    if (proposed=='fraudulent' and f<=b) or (proposed=='legitimate' and b<=f):reasons.append('Proposed decision conflicts with hypothesis comparison')
    if proposed=='inconclusive' and decision['evidence_sufficiency']=='adequate' and max(f,b)>=2 and f!=b:reasons.append('Abstention despite unequal moderate/strong support; analyst review needed')
    consistency_issues=list(reasons)
    result['assessment_consistency_issues']=consistency_issues
    result['evidence_direction']='undifferentiated' if consistency_issues else 'fraud_supporting' if f>b and f>=2 else 'legitimate_supporting' if b>f and b>=2 else 'undifferentiated'
    if consistency_issues:
        # Preserve Qwen's actual opinion in detective_model_output, but do not present an inconsistent decision as validated.
        decision['decision']='inconclusive';decision['confidence']='low';decision['reasoning']='Assessment requires human review because model support and cited findings are inconsistent. Original model response is preserved separately.'
        proposed='inconclusive'
    # Other evidence and human review controls remain unchanged.
    if pending:reasons.append('required evidence checks missing')
    if stop=='step_cap':reasons.append('investigation step cap reached')
    if any(c['possibly_limited'] for c in coverage):reasons.append('one or more retrieved row sets reached limit')
    if proposed=='inconclusive' or decision['confidence']=='low':reasons.append('inconclusive or low confidence')
    if proposed!='inconclusive' and not any(f['direction']==direction for f in decision['findings']):reasons.append('no directional finding for proposed decision')
    if decision.get('material_questions',decision['unresolved_questions']):reasons.append('material unresolved questions remain')
    if decision['evidence_sufficiency']!='adequate':reasons.append('Detective evidence sufficiency limited or insufficient')
    if scoring['coverage_issues']:reasons.append('historical evidence scope or coverage incomplete')
    if result.get('detective_omitted_fact_ids'):reasons.append('some facts omitted from Detective context; full audit retained')
    disposition='human_review' if reasons else proposed
    result.update({'status':'completed_with_human_review' if reasons else 'completed','case_disposition':disposition,'needs_human_review':bool(reasons),'detective_decision':decision,'review_reasons':reasons,'automated_classification':None if reasons else proposed,'provisional_classification':proposed if proposed!='inconclusive' else None})
    ledger.append_trace('assessment',decision=decision,disposition=disposition,review_reasons=reasons)
    result.pop('failed_stage',None)
    return result

def run_faa_v42(alert_id,model_client,max_steps=18,output_root='/kaggle/working/cyfinx_faa_v42_rc2',planner=None):
    """Run one alert. Optional planner callback receives state/options, returns check ID (not wired to XGBoost yet)."""
    if not isinstance(max_steps,int) or not 1<=max_steps<=30:raise ValueError('max_steps must be 1..30')
    start=perf_counter();run_id=uuid4().hex[:12];out=Path(output_root)/run_id;out.mkdir(parents=True)
    ledger=EvidenceLedger(out/'evidence_ledger.jsonl',out/'investigation_trace.jsonl')
    first=len(getattr(model_client,'call_metrics',[]));steps=[];facts={};coverage=[];case={};state={};stage='intake'
    result={'version':VERSION,'run_id':run_id,'alert_id':alert_id,'steps':steps,'status':'technical_failure','case_disposition':'human_review','needs_human_review':True,'detective_decision':None,'retrieval_llm_calls':0}
    def persist():_save(out/'investigation_result.json',result)
    def resolve_proposal(requested,opts,pending,step_number,source):
        chosen,reason=resolve_next_check(requested,opts,pending,a['Alert_type'])
        if reason:
            event={'step_number':step_number,'source':source,'requested':requested,'selected':chosen,'reason':reason,'eligible_checks':list(opts)}
            result.setdefault('planning_overrides',[]).append(event)
            ledger.append_trace('planning_override',**event)
            print(f'Planning recovery: {requested!r} -> {chosen} ({reason})',flush=True)
        return chosen
    try:
        loader=FraudAnalystAssistant(model_client=model_client);schemas=loader._load_schemas();a,tx=loader._load_case(alert_id)
        cutoff=require_cutoff(a['Alert_timestamp']);t=normalize_timestamp(tx.get('Timestamp'))
        if t is None or t>cutoff:raise ValueError('Linked transaction is outside alert boundary')
        if a['Alert_type'] not in REQUIRED:raise ValueError('Unsupported alert type')
        # Exclude alert/case status from reasoning; no labels or complaint outcome used.
        a={k:v for k,v in a.items() if k!='Alert_status'};case={'alert':a,'transaction':tx};case['case_time_anchor']=_case_time_anchor(case)
        result['case_context']=case;result['schema_registry']=loader.schema_registry_info
        ledger.register_case_snapshot(a,tx,alert_cutoff=a['Alert_timestamp']);ledger.append_trace('intake',alert_id=alert_id)
        mandatory=set(REQUIRED[a['Alert_type']]);next_check=None;stop='step_cap';last=None
        for i in range(1,max_steps+1):
            opts,unavailable=available_checks(case,schemas,steps);done={s['check_id'] for s in steps};pending=mandatory-done
            opts=eligible_checks(opts,pending) if pending else opts
            if not opts:stop='catalogue_exhausted';break
            stage='planning';descriptions={k:v['description'] for k,v in opts.items()}
            if planner is not None:
                next_check=planner(copy.deepcopy({'case':case,'steps':steps,'facts':facts,'pending_required':sorted(pending)}),copy.deepcopy(descriptions))
            elif next_check not in opts:
                def check(v):
                    if not isinstance(v,dict) or not isinstance(v.get('next_check'),str) or not v['next_check'].strip():raise ValueError('next_check must be a nonempty string')
                p=_call(model_client,'FAA Planning',COMMON+' Select one useful check using ONLY these exact IDs: '+_json(list(opts))+'. JSON {"next_check":"available ID"}.',case,facts,coverage,{'available':descriptions,'pending_required':sorted(pending)},200,check,out/f'step_{i}'/'planning');next_check=resolve_proposal(p['next_check'],opts,pending,i,'initial_planning')
            if next_check not in opts:raise ValueError('Planner returned unavailable check')
            entry=opts[next_check];q=entry['query'];table=q['table'];req={'queries':[q]};stage='retrieval'
            signature=lambda query:_json({k:v for k,v in query.items() if k!='name'})
            if any(signature(s['query'])==signature(q) for s in steps):raise ValueError('Duplicate query target blocked')
            print(f'Step {i}: {next_check}',flush=True)
            ledger.append_trace('planning',step_number=i,check_id=next_check,request=req)
            gathered=tool.execute_retrieval_request(req,out/f'step_{i}',allowed_tables=[table],allowed_columns={table:q['columns']},evidence_cutoff=a['Alert_timestamp'],case_time_anchor=case['case_time_anchor'])
            ev=gathered['evidence_results'];logs=gathered['retrieval_execution_log']
            valid=validate_temporal_scope(retrieval_request=gathered['retrieval_request'],evidence_results=ev,execution_log=logs,selected_lead='',alert_timestamp=a['Alert_timestamp'],case_time_anchor=case['case_time_anchor'],case_customer_id=a['Customer_ID'],case_transaction_id=tx['Transaction_ID'],allow_cross_account=next_check=='linked_transactions',canonical_action_id=entry['action_id'])
            if not valid['valid']:raise ValueError('Temporal/attribution validation: '+str(valid['issues']))
            # Independently confirm selected identifier scope and source primary keys.
            for payload in ev.values():
                rows=payload['rows'];allowed=q['filters'][0]['value'];allowed=allowed if isinstance(allowed,list) else [allowed];col=q['filters'][0]['column']
                if any(str(r.get(col)) not in allowed for r in rows):raise ValueError('Scope violation')
                if len(rows)!=len(payload['source_record_ids']):raise ValueError('Source ID mismatch')
            step={'step_number':i,'check_id':next_check,'action_id':entry['action_id'],'query':q,'retrieval_request':gathered['retrieval_request'],'evidence':ev,'temporal_validation':valid,'execution_log':logs};steps.append(step)
            ledger.register_raw_records(ev,step_number=i,alert_cutoff=a['Alert_timestamp'],retrieval_request=gathered['retrieval_request'],execution_log=logs)
            ledger.append_trace('retrieval',step_number=i,validation=valid,execution_log=logs)
            facts,coverage=facts_for(steps);_save(out/'facts_and_sources.json',facts);persist()
            opts,unavailable=available_checks(case,schemas,steps);done={s['check_id'] for s in steps};pending=mandatory-done
            opts=eligible_checks(opts,pending) if pending else opts
            stage='analysis';descriptions={k:v['description'] for k,v in opts.items()}
            if not opts:
                stop='catalogue_exhausted';break
            if i==max_steps:stop='step_cap';break
            # Analysis and next action share one call; latest state replaces stale questions.
            def check(v):
                if not isinstance(v,dict) or not isinstance(v.get('assessment'),str) or not isinstance(v.get('open_questions'),list) or any(not isinstance(x,str) for x in v['open_questions']):raise ValueError('Invalid analysis fields')
                if v.get('decision') not in ('continue','stop'):raise ValueError('Invalid investigation decision')
                if v['decision']=='continue' and (not isinstance(v.get('next_check'),str) or not v['next_check'].strip()):raise ValueError('CONTINUE requires a nonempty next_check string')
                if v['decision']=='stop' and v.get('next_check') is not None:raise ValueError('STOP requires null next_check')
            contract=COMMON+' Analyze collective facts, list only currently unresolved questions, then choose next check. For CONTINUE, choose ONLY from these exact available IDs: '+_json(list(opts))+'. Never select an unavailable check; choose an available prerequisite instead. Stop only when additional evidence would not materially change assessment and required available checks are done. JSON {"assessment":"max 60 words","open_questions":["max 3 questions"],"decision":"continue or stop","next_check":"available ID or null"}.'
            last=_call(model_client,'FAA Analysis and Planning',contract,case,facts,coverage,{'available':descriptions,'pending_required':sorted(pending),'unavailable':unavailable},600,check,out/f'step_{i}'/'analysis')
            step['analysis']=last;state=last;ledger.append_trace('analysis',step_number=i,analysis=last);persist()
            if last['decision']=='stop':
                # Required checks that are currently available cannot be bypassed; deterministic recovery is logged.
                required_choice,required_reason=resolve_next_check(None,opts,pending,a['Alert_type'])
                if pending and required_reason != 'available catalogue fallback':
                    next_check=required_choice;ledger.append_trace('coverage_override',next_check=next_check,reason=required_reason)
                else:stop='model_stop';break
            else:next_check=resolve_proposal(last['next_check'],opts,pending,i,'analysis_next_check')
        done={s['check_id'] for s in steps};pending=sorted(mandatory-done);opts,unavailable=available_checks(case,schemas,steps)
        result.update({'stop_reason':stop,'missing_required_checks':pending,'available_remaining_checks':list(opts),'unavailable_checks':unavailable,'coverage':coverage,'facts':facts,'latest_analysis':state})
        ledger.append_trace('evidence_collection_stop',reason=stop,missing_required=pending)
        stage='historical_behavior'
        _assess_v42(result,case,steps,facts,coverage,stop,pending,unavailable,model_client,out,ledger,persist)
    except Exception as e:
        result.update({'status':'technical_failure','failed_stage':result.get('failed_stage',stage),'human_review_reason':str(e),'case_disposition':'human_review','needs_human_review':True,'automated_classification':None});ledger.append_trace('technical_failure',stage_name=stage,error=str(e))
    finally:
        result['wall_seconds']=round(perf_counter()-start,3);result['model_calls']=list(getattr(model_client,'call_metrics',[]))[first:];result.update(ledger.paths());persist()
        # Always retain a readable report, including technical failures and abstentions.
        d=result.get('detective_decision') or {}; lines=[f'# CyFinX investigation {alert_id}',f'Status: {result["status"]}',f'Disposition: {result["case_disposition"]}',f'Stop: {result.get("stop_reason")}',f'Proposed decision: {d.get("decision")}',f'Confidence: {d.get("confidence")}',d.get('reasoning',''),str(result.get('human_review_reason','')),'## Findings']
        for f in d.get('findings',[]):lines.append(f"* {f['direction']}: {f['finding']} | {', '.join(f['evidence_refs'])}")
        lines+=['## Experimental risk assessment',_json(result.get('risk_assessment',{}))]+['## Evidence coverage']+[f"* {c['check']}: {c['count']} records; {c['status']}; possibly limited={c['possibly_limited']}" for c in coverage]+['## Open questions and limitations']+d.get('unresolved_questions',[])+d.get('limitations',[])+result.get('review_reasons',[])+['Full verified source records, prompts and facts are in the run directory.']
        (out/'investigation_report.md').write_text('\n'.join(lines),encoding='utf-8')
        print('Status:',result['status'],'| disposition:',result['case_disposition'],'| runtime:',result['wall_seconds'],'s');print('Saved:',out)
    return result


def reassess_faa_v42(previous_result,model_client,output_root='/kaggle/working/cyfinx_faa_v42_rc2'):
    """Development-only reassessment of previously completed RC2 evidence.
    Runs new historical queries and Detective, not the original planning loop.
    Preserves prior result. Does not count as an independent end-to-end run.
    """
    if previous_result.get('status') not in ('completed','completed_with_human_review'):
        raise ValueError('Reassessment requires completed RC2 investigation evidence')
    start=perf_counter();run_id=uuid4().hex[:12];out=Path(output_root)/run_id;out.mkdir(parents=True)
    ledger=EvidenceLedger(out/'evidence_ledger.jsonl',out/'investigation_trace.jsonl')
    case=copy.deepcopy(previous_result['case_context']);steps=copy.deepcopy(previous_result['steps']);cutoff=require_cutoff(case['alert']['Alert_timestamp'])
    # Confirm case snapshot against live verified database and check every saved row's source and scope.
    loader=FraudAnalystAssistant(model_client=model_client);loader._load_schemas();a,tx=loader._load_case(case['alert']['Alert_ID'])
    if a['Customer_ID']!=case['alert']['Customer_ID'] or require_cutoff(a['Alert_timestamp'])!=cutoff or tx['Transaction_ID']!=case['transaction']['Transaction_ID']:
        raise ValueError('Saved case snapshot does not match operational database')
    for step in steps:
        if not (step.get('temporal_validation') or {}).get('valid'):raise ValueError('Previously unverified evidence cannot be reused')
        q=step['query'];col=q['filters'][0]['column'];vals=q['filters'][0]['value'];vals=vals if isinstance(vals,list) else [vals]
        for payload in step['evidence'].values():
            table=payload['table'];pk=TABLE_PRIMARY_KEYS[table];stamp=BOUNDARY_COLUMNS[table]
            if table!=q['table'] or len(payload['source_record_ids'])!=len(payload['rows']):raise ValueError('Saved source mismatch')
            for row,ref in zip(payload['rows'],payload['source_record_ids']):
                t=normalize_timestamp(row[stamp])
                if t is None or t>cutoff or str(row[col]) not in vals or str(row[pk])!=str(ref):raise ValueError('Saved row scope or time mismatch')
        ledger.register_raw_records(step['evidence'],step_number=step['step_number'],alert_cutoff=case['alert']['Alert_timestamp'],retrieval_request=step['retrieval_request'],execution_log=step['execution_log'])
    ledger.register_case_snapshot(case['alert'],case['transaction'],alert_cutoff=case['alert']['Alert_timestamp'])
    facts,coverage=facts_for(steps);pending=sorted(set(REQUIRED[case['alert']['Alert_type']])-{s['check_id'] for s in steps})
    result={'version':VERSION,'run_id':run_id,'alert_id':case['alert']['Alert_ID'],'case_context':case,'steps':steps,'status':'technical_failure','case_disposition':'human_review','needs_human_review':True,'detective_decision':None,'mode':'historical_reassessment','original_run_id':previous_result.get('run_id'),'original_status':previous_result.get('status'),'missing_required_checks':pending,'stop_reason':previous_result.get('stop_reason'),'retrieval_llm_calls':0}
    def persist():_save(out/'investigation_result.json',result)
    first=len(getattr(model_client,'call_metrics',[]))
    try:
        _assess_v42(result,case,steps,facts,coverage,result['stop_reason'],pending,previous_result.get('unavailable_checks',{}),model_client,out,ledger,persist)
        # A recovered review is never an automated final disposition, even if the new hypothesis is directional.
        result['reassessment_candidate_disposition']=result['case_disposition'];result['case_disposition']='human_review';result['needs_human_review']=True;result['automated_classification']=None;result['status']='completed_with_human_review';result.setdefault('review_reasons',[]).append('development reassessment of previously investigated evidence')
    except Exception as e:
        result.update({'status':'technical_failure','human_review_reason':str(e),'automated_classification':None})
        ledger.append_trace('technical_failure',stage_name=result.get('failed_stage'),error=str(e))
    finally:
        result['wall_seconds']=round(perf_counter()-start,3);result['model_calls']=list(getattr(model_client,'call_metrics',[]))[first:];result.update(ledger.paths());persist()
    d=result.get('detective_decision') or {}
    (out/'investigation_report.md').write_text('# CyFinX development reassessment\nOriginal run: '+str(result.get('original_run_id'))+'\nDisposition: '+str(result['case_disposition'])+'\n'+json.dumps(d,indent=2,default=str)+'\nFull facts, coverage and historical source records are retained in this directory.',encoding='utf-8')
    print('Status:',result['status'],'| disposition:',result['case_disposition'],'| runtime:',result['wall_seconds'],'s');print('Saved:',out)
    return result


def print_faa_v42_summary(result):
    d=result.get('detective_decision') or {};risk=result.get('risk_assessment') or {}
    print('Status:',result.get('status'),'| mode:',result.get('mode','full investigation'))
    print('Risk score:',risk.get('score'),'| band:',risk.get('band'))
    print('Proposed decision:',d.get('decision'),'| confidence:',d.get('confidence'))
    print('Reasoning:',d.get('reasoning'))
    print('Evidence direction:',result.get('evidence_direction'),'| sufficiency:',d.get('evidence_sufficiency'))
    for name,h in d.get('hypotheses',{}).items():print(name,'support:',h.get('support'),'|',h.get('reason'))
    print('Disposition:',result.get('case_disposition'),'| runtime:',result.get('wall_seconds'))
    print('Missing checks:',result.get('missing_required_checks'),'| review reasons:',result.get('review_reasons'))
    if result.get('human_review_reason'):print('Error:',result['human_review_reason'])
    print('Risk indicators:')
    for f in risk.get('risk_factors',[]):print(f['group'],f['points'],f['reason'])
    print('Mitigating indicators:')
    for f in risk.get('mitigating_factors',[]):print(f['group'],f['points'],f['reason'])
    print('Material questions:',d.get('material_questions',d.get('unresolved_questions')))

def resume_detective_v42(previous_result,model_client,output_root='/kaggle/working/cyfinx_faa_v42_rc2'):
    """Retry only the failed Detective using the already saved v4.2 evidence.
    No database access or investigation replay. Original run remains unchanged.
    This is a development reassessment, never an automated closure.
    """
    import shutil
    if previous_result.get('failed_stage')!='detective' or previous_result.get('status')!='technical_failure':
        raise ValueError('Expected a saved v4.2 Detective-stage technical failure')
    source=Path(previous_result['historical_evidence_file']).parent
    saved=json.loads((source/'investigation_result.json').read_text())
    if saved.get('run_id')!=previous_result.get('run_id') or saved.get('failed_stage')!='detective' or saved.get('status')!='technical_failure':raise ValueError('Saved run mismatch')
    # Reopen saved evidence and verify ledger integrity before reusing it.
    facts=json.loads((source/'facts_and_sources.json').read_text());history=json.loads((source/'historical_evidence.json').read_text())
    if facts!=saved['facts'] or history['risk_assessment']!=saved['risk_assessment'] or any(facts.get(k)!=v for k,v in history['facts'].items()):raise ValueError('Saved facts or scoring mismatch')
    source_ledger=source/'evidence_ledger.jsonl';source_trace=source/'investigation_trace.jsonl'
    if not source_ledger.is_file() or not source_trace.is_file():raise ValueError('Missing original audit files')
    EvidenceLedger(source_ledger,source_trace)
    digest=hashlib.sha256((source/'historical_evidence.json').read_bytes()).hexdigest()
    snapshots=[x for x in map(json.loads,source_ledger.read_text().splitlines()) if x.get('record_type')=='historical_query_snapshot']
    if not snapshots or any(x.get('audit_sha256')!=digest for x in snapshots):raise ValueError('Historical audit digest mismatch')
    run_id=uuid4().hex[:12];out=Path(output_root)/run_id;out.mkdir(parents=True)
    for name in ('historical_evidence.json','facts_and_sources.json','rga_evidence_report.json','evidence_ledger.jsonl','investigation_trace.jsonl'):
        shutil.copy2(source/name,out/name)
    shutil.copy2(source/'investigation_result.json',out/'previous_result.json')
    if (source/'detective').exists():shutil.copytree(source/'detective',out/'previous_detective')
    ledger=EvidenceLedger(out/'evidence_ledger.jsonl',out/'investigation_trace.jsonl')
    result=copy.deepcopy(saved)
    for k in ('human_review_reason','review_reasons','detective_decision','automated_classification','provisional_classification','evidence_direction','assessment_consistency_issues','detective_model_output'):result.pop(k,None)
    result.update(version=VERSION,run_id=run_id,mode='detective_only_reassessment',previous_run_id=saved['run_id'],previous_run_path=str(source),historical_evidence_file=str(out/'historical_evidence.json'),detective_decision=None,automated_classification=None,case_disposition='human_review',needs_human_review=True)
    def persist():_save(out/'investigation_result.json',result)
    start=perf_counter();first=len(getattr(model_client,'call_metrics',[]));ledger.append_trace('detective_retry',previous_run_id=saved['run_id'],database_queries=0)
    try:
        _finish_assess_v42(result,saved['case_context'],facts,saved['coverage'],saved['stop_reason'],saved['missing_required_checks'],saved.get('unavailable_checks',{}),model_client,out,ledger,history['facts'],saved['risk_assessment'])
        result['reassessment_candidate_disposition']=result['case_disposition'];result.update(status='completed_with_human_review',case_disposition='human_review',needs_human_review=True,automated_classification=None)
        result.setdefault('review_reasons',[]).append('development reassessment of saved evidence')
    except Exception as e:
        result.update(status='technical_failure',human_review_reason=str(e),automated_classification=None)
        ledger.append_trace('technical_failure',stage_name='detective',error=str(e))
    finally:
        result['wall_seconds']=round(perf_counter()-start,3);result['model_calls']=list(getattr(model_client,'call_metrics',[]))[first:];result.update(ledger.paths());persist()
        (out/'investigation_report.md').write_text('# CyFinX Detective reassessment\nOriginal failed run: '+saved['run_id']+'\nDisposition: '+result['case_disposition']+'\n'+json.dumps(result.get('detective_decision'),indent=2,default=str)+'\nFull evidence and earlier rejected responses retained.',encoding='utf-8')
    print('Saved:',out);return result

print('CyFinX FAA v4.2 RC2 ready. Single citation contract and Detective-only recovery enabled.')
