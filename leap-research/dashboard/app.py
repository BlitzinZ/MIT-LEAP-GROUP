"""Local Ollama transcript-grounded math dashboard. Run from any directory."""
import argparse, json, os, re, threading, time, hashlib, urllib.request, urllib.error
from pathlib import Path
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE/'templates'))
PROJECT = Path(os.environ.get('UROP_PROJECT', BASE.parent)).expanduser().resolve()
TRANSCRIPTS = Path(os.environ.get('UROP_TRANSCRIPTS', PROJECT/'data'/'transcripts')).expanduser().resolve()
OUT = PROJECT/'outputs'/'vision'
CACHE = PROJECT/'outputs'/'accuracy_cache.json'
OLLAMA = os.environ.get('OLLAMA_URL','http://localhost:11434').rstrip('/')
JUDGE = os.environ.get('OLLAMA_JUDGE','gemma4:e2b')
lock = threading.Lock()
state = {'records': {}, 'errors': {}, 'active': None, 'last_scan': None}


def load_cache():
    if CACHE.exists():
        try:
            payload=json.loads(CACHE.read_text()); state['records']=payload.get('records',{}); state['errors']=payload.get('errors',{})
        except Exception: pass


def save_cache():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    temp=CACHE.with_suffix('.tmp')
    temp.write_text(json.dumps({'records':state['records'],'errors':state['errors']},indent=2))
    temp.replace(CACHE)


def transcript_text(path):
    raw=path.read_text(encoding='utf-8-sig',errors='replace')
    lines=[]
    for line in raw.splitlines():
        line=line.strip()
        if not line or re.fullmatch(r'\d+',line) or '-->' in line or re.fullmatch(r'\[.*?\]',line): continue
        if not lines or lines[-1]!=line: lines.append(line)
    return ' '.join(lines)


def transcript_for(lecture):
    options=[TRANSCRIPTS/f'{lecture}-en.srt',TRANSCRIPTS/f'{lecture}.srt']
    return next((p for p in options if p.exists()),None)


def find_pages():
    pages=[]
    if not OUT.is_dir(): return pages
    for p in sorted(OUT.glob('*/transcriptions/*_transcription.md')):
        match=re.fullmatch(r'(.+?)_bn_page_(\d+)_transcription\.md',p.name)
        if not match: continue
        lecture,page=match.group(1),int(match.group(2))
        if transcript_for(lecture) is None: continue
        pages.append({'model':p.parent.parent.name,'lecture':lecture,'page':page,'file':p})
    return pages


def key(p): return f"{p['model']}|{p['lecture']}|{p['page']}"


def signature(p):
    tr=transcript_for(p['lecture'])
    a=p['file'].stat(); b=tr.stat()
    return hashlib.sha256(f'{a.st_size}/{a.st_mtime_ns}/{b.st_size}/{b.st_mtime_ns}/{JUDGE}/v4_schema'.encode()).hexdigest()[:20]


# Require an explicit schema for the judge rather than unconstrained JSON mode.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "status": {"type": "string", "enum": ["supported", "contradicted", "unverifiable"]},
                    "evidence": {"type": "string"},
                },
                "required": ["claim", "status", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def ollama_score(page):
    ref=transcript_text(transcript_for(page['lecture']))
    prediction=page['file'].read_text(encoding='utf-8',errors='replace')
    # Sending full transcripts is expensive; truncate safely and disclose in record.
    ref_limit=33000; pred_limit=14000
    truncated=len(ref)>ref_limit or len(prediction)>pred_limit
    prompt='''You are an exacting mathematical transcription agreement evaluator. The LECTURE CAPTIONS are the ONLY GROUND TRUTH as instructed by the researcher. Evaluate the math stated in the MODEL PAGE OUTPUT against the captions for the same lecture. Captions do NOT have page breaks: do not assume every caption claim belongs on this page.
Extract up to 30 DISTINCT substantive mathematical claims from MODEL PAGE OUTPUT; deduplicate repeats. For each claim, assign status:
"supported" only if the captions unambiguously state the same mathematical value/relation (verbal phrasing counts),
"contradicted" only if the captions explicitly state an incompatible mathematical value/relation,
"unverifiable" if the captions do not state enough to establish support or contradiction. Never infer that a claim is wrong merely because it is absent from captions. Do not invent caption evidence. For factual claims like physical equations, check symbols, constants, signs and fractions. Repeated identical model errors count once. Ignore non-math prose. Use terse evidence snippets quoted from captions where available.
Respond with a JSON object ONLY: {"claims":[{"claim":"...","status":"supported|contradicted|unverifiable","evidence":"short quote from captions or empty"}]}.
LECTURE CAPTIONS:\n'''+ref[:ref_limit]+'\nMODEL PAGE OUTPUT:\n'+prediction[:pred_limit]
    req=urllib.request.Request(OLLAMA+'/api/chat',data=json.dumps({'model':JUDGE,'messages':[{'role':'user','content':prompt}],'stream':False,'format':JUDGE_SCHEMA,'options':{'temperature':0}}).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=240) as response: data=json.load(response)
    except urllib.error.URLError as exc:
        raise RuntimeError(f'Ollama unavailable: {exc}') from exc
    raw=data.get('message',{}).get('content','')
    try: parsed=json.loads(raw)
    except json.JSONDecodeError as exc: raise RuntimeError('Judge did not return valid JSON') from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get('claims'), list):
        raise RuntimeError('Judge response did not match expected schema')
    claims=[]
    for c in parsed['claims']:
        if not isinstance(c,dict) or c.get('status') not in ('supported','contradicted','unverifiable'): continue
        claims.append({'claim':str(c.get('claim',''))[:350],'status':c['status'],'evidence':str(c.get('evidence',''))[:400]})
    supported=sum(c['status']=='supported' for c in claims)
    contradicted=sum(c['status']=='contradicted' for c in claims)
    unverified=sum(c['status']=='unverifiable' for c in claims)
    checked=supported+contradicted
    return {'model':page['model'],'lecture':page['lecture'],'page':page['page'],'supported':supported,'contradicted':contradicted,'unverifiable':unverified,'checked':checked,'score':round(100*supported/checked,1) if checked else None,'claims':claims,'truncated':truncated,'updated':time.strftime('%Y-%m-%d %H:%M:%S'),'signature':signature(page)}


def worker():
    with lock:
        state['active']='Scanning results'
    try:
        for p in find_pages():
            k=key(p)
            if state['records'].get(k,{}).get('signature')==signature(p): continue
            with lock: state['active']=f"{p['model']} · {p['lecture']} · page {p['page']}"
            try:
                result=ollama_score(p)
                with lock:
                    state['records'][k]=result; state['errors'].pop(k,None);save_cache()
            except Exception as exc:
                with lock:
                    state['errors'][k]=str(exc); save_cache()
                # Don't loop constantly on unavailable judge.
                if 'Ollama unavailable' in str(exc): break
    finally:
        with lock: state['active']=None;state['last_scan']=time.strftime('%Y-%m-%d %H:%M:%S')


def start_worker():
    with lock:
        if state['active'] is not None: return False
        state['active']='Queued'
    threading.Thread(target=worker,daemon=True).start()
    return True

@app.get('/')
def index(): return render_template('index.html')

@app.get('/api/status')
def status():
    pages=find_pages(); current={key(p):p for p in pages}
    records=[]
    for k,p in current.items():
        rec=state['records'].get(k)
        stale=rec is None or rec.get('signature')!=signature(p)
        records.append(dict((rec or {}),model=p['model'],lecture=p['lecture'],page=p['page'],stale=stale,error=state['errors'].get(k)))
    groups={}
    for r in records:
        g=groups.setdefault(r['model'],{'model':r['model'],'supported':0,'contradicted':0,'unverifiable':0,'pages':0,'evaluated':0})
        g['pages']+=1
        if not r['stale']:
            g['evaluated']+=1
            for field in ('supported','contradicted','unverifiable'):g[field]+=r.get(field,0)
    for g in groups.values():
        denom=g['supported']+g['contradicted']
        g['score']=round(100*g['supported']/denom,1) if denom else None
    return jsonify({'models':sorted(groups.values(),key=lambda x:x['model']),'pages':records,'active':state['active'],'last_scan':state['last_scan'],'judge':JUDGE,'project':str(PROJECT),'transcripts':str(TRANSCRIPTS)})

@app.post('/api/evaluate')
def evaluate(): return jsonify({'started':start_worker()})

def watcher():
    # Check outputs for new or changed runs every 15 seconds, without rescoring unchanged files.
    while True:
        time.sleep(15)
        if any(state['records'].get(key(p),{}).get('signature')!=signature(p) for p in find_pages()): start_worker()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',default=str(PROJECT),help='Path to learner_urop project directory')
    parser.add_argument('--transcripts',default=str(TRANSCRIPTS),help='Path to unzipped .srt transcript directory')
    parser.add_argument('--judge',default=JUDGE,help='Installed Ollama model used for evaluation')
    parser.add_argument('--port',type=int,default=5050)
    args=parser.parse_args()
    PROJECT=Path(args.project).expanduser().resolve(); TRANSCRIPTS=Path(args.transcripts).expanduser().resolve(); OUT=PROJECT/'outputs'/'vision'; JUDGE=args.judge
    CACHE=PROJECT/'outputs'/'accuracy_cache.json'
    load_cache();threading.Thread(target=watcher,daemon=True).start()
    start_worker()
    print(f'Open http://127.0.0.1:{args.port} | project={PROJECT} | transcripts={TRANSCRIPTS} | judge={JUDGE}',flush=True)
    app.run(host='127.0.0.1',port=args.port,threaded=True,use_reloader=False)
