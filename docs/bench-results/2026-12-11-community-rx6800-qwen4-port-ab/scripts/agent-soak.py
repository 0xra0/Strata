#!/usr/bin/env python3
import copy, json, socket, subprocess, time, urllib.request
PY='/mnt/ssd/Strata/terminal/.venv/bin/python'; SERVER='/mnt/ssd/Strata/terminal/serve/server.py'
CFG='/mnt/ssd/Strata-data/strata-qwen4-35b.json'; SYS=open('/tmp/ab-agent-system.txt').read()
A='/tmp/ab-old-src/build-q4lite/strata'; B='/mnt/ssd/Strata/engine/strata'; BASE=json.load(open(CFG))
TOOLS=[
 {'type':'function','function':{'name':'read_doc','description':'Read a file from the Strata repository','parameters':{'type':'object','properties':{'path':{'type':'string'}},'required':['path']}}},
 {'type':'function','function':{'name':'search_docs','description':'Search project documentation for a phrase','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query']}}}]
TASKS=[
 ('read', 'Use the read_doc tool to open AGENTS.md. Call the tool now.', 'AGENTS.md contains the build and install instructions.'),
 ('search','Use the search_docs tool to find STRATA_ADAPT_FETCH. Call the tool now.', 'STRATA_ADAPT_FETCH is documented in docs/DETAILS.md.'),
 ('read2','Use the read_doc tool to open docs/DETAILS.md. Call the tool now.', 'docs/DETAILS.md has the engine settings and measured numbers.'),
]
def free():
    s=socket.socket()
    try: s.bind(('127.0.0.1',8087)); return True
    except OSError: return False
    finally: s.close()
def set_exe(exe):
    d=copy.deepcopy(BASE); d['exe']=exe
    json.dump(d,open(CFG,'w'),indent=2); open(CFG,'a').write('\n')
def start(exe,phase):
    set_exe(exe); log=open('/tmp/soak-%s-server.log'%phase,'w')
    p=subprocess.Popen([PY,SERVER,'--engine','strata','--config',CFG,'--port','8087'],cwd='/mnt/ssd/Strata/terminal',stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    end=time.time()+600
    while time.time()<end:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8087/health',timeout=3) as r:
                if json.load(r).get('loaded'): return p
        except Exception: pass
        time.sleep(10)
    raise RuntimeError('not ready '+phase)
def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try: p.wait(timeout=120)
        except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=30)
    end=time.time()+120
    while time.time()<end and not free(): time.sleep(5)
    if not free(): raise RuntimeError('port busy')
def post(messages):
    p={'model':'qwen4-35b-a3b','messages':[{'role':'system','content':SYS}]+messages,'tools':TOOLS,'max_tokens':96,'temperature':0,'reasoning_effort':'off'}
    req=urllib.request.Request('http://127.0.0.1:8087/v1/chat/completions',data=json.dumps(p).encode(),headers={'Content-Type':'application/json'})
    t=time.time()
    with urllib.request.urlopen(req,timeout=600) as r: d=json.load(r)
    wall=time.time()-t; c=d['choices'][0]
    msg=c.get('message') or {}
    calls=msg.get('tool_calls') or []
    return {'wall':round(wall,3),'timings':d.get('timings'),'usage':d.get('usage'),'finish':c.get('finish_reason'),
            'message':{'role':'assistant','content':msg.get('content'),'tool_calls':calls},
            'tool_names':[x.get('function',{}).get('name') for x in calls],
            'tool_args':[x.get('function',{}).get('arguments') for x in calls]}
def run_phase(phase):
    out=[]
    for rep in (1,2):
        for name,question,result in TASKS:
            messages=[{'role':'user','content':question}]
            t0=time.time(); step1=post(messages)
            calls=step1['message']['tool_calls']
            step1['name']='%s_r%d_task'%(name,rep); step1['rep']=rep; out.append(step1)
            follow=messages+[step1['message']]
            if calls:
                for c in calls:
                    follow.append({'role':'tool','tool_call_id':c.get('id'),'content':result})
            follow.append({'role':'user','content':'Reply with exactly: DONE'})
            step2=post(follow); step2['name']='%s_r%d_follow'%(name,rep); step2['rep']=rep; out.append(step2)
            print('%-14s tools=%-12s task=%5.2fs gen=%5.1f follow=%5.2fs cached=%s/%s' %
                  (step1['name'],','.join(step1['tool_names']) or '-',step1['wall'],
                   (step1['timings'] or {}).get('predicted_per_second',0),step2['wall'],
                   (step2['timings'] or {}).get('cache_n'),(step2['timings'] or {}).get('cache_n',0)+(step2['timings'] or {}).get('prompt_n',0)),flush=True)
    json.dump(out,open('/tmp/soak-%s.json'%phase,'w'),indent=2)
def main():
    p=None
    try:
        stop(p)
        for phase,exe in [('A1',A),('B1',B),('B2',B),('A2',A)]:
            print('\n=== %s %s ==='%(phase,exe),flush=True)
            p=start(exe,phase); run_phase(phase); stop(p); p=None
    finally:
        stop(p); set_exe(B)
    print('DONE',flush=True)
if __name__=='__main__': main()
