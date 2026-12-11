#!/usr/bin/env python3
import copy, json, socket, subprocess, time, urllib.request
PY='/mnt/ssd/Strata/terminal/.venv/bin/python'; SERVER='/mnt/ssd/Strata/terminal/serve/server.py'
CFG='/mnt/ssd/Strata-data/strata-qwen4-35b.json'; SYS=open('/tmp/ab-long-system.txt').read()
BASE=json.load(open(CFG)); TOOLS=[{'type':'function','function':{'name':'get_weather','description':'Get weather','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}]
def cfg(chunk):
    d=copy.deepcopy(BASE); d['args'][d['args'].index('--prefill')+1]=str(chunk); return d
def free():
    s=socket.socket()
    try: s.bind(('127.0.0.1',8087)); return True
    except OSError: return False
    finally: s.close()
def start(chunk,phase):
    json.dump(cfg(chunk),open(CFG,'w'),indent=2); open(CFG,'a').write('\n')
    log=open('/tmp/pref-%s-server.log'%phase,'w')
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
def ask(reason_off):
    p={'model':'qwen4-35b-a3b','messages':[{'role':'system','content':SYS},{'role':'user','content':'What is the weather in Paris? Use the get_weather tool.'}],'tools':TOOLS,'max_tokens':64,'temperature':0}
    if reason_off: p['reasoning_effort']='off'
    req=urllib.request.Request('http://127.0.0.1:8087/v1/chat/completions',data=json.dumps(p).encode(),headers={'Content-Type':'application/json'})
    t=time.time()
    with urllib.request.urlopen(req,timeout=600) as r: d=json.load(r)
    return {'wall':round(time.time()-t,3),'timings':d.get('timings'),'usage':d.get('usage')}
def main():
    p=None; out={}
    try:
        stop(p)
        for phase,chunk in [('A1',4096),('B1',8192),('B2',8192),('A2',4096)]:
            p=start(chunk,phase)
            cold=ask(True); warm=ask(True); out[phase]={'chunk':chunk,'cold':cold,'warm':warm}
            print(phase,chunk,'cold prompt_ms=%.0f wall=%.2f'%(cold['timings']['prompt_ms'],cold['wall']),
                  'warm prompt_ms=%.0f gen=%.1f'%(warm['timings']['prompt_ms'],warm['timings']['predicted_per_second']),flush=True)
            stop(p); p=None
    finally:
        stop(p); json.dump(cfg(8192),open(CFG,'w'),indent=2); open(CFG,'a').write('\n')
    json.dump(out,open('/tmp/tune-prefill-confirm.json','w'),indent=2)
    print('DONE')
if __name__=='__main__': main()
