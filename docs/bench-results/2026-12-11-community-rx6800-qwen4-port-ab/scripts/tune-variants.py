#!/usr/bin/env python3
import copy, json, socket, subprocess, time, urllib.request

PY = '/mnt/ssd/Strata/terminal/.venv/bin/python'
SERVER = '/mnt/ssd/Strata/terminal/serve/server.py'
CFG = '/mnt/ssd/Strata-data/strata-qwen4-35b.json'
SYS = open('/tmp/ab-long-system.txt').read()
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the current weather for a city',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
BASE = json.load(open(CFG))


def variant(name):
    d = copy.deepcopy(BASE)
    a = d['args']
    if name == 'prefill8192':
        a[a.index('--prefill') + 1] = '8192'
    elif name == 'prefill2048':
        a[a.index('--prefill') + 1] = '2048'
    elif name == 'qsa_pa_v3':
        d['env']['STRATA_QSA_PA_V3'] = '1'
    elif name == 'budget1024':
        d['reasoning_budget_tokens'] = 1024
    elif name == 'spec6':
        a[a.index('--spec') + 1] = '6'
    return d


def port_free():
    s = socket.socket()
    try:
        s.bind(('127.0.0.1', 8087)); return True
    except OSError:
        return False
    finally:
        s.close()


def write_cfg(d):
    with open(CFG, 'w') as f:
        json.dump(d, f, indent=2); f.write('\n')


def start(name):
    write_cfg(variant(name))
    log = open('/tmp/tune-%s-server.log' % name, 'w')
    p = subprocess.Popen([PY, SERVER, '--engine', 'strata', '--config', CFG, '--port', '8087'],
                         cwd='/mnt/ssd/Strata/terminal', stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8087/health', timeout=3) as r:
                if json.load(r).get('loaded'):
                    return p
        except Exception:
            pass
        time.sleep(10)
    raise RuntimeError('not ready: ' + name)


def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(timeout=30)
    deadline = time.time() + 120
    while time.time() < deadline and not port_free():
        time.sleep(5)
    if not port_free():
        raise RuntimeError('port busy')


def ask(case, reasoning_off, max_tokens):
    p = {'model': 'qwen4-35b-a3b', 'messages': [{'role': 'system', 'content': SYS},
         {'role': 'user', 'content': 'What is the weather in Paris? Use the get_weather tool.'}],
         'tools': TOOLS, 'max_tokens': max_tokens, 'temperature': 0}
    if reasoning_off:
        p['reasoning_effort'] = 'off'
    req = urllib.request.Request('http://127.0.0.1:8087/v1/chat/completions',
                                 data=json.dumps(p).encode(), headers={'Content-Type': 'application/json'})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    wall = time.time() - t
    c = d['choices'][0]
    return {'case': case, 'wall': round(wall, 3), 'timings': d.get('timings'), 'usage': d.get('usage'),
            'finish': c.get('finish_reason'), 'tool': bool(c.get('message', {}).get('tool_calls'))}


def bench(name):
    out = []
    for case, off, mx in [('cold_long_tool', True, 64), ('warm_tool', True, 64),
                          ('reason_tool', False, 320), ('warm_tool2', True, 64)]:
        r = ask(case, off, mx); out.append(r)
        t = r['timings'] or {}; u = r['usage'] or {}
        print('%-22s wall=%6.2fs cached=%5s/%s prompt=%7.1fms gen=%6.1f tok/s out=%-4s reason=%-4s tools=%s' %
              (case, r['wall'], t.get('cache_n'), t.get('cache_n', 0) + t.get('prompt_n', 0),
               t.get('prompt_ms', 0), t.get('predicted_per_second', 0), u.get('completion_tokens'),
               u.get('completion_tokens_details', {}).get('reasoning_tokens'), r['tool']), flush=True)
    json.dump(out, open('/tmp/tune-%s.json' % name, 'w'), indent=2)


def main():
    proc = None
    try:
        stop(proc)
        for name in ['base', 'prefill8192', 'prefill2048', 'qsa_pa_v3', 'budget1024', 'spec6']:
            print('\n=== %s ===' % name, flush=True)
            proc = start(name)
            bench(name)
            stop(proc); proc = None
    finally:
        stop(proc)
        write_cfg(BASE)
    print('\nDONE', flush=True)


if __name__ == '__main__':
    main()
