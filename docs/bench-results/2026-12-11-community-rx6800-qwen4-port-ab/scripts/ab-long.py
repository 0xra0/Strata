#!/usr/bin/env python3
import json, socket, statistics, subprocess, time, urllib.request

PY = '/mnt/ssd/Strata/terminal/.venv/bin/python'
SERVER = '/mnt/ssd/Strata/terminal/serve/server.py'
CFG = '/mnt/ssd/Strata-data/strata-qwen4-35b.json'
OLD = '/tmp/ab-old-src/build-q4lite/strata'
NEW = '/mnt/ssd/Strata/build-rocm102-gfx1030-q4lite/strata'
URL = 'http://127.0.0.1:8087/v1/chat/completions'
SYS = open('/tmp/ab-long-system.txt').read()
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the current weather for a city',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
# A long shared prefix, a tool call, then a follow-up that reuses the same prefix.
STEPS = [
    ('ask', [{'role': 'user', 'content': 'Reply with exactly: OK'}], None, 2),
    ('tool', [{'role': 'user', 'content': 'What is the weather in Paris? Use the get_weather tool.'}], TOOLS, 64),
    ('follow', [{'role': 'user', 'content': 'The tool reported sunny and 22 C. Now reply with exactly: DONE'}], None, 2),
]


def port_free():
    s = socket.socket()
    try:
        s.bind(('127.0.0.1', 8087)); return True
    except OSError:
        return False
    finally:
        s.close()


def set_exe(exe):
    d = json.load(open(CFG)); d['exe'] = exe
    with open(CFG, 'w') as f:
        json.dump(d, f, indent=2); f.write('\n')


def start(exe, phase):
    set_exe(exe)
    log = open('/tmp/ab-long-%s-server.log' % phase, 'w')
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
    raise RuntimeError('server not ready: ' + phase)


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
        raise RuntimeError('port 8087 still in use')


def ask(name, messages, tools, max_tokens):
    payload = {'model': 'qwen4-35b-a3b', 'messages': [{'role': 'system', 'content': SYS}] + messages,
               'max_tokens': max_tokens, 'temperature': 0, 'reasoning_effort': 'off'}
    if tools:
        payload['tools'] = tools
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    wall = time.time() - t
    c = d['choices'][0]
    return {'name': name, 'wall': round(wall, 3), 'timings': d.get('timings'), 'usage': d.get('usage'),
            'finish': c.get('finish_reason'), 'tool': bool(c.get('message', {}).get('tool_calls')),
            'content': (c.get('message', {}).get('content') or '')[:100]}


def bench(phase):
    out = []
    for rep in (1, 2):
        for name, msgs, tools, mx in STEPS:
            label = '%s_r%d' % (name, rep)
            r = ask(label, msgs, tools, mx); r['rep'] = rep
            out.append(r)
            t = r['timings'] or {}
            print('%-12s wall=%6.2fs cached=%5s/%s prompt=%7.1fms gen=%6.1f tok/s tok=%-3s tools=%s' %
                  (label, r['wall'], t.get('cache_n'), t.get('cache_n', 0) + t.get('prompt_n', 0),
                   t.get('prompt_ms', 0), t.get('predicted_per_second', 0),
                   r['usage'].get('completion_tokens'), r['tool']), flush=True)
    json.dump(out, open('/tmp/ab-long-%s.json' % phase, 'w'), indent=2)


def main():
    proc = None
    try:
        stop(proc)
        for phase, exe in [('A1', OLD), ('B1', NEW), ('B2', NEW), ('A2', OLD)]:
            print('\n=== phase %s: %s ===' % (phase, exe), flush=True)
            proc = start(exe, phase)
            bench(phase)
            stop(proc); proc = None
    finally:
        stop(proc)
        set_exe(NEW)
    print('\nDONE', flush=True)


if __name__ == '__main__':
    main()
