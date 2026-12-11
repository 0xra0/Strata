#!/usr/bin/env python3
import base64, json, os, signal, socket, statistics, subprocess, time, urllib.request

PY = '/mnt/ssd/Strata/terminal/.venv/bin/python'
SERVER = '/mnt/ssd/Strata/terminal/serve/server.py'
CFG = '/mnt/ssd/Strata-data/strata-qwen4-35b.json'
OLD = '/tmp/ab-old-src/build-q4lite/strata'
NEW = '/mnt/ssd/Strata/build-rocm102-gfx1030-q4lite/strata'
URL = 'http://127.0.0.1:8087/v1/chat/completions'
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the current weather for a city',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
IMG = base64.b64encode(open('/mnt/ssd/Strata/engine/tests/qwen4/data/pic_448.png', 'rb').read()).decode()
CASES = [
    ('text', {'role': 'user', 'content': 'Reply with exactly: OK'}, None, 32),
    ('tool', {'role': 'user', 'content': 'What is the weather in Paris? Use the get_weather tool.'}, TOOLS, 64),
    ('image', {'role': 'user', 'content': [{'type': 'text', 'text': 'What is in this image? Answer in one short sentence.'},
              {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + IMG}}]}, None, 64),
]


def port_free():
    s = socket.socket()
    try:
        s.bind(('127.0.0.1', 8087))
        return True
    except OSError:
        return False
    finally:
        s.close()


def set_exe(exe):
    d = json.load(open(CFG))
    d['exe'] = exe
    with open(CFG, 'w') as f:
        json.dump(d, f, indent=2)
        f.write('\n')


def start(exe, phase):
    set_exe(exe)
    log = open('/tmp/ab-%s-server.log' % phase, 'w')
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
            p.kill()
            p.wait(timeout=30)
    deadline = time.time() + 120
    while time.time() < deadline and not port_free():
        time.sleep(5)
    if not port_free():
        raise RuntimeError('port 8087 still in use')


def ask(name, message, tools, max_tokens):
    payload = {'model': 'qwen4-35b-a3b', 'messages': [message], 'max_tokens': max_tokens,
               'temperature': 0, 'reasoning_effort': 'off'}
    if tools:
        payload['tools'] = tools
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    t = time.time()
    with urllib.request.urlopen(req, timeout=400) as r:
        d = json.load(r)
    wall = time.time() - t
    c = d['choices'][0]
    return {'name': name, 'wall': round(wall, 3), 'timings': d.get('timings'), 'usage': d.get('usage'),
            'finish': c.get('finish_reason'), 'tool': bool(c.get('message', {}).get('tool_calls')),
            'content': (c.get('message', {}).get('content') or '')[:120]}


def bench(phase):
    out = []
    for rep in range(3):
        for name, msg, tools, mx in CASES:
            r = ask('%s_r%d' % (name, rep + 1), msg, tools, mx)
            r['rep'] = rep + 1
            out.append(r)
            print('%-12s wall=%5.2fs gen=%6.1f tok/s prompt=%5.0fms tok=%-3s tools=%s' %
                  (r['name'], r['wall'], (r['timings'] or {}).get('predicted_per_second', 0),
                   (r['timings'] or {}).get('prompt_ms', 0), r['usage'].get('completion_tokens'), r['tool']), flush=True)
    json.dump(out, open('/tmp/ab-%s.json' % phase, 'w'), indent=2)


def main():
    phases = [('A1', OLD), ('B1', NEW), ('B2', NEW), ('A2', OLD)]
    proc = None
    try:
        stop(proc)
        for phase, exe in phases:
            print('\n=== phase %s: %s ===' % (phase, exe), flush=True)
            proc = start(exe, phase)
            bench(phase)
            stop(proc)
            proc = None
    finally:
        stop(proc)
        set_exe(NEW)
    print('\nDONE', flush=True)


if __name__ == '__main__':
    main()
