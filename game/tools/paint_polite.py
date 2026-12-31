"""Paints the waiting sheets one by one, but only while nobody else needs the graphics card.   python paint_polite.py root [sheet ...]
Watches the other ComfyUI (port 8188, read only). When that one has work, ours (port 8189) stops, hands back its memory and tries the sheet again later."""
import sys, os, json, time, subprocess, urllib.request, urllib.error
root = sys.argv[1]; T = os.path.dirname(os.path.abspath(__file__)); METAL = ('wheel', 'gears', 'props'); todo = sys.argv[2:] or 'doorway faces bands piers round roof low short small wheel gears props'.split()
def ask(port, path, d=None): return urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(d).encode() if d is not None else None, {'Content-Type': 'application/json'}), timeout=15).read()
def busy():
    try: q = json.loads(ask(8188, '/queue')); return bool(q['queue_running'] or q['queue_pending'])
    except urllib.error.URLError as e: return not isinstance(e.reason, ConnectionRefusedError)      # closed: the card is ours; slow to answer: it is working
    except Exception: return True
def quiet(s):
    t = time.time()
    while time.time() - t < s:
        if busy(): t = time.time()
        time.sleep(3)
say = lambda *a: print(time.strftime('%H:%M'), *a, flush=True)
for n in todo:
    fails = 0
    while not (os.path.exists(f'{root}/sheet-{n}.png') and os.path.getsize(f'{root}/sheet-{n}.png')):
        quiet(20); say('painting', n); p = subprocess.Popen([sys.executable, '-u', T + '/kit_paint.py', 'paint', root, f'{root}/style-metal.png' if n in METAL else f'{root}/style.png', n, '1', '20'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); off = False
        while p.poll() is None:
            if busy(): off = True; ask(8189, '/interrupt', {}); ask(8189, '/free', {'unload_models': True, 'free_memory': True}); say('the other job needs the card: stopped', n); p.kill(); break
            time.sleep(2)
        if not off:
            r = p.stdout.read().strip()[-500:]; say(r)
            if p.returncode: fails += 1; ask(8189, '/free', {'unload_models': True, 'free_memory': True})
            if fails == 2: say('gave up on', n); break
say('ALL SHEETS'); ask(8189, '/free', {'unload_models': True, 'free_memory': True})
