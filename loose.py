"""LooseQualia 3: a frozen Qwen walks through its own concepts, FLUX paints where it stands, and an eye
looks at the painting and moves it.

    python3.13 loose.py              then open http://127.0.0.1:8030
    python3.13 loose.py --headless --minutes 60     no page: it wanders alone and writes trip.json
    python3.13 loose.py --tiny       random tiny models, to check the plumbing without downloads

One Qwen (the 4B text encoder of FLUX.2 klein) is the landscape, the explorer's mind and the reader for the
painter. It walks a leg, then the card is handed to FLUX, which paints every step of that leg.
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

import eye
import harvest
import painter
import qwen
from explorer import Expedition, GOALS
from img_knob import contrast_1d, write_animation
from space import Space, unit
from trip import Trip, stamp
import wear as wearing

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ('spot', 'word', 'thought')


def fenced_words(fence, out_dir):
    with open(os.path.join(HERE, 'data', 'words.json'), encoding='utf-8') as f:
        data = json.load(f)
    keep = [i for i, w in enumerate(data['w']) if not fence.blocked(w)]
    for key in ('w', 'lexi', 'kind'):
        data[key] = [data[key][i] for i in keep]
    data['p'] = np.asarray(data['p']).reshape(-1, 3)[keep].ravel().tolist()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'words_fenced.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return path


def broken(text):
    """Words that fell apart under too strong a push: one sign or word over and over."""
    words = re.findall(r'\w+', text.lower())
    return bool(re.search(r'([^\w\s])\1{5,}', text)) or (len(words) >= 8 and len(set(words)) / len(words) < 0.4)


class Loose:
    def __init__(self, lens, picture_filter=None, fence=None, size=512, seed=42, limit=None,
                 goal=GOALS[0], start='thought', runs=os.path.join(HERE, 'runs'), eye_loader=eye.load_siglip,
                 names=False, more=100000, words='model', harvest_checks=None, wear=0.0, recover=0.05, budget=1.15):
        self.lens, self.filter, self.fence = lens, picture_filter, fence or painter.Fence()
        self.lm = qwen.Lm(lens.encoder, lens.pipe.tokenizer, lens.device)
        self.lm.read = lens.out_layers[0] - 1          # the block whose output FLUX reads first
        lens.swap.use(lens.encoder)
        print('reading the words (cached after the first run)...', flush=True)
        words_file = fenced_words(self.fence, runs)
        if words == 'model':
            words_file, added = harvest.add_to(words_file, lens.pipe.tokenizer, self.fence, names=names, more=more,
                                               **(harvest_checks or {}))
            print(f'harvested {added} more words', flush=True)
        space = Space(self.lm, words_file=words_file, limit=limit, cache_dir=runs)
        painter.pca_layout(space)
        clean = space.clean
        space.clean = lambda c: '' if self.fence.blocked(c) else clean(c)
        self.exp = Expedition(self.lm, space, goal=goal, start=start, step_delay=0.0)
        self.wear = wearing.Wear(self.lm, space, wear, recover, budget) if wear > 0 else None
        exp = self.exp              # the start marker was "home", which pulled the explorer toward the word home
        exp.markers = {('start' if k == 'home' else k): v for k, v in exp.markers.items()}
        self._no_same_road_twice()
        self.knob = dict(source='spot', words=1.0, picture=1.0, mind=1.0, sealed=True, per_step=6, restless=False,
                         eye='off', eye_moves='turn', pull=0.5, boredom=0.5)
        self.eye, self.eye_loader, self.runs = None, eye_loader, runs
        self.to_see, self.lately, self.saw = None, None, ''   # newest painting; slow trace of where it was
        self.size, self.seed = size, seed
        self.folder = os.path.join(runs, time.strftime('%Y%m%d-%H%M%S'))
        os.makedirs(self.folder, exist_ok=True)
        self.lock = threading.Lock()
        self.frames, self.count, self.skipped = [], 0, 0
        self.guard = dict(freeze=False, black=False, drop=-1, stops=0)    # drop: nothing up to this frame may be shown
        self.cursor = None              # the spot being painted
        self.last_spot, self.walked = None, []
        self.been, self.heard_at = [], None     # for getting unstuck
        self.road, self.road_step = None, 0      # (from, to) of the latest trip, and the step it began at
        self.jumps = []
        self.rng = np.random.default_rng(seed)
        self.eye_note, self.pictures = None, []             # this leg's part of the trip
        self.trip = Trip(self.folder, dict(size=size, seed=seed, words=len(space.words),
                                           goal=self.exp.goal, start=self.exp.markers['start'][0], wear=wear))
        self.trip.log = [dict(e) for e in self.exp.events]
        self._watch()

    # ------------------------------------------------------------------ listening in on the explorer
    def _watch(self):
        observe, reply, event = self.exp.observe, self.lm.reply, self.exp.event

        def logged(text, who='world'):
            event(text, who)
            self.trip.log.append(dict(t=round(time.time(), 2), who=who, text=text))

        def seen(first=False):
            observe(first)
            self.walked.append(dict(p=self.exp.body.p.copy(), word=self.exp.near[0][0]))

        def thinking(user, max_new_tokens=70, temperature=0.7, add=None, seed=None):
            beta, hook = self.knob['mind'], None
            if beta != 1.0 and add is None and temperature > 0:     # the knob on its own reading, not on LISTEN
                def turn(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] < 2:                              # only the pass that reads the prompt
                        return None
                    h = h.clone()
                    h[0] = contrast_1d(h[0].float(), beta).to(h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hook = self.lm.layers[self.lm.read].register_forward_hook(turn)
            try:
                return reply(user, max_new_tokens=max_new_tokens, temperature=temperature, add=add, seed=seed)
            finally:
                if hook:
                    hook.remove()

        listen = self.exp.listen

        def listen_once():
            exp = self.exp
            spot, strength = exp.body.p.copy(), exp.steer
            if self.heard_at is not None and self.heard_at[1] == strength \
                    and np.linalg.norm(spot - self.heard_at[0]) < 0.25 * exp.sp.m:
                exp.recent.append('You already listened here. It says the same thing until you move.')
                exp.event('(already listened at this spot, not asking again)', 'world')
                return
            self.heard_at = (spot, strength)
            listen()
            if broken(exp.listens[-1]['here']):             # do not feed the breakage back into its mind
                exp.recent[-1] = 'You listened here, but only broken words came out.'
                exp.event(f'(the words broke at listen strength {strength:g}; around 1 is safer)', 'world')

        self.exp.observe, self.lm.reply, self.exp.listen, self.exp.event = seen, thinking, listen_once, logged
        self.walked.append(dict(p=self.exp.body.p.copy(), word=self.exp.near[0][0]))

    # ------------------------------------------------------------------ getting unstuck
    def _no_same_road_twice(self):
        """The same BRIDGE twice in a row walks out and straight back to where it stands. The second one is not
        walked: it is told so and takes one step forward instead."""
        exp = self.exp
        act = exp.act

        def guarded(a, by):
            if by == 'explorer' and a.get('op') == 'bridge' and exp.last_actions \
                    and exp.describe(a) == exp.last_actions[-1]:
                exp.recent.append(f'You just walked the road from "{a["a"]}" to "{a["b"]}". Walking it again '
                                  f'teaches nothing new, so you only stepped forward. Choose another place.')
                exp.event('(the same road twice in a row: one step forward instead)', 'world')
                with exp.lock:
                    exp.last_actions = (exp.last_actions + [exp.describe(a)])[-6:]
                exp.walk(1, 0.25 * exp.sp.m)
                return
            return act(a, by)
        exp.act = guarded

    def circling(self):
        """True when the nearest concepts are still largely those of three decisions ago."""
        self.been = (self.been + [{w for w, _, _ in self.exp.near}])[-4:]
        return len(self.been) == 4 and len(self.been[0] & self.been[-1]) >= 3

    def carry_away(self):
        """The program, not the model, picks a far word and sends the explorer there. The page says so."""
        exp, sp = self.exp, self.exp.sp
        cos = sp.U @ unit(exp.body.p)
        far = np.argsort(cos)[:max(len(sp.words) // 5, 1)]  # anywhere in the far fifth of the whole space
        here, there = exp.near[0][0], sp.words[int(self.rng.choice(far))]
        exp.event(f'restless: it was circling "{here}", so the program sends it to "{there}"', 'you')
        exp.recent = [f'You had been circling "{here}" for too long and are being carried away.']
        exp.last_actions, self.been = [], []
        exp.act({'op': 'go', 'a': there}, by='restless')

    # ------------------------------------------------------------------ the eye
    def open_eye(self):
        """Load the eye and have it read every word, if it is not open yet."""
        if self.eye is not None:
            return True
        self.exp.event('opening the eye (the first time it reads every word)...', 'world')
        try:
            self.eye = eye.Eye(self.exp.sp, *self.eye_loader(), cache_dir=self.runs)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.knob['eye'] = 'off'
            self.exp.event(f'the eye could not open, so it is off: {e}', 'you')
            return False
        return True

    def steer_to(self, v, word, share):
        """Turn the body part of the way to where the sight is, through the ring, then walk part of the way there.
        What is left of the old heading carries on, so it curves instead of being dragged."""
        exp = self.exp
        with exp.lock:
            far = float(np.linalg.norm(v - exp.body.p))
            if far < 0.08 * exp.sp.m or share <= 0:
                return
            angle = share * exp.body.recut(word, v)
        while abs(angle) > 1e-6:
            d = float(np.clip(angle, -np.pi / 4, np.pi / 4))
            exp.turn(d)
            angle -= d
        exp.walk(3, share * far / 3)

    def drift(self):
        """Look at the newest painting and move part of the way toward what is in it."""
        k, exp, sp = dict(self.knob), self.exp, self.exp.sp
        if k['eye'] == 'off' or self.to_see is None:
            return
        if not self.open_eye():
            return
        img, self.to_see = self.to_see, None
        shuffled = k['eye'] == 'shuffled'
        v, saw, toward = self.eye.look(img, self.lately, k['boredom'], shuffled)
        with exp.lock:
            p = exp.body.p
            self.lately = p.copy() if self.lately is None else 0.7 * self.lately + 0.3 * p
        if k['eye_moves'] == 'turn':
            self.steer_to(v, toward[0], k['pull'])
        else:
            with exp.lock:
                new = exp.body.p + k['pull'] * (v - exp.body.p)
                exp.body.p = new * (sp.m / max(float(np.linalg.norm(new)), 1e-9))     # keep a word's length
                exp.body.trail = (exp.body.trail + [sp.to3d(exp.body.p).tolist()])[-600:]
                exp.stats['steps'] += 1
        self.eye_note = dict(mode=k['eye'], moves=k['eye_moves'], saw=saw, toward=toward)
        self.saw = f'the eye saw: {", ".join(saw[:3])}' + (f' · shuffled, pushed to: {toward[0]}' if shuffled else '')
        exp.event(self.saw, 'world')
        exp.recent.append(f'You looked at your own picture and drifted toward "{toward[0]}".')
        exp.observe()
        with open(os.path.join(self.folder, 'eye.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(frame=self.count, mode=k['eye'], moves=k['eye_moves'], pull=k['pull'], boredom=k['boredom'], saw=saw,
                                    toward=toward, now_near=[w for w, _, _ in exp.near[:4]])) + '\n')

    # ------------------------------------------------------------------ one leg: walk, then paint
    def shots(self, k):
        """What to paint for this leg: (caption, spot or None, prompt or None, jump or None). Each jump (the eye's,
        then the explorer's) is painted on its own straight line, not along the steps in between."""
        if k['source'] == 'thought':
            thought = self.exp.thought
            return [(thought, None, thought, None)] if thought.strip() else []
        out, last = [], self.last_spot
        for a, b in self.jumps:
            spots = [a + (b - a) * j / (k['per_step'] + 1) for j in range(k['per_step'] + 2)]
            if last is not None and np.allclose(spots[0], last):
                spots = spots[1:]                           # the last line already ended on this picture
            for spot in spots:
                word = self.exp.sp.nearest(spot, 1)[0][0]
                prompt = f'{painter.CARRIER} {word}' if k['source'] == 'word' else None
                out.append((word if prompt else f'near {word}', spot, prompt, (a, b)))
            last = b
        return out

    def paint(self):
        k = dict(self.knob)
        ready = []
        for caption, spot, prompt, jump in self.shots(k):
            if self.fence.blocked(caption):
                self.skipped += 1
                continue
            if prompt is None:
                embeds, s, e = painter.spot_embeds(self.lens, self.lm, self.exp.sp.raw(spot), sealed=k['sealed'])
                cond = painter.knob_words(self.lens, embeds, s, e, k['words'])
            else:
                cond = self.lens.condition(prompt, k['words'], 0, k['sealed'], False, False, '', 0.0, 0, 7919, turn=True)
            ready.append((caption, spot, jump, tuple(t.cpu() for t in cond)))
        for caption, spot, jump, cond in ready:            # the card changes hands once per leg
            began = time.time()
            img, _ = self.lens.generate(caption, target='text' if k['picture'] == 1.0 else 'spatial',
                                        beta=k['picture'], stage='double', size=self.size, seed=self.seed,
                                        steps=4, prepared=cond)
            self.cursor, self.road = spot, jump or self.road
            if self.filter and not self.filter.ok(img):
                self.skipped += 1
                self.exp.event('(a picture was held back by the filter)', 'world')
                continue
            self.keep(img, caption, k, round(time.time() - began, 1))
            self.to_see, self.last_spot = img, spot
            if self.exp.paused:
                break
        self.cursor = None

    def keep(self, img, caption, knob, seconds):
        img.save(os.path.join(self.folder, f'frame_{self.count:05d}.png'))
        with open(os.path.join(self.folder, 'log.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(frame=self.count, caption=caption, **knob)) + '\n')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=90)
        data = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        self.pictures.append(dict(file=f'frame_{self.count:05d}.png', caption=caption))
        with self.lock:
            self.frames = (self.frames + [dict(i=self.count, img=data, caption=caption, seconds=seconds)])[-100:]
            self.count += 1

    def leg(self):
        exp, began = self.exp, time.time()
        self.lens.swap.use(self.lens.encoder)
        self.walked = self.walked[-1:] if self.count == 0 else []
        self.eye_note, self.pictures = None, []
        knobs, goal = dict(self.knob), exp.goal
        heard, unread, held = exp.stats['listens'], exp.stats['unparsed'], self.skipped
        here, p0 = exp.near[0][0], exp.body.p.copy()
        step = exp.stats['steps']
        self.drift()                    # before deciding, so the explorer finds itself already moved
        p1 = exp.body.p.copy()
        if self.knob['restless'] and not exp.queue and self.circling():
            self.carry_away()
            who = 'restless'
        else:
            who = exp.think()
        p2 = exp.body.p.copy()
        action = exp.last_actions[-1] if exp.last_actions else ''
        self.jumps = [(a, b) for a, b in ((p0, p1), (p1, p2))         # the eye's jump, then the decision's
                      if float(np.linalg.norm(b - a)) > 1e-3 * exp.sp.m]
        if self.jumps:
            self.road, self.road_step = self.jumps[-1], step
        self.paint()
        self.record(began, goal, knobs, here, who, action, (p0, p1, p2), heard, unread, held)
        if self.wear:
            self.wear_down()

    def wear_down(self):
        """After the pictures, wear the model where this leg walked."""
        self.lens.swap.use(self.lens.encoder)               # painting left FLUX on the card
        read = self.wear.leg([w['p'] for w in self.walked] or [self.exp.body.p.copy()])
        self.exp.event(f'wear: scar {self.wear.size():.2f}' + (', the map is read again' if read else ''), 'world')

    def record(self, began, goal, knobs, here, who, action, spots, heard, unread, held):
        """Add this leg to the trip and rewrite trip.json."""
        exp, m = self.exp, self.exp.sp.m
        p0, p1, p2 = spots
        path = [w['word'] for w in self.walked]
        reads = {name: [str(w) for w, _ in (r['cal'] or r['raw'])[:3]] for name, r in exp.read.items()}
        leg = dict(n=len(self.trip.legs) + 1, time=stamp(), seconds=round(time.time() - began, 1), goal=goal,
                   knobs=knobs, started_near=here, eye=self.eye_note,
                   moved_by_eye=round(float(np.linalg.norm(p1 - p0)) / m, 3), decided_by=who,
                   thought=exp.thought if who == 'explorer' else '', reply=exp.reply_text if who == 'explorer' else '',
                   action=action, understood=exp.stats['unparsed'] == unread,
                   moved_by_decision=round(float(np.linalg.norm(p2 - p1)) / m, 3),
                   walked_past=[w for i, w in enumerate(path) if i == 0 or w != path[i - 1]],
                   near=[[w, round(float(c), 3)] for w, c, _ in exp.near], model_reads_spot=reads,
                   listened=({key: exp.listens[-1][key] for key in ('where', 'strength', 'here', 'plain', 'random')}
                             if exp.stats['listens'] > heard else None),
                   pictures=self.pictures, pictures_held_back=self.skipped - held)
        self.trip.legs.append(leg)
        self.trip.write()
        return leg

    def save_trip(self):
        """A copy of the trip as it is now, under its own name."""
        path = self.trip.write(time.strftime('trip_%H%M%S.json'))
        self.exp.event(f'trip saved: {path}', 'you')
        return dict(ok=True, path=path)

    def wander(self, minutes=0, legs=0):
        """Headless: walk and paint with nobody watching, until the time, the leg count or Ctrl+C."""
        until = time.time() + 60 * minutes if minutes else float('inf')
        done = failed = 0
        try:
            while time.time() < until and (not legs or done < legs) and failed < 5:
                try:
                    self.leg()
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.exp.event(f'(error: {e!r})', 'world')
                    failed += 1
                    time.sleep(2.0)
                    continue
                done, failed = done + 1, 0
                t = self.trip.legs[-1]
                saw = f'  eye: {", ".join(t["eye"]["saw"][:2])}' if t['eye'] else ''
                print(f'{t["time"][11:]}  leg {t["n"]}: {t["started_near"]} -> {t["near"][0][0]}{saw}'
                      f'  {t["decided_by"]}: {t["action"]}', flush=True)
            if failed >= 5:
                print('Five legs in a row failed, so it stopped.')
        except KeyboardInterrupt:
            print('Stopped.')
        return self.trip.write()

    def run(self, stop):
        while not stop.is_set():
            if self.exp.paused and not self.exp.queue:
                time.sleep(0.2)
                continue
            try:
                self.leg()
            except Exception as e:          # keep the page alive; show the error in the log
                import traceback
                traceback.print_exc()
                self.exp.event(f'(error: {e!r})', 'world')
                time.sleep(2.0)

    # ------------------------------------------------------------------ for the page
    def state(self):
        s = self.exp.state()
        cursor = self.cursor
        if self.road:                       # the line being painted, not the whole journey
            a, b = self.road
            s['trail'] = [self.exp.sp.to3d(a + (b - a) * f).tolist() for f in np.linspace(0, 1, 12)]
            s['crossings'] = [c for c in s['crossings'] if c['n'] > self.road_step]
        if cursor is not None:              # keep the galaxy where the newest picture was painted
            s['pos'] = self.exp.sp.to3d(cursor).tolist()
        return s

    def new_frames(self, after):
        with self.lock:
            after = max(after, self.guard['drop'])              # dropped pictures are not even sent
            return dict(items=[f for f in self.frames if f['i'] > after][:6], count=self.count,
                        skipped=self.skipped, guard=dict(self.guard), folder=self.folder,
                        saw=self.saw if self.knob['eye'] != 'off' else '',
                        say='' if self.fence.blocked(self.exp.thought) else self.exp.thought)

    def set_guard(self, c):
        """Freeze / black / drop, from the preview window or the show window. It lives here so both obey it."""
        with self.lock:
            for name in ('freeze', 'black'):
                if name in c:
                    self.guard[name] = bool(c[name])
            if c.get('drop') or c.get('freeze'):
                self.guard['drop'] = self.count - 1
            if c.get('drop') or c.get('freeze') or c.get('black'):
                self.guard['stops'] += 1                        # tells the voice to forget what it was about to say
            return dict(ok=True, guard=dict(self.guard))

    def set_knob(self, c):
        k = self.knob
        if c.get('source') in SOURCES:
            k['source'] = c['source']
        if c.get('eye') in ('off', 'on', 'shuffled'):
            k['eye'] = c['eye']
        if c.get('eye_moves') in ('turn', 'pull'):
            k['eye_moves'] = c['eye_moves']
        for name, lo, hi in (('words', 0.0, 3.0), ('picture', 0.0, 2.5), ('mind', 0.3, 2.0), ('pull', 0.0, 1.0),
                             ('boredom', 0.0, 2.0)):
            if name in c:
                k[name] = float(np.clip(float(c[name]), lo, hi))
        for name in ('sealed', 'restless'):
            if name in c:
                k[name] = bool(c[name])
        if 'per_step' in c:
            k['per_step'] = int(np.clip(int(c['per_step']), 0, 60))
        return dict(ok=True, knob=k)

    def film(self, fps=8):
        names = sorted(n for n in os.listdir(self.folder) if n.startswith('frame_'))[-600:]
        if len(names) < 2:
            return dict(ok=False, error='not enough frames yet')
        images = [Image.open(os.path.join(self.folder, n)).convert('RGB') for n in names]
        paths = write_animation(self.folder, images, fps=fps, loop=False)
        return dict(ok=True, files=[os.path.basename(p) for p in paths], folder=self.folder)


def handler(app):
    html = 'text/html; charset=utf-8'
    pages = {'/': ('index.html', html), '/picture.js': ('picture.js', 'text/javascript'),
             '/preview': ('preview.html', html)}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype='application/json', code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj):
            self.send(json.dumps(obj).encode())

        def local(self):
            return self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')

        def do_GET(self):
            url = urlparse(self.path)
            if not self.local():
                return self.send(b'no', 'text/plain', 403)
            if url.path == '/layout':
                self.json(app.exp.layout())
            elif url.path == '/state':
                self.json(app.state())
            elif url.path == '/frames':
                self.json(app.new_frames(int(parse_qs(url.query).get('after', ['-1'])[0])))
            elif url.path in pages:
                name, ctype = pages[url.path]
                with open(os.path.join(HERE, 'static', name), 'rb') as f:
                    self.send(f.read(), ctype)
            else:
                self.send(b'', 'text/plain', 404)

        def do_POST(self):
            if not self.local() or self.headers.get('Content-Type') != 'application/json':
                return self.send(b'no', 'text/plain', 403)
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            path = urlparse(self.path).path
            if path == '/cmd':
                self.json(app.exp.command(body))
            elif path == '/knob':
                self.json(app.set_knob(body))
            elif path == '/guard':
                self.json(app.set_guard(body))
            elif path == '/film':
                self.json(app.film())
            elif path == '/trip':
                self.json(app.save_trip())
            else:
                self.send(b'', 'text/plain', 404)
    return H


def keep_awake():
    """A Windows machine left alone goes to sleep. Ask it not to while this program runs."""
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=int, default=512, help='picture size; bigger is slower')
    ap.add_argument('--seed', type=int, default=42, help='noise seed, the same for every frame')
    ap.add_argument('--goal', default=GOALS[0])
    ap.add_argument('--start', default='thought', help='the word the explorer wakes up at')
    ap.add_argument('--limit', type=int, help='use only the first N words')
    ap.add_argument('--no-filter', action='store_true', help='show pictures without the classifier')
    ap.add_argument('--wear', type=float, default=0.2, help='how much one leg wears the model where it walked; 0: off')
    ap.add_argument('--recover', type=float, default=0.05, help='share of the wear that fades each leg')
    ap.add_argument('--budget', type=float, default=1.15, help='largest size of the wear')
    ap.add_argument('--port', type=int, default=8030)
    ap.add_argument('--words', choices=('model', 'wordnet'), default='model',
                    help='model: the 8,000 nouns plus whole words harvested from Qwen; wordnet: only the 8,000')
    ap.add_argument('--names', action='store_true', help='also harvest Capitalised words: places, people, brands')
    ap.add_argument('--more', type=int, default=100000,
                    help='also harvest from this many frequent English words; 0: only the model\'s own tokens')
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--tiny', action='store_true', help='random tiny models, plumbing only')
    h = ap.add_argument_group('headless: no page, it wanders alone and writes trip.json')
    h.add_argument('--headless', action='store_true')
    h.add_argument('--minutes', type=float, default=0, help='stop after this long (0: until Ctrl+C)')
    h.add_argument('--legs', type=int, default=0, help='stop after this many decisions (0: no limit)')
    h.add_argument('--eye', choices=('off', 'on', 'shuffled'), help='default: on when headless, else off')
    h.add_argument('--eye-moves', choices=('turn', 'pull'), default='turn',
                   help='turn: the body turns toward what it saw and walks; pull: it is slid there (LooseQualia 2)')
    h.add_argument('--pull', type=float, default=0.5)
    h.add_argument('--boredom', type=float, default=0.5)
    h.add_argument('--mind', type=float, default=1.0, help='the knob on its own reading')
    h.add_argument('--in-betweens', type=int, default=6, help='pictures between the two ends of a trip')
    h.add_argument('--restless', action='store_true', help='when it circles one area, send it somewhere far')
    a = ap.parse_args(argv)
    picture_filter, eye_loader, checks = None, eye.load_siglip, None
    if a.tiny:
        import tiny
        lens, a.size, a.limit, eye_loader = tiny.lens(), 128, a.limit or 300, tiny.eye
        a.words = 'wordnet'
    else:
        import faulthandler
        from flux_knob import KleinLens
        faulthandler.enable()
        if not a.no_filter:
            try:
                picture_filter = painter.PictureFilter()
            except Exception as e:      # asked for a filter and cannot have one: do not run without saying so
                raise SystemExit(f'The picture filter could not load ({e}). Fix that, or run with --no-filter.')
        lens = KleinLens()
    app = Loose(lens, picture_filter, size=a.size, seed=a.seed, limit=a.limit, wear=a.wear, recover=a.recover, budget=a.budget, goal=a.goal,
                start=a.start, eye_loader=eye_loader, names=a.names, more=a.more, words=a.words,
                harvest_checks=checks)
    app.set_knob(dict(eye=a.eye or ('on' if a.headless else 'off'), pull=a.pull, boredom=a.boredom, mind=a.mind,
                      per_step=a.in_betweens, restless=a.restless, eye_moves=a.eye_moves))
    app.open_eye()      # the long read happens now, not in the middle of a show
    if not a.tiny:          # if this is gibberish, the explorer's mind is not working
        print('The mind, asked to say hello:', app.lm.reply('Say hello in one short sentence.', 30, 0), flush=True)
    if a.headless:
        sys.stdout.reconfigure(errors='replace')        # a redirected Windows console cannot print every word
        keep_awake()
        k = app.knob
        print(f'Wandering on its own. eye {k["eye"]} ({k["eye_moves"]}), pull {k["pull"]:g}, boredom {k["boredom"]:g}, '
              f'restless {"on" if k["restless"] else "off"}. Ctrl+C stops it.', flush=True)
        print(f'The trip is rewritten after every leg: {os.path.join(app.folder, "trip.json")}', flush=True)
        path = app.wander(a.minutes, a.legs)
        print(json.dumps(app.trip.summary(app.trip.legs) if app.trip.legs else {}, ensure_ascii=False))
        print(f'Trip saved: {path}')
        return
    stop = threading.Event()
    threading.Thread(target=app.run, args=(stop,), daemon=True).start()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), handler(app))
    url = f'http://127.0.0.1:{a.port}'
    print(f'LooseQualia 3 is running at {url}  (Ctrl+C to stop)', flush=True)
    print(f'For a live show, keep {url}/preview open where the audience cannot see it.', flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop.set()


if __name__ == '__main__':
    main()
