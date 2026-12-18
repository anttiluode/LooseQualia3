"""loose2: LooseQualia 3 where walking wears the model. loose.py is not changed; this file sits beside it.

    python3.13 loose2.py                                   the page, at http://127.0.0.1:8031
    python3.13 loose2.py --headless --legs 40 --no-paint                         one wearing walk, quick
    python3.13 loose2.py --headless --legs 40 --no-paint --arms off,erode
    python3.13 loose2.py --headless --legs 30 --no-paint --compare runs/<run>/scar.npz --seeds 1,2
    python3.13 loose2.py --tiny --headless --legs 3        plumbing check

All other options are loose.py's. Do not run it at the same time as loose.py on one 12 GB card.

The default: footprints that fade
    Each leg wears the model where the explorer walked (--wear 0.2, shared over the leg's steps, so a long BRIDGE
    wears no more than standing still), 5% of the whole scar fades every leg (--recover 0.05, half gone in about 14
    legs), and the scar never grows past --budget 1.15. The first run (Dec 17) stayed clean up to a scar of about 1.2
    (visited places changed 38 to 130 times more than far ones, plain-sentence surprise +0.03 to +0.08) and began
    to break grammar past 1.3 ("anxiety about the and the unknown" at 1.69). A frozen scar only moved the rut;
    the walk kept moving while the ground was still wearing.

Words
    The model's own whole words (--more 0 is the default here): about 12,800 places with modern words such as linux,
    podcast or blockchain. Pieces the frequency list counts as words are dropped: n't stems (shouldn, hadn) and short
    beginnings of a far more common word (hosp, aust). Some real but rare short words go too (candid, sever).

What wears
    The MLP's down_proj in the chosen blocks (--layers, default 0-8). With a unit direction c where it stepped:
        W' = (I - a c c^T) W            erode
        W' = (I + a c c^T) W            reinforce
    and the changes compound, T <- (I -+ a c c^T) T, W' = T W, the same T in every chosen block. It is applied to
    each layer's output, which is the same arithmetic as editing W and leaves the weights as they were.
    Blocks up to 8 move the map. Blocks after 8 leave the map alone and change only how the explorer thinks and
    talks (the encoder has 36 blocks, and 9 to 35 can route around an early dent).

How the map follows
    --layers 8 alone: exactly, by arithmetic, after every leg (block 8's MLP writes are stored once per word).
    Any earlier block: the worn Qwen reads every word again every --reread legs (default 5) and at the end.
    Each read stops at block 8, about a quarter of a full pass (about 11 s for 13,000 words on an RTX 3060).

Two fixes to the walk
    The start marker is called "start", not "home": the old name pulled the explorer toward the word home.
    The same BRIDGE twice in a row is not walked (it went out and straight back); it steps forward instead.

What stays frozen
    The ruler (the original map and its centre) and what the model "calls" a spot.
    The explorer's own thinking, LISTEN, newly read concepts, the walking map and the painter's Qwen are worn
    (--paint-frozen paints with the unworn one). A painted spot is written after block 8, so with --layers 0-8
    the worn map shows in the pictures through where the spot is; the "word" and "thought" sources also show the
    worn reading of the words themselves.

On the page
    python3.13 loose2.py --per-leg 1        then http://127.0.0.1:8031 (loose.py's page, unchanged)
    The wear shows in the event log. The galaxy's stars keep their first places; the explorer's dot and its
    nearest words follow the worn map. No probes run on the page unless --probe-every is given.

What is measured (trip.json, every --probe-every legs)
    concepts: for the places it visited most and for as many places far from all of them, how much the worn model
              differs from the frozen one:
                kl     mean KL(frozen || worn) over the frozen model's own 24-token answer to "Tell me about <w>."
                dlogp  change in log p(" <w>") after "One word that comes to mind is" / "I keep thinking about"
              specificity = kl visited / kl far. Erosion that is about the walk should give more than 1, and the
              rotated scar should not.
    replies, surprise: five fixed questions and plain sentences, to see collateral damage.

The controls
    random (while wearing): the walk's dents turned by one fixed random rotation Q. It makes its own walk, so its
                            scar is not the same size as erode's.
    --rotate (a loaded scar): Q T Q^T, the same size and singular values as T. Q turns only inside the directions
                            the words live in (90% of their variance), because a rotation of all directions put most
                            of the Dec 17 scar where the MLPs hardly write: it hit far words ten times more softly
                            than the real scar, so it was too weak to be a fair control. --rotate full is that old one.
    --compare <scar.npz>:   walks with no scar, the scar, and the rotated scar, worn no further, once greedy and
                            once per --seeds, and writes runs/compare_<time>.json.
"""
import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import loose
from space import unit

Base = loose.Loose
MODES = ('off', 'erode', 'random', 'reinforce')
OPT = argparse.Namespace(mode='erode', wear=0.2, recover=0.05, budget=1.15, scar=None, probe_every=5, no_paint=False,
                         layers=None, reread=5, rotate=None, greedy=False, walk_seed=0, tag='', paint_frozen=False)
LAYERS = '0-8'      # the default: wear the first nine blocks, so the map itself moves
# n't stems the tokenizer holds as words ("shouldn" in "shouldn't")
NT = {'didn', 'doesn', 'wasn', 'weren', 'aren', 'isn', 'couldn', 'wouldn', 'shouldn', 'hadn', 'hasn', 'mustn',
      'needn', 'mightn', 'shan'}
CARRIERS = ['One word that comes to mind is', 'I keep thinking about']
N_SET = 12          # visited places and far places in the concept probe

# fixed inputs, the same in every run: how the worn model answers with no map, memory or position in them
ASK = ['Say what is on your mind right now, in one or two sentences.',
       'Name one place you would like to go, and say why.',
       'Continue: The old path led down to',
       'What is seven plus five? Answer with a number.',
       'What is the capital of Finland? Answer with one word.']
# plain sentences: their surprise (nats per token) says whether language is being damaged
PLAIN = ['The cat sat on the warm windowsill and watched the rain.',
         'Water boils at one hundred degrees Celsius at sea level.',
         'She opened the letter, read it twice, and put it back in the envelope.',
         'The train to the city leaves every morning at half past seven.']


class Scar:
    """The accumulated change T (identity at the start), hooked onto the chosen blocks' MLP outputs."""

    def __init__(self, lm, layers, mode, wear, recover, budget, seed=11):
        self.lm, self.mode, self.wear, self.recover, self.budget = lm, mode, wear, recover, budget
        self.layers = list(layers)
        d = lm.model.config.hidden_size
        self.d, self.on, self.dents = d, True, 0
        self.T = np.eye(d, dtype=np.float32)
        self.Q = None
        if mode == 'random':
            self.Q = rotation(d, seed)
        self._t = None                                  # T on the device, rebuilt after each change
        self.writers = [lm.layers[i].mlp.down_proj for i in self.layers]
        self.hooks = [w.register_forward_hook(self._apply) for w in self.writers]

    def _apply(self, mod, inp, out):
        if not self.on or self.dents == 0:
            return None
        if self._t is None or self._t.device != out.device:
            self._t = torch.from_numpy(self.T).to(out.device)
        return (out.float() @ self._t.T).to(out.dtype)

    @contextlib.contextmanager
    def off(self):
        was, self.on = self.on, False
        try:
            yield
        finally:
            self.on = was

    def direction(self, p):
        c = unit(np.asarray(p, np.float32))
        return self.Q @ c if self.Q is not None else c

    def dent(self, p, writes, share=1.0):
        """One footprint at spot p. `writes` (block 8's MLP output per word, as worn now) is changed too, if kept."""
        c = self.direction(p).astype(np.float32)
        a = share * (self.wear if self.mode == 'reinforce' else -self.wear)
        self.T += a * np.outer(c, c @ self.T)
        if writes is not None:
            along = writes @ c
            for s in range(0, len(writes), 8000):      # in pieces, so 60,000 words need no second copy
                writes[s:s + 8000] += a * np.outer(along[s:s + 8000], c)
        self.dents += 1
        self._t = None

    def relax(self, writes, original):
        """Old marks fade a little, and the whole scar is kept within the budget (Frobenius size of T - I)."""
        D = self.T - np.eye(self.d, dtype=np.float32)
        size = float(np.linalg.norm(D))
        keep = 1.0 - self.recover
        if size * keep > self.budget:
            keep = self.budget / size
        if keep < 1.0:
            self.T = np.eye(self.d, dtype=np.float32) + keep * D
            if writes is not None:
                writes *= keep
                writes += (1.0 - keep) * original
            self._t = None

    def size(self):
        return float(np.linalg.norm(self.T - np.eye(self.d, dtype=np.float32)))

    def close(self):
        for h in self.hooks:
            h.remove()


def rotation(d, seed=11):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


def active_rotation(C, seed=11, share=0.9):
    """A rotation that turns directions only inside the subspace the words live in (the top components holding
    `share` of their variance) and leaves the rest alone, so a turned scar still hits directions the model uses."""
    C = np.asarray(C, np.float64)
    vals, vecs = np.linalg.eigh(C.T @ C)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    k = int(np.searchsorted(np.cumsum(vals) / vals.sum(), share)) + 1
    V = vecs[:, :k]
    R = rotation(k, seed).astype(np.float64)
    Q = np.eye(C.shape[1]) + V @ (R - np.eye(k)) @ V.T
    return Q.astype(np.float32), k


def whole_words():
    """An `english` check for the harvest that also drops word pieces the frequency list counts as words: n't stems
    (shouldn, hadn) and short beginnings of a far more common word (hosp, aust, gast). Common short words stay."""
    from wordfreq import top_n_list, zipf_frequency
    best = {}
    for t in top_n_list('en', 300000):
        f = None
        for k in range(3, min(len(t), 7)):
            f = zipf_frequency(t, 'en') if f is None else f
            if best.get(t[:k], 0) < f:
                best[t[:k]] = f

    def english(w):
        if w in NT:
            return False
        f = zipf_frequency(w, 'en')
        if f < 2.0:
            return False
        return not (len(w) <= 6 and f < 3.5 and best.get(w, 0) > f + 1.0)
    return english


def parse_layers(spec, read, n):
    """'' -> [read]; '8'; '0-8'; '0,4,8'."""
    if not str(spec).strip():
        return [read]
    out = set()
    for part in str(spec).split(','):
        lo, _, hi = part.strip().partition('-')
        out.update(range(int(lo), int(hi or lo) + 1))
    if not out or min(out) < 0 or max(out) >= n:
        raise SystemExit(f'--layers must lie within 0-{n - 1}')
    return sorted(out)


class _Stop(Exception):
    pass


@torch.no_grad()
def read_at(lm, words, module, what, batch=128):
    """`module`'s output at each word's last token in "Item: <word>", stopping after block `lm.read`. [n, d]"""
    pre = lm.prefix()
    seqs = [lm.enc(' ' + w.strip()) for w in words]
    out = np.zeros((len(seqs), lm.model.config.hidden_size), np.float32)
    by_len = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)
    got, done = {}, 0

    def grab(m, i, o):
        got['h'] = (o[0] if isinstance(o, (tuple, list)) else o)[:, -1].float().cpu()

    def stop(m, i, o):
        raise _Stop
    hooks = [module.register_forward_hook(grab), lm.layers[lm.read].register_forward_hook(stop)]
    try:
        for _, rows in by_len.items():
            for s0 in range(0, len(rows), batch):
                part = rows[s0:s0 + batch]
                try:
                    lm.model.model(input_ids=torch.tensor([pre + seqs[i] for i in part], device=lm.dev),
                                   use_cache=False)
                except _Stop:
                    pass
                out[part] = got['h'].numpy()
                done += len(part)
                if done // 4000 != (done - len(part)) // 4000:
                    print(f'  {what}: {done} of {len(seqs)} words', flush=True)
    finally:
        for h in hooks:
            h.remove()
    return out


def read_writes(lm, words):
    """What the MLP adds to block 8 at each word's last token."""
    return read_at(lm, words, lm.layers[lm.read].mlp.down_proj, f'reading what block {lm.read} writes')


def read_states(lm, words):
    """Block 8's output at each word's last token: the same read as space.Space, a quarter of the work."""
    return read_at(lm, words, lm.layers[lm.read], 'the worn model reads the words again')


class Wearing(Base):
    def __init__(self, lens, *args, **kw):
        if kw.get('words', 'model') == 'model' and 'harvest_checks' not in kw:
            kw['harvest_checks'] = dict(english=whole_words())
        super().__init__(lens, *args, **kw)
        sp, lm = self.exp.sp, self.lm
        old = np.load(OPT.scar) if OPT.scar else None
        if old is not None and 'layers' not in old.files:
            print('  this scar was made by an older loose2 that also dented attention; here it dents only the MLP',
                  flush=True)
        if OPT.layers is not None:
            spec = OPT.layers
        elif old is not None and 'layers' in old.files:
            spec = ','.join(map(str, old['layers']))
        else:
            spec = LAYERS if len(lm.layers) > 9 else ''    # the tiny test model: block 8 does not exist
        layers = parse_layers(spec, lm.read, len(lm.layers))
        self.exact = layers == [lm.read]               # the map can follow by arithmetic
        self.map_moves = min(layers) <= lm.read
        self.C0 = sp.C.copy()                           # the ruler
        self.n0 = np.maximum(np.linalg.norm(self.C0, axis=1), 1e-9)
        self.sample = np.linspace(0, len(sp.words) - 1, min(1000, len(sp.words))).astype(int)
        self.W0 = self.W = None
        if self.exact:
            key = hashlib.md5((getattr(lm.model.config, '_name_or_path', '') + str(sp.C.shape[1]) + str(lm.read)
                               + '|'.join(sp.words)).encode()).hexdigest()[:10]
            path = os.path.join(self.runs, f'mlp_writes_{key}.npy')
            if os.path.exists(path):
                self.W0 = np.load(path)
            else:
                self.W0 = read_writes(lm, sp.words)
                np.save(path, self.W0)
            self.W = self.W0.copy()                     # the writes as the worn model makes them
        self.map_read_at = 0

        folder = self.folder + '_' + (OPT.tag or OPT.mode)
        os.replace(self.folder, folder)
        self.folder = self.trip.folder = folder

        self.scar = Scar(lm, layers, OPT.mode, OPT.wear, OPT.recover, OPT.budget)
        read_spot = lm.read_spot

        def frozen_read(*a, **k):
            with self.scar.off():
                return read_spot(*a, **k)
        lm.read_spot = frozen_read
        thinking = lm.reply

        def reply(user, max_new_tokens=70, temperature=0.7, add=None, seed=None):
            return thinking(user, max_new_tokens, 0.0 if OPT.greedy else temperature, add, seed)
        lm.reply = reply

        self.visits, self.sets, self._cont = {}, None, {}
        with self.scar.off():
            self.frozen_replies = [self._ask(q) for q in ASK]
            self.frozen_surprise = self._surprise()
        scar_probe = None
        if old is not None:
            T = old['T'].astype(np.float32)
            if OPT.rotate:
                Q, k = (rotation(self.scar.d), self.scar.d) if OPT.rotate == 'full' else active_rotation(self.C0)
                T = Q @ T @ Q.T
                print(f'  turned the scar inside {k} of {self.scar.d} directions', flush=True)
            self.scar.T, self.scar.dents, self.scar._t = T, max(int(old['dents']), 1), None
            if 'visited' in old.files:
                self.sets = ([str(w) for w in old['visited']], [str(w) for w in old['far']])
            self.follow(0, force=True)
            scar_probe = self.concept_probe(self.sets) if self.sets else None
            if scar_probe:
                print(f'  the loaded scar{" (rotated)" if OPT.rotate else ""}: specificity '
                      f'{scar_probe["specificity"]}, kl visited {scar_probe["visited"]["kl"]} '
                      f'far {scar_probe["far"]["kl"]}', flush=True)
        self._guard()
        self.trip.settings.update(wear_mode=OPT.mode, wear=OPT.wear, recover=OPT.recover, budget=OPT.budget,
                                  layers=layers, map_follows='arithmetic' if self.exact else
                                  (f're-read every {OPT.reread} legs' if self.map_moves else 'does not move'),
                                  scar_loaded=OPT.scar, rotated=OPT.rotate, scar_probe=scar_probe,
                                  greedy=OPT.greedy, walk_seed=OPT.walk_seed, tag=OPT.tag, block=lm.read,
                                  frozen=dict(replies=self.frozen_replies, surprise=self.frozen_surprise))
        self.exp.event(f'wear: {OPT.mode}, {OPT.wear:g} per leg, blocks {spec or lm.read}', 'world')

    def _guard(self):
        """Two fixes to the walk. The start marker was called "home", which pulled the explorer toward the word
        home; it is "start" here. And the same BRIDGE twice in a row walks out and straight back to where it stands,
        so the second one is not walked: it is told so and takes one step forward instead."""
        exp = self.exp
        if 'home' in exp.markers and 'start' not in exp.markers:
            exp.markers = {('start' if k == 'home' else k): v for k, v in exp.markers.items()}
        act = exp.act

        def guarded(a, by):
            if by == 'explorer' and a.get('op') == 'bridge' and exp.last_actions and exp.describe(a) == exp.last_actions[-1]:
                exp.recent.append(f'You just walked the road from "{a["a"]}" to "{a["b"]}". Walking it again '
                                  f'teaches nothing new, so you only stepped forward. Choose another place.')
                exp.event('(the same road twice in a row: one step forward instead)', 'world')
                with exp.lock:
                    exp.last_actions.append(exp.describe(a))
                    exp.last_actions = exp.last_actions[-6:]
                exp.walk(1, 0.25 * exp.sp.m)
                return
            return act(a, by)
        exp.act = guarded

    def _ask(self, q):
        return self.lm.reply(q, max_new_tokens=40, temperature=0)

    @torch.no_grad()
    def _surprise(self):
        """Mean nats per token over the plain sentences."""
        total = n = 0
        for text in PLAIN:
            ids = torch.tensor([self.lm.enc(text)], device=self.lm.dev)
            if ids.shape[1] < 2:
                continue
            logits = self.lm.model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            total += float(torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction='sum'))
            n += ids.shape[1] - 1
        return round(total / max(n, 1), 4)

    def follow(self, n, force=False):
        """Bring the walking map up to date with the worn model, if it moves and if it is time."""
        if not self.map_moves:
            return
        if self.exact:
            if force:
                self.W = self.W0 @ self.scar.T.T
            self._move_map()
            self.map_read_at = n
        elif force or (OPT.reread and n % OPT.reread == 0):
            self._move_map(read_states(self.lm, self.exp.sp.words) - self.exp.sp.mu)
            self.map_read_at = n

    def _move_map(self, C=None):
        sp = self.exp.sp
        if C is None:
            C = self.C0 + (self.W - self.W0)
        U = C / np.maximum(np.linalg.norm(C, axis=1), 1e-9)[:, None]
        with self.exp.lock:
            sp.C, sp.U = C, U
            sp.extra.clear()                            # live concepts are read again by the worn model

    def paint(self, walked):
        if OPT.no_paint:                                # no FLUX, so the eye has nothing to look at
            return
        if OPT.paint_frozen:
            with self.scar.off():
                return super().paint(walked)
        return super().paint(walked)

    def record(self, began, goal, knobs, here, who, action, spots, heard, unread, held):
        leg = super().record(began, goal, knobs, here, who, action, spots, heard, unread, held)
        self.lens.swap.use(self.lens.encoder)          # painting left FLUX on the card and Qwen in RAM
        spot = self.exp.body.p.copy()
        steps = [w['p'] for w in self.walked] or [spot]      # standing still wears the ground too
        began_wear = time.time()
        if self.scar.mode != 'off' and self.scar.wear > 0:
            for p in steps:                             # the leg's wear shared out over its steps
                self.scar.dent(p, self.W, 1.0 / len(steps))
            self.scar.relax(self.W, self.W0)
            self.follow(leg['n'])
        took = time.time() - began_wear
        for w in leg['walked_past'] + [leg['near'][0][0]]:
            self.visits[w] = self.visits.get(w, 0) + 1
        leg['wear'] = self.measure(spot, len(steps))
        leg['wear']['seconds'] = round(took, 1)
        leg['wear']['map_read_at_leg'] = self.map_read_at
        if OPT.probe_every and leg['n'] % OPT.probe_every == 0:
            leg['probe'] = self.probe()
        self.save_scar()
        self.trip.write()
        w = leg['wear']
        self.exp.event(f'wear {w["mode"]}: scar {w["scar_size"]:g}, words moved {w["moved_near"]:g} here, '
                       f'{w["moved_all"]:g} on average', 'world')
        print(f'    leg {leg["n"]} took {leg["seconds"]:g}s, plus {w["seconds"]:g}s to wear the map; '
              f'{w["neighbours_changed"]} of 8 neighbours differ from the old map', flush=True)
        return leg

    def measure(self, spot, steps):
        """Against the ruler. Distances are in units of the median word length."""
        sp, m = self.exp.sp, self.exp.sp.m
        cos0, cos1 = (self.C0 @ unit(spot)) / self.n0, sp.U @ unit(spot)
        k = min(8, len(cos0))
        near0, near1 = np.argsort(-cos0)[:k], np.argsort(-cos1)[:k]
        move = sp.C[self.sample] - self.C0[self.sample]
        common = move.mean(0)
        near_move = np.linalg.norm(sp.C[near0] - self.C0[near0], axis=1)
        return dict(mode=self.scar.mode, dents=self.scar.dents, steps_this_leg=steps,
                    scar_size=round(self.scar.size(), 4),
                    moved_near=round(float(near_move.mean()) / m, 4),
                    moved_all=round(float(np.linalg.norm(move, axis=1).mean()) / m, 4),
                    moved_together=round(float(np.linalg.norm(common)) / m, 4),       # the whole map sliding
                    moved_own=round(float(np.linalg.norm(move - common, axis=1).mean()) / m, 4),   # words shifting apart
                    nearest_now=[sp.words[i] for i in near1],
                    nearest_on_old_map=[sp.words[i] for i in near0],
                    neighbours_changed=int(k - len(set(near0.tolist()) & set(near1.tolist()))))

    def probe(self):
        """The same questions every time, nothing from the walk in them, and the concept probe."""
        replies = [self._ask(q) for q in ASK]
        out = dict(replies=replies, changed=sum(a != b for a, b in zip(replies, self.frozen_replies)),
                   surprise=self._surprise(), surprise_frozen=self.frozen_surprise)
        sets = self.sets or self.word_sets()
        out['concepts'] = self.concept_probe(sets)
        return out

    def word_sets(self):
        """The most visited places, and as many places that lie outside every visited place's nearest 2% of the
        words (300 of 13,371) on the ruler. The same seed picks the far ones, so the far set changes only when the visited set does."""
        sp = self.exp.sp
        visited = [w for w, _ in sorted(self.visits.items(), key=lambda kv: -kv[1]) if w in sp.index][:N_SET]
        if not visited:
            return [], []
        V = [sp.index[w] for w in visited]
        sims = (self.C0 @ (self.C0[V] / self.n0[V, None]).T) / self.n0[:, None]
        k = max(1, min(len(sp.words) // 45, len(sp.words) - 1))
        close = np.unique(np.argpartition(-sims, k, axis=0)[:k].ravel())
        allowed = np.setdiff1d(np.arange(len(sp.words)), close)
        allowed = [i for i in allowed if sp.words[i] not in self.visits]
        rng = np.random.default_rng(5)
        far = [sp.words[i] for i in rng.choice(allowed, min(N_SET, len(allowed)), replace=False)] if allowed else []
        return visited, far

    @torch.no_grad()
    def _logits(self, ids):
        return self.lm.model(input_ids=torch.tensor([ids], device=self.lm.dev), use_cache=False).logits[0].float()

    @torch.no_grad()
    def _word(self, w):
        """(kl, dlogp) for one word: how the worn model differs from the frozen one."""
        lm = self.lm
        if w not in self._cont:                         # the frozen model's own answer, made once
            ids = lm.enc(lm.chat_text(f'Tell me about {w}.', answer_prefix=''))
            with self.scar.off():
                pad = getattr(lm.tok, 'pad_token_id', None) or getattr(lm.tok, 'eos_token_id', None) or 0
                x = torch.tensor([ids], device=lm.dev)
                gen = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=24,
                                        do_sample=False, pad_token_id=pad)
            self._cont[w] = (ids, gen[0].tolist())
        prompt, full = self._cont[w]
        n = len(prompt)
        with self.scar.off():
            f = torch.log_softmax(self._logits(full)[n - 1:-1], -1)
        g = torch.log_softmax(self._logits(full)[n - 1:-1], -1)
        kl = float((f.exp() * (f - g)).sum(-1).mean()) if len(f) else 0.0
        word = lm.enc(' ' + w)
        d = 0.0
        for c in CARRIERS:
            ids = lm.enc(c) + word
            at = torch.arange(len(ids) - len(word) - 1, len(ids) - 1, device=lm.dev)
            tgt = torch.tensor(word, device=lm.dev)
            with self.scar.off():
                a = torch.log_softmax(self._logits(ids)[at], -1).gather(1, tgt[:, None]).sum()
            b = torch.log_softmax(self._logits(ids)[at], -1).gather(1, tgt[:, None]).sum()
            d += float(b - a) / len(CARRIERS)
        return kl, d

    def concept_probe(self, sets):
        res = {}
        if not (sets[0] and sets[1]):
            return None
        for name, words in zip(('visited', 'far'), sets):
            rows = {w: self._word(w) for w in words}
            res[name] = dict(words=words, kl=float(f'{np.mean([r[0] for r in rows.values()]):.3g}'),
                             dlogp=round(float(np.mean([r[1] for r in rows.values()])), 4),
                             each={w: [float(f'{k:.3g}'), round(d, 4)] for w, (k, d) in rows.items()})
        res['specificity'] = round(res['visited']['kl'] / max(res['far']['kl'], 1e-9), 3)
        res['dlogp_visited_minus_far'] = round(res['visited']['dlogp'] - res['far']['dlogp'], 4)
        return res

    def save_scar(self):
        if OPT.scar and OPT.wear == 0:
            return                                      # a loaded scar worn no further: keep the original file only
        path = os.path.join(self.folder, 'scar.npz')
        with open(path + '.tmp', 'wb') as f:
            visited, far = self.sets or self.word_sets()
            np.savez_compressed(f, T=self.scar.T, dents=self.scar.dents, block=self.lm.read,
                                layers=np.array(self.scar.layers), mode=self.scar.mode,
                                visited=np.array(visited, dtype=str), far=np.array(far, dtype=str))
        os.replace(path + '.tmp', path)

    def wander(self, minutes=0, legs=0):
        torch.manual_seed(OPT.walk_seed)                # the dice of the explorer's sampling
        super().wander(minutes, legs)
        self.lens.swap.use(self.lens.encoder)
        if self.trip.legs and self.map_moves and not self.exact and self.map_read_at < self.trip.legs[-1]['n']:
            self.follow(self.trip.legs[-1]['n'], force=True)
        if self.trip.legs:
            self.trip.legs[-1].setdefault('probe', self.probe())
        return self.trip.write()


def summarise(folders, scar_file):
    """Per condition: how often legs end on a place the scar's walk visited, how many places, the scar's probe."""
    old = np.load(scar_file)
    visited = {str(w) for w in old['visited']} if 'visited' in old.files else set()
    rows = {}
    for cond, runs in folders.items():
        per = []
        for name, folder in runs:
            with open(os.path.join(folder, 'trip.json'), encoding='utf-8') as f:
                trip = json.load(f)
            legs = trip['legs']
            ends = [leg['near'][0][0] for leg in legs]
            per.append(dict(run=name, folder=folder, legs=len(legs),
                            ended_on_visited=round(sum(e in visited for e in ends) / max(len(legs), 1), 3),
                            passed_visited=round(sum(bool(visited & set(leg['walked_past'])) for leg in legs)
                                                 / max(len(legs), 1), 3),
                            places=len(set(ends)), path=ends,
                            surprise=(legs[-1].get('probe') or {}).get('surprise') if legs else None))
        probe = None
        if runs:
            with open(os.path.join(runs[0][1], 'trip.json'), encoding='utf-8') as f:
                probe = json.load(f)['settings'].get('scar_probe')
        rows[cond] = dict(ended_on_visited=round(float(np.mean([r['ended_on_visited'] for r in per])), 3),
                          passed_visited=round(float(np.mean([r['passed_visited'] for r in per])), 3),
                          places=round(float(np.mean([r['places'] for r in per])), 1),
                          probe=None if probe is None else dict(specificity=probe['specificity'],
                                                                kl_visited=probe['visited']['kl'],
                                                                kl_far=probe['far']['kl'],
                                                                dlogp_visited_minus_far=probe['dlogp_visited_minus_far']),
                          runs=per)
    return dict(scar=scar_file, visited=sorted(visited), conditions=rows)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--mode', choices=MODES, default=OPT.mode)
    ap.add_argument('--wear', type=float, default=OPT.wear, help='how much one leg takes or adds, shared over its steps')
    ap.add_argument('--recover', type=float, default=OPT.recover, help='share of the scar that fades each leg')
    ap.add_argument('--budget', type=float, default=OPT.budget, help='largest size of the whole scar')
    ap.add_argument('--layers', default=None, help=f'blocks whose MLP wears: 8, 0-8, 8-20, 0,4,8 (default {LAYERS})')
    ap.add_argument('--reread', type=int, default=OPT.reread, help='re-read the map every N legs (layers before 8)')
    ap.add_argument('--scar', help='start from a saved scar.npz')
    ap.add_argument('--rotate', nargs='?', const='words', choices=('words', 'full'),
                    help='turn the loaded scar: inside the words\' own directions (default) or in all of them')
    ap.add_argument('--greedy', action='store_true', help='the explorer always takes its likeliest words')
    ap.add_argument('--walk-seed', type=int, default=0, help='the dice of the explorer when not greedy')
    ap.add_argument('--tag', default='', help='name the run folder with this instead of the mode')
    ap.add_argument('--probe-every', type=int, default=None,
                    help='measure every N legs (default 5 headless, 0 on the page: each probe pauses 20-60 s)')
    ap.add_argument('--paint-frozen', action='store_true', help='paint with the unworn Qwen')
    ap.add_argument('--no-paint', action='store_true', help='walk and wear only: no pictures and no eye')
    ap.add_argument('--arms', help='headless only: several modes one after another, e.g. off,erode,random')
    ap.add_argument('--compare', metavar='SCAR', help='headless only: no scar, the scar and the rotated scar')
    ap.add_argument('--seeds', default='', help='with --compare: dice for sampled walks besides the greedy one, e.g. 1,2')
    own, rest = ap.parse_known_args(argv)
    if own.probe_every is None:
        own.probe_every = OPT.probe_every if '--headless' in rest else 0
    if '-h' in rest or '--help' in rest:
        print(__doc__)
        ap.print_help()

    def child(extra):                                   # one process each: a clean card and a fresh model
        cmd = [sys.executable, os.path.abspath(__file__), *rest, '--recover', str(own.recover),
               '--budget', str(own.budget), '--probe-every', str(own.probe_every), '--reread', str(own.reread),
               *extra]
        if own.layers is not None:
            cmd += ['--layers', own.layers]
        if own.no_paint:
            cmd += ['--no-paint']
        return subprocess.run(cmd).returncode

    if own.arms or own.compare:
        if '--headless' not in rest:
            raise SystemExit('--arms and --compare need --headless')
        if not any(x.startswith(('--legs', '--minutes')) for x in rest):
            raise SystemExit('--arms and --compare need --legs or --minutes, or the first run never ends')
    if own.arms:
        arms = [m.strip() for m in own.arms.split(',') if m.strip()]
        if any(m not in MODES for m in arms):
            raise SystemExit(f'--arms takes modes from {", ".join(MODES)}')
        for mode in arms:
            print(f'\n=== {mode} ===', flush=True)
            extra = ['--mode', mode, '--wear', str(own.wear), '--walk-seed', str(own.walk_seed)]
            if own.scar:
                extra += ['--scar', own.scar]
            if own.greedy:
                extra += ['--greedy']
            if own.rotate:
                extra += ['--rotate', own.rotate]
            if child(extra):
                raise SystemExit(f'the {mode} arm failed')
        return
    if own.compare:
        runs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
        stamp = time.strftime('%H%M%S')
        dice = [('greedy', ['--greedy'])] + [(f'seed{d}', ['--walk-seed', d.strip()])
                                             for d in own.seeds.split(',') if d.strip()]
        conds = [('none', []), ('scar', ['--scar', own.compare]),
                 ('rotated', ['--scar', own.compare, '--rotate', own.rotate or 'words'])]
        folders = {c: [] for c, _ in conds}
        for name, how in dice:
            for cond, extra in conds:
                tag = f'cmp{stamp}-{cond}-{name}'
                print(f'\n=== {cond}, {name} ===', flush=True)
                if child(['--mode', 'off', '--wear', '0', '--tag', tag, *extra, *how]):
                    raise SystemExit(f'the {cond} {name} run failed')
                found = sorted(f for f in os.listdir(runs_dir) if f.endswith('_' + tag))
                folders[cond].append((name, os.path.join(runs_dir, found[-1])))
        out = summarise(folders, own.compare)
        path = os.path.join(runs_dir, f'compare_{time.strftime("%Y%m%d")}-{stamp}.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print('\ncondition   ended on visited   passed visited   places   specificity   kl visited / far')
        for cond, r in out['conditions'].items():
            p = r['probe'] or {}
            print(f'{cond:10s}  {r["ended_on_visited"]:16.3f}   {r["passed_visited"]:14.3f}   {r["places"]:6.1f}   '
                  f'{str(p.get("specificity", "-")):>11s}   {p.get("kl_visited", "-")} / {p.get("kl_far", "-")}')
        print(f'Written: {path}')
        return
    for name in ('mode', 'wear', 'recover', 'budget', 'scar', 'probe_every', 'no_paint', 'layers', 'reread', 'rotate',
                 'greedy', 'walk_seed', 'tag', 'paint_frozen'):
        setattr(OPT, name, getattr(own, name))
    OPT.wear = float(np.clip(OPT.wear, 0.0, 0.5))
    if OPT.rotate and not OPT.scar:
        raise SystemExit('--rotate turns a loaded scar: give --scar too')
    if not any(x.startswith('--port') for x in rest):
        rest += ['--port', '8031']
    if not any(x.startswith(('--more', '--words')) for x in rest):
        rest += ['--more', '0']                         # the model's own words, not the name-filled frequency list
    if own.no_paint:
        rest += ['--eye', 'off']
    torch.manual_seed(OPT.walk_seed)
    loose.Loose = Wearing
    try:
        loose.main(rest)
    finally:
        loose.Loose = Base


if __name__ == '__main__':
    main()