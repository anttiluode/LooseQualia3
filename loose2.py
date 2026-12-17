"""loose2: LooseQualia 3 where walking wears the map. loose.py is not changed; this file sits beside it.

    python3.13 loose2.py                                   the page, at http://127.0.0.1:8031
    python3.13 loose2.py --headless --minutes 30           no page, writes trip.json
    python3.13 loose2.py --headless --minutes 30 --no-paint --more 0     the quick way to study wear
    python3.13 loose2.py --headless --legs 60 --arms off,erode,random,reinforce
    python3.13 loose2.py --headless --legs 20 --scar runs/<run>/scar.npz --wear 0      an old scar, not worn further
    python3.13 loose2.py --tiny --headless --legs 3        plumbing check

All other options are loose.py's. Do not run it at the same time as loose.py on one 12 GB card.

What wears
    Block 8 (the block the landscape is read after) adds to the state through two matrices, attention's o_proj and
    the MLP's down_proj. With a unit direction c where the explorer stepped, both are changed as
        W' = (I - a c c^T) W            erode
        W' = (I + a c c^T) W            reinforce
    and the changes compound, T <- (I -+ a c c^T) T, W' = T W. It is applied to the two layers' outputs, which is
    the same arithmetic as editing W and leaves the weights on disk and in memory as they were.

The map moves with it, exactly
    Both matrices only add to block 8's output, so a word's new state is its old state minus what T takes out of
    what the two matrices wrote there. Those writes are stored once per word (one more read at the first start),
    and every dent then updates all the words by arithmetic.

What stays frozen
    The ruler (the original map and its centre), what the model "calls" a spot, and the painter's reading of Qwen.
    The explorer's own thinking, LISTEN, newly read concepts and the walking map are worn.

The control
    random: the same walk makes the same sizes of dents, all turned by one fixed random rotation Q, so the scar is
    Q T Q^T: equal in size and shape, unrelated in direction.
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
OPT = argparse.Namespace(mode='erode', wear=0.05, recover=0.01, budget=6.0, scar=None, probe_every=5, no_paint=False)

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
    """The accumulated change T (identity at the start), hooked onto the two writers of the read block."""

    def __init__(self, lm, mode, wear, recover, budget, seed=11):
        self.lm, self.mode, self.wear, self.recover, self.budget = lm, mode, wear, recover, budget
        d = lm.model.config.hidden_size
        self.d, self.on, self.dents = d, True, 0
        self.T = np.eye(d, dtype=np.float32)
        self.Q = None
        if mode == 'random':
            q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
            self.Q = (q * np.sign(np.diag(r))).astype(np.float32)
        self._t = None                                  # T on the device, rebuilt after each change
        block = lm.layers[lm.read]
        self.writers = (block.self_attn.o_proj, block.mlp.down_proj)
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

    def dent(self, p, writes):
        """One footprint at spot p. `writes` is (rows of the writers' output as worn now), changed in place too."""
        c = self.direction(p).astype(np.float32)
        a = self.wear if self.mode == 'reinforce' else -self.wear
        self.T += a * np.outer(c, c @ self.T)
        along = writes @ c
        for s in range(0, len(writes), 8000):          # in pieces, so 60,000 words need no second copy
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
            writes *= keep
            writes += (1.0 - keep) * original
            self._t = None

    def size(self):
        return float(np.linalg.norm(self.T - np.eye(self.d, dtype=np.float32)))

    def close(self):
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def read_writes(lm, words, batch=128):
    """What the two writers add to block 8 at each word's last token, in "Item: <word>". float32 [n, d]."""
    pre = lm.prefix()
    seqs = [lm.enc(' ' + w.strip()) for w in words]
    out = np.zeros((len(seqs), lm.model.config.hidden_size), np.float32)
    by_len = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)
    block, got, done = lm.layers[lm.read], {}, 0

    def grab(name):
        return lambda m, i, o: got.__setitem__(name, o[:, -1].float().cpu())
    hooks = [block.self_attn.o_proj.register_forward_hook(grab('a')), block.mlp.down_proj.register_forward_hook(grab('m'))]
    try:
        for _, rows in by_len.items():
            for s0 in range(0, len(rows), batch):
                part = rows[s0:s0 + batch]
                lm.model.model(input_ids=torch.tensor([pre + seqs[i] for i in part], device=lm.dev), use_cache=False)
                out[part] = (got['a'] + got['m']).numpy()
                done += len(part)
                if done // 4000 != (done - len(part)) // 4000:
                    print(f'  reading what block {lm.read} writes: {done} of {len(seqs)} words', flush=True)
    finally:
        for h in hooks:
            h.remove()
    return out


class Wearing(Base):
    def __init__(self, lens, *args, **kw):
        super().__init__(lens, *args, **kw)
        sp = self.exp.sp
        key = hashlib.md5((getattr(self.lm.model.config, '_name_or_path', '') + str(sp.C.shape[1]) + str(self.lm.read)
                           + '|'.join(sp.words)).encode()).hexdigest()[:10]
        path = os.path.join(self.runs, f'writes_{key}.npy')
        if os.path.exists(path):
            self.W0 = np.load(path)
        else:
            self.W0 = read_writes(self.lm, sp.words)
            np.save(path, self.W0)
        self.W = self.W0.copy()                         # the writes as the worn model makes them
        self.C0 = sp.C.copy()                           # the ruler
        self.n0 = np.maximum(np.linalg.norm(self.C0, axis=1), 1e-9)
        self.sample = np.linspace(0, len(sp.words) - 1, min(1000, len(sp.words))).astype(int)

        folder = self.folder + f'_{OPT.mode}'
        os.replace(self.folder, folder)
        self.folder = self.trip.folder = folder

        self.scar = Scar(self.lm, OPT.mode, OPT.wear, OPT.recover, OPT.budget)
        read_spot = self.lm.read_spot

        def frozen_read(*a, **k):
            with self.scar.off():
                return read_spot(*a, **k)
        self.lm.read_spot = frozen_read

        with self.scar.off():
            self.frozen_replies = [self._ask(q) for q in ASK]
            self.frozen_surprise = self._surprise()
        if OPT.scar:
            old = np.load(OPT.scar)
            self.scar.T, self.scar.dents = old['T'].astype(np.float32), int(old['dents'])
            self.W = self.W0 @ self.scar.T.T
            self._move_map()
        self.trip.settings.update(wear_mode=OPT.mode, wear=OPT.wear, recover=OPT.recover, budget=OPT.budget,
                                  scar_loaded=OPT.scar, block=self.lm.read,
                                  frozen=dict(replies=self.frozen_replies, surprise=self.frozen_surprise))
        self.exp.event(f'wear: {OPT.mode}, {OPT.wear:g} per step', 'world')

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

    def _move_map(self):
        sp = self.exp.sp
        C = self.C0 + (self.W - self.W0)
        U = C / np.maximum(np.linalg.norm(C, axis=1), 1e-9)[:, None]
        with self.exp.lock:
            sp.C, sp.U = C, U
            sp.extra.clear()                            # live concepts are read again by the worn model

    def paint(self, walked):
        if OPT.no_paint:                                # no FLUX, so the eye has nothing to look at
            return
        with self.scar.off():
            super().paint(walked)

    def record(self, began, goal, knobs, here, who, action, spots, heard, unread, held):
        leg = super().record(began, goal, knobs, here, who, action, spots, heard, unread, held)
        spot = self.exp.body.p.copy()
        steps = [w['p'] for w in self.walked] or [spot]      # standing still wears the ground too
        began_wear = time.time()
        if self.scar.mode != 'off' and self.scar.wear > 0:
            for p in steps:
                self.scar.dent(p, self.W)
            self.scar.relax(self.W, self.W0)
            self._move_map()
        took = time.time() - began_wear
        leg['wear'] = self.measure(spot, len(steps))
        leg['wear']['seconds'] = round(took, 1)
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
        """The same questions every time, nothing from the walk in them."""
        replies = [self._ask(q) for q in ASK]
        return dict(replies=replies, changed=sum(a != b for a, b in zip(replies, self.frozen_replies)),
                    surprise=self._surprise(), surprise_frozen=self.frozen_surprise)

    def save_scar(self):
        path = os.path.join(self.folder, 'scar.npz')
        with open(path + '.tmp', 'wb') as f:
            np.savez_compressed(f, T=self.scar.T, dents=self.scar.dents, block=self.lm.read)
        os.replace(path + '.tmp', path)

    def wander(self, minutes=0, legs=0):
        super().wander(minutes, legs)
        if self.trip.legs:
            self.trip.legs[-1].setdefault('probe', self.probe())
        return self.trip.write()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--mode', choices=MODES, default=OPT.mode)
    ap.add_argument('--wear', type=float, default=OPT.wear, help='how much each step takes or adds (0 to 0.5)')
    ap.add_argument('--recover', type=float, default=OPT.recover, help='share of the scar that fades each leg')
    ap.add_argument('--budget', type=float, default=OPT.budget, help='largest size of the whole scar')
    ap.add_argument('--scar', help='start from a saved scar.npz')
    ap.add_argument('--probe-every', type=int, default=OPT.probe_every)
    ap.add_argument('--no-paint', action='store_true', help='walk and wear only: no pictures and no eye')
    ap.add_argument('--arms', help='headless only: several modes one after another, e.g. off,erode,random')
    own, rest = ap.parse_known_args(argv)
    if '-h' in rest or '--help' in rest:
        print(__doc__)
        ap.print_help()
    if own.arms:
        arms = [m.strip() for m in own.arms.split(',') if m.strip()]
        if '--headless' not in rest or any(m not in MODES for m in arms):
            raise SystemExit(f'--arms needs --headless and modes from {", ".join(MODES)}')
        if not any(x.startswith(('--legs', '--minutes')) for x in rest):
            raise SystemExit('--arms needs --legs or --minutes, or the first arm never ends')
        for mode in arms:                               # one process each: a clean card and a fresh model
            print(f'\n=== {mode} ===', flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), *rest, '--mode', mode, '--wear', str(own.wear),
                   '--recover', str(own.recover), '--budget', str(own.budget), '--probe-every', str(own.probe_every)]
            if own.scar:
                cmd += ['--scar', own.scar]
            if own.no_paint:
                cmd += ['--no-paint']
            if subprocess.run(cmd).returncode:
                raise SystemExit(f'the {mode} arm failed')
        return
    for name in ('mode', 'wear', 'recover', 'budget', 'scar', 'probe_every', 'no_paint'):
        setattr(OPT, name, getattr(own, name))
    OPT.wear = float(np.clip(OPT.wear, 0.0, 0.5))
    if not any(x.startswith('--port') for x in rest):
        rest += ['--port', '8031']
    if own.no_paint:
        rest += ['--eye', 'off']
    torch.manual_seed(0)                                # arms start from the same dice
    loose.Loose = Wearing
    try:
        loose.main(rest)
    finally:
        loose.Loose = Base


if __name__ == '__main__':
    main()
