"""Footprints that fade, so it does not keep going back to the same subjects.

Wherever the explorer steps, the MLPs of blocks 0 to 8 write a little less in that direction:
    W' = (I - a c c^T) W            c: unit direction of the spot, a: the leg's wear shared over its steps
The whole change T is kept in one matrix, part of it fades every leg, and its size is capped by a budget. The
weights themselves are not edited, and closing the program forgets everything. The map the explorer walks on is
read again from the worn model every few legs. What the model "calls" a spot is still read unworn.
"""
import contextlib

import numpy as np
import torch

from space import unit

LAYERS = range(9)
REREAD = 5          # legs between two reads of the map


class _Stop(Exception):
    pass


@torch.no_grad()
def read_states(lm, words, batch=128):
    """Block 8's output at each word's last token in "Item: <word>" (the read space.Space makes), stopping there."""
    pre = lm.prefix()
    seqs = [lm.enc(' ' + w.strip()) for w in words]
    out = np.zeros((len(seqs), lm.model.config.hidden_size), np.float32)
    by_len = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)
    got, done = {}, 0

    def grab(m, i, o):
        got['h'] = (o[0] if isinstance(o, (tuple, list)) else o)[:, -1].float().cpu()
        raise _Stop
    hook = lm.layers[lm.read].register_forward_hook(grab)
    try:
        for rows in by_len.values():
            for s0 in range(0, len(rows), batch):
                part = rows[s0:s0 + batch]
                try:
                    lm.model.model(input_ids=torch.tensor([pre + seqs[i] for i in part], device=lm.dev),
                                   use_cache=False)
                except _Stop:
                    pass
                out[part] = got['h'].numpy()
                done += len(part)
                if done // 8000 != (done - len(part)) // 8000:
                    print(f'  the worn model reads the words again: {done} of {len(seqs)}', flush=True)
    finally:
        hook.remove()
    return out


class Wear:
    def __init__(self, lm, space, wear=0.2, recover=0.05, budget=1.15):
        self.lm, self.sp, self.wear, self.recover, self.budget = lm, space, wear, recover, budget
        self.layers = [i for i in LAYERS if len(lm.layers) > LAYERS[-1]] or [lm.read]      # the tiny test model
        self.d = lm.model.config.hidden_size
        self.T = np.eye(self.d, dtype=np.float32)
        self.on, self.dents, self.legs, self._t = True, 0, 0, None
        self.hooks = [lm.layers[i].mlp.down_proj.register_forward_hook(self._apply) for i in self.layers]
        read_spot = lm.read_spot

        def unworn(*a, **k):
            with self.off():
                return read_spot(*a, **k)
        lm.read_spot = unworn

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

    def size(self):
        return float(np.linalg.norm(self.T - np.eye(self.d, dtype=np.float32)))

    def leg(self, spots):
        """Wear where this leg went (standing still wears the ground too), let old marks fade, and every REREAD
        legs move the map. True if the map was read again. Qwen must be on the card."""
        for p in spots:
            c = unit(np.asarray(p, np.float32)).astype(np.float32)
            self.T -= self.wear / len(spots) * np.outer(c, c @ self.T)
            self.dents += 1
        identity = np.eye(self.d, dtype=np.float32)
        keep = min(1.0 - self.recover, self.budget / max(self.size(), 1e-9))
        self.T = identity + keep * (self.T - identity)
        self._t = None
        self.legs += 1
        if self.legs % REREAD:
            return False
        C = read_states(self.lm, self.sp.words) - self.sp.mu
        self.sp.C, self.sp.U = C, C / np.maximum(np.linalg.norm(C, axis=1), 1e-9)[:, None]
        self.sp.extra.clear()                                  # live concepts are read again too
        return True
