"""The landscape (Qwen's block-8 concept space) and the explorer's body in it.

Space
    Every concept is its block-8 state, centred by the mean of the 8,000 words. A spot is any vector in that
    2048-dimensional space, not only a word. Nearness is cosine. The 3D picture is ConceptEyeTaxonomy2's PCA
    layout of the words; a spot that is not a word is drawn at the softmax-weighted mean of its nearest
    words' places. The picture is a map; the walking happens in 2048 dimensions.

Body
    The explorer stands at a spot p and faces along a 2D plane cut through the space: u is the way it faced
    when the plane was cut, v points toward whatever it turned to face. The heading ring (ring.py, the fly's
    ellipsoid body from MotorCircuitLLM2Claude) holds the angle inside that plane and does every turn.
    Forward is cos(h) u + sin(h) v. Where a landmark lies relative to the body is the fly's vector step,
    arg(z_landmark * conj(z_heading)), from the landmark's projection on the plane.

    A plane through 2048 dimensions has no natural left and right. "Right" is the side of v, and when a new
    plane is cut, v's sign is chosen to agree with the old v, so "right" stays roughly the same side as the
    explorer moves on.
"""
import hashlib
import json
import os
import numpy as np

from ring import HeadingRing, wrap

HERE = os.path.dirname(os.path.abspath(__file__))


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-9)


class Space:
    def __init__(self, lm, words_file=os.path.join(HERE, "data", "words.json"), limit=None, cache_dir=None):
        with open(words_file, encoding="utf-8") as f:
            data = json.load(f)
        n = len(data["w"]) if limit is None else min(limit, len(data["w"]))
        self.words = data["w"][:n]
        self.lexnames = data["lex"]
        self.lex = data["lexi"][:n]
        self.kind = data["kind"][:n]
        self.P = np.asarray(data["p"], np.float32).reshape(-1, 3)[:n]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.lm = lm
        R = self._read_all(cache_dir)
        self.mu = R.mean(0)
        self.C = R - self.mu
        nr = np.linalg.norm(self.C, axis=1)
        self.m = float(np.median(nr))
        self.U = self.C / np.maximum(nr, 1e-9)[:, None]
        self.extra = {}                       # concepts read live (not among the 8,000 words)

    def _read_all(self, cache_dir):
        d = self.lm.model.config.hidden_size
        key = hashlib.md5((getattr(self.lm.model.config, "_name_or_path", "") + str(d) + str(self.lm.read)
                           + "|".join(self.words)).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f"states_{key}.npy") if cache_dir else None
        if path and os.path.exists(path):
            return np.load(path)
        parts = []
        for i in range(0, len(self.words), 4000):
            parts.append(self.lm.states(self.words[i:i + 4000]))
            print(f'  Qwen has read {min(i + 4000, len(self.words))} of {len(self.words)} words', flush=True)
        R = np.concatenate(parts)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.save(path, R)
        return R

    # ------------------------------------------------------------------ concepts and spots
    def clean(self, concept):
        c = " ".join(str(concept).strip().strip(".,;:!?\"'()[]").lower().split()[:3])
        return c

    def vec(self, concept):
        """Centred block-8 state of a concept: one of the 8,000 words, or read from Qwen on the spot."""
        c = self.clean(concept)
        if not c:
            return None
        if c in self.index:
            return self.C[self.index[c]]
        if c not in self.extra:
            self.extra[c] = self.lm.states([c])[0] - self.mu
        return self.extra[c]

    def nearest(self, p, k=8):
        cos = self.U @ unit(p)
        ix = np.argpartition(-cos, min(k, len(cos) - 1))[:k]
        ix = ix[np.argsort(-cos[ix])]
        return [(self.words[i], float(cos[i]), int(i)) for i in ix]

    def to3d(self, p, k=12, sharp=25.0):
        cos = self.U @ unit(p)
        ix = np.argpartition(-cos, min(k, len(cos) - 1))[:k]
        w = np.exp(sharp * (cos[ix] - cos[ix].max()))
        return (w[:, None] * self.P[ix]).sum(0) / w.sum()

    def raw(self, p):
        """The spot as a residual-stream vector to write into Qwen: the word mean plus p, rescaled to the
        median word length (a blend of words is shorter than a word; norm-matched as in ConceptEye)."""
        return self.mu + p * (self.m / max(float(np.linalg.norm(p)), 1e-9))


SIDES = [(22.5, "straight ahead"), (67.5, "ahead and to the {s}"), (112.5, "to my {s}"),
         (157.5, "behind me and to the {s}"), (180.1, "behind me")]


class Body:
    def __init__(self, space, start, seed=0):
        self.sp = space
        self.rng = np.random.default_rng(seed)
        self.ring = HeadingRing(n=64, kappa=4.0, heading=0.0)
        self.p = space.vec(start).copy()
        self.here_name = start
        d = len(self.p)
        self.u = unit(self.rng.standard_normal(d))
        self.v = unit(self._orth(self.rng.standard_normal(d), self.u))
        self.facing = "nowhere yet"            # what the plane's u was aimed at
        self.toward = "nowhere yet"            # what the plane's v was aimed at
        self.trail = [space.to3d(self.p).tolist()]

    @staticmethod
    def _orth(w, u):
        return w - (w @ u) * u

    @property
    def heading(self):
        return self.ring.heading

    def forward(self):
        h = self.heading
        return np.cos(h) * self.u + np.sin(h) * self.v

    def recut(self, label, target):
        """Cut a new plane through the current forward direction and the target. Returns the target's
        angle in the new plane (the turn the ring must make). The ring is reset to 0 = the old forward."""
        f = self.forward()
        w = self._orth(target - self.p, f)
        if np.linalg.norm(w) < 1e-6 * self.sp.m:
            w = self._orth(self.rng.standard_normal(len(f)), f)
        v = unit(w)
        if v @ self.v < 0:            # keep "right" on the same side as before
            v = -v
        if self.toward != label:
            self.facing = self.toward
        self.toward = label
        self.u, self.v = unit(f), v
        self.ring.set(0.0)
        d = target - self.p
        return float(np.arctan2(d @ self.v, d @ self.u))

    def turn(self, delta):
        self.ring.turn(delta)

    def step(self, size):
        self.p = self.p + size * self.forward()
        self.trail.append(self.sp.to3d(self.p).tolist())
        self.trail = self.trail[-600:]

    # ------------------------------------------------------------------ the felt sense
    def bearing(self, x):
        """Where x lies relative to the body: egocentric angle (radians, + = right), distance in units of the
        median word length, and how much of the way to it lies inside the current plane (0..1)."""
        d = x - self.p
        a, b = float(d @ self.u), float(d @ self.v)
        inplane = np.hypot(a, b)
        dist = float(np.linalg.norm(d))
        ego = float(wrap(np.arctan2(b, a) - self.heading))
        return {"ego": ego, "dist": dist / self.sp.m, "inplane": inplane / max(dist, 1e-9)}

    @staticmethod
    def phrase(label, b):
        deg = abs(np.degrees(b["ego"]))
        side = "right" if b["ego"] > 0 else "left"
        where = next(t for lim, t in SIDES if deg < lim).format(s=side)
        far = "very close" if b["dist"] < 0.35 else "near" if b["dist"] < 0.8 else "some way off" if b["dist"] < 1.2 else "far"
        s = f'"{label}" is {where}, {far}'
        if b["inplane"] < 0.5:
            s += ", but most of the way to it runs outside my plane"
        return s
