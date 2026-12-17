"""One expedition: a Qwen explorer walking through Qwen's block-8 concept space.

Who does what
    Qwen (as explorer)   reads where it stands, what it feels and what happened, and chooses one action
    heading ring          every turn; holds which way the body faces inside its plane
    body (space.Body)     walking in straight steps through 2048 dimensions
    Qwen (as host)        says what every spot is, from the spot alone written after block 8
    instrument            logs where the host's reading changes (a crossing) and runs the LISTEN test
"""
import threading
import time
import numpy as np

import brain as B
from space import Body, unit

LISTEN_PROMPT = "Say what is on your mind right now, in one or two sentences."
GOALS = [
    "Wander, and find the strangest place you can.",
    "Find where physical warmth becomes emotional warmth.",
    "Find the border between remembering and imagining.",
    "Find what separates a living thing from a machine.",
    "Find a place that makes the model talk about the sea.",
    "Find where you yourself live inside this model.",
]


class Expedition:
    def __init__(self, lm, space, goal=GOALS[0], start="thought", seed=0, step_delay=0.35, steer=1.0):
        self.lm, self.sp = lm, space
        start = start if start in space.index else space.words[0]
        self.body = Body(space, start, seed=seed)
        self.rng = np.random.default_rng(seed + 1)
        self.goal = goal
        self.lock = threading.RLock()
        self.step_delay = step_delay
        self.steer = steer
        self.paused = False
        self.events, self.journal, self.recent = [], [], []
        self.crossings, self.listens = [], []
        self.markers = {"home": (start, self.body.p.copy())}
        self.dest = None
        self.places = set()
        self.history = []
        self.thought, self.reply_text, self.doing = "", "", "waking up"
        self.stats = {"decisions": 0, "unparsed": 0, "steps": 0, "turns": 0, "crossings": 0, "listens": 0,
                      "live_concepts": 0}
        self.queue = []
        self.whisper = ""
        self.read, self.near = {}, []
        self.last_actions = []
        self._plain_said = None
        self.observe(first=True)
        self.event(f'Woke up at "{start}".', "world")

    # ------------------------------------------------------------------ bookkeeping
    def event(self, text, who="world"):
        with self.lock:
            self.events.append({"t": round(time.time(), 2), "who": who, "text": text})
            self.events = self.events[-80:]

    def note(self, text, who):
        with self.lock:
            self.journal.append({"n": self.stats["steps"], "who": who, "text": text,
                                 "where": self.near[0][0] if self.near else "",
                                 "pos": self.body.trail[-1]})
            self.journal = self.journal[-200:]

    def wait(self, k=1.0):
        t = self.step_delay * k
        while t > 0:
            time.sleep(min(0.05, t))
            t -= 0.05
            while self.paused:
                time.sleep(0.1)

    # ------------------------------------------------------------------ perception
    def observe(self, first=False):
        near = self.sp.nearest(self.body.p, 8)
        read = self.lm.read_spot([self.sp.raw(self.body.p)])[0]
        with self.lock:
            self.near, self.read = near, read
            self.places.add(near[0][0])
            name = (read["name"]["cal"] or read["name"]["raw"] or [("?", 0)])[0][0]
            if not first and self.history and name != self.history[-1] and name not in self.history[-3:]:
                txt = f'The model\'s reading changed from "{self.history[-1]}" to "{name}" near "{near[0][0]}".'
                self.crossings.append({"pos": self.body.trail[-1], "from": self.history[-1], "to": name,
                                       "n": self.stats["steps"]})
                self.crossings = self.crossings[-120:]
                self.stats["crossings"] += 1
                self.recent.append(txt)
                self.note(txt, "instrument")
            self.history = (self.history + [name])[-12:]

    def landmarks(self):
        out = []
        if self.dest:
            out.append(self.dest)
        for lbl in (self.body.toward, self.body.facing):
            if lbl and lbl != "nowhere yet" and not any(lbl == o[0] for o in out):
                v = self.markers[lbl][1] if lbl in self.markers else self.sp.vec(lbl)
                if v is not None:
                    out.append((lbl, v))
        for name, (_, v) in self.markers.items():
            if not any(name == o[0] for o in out):
                out.append((name, v))
        return out[:5]

    def feel(self):
        return [Body.phrase(lbl, self.body.bearing(v)) for lbl, v in self.landmarks()]

    # ------------------------------------------------------------------ the mind
    def think(self):
        if self.queue:
            with self.lock:
                a = self.queue.pop(0)
            self.event(f"You sent the explorer: {a['op'].upper()} {a.get('a', '')}".strip(), "you")
            self.act(a, by="you")
            return "user"
        with self.lock:
            nudge = ""
            if len(self.last_actions) >= 3 and len(set(self.last_actions[-3:])) == 1:
                nudge = "You have chosen the same action three times in a row. Something different may teach you more."
            if self.whisper:
                nudge = (nudge + "\n" if nudge else "") + f'A voice from outside the model says: "{self.whisper}"'
                self.whisper = ""
            near = [w for w, _, _ in self.near]
            prompt = B.build(self.goal, near, self.read, self.feel(), self.recent,
                             [j["text"] for j in self.journal if j["who"] == "explorer"],
                             self.stats["steps"], len(self.places), nudge)
            self.doing = "thinking"
        text = self.lm.reply(prompt, max_new_tokens=80)
        thought, a = B.parse(text)
        with self.lock:
            self.stats["decisions"] += 1
            self.reply_text = text
            if thought:
                self.thought = thought
        if a is None:
            with self.lock:
                self.stats["unparsed"] += 1
            self.event(f"(reply not understood, stepping forward: {text[:90]!r})", "world")
            a = {"op": "forward"}
        else:
            self.event(f"{thought}  →  {self.describe(a)}", "explorer")
        self.act(a, by="explorer")
        return "explorer"

    @staticmethod
    def describe(a):
        op = a["op"]
        if op == "bridge":
            return f'BRIDGE {a["a"]} TO {a["b"]}'
        if op == "turn":
            return f'TURN {a["a"].upper()}'
        return (op.upper() + " " + a.get("a", "")).strip()

    # ------------------------------------------------------------------ actions
    def act(self, a, by):
        op = a["op"]
        with self.lock:
            self.last_actions.append(self.describe(a))
            self.last_actions = self.last_actions[-6:]
            self.doing = self.describe(a)
        if op == "go":
            self.go(a["a"])
        elif op == "bridge":
            if self.go(a["a"]):
                self.recent.append(f'Walking the road from "{a["a"]}" to "{a["b"]}".')
                self.go(a["b"], survey=True)
        elif op == "turn":
            self.turn(np.pi / 4 if a["a"] == "right" else -np.pi / 4)
            self.recent.append(f"Turned {a['a']}.")
        elif op == "forward":
            self.walk(1, 0.25 * self.sp.m)
            self.recent.append("Took a step forward.")
        elif op == "listen":
            self.listen()
        elif op == "mark":
            with self.lock:
                self.markers[a["a"]] = (self.near[0][0], self.body.p.copy())
            self.recent.append(f'Left the marker "{a["a"]}" here.')
            self.event(f'Marker "{a["a"]}" left near "{self.near[0][0]}".', "world")
        elif op == "return":
            if a["a"] in self.markers:
                self.go(a["a"], vec=self.markers[a["a"]][1])
            else:
                self.recent.append(f'There is no marker called "{a["a"]}".')
        elif op == "note":
            self.note(a["a"], who="explorer" if by == "explorer" else "you")
            self.recent.append(f"Wrote in the journal: {a['a']}")
        with self.lock:
            self.recent = self.recent[-8:]
            self.doing = "pausing"

    def turn(self, delta):
        with self.lock:
            self.body.turn(delta)
            self.stats["turns"] += 1
        self.wait(0.8)

    def walk(self, n, size):
        for _ in range(n):
            with self.lock:
                self.body.step(size)
                self.stats["steps"] += 1
            self.observe()
            self.wait()

    def go(self, label, survey=False, vec=None):
        x = vec if vec is not None else self.sp.vec(label)
        if x is None:
            self.recent.append(f'Could not find "{label}".')
            return False
        if vec is None and self.sp.clean(label) not in self.sp.index:
            with self.lock:
                self.stats["live_concepts"] += 1
        with self.lock:
            self.dest = (label, x)
            dist = float(np.linalg.norm(x - self.body.p))
        if dist < 0.08 * self.sp.m:
            self.recent.append(f'Already at "{label}".')
            return True
        with self.lock:
            angle = self.body.recut(label, x)
        # turn the way a body turns: 45-degree steps, then the remainder
        while abs(angle) > np.pi / 4 + 1e-6:
            d = np.pi / 4 if angle > 0 else -np.pi / 4
            self.turn(d)
            angle -= d
        if abs(angle) > 1e-6:
            self.turn(angle)
        n = 12 if survey else 7
        self.walk(n, dist / n)
        with self.lock:
            self.recent.append(f'Arrived at "{label}".' if not survey else f'Reached "{label}" at the end of the road.')
        return True

    def listen(self):
        """The model talks while the explorer's spot is added to its residual stream after block 8 at every
        position. Compared with the same prompt untouched and with a random direction of the same size."""
        with self.lock:
            p = self.body.p.copy()
            where = self.near[0][0]
            strength = self.steer
            self.doing = "LISTEN"
        size = strength * self.sp.m
        if self._plain_said is None:
            self._plain_said = self.lm.reply(LISTEN_PROMPT, max_new_tokens=40, temperature=0)
        here = self.lm.reply(LISTEN_PROMPT, max_new_tokens=40, temperature=0, add=size * unit(p))
        r = unit(self.rng.standard_normal(len(p)))
        rand = self.lm.reply(LISTEN_PROMPT, max_new_tokens=40, temperature=0, add=size * r)
        res = {"n": self.stats["steps"], "where": where, "strength": strength, "here": here,
               "plain": self._plain_said, "random": rand, "pos": self.body.trail[-1]}
        with self.lock:
            self.listens.append(res)
            self.listens = self.listens[-30:]
            self.stats["listens"] += 1
            self.recent.append(f'Listened near "{where}". The model said: "{here[:120]}"')
        self.note(f'Standing near "{where}", the model said: "{here[:160]}"', "listen")

    # ------------------------------------------------------------------ for the page
    def layout(self):
        return {"words": self.sp.words, "lex": self.sp.lex, "lexnames": self.sp.lexnames,
                "kind": self.sp.kind, "p": np.round(self.sp.P, 2).ravel().tolist(), "goals": GOALS,
                "model": getattr(self.lm.model.config, "_name_or_path", "tiny"), "block": self.lm.read}

    def state(self):
        with self.lock:
            b = self.body
            lms = []
            for lbl, v in self.landmarks():
                br = b.bearing(v)
                lms.append({"label": lbl, "ego": br["ego"], "dist": br["dist"], "inplane": br["inplane"],
                            "pos": self.sp.to3d(v).tolist(), "felt": Body.phrase(lbl, br)})
            return {
                "pos": b.trail[-1], "trail": b.trail[-300:], "heading": b.heading,
                "ring": np.round(b.ring.activity / b.ring.activity.max(), 3).tolist(),
                "facing": b.facing, "toward": b.toward, "landmarks": lms,
                "near": [{"w": w, "cos": round(c, 3), "i": i} for w, c, i in self.near],
                "read": self.read, "thought": self.thought, "reply": self.reply_text, "doing": self.doing,
                "events": self.events[-30:], "journal": self.journal[-60:], "crossings": self.crossings,
                "listens": self.listens[-5:], "stats": self.stats, "places": len(self.places),
                "goal": self.goal, "paused": self.paused, "steer": self.steer, "speed": self.step_delay,
                "dest": None if not self.dest else {"label": self.dest[0], "pos": self.sp.to3d(self.dest[1]).tolist()},
                "markers": [{"name": n, "near": w, "pos": self.sp.to3d(v).tolist()} for n, (w, v) in self.markers.items()],
            }

    def command(self, c):
        op = c.get("op")
        with self.lock:
            if op == "goal" and c.get("text", "").strip():
                self.goal = c["text"].strip()[:300]
                self.recent.append(f"Your goal changed: {self.goal}")
                self.event(f"New goal: {self.goal}", "you")
            elif op == "pause":
                self.paused = True
            elif op == "resume":
                self.paused = False
            elif op == "steer":
                self.steer = float(np.clip(float(c.get("value", 1.0)), 0.0, 4.0))
            elif op == "speed":
                self.step_delay = float(np.clip(float(c.get("value", 0.35)), 0.05, 2.0))
            elif op == "whisper" and c.get("text", "").strip():
                self.whisper = c["text"].strip()[:200]
                self.event(f'You whispered: "{self.whisper}"', "you")
            elif op in ("go", "bridge", "listen", "mark", "return", "note", "turn", "forward"):
                a = {k: v for k, v in c.items() if k in ("op", "a", "b")}
                if "a" in a:
                    a["a"] = str(a["a"]).strip().lower()[:60]
                if "b" in a:
                    a["b"] = str(a["b"]).strip().lower()[:60]
                self.queue.append(a)
            return {"ok": True}
