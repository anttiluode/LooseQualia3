"""The explorer's prompt and the parsing of its reply. Every choice is Qwen's; a reply that cannot be parsed
is counted on screen and the body takes one step forward instead."""
import re

ACTIONS = """GO <concept>            travel toward a concept (any word or short phrase)
BRIDGE <concept> TO <concept>   travel to the first, then walk the straight road to the second while the model reads every step
TURN LEFT / TURN RIGHT  turn 45 degrees inside your plane
FORWARD                 take one step the way you face
LISTEN                  let the model talk while it stands where you stand
MARK <name>             leave a marker here
RETURN <name>           travel back to a marker
NOTE <finding>          write a finding in your journal"""

PROMPT = """You are a small explorer inside the mind of a language model. The landscape is made of the model's own concepts: every place is a mixture of ideas, and you travel by moving toward or away from them. You cannot see coordinates. You feel where things are.

Your research goal: {goal}

Where you stand:
- The nearest concepts are: {near}.
- Shown this exact spot, the model calls it "{name}", a kind of "{kind}", meaning "{mean}".
- You have taken {steps} steps and passed {places} different places.
{feel}
What happened lately:
{recent}
{notes}{nudge}
Actions:
{actions}

Reply in exactly two lines:
THOUGHT: where you think you are and what you want, in one sentence
ACTION: one action from the list"""


def build(goal, near, read, feel, recent, notes, steps, places, nudge=""):
    def top(q):
        c = read.get(q, {}).get("cal") or read.get(q, {}).get("raw") or [("?", 0)]
        return c[0][0]
    feel_txt = "".join(f"- You feel {f}.\n" for f in feel) or "- You feel nothing nearby.\n"
    recent_txt = "\n".join(f"- {r}" for r in recent[-5:]) or "- You have just woken up here."
    notes_txt = ("Your journal so far:\n" + "\n".join(f"- {n}" for n in notes[-4:]) + "\n") if notes else ""
    return PROMPT.format(goal=goal, near=", ".join(near[:6]), name=top("name"), kind=top("kind"),
                         mean=top("mean"), steps=steps, places=places, feel=feel_txt, recent=recent_txt,
                         notes=notes_txt, nudge=(nudge + "\n") if nudge else "", actions=ACTIONS)


_CONCEPT = r"([A-Za-z][A-Za-z \-']{0,40}?)"


def parse(text):
    """-> (thought, action dict or None)."""
    thought = ""
    m = re.search(r"THOUGHT\s*:\s*(.+)", text, re.I)
    if m:
        thought = m.group(1).strip().split("\n")[0][:240]
    m = re.search(r"ACTION\s*:\s*(.+)", text, re.I)
    line = (m.group(1) if m else text).strip().split("\n")[0]
    line = line.strip().strip("*`\"'").strip()
    a = None
    pats = [
        (r"^BRIDGE\s+(?:FROM\s+)?" + _CONCEPT + r"\s+(?:TO|AND|->)\s+" + _CONCEPT + r"\s*[.!]?$",
         lambda g: {"op": "bridge", "a": g[0].strip(), "b": g[1].strip()}),
        (r"^GO\s+(?:TO(?:WARD)?S?\s+)?" + _CONCEPT + r"\s*[.!]?$", lambda g: {"op": "go", "a": g[0].strip()}),
        (r"^TURN\s+(LEFT|RIGHT)\b", lambda g: {"op": "turn", "a": g[0].lower()}),
        (r"^FORWARD\b", lambda g: {"op": "forward"}),
        (r"^LISTEN\b", lambda g: {"op": "listen"}),
        (r"^MARK\s+" + _CONCEPT + r"\s*[.!]?$", lambda g: {"op": "mark", "a": g[0].strip()}),
        (r"^RETURN\s+(?:TO\s+)?" + _CONCEPT + r"\s*[.!]?$", lambda g: {"op": "return", "a": g[0].strip()}),
        (r"^NOTE\s*:?\s+(.{3,200})$", lambda g: {"op": "note", "a": g[0].strip()}),
    ]
    for pat, make in pats:
        mm = re.match(pat, line, re.I)
        if mm:
            a = make(mm.groups())
            break
    if a and a.get("a") is not None and a["op"] not in ("turn", "note"):
        a["a"] = a["a"].strip(" .,'\"<>").lower()
        if not a["a"]:
            a = None
    if a and a.get("b") is not None:
        a["b"] = a["b"].strip(" .,'\"<>").lower()
        if not a["b"]:
            a = None
    return thought, a
