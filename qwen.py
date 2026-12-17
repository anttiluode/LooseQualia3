"""Frozen Qwen3-1.7B, used three ways at once.

1. As the LANDSCAPE: a concept's state is the residual stream after block 8 at the concept's last token in
   "Item: <concept>". This is the read used by ConceptEyeTaxonomy / ConceptEyeTaxonomy2.
2. As the HOST who says what a spot is: any vector is written into the neutral slot of "Item: thing" after
   block 8 and Qwen is asked what the item is (ConceptEyeTaxonomy2's "state" readout, which there lifted
   WordNet's category words about as well as the phrase in plain text did for idioms).
3. As the EXPLORER's mind: ordinary chat replies, and a steering test where a direction is added to the
   residual stream after block 8 while Qwen talks.

The same frozen weights do all three. The explorer walks through the model it is made of.
"""
import re
import zlib
import numpy as np
import torch

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"   # the checkpoint every motor-circuit / taxonomy repo uses
READ = 8                                                  # block whose output is the landscape
USER = "Item: {w}\n\n{q}"
QUESTIONS = {
    "name": "What is the item above? Answer with one word.",
    "kind": "What kind of thing is the item above? Answer with one word.",
    "mean": "What does the item above mean? Answer with one word.",
}
PREFIX = "Answer:"
NEUTRAL = ("thing", "something", "stuff")
FLOOR = np.log(1e-3)      # calibrated answers need p >= 0.001, so rare tokens cannot win


def _hs(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class Lm:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.dev = model.eval(), tok, device
        self.layers = model.model.layers
        self.read = min(READ, len(self.layers) - 1)
        self.dtype = next(model.parameters()).dtype
        self.neutral = next((w for w in NEUTRAL if self.slot(w, "name")[1] is not None), None)
        if self.neutral is None:
            raise SystemExit("STOP: no single-token neutral slot")
        self._plain = {}

    # ------------------------------------------------------------------ prompts
    def enc(self, text):
        return list(self.tok.encode(text, add_special_tokens=False))

    def chat_text(self, user, answer_prefix=PREFIX):
        if getattr(self.tok, "chat_template", None):
            msgs = [{"role": "user", "content": user}]
            try:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            except TypeError:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = user + "\n"
        return text + answer_prefix

    def slot(self, word, q):
        text = self.chat_text(USER.format(w=word, q=QUESTIONS[q]))
        at = text.index("Item: " + word) + len("Item:")
        before, upto = self.enc(text[:at]), self.enc(text[:at + 1 + len(word)])
        ids = self.enc(text)
        ok = len(upto) == len(before) + 1 and upto[:-1] == before and ids[:len(upto)] == upto
        return ids, (len(before) if ok else None)

    def prefix(self):
        if not hasattr(self, "_prefix"):
            text = self.chat_text(USER.format(w=self.neutral, q=QUESTIONS["name"]))
            self._prefix = self.enc(text[:text.index("Item: " + self.neutral) + len("Item:")])
        return self._prefix

    # ------------------------------------------------------------------ the landscape
    @torch.no_grad()
    def states(self, concepts, batch=128):
        """Block-8 state at the last token of "Item: <concept>" for each concept. float32 [n, d]."""
        pre = self.prefix()
        seqs = [self.enc(" " + c.strip()) for c in concepts]
        out = np.zeros((len(seqs), self.model.config.hidden_size), np.float32)
        by_len = {}
        for i, s in enumerate(seqs):
            by_len.setdefault(len(s), []).append(i)
        for _, rows in by_len.items():
            for s0 in range(0, len(rows), batch):
                part = rows[s0:s0 + batch]
                x = torch.tensor([pre + seqs[i] for i in part], device=self.dev)
                store = {}
                h = self.layers[self.read].register_forward_hook(
                    lambda m, i, o: store.__setitem__("h", _hs(o)[:, -1].float().cpu()))
                try:
                    self.model.model(input_ids=x)
                finally:
                    h.remove()
                out[part] = store["h"].numpy()
        return out

    # ------------------------------------------------------------------ the host says what a spot is
    @torch.no_grad()
    def plain(self, q):
        if q not in self._plain:
            ids, _ = self.slot(self.neutral, q)
            h = self.model.model(input_ids=torch.tensor([ids], device=self.dev)).last_hidden_state[:, -1]
            self._plain[q] = torch.log_softmax(self.model.lm_head(h).float(), -1)[0]
        return self._plain[q]

    @torch.no_grad()
    def patched(self, vecs, q):
        """Write each raw vector into the neutral slot after block 8 and ask question q. Log-probs [n, V]."""
        ids, pos = self.slot(self.neutral, q)
        V = torch.as_tensor(np.asarray(vecs, np.float32), device=self.dev, dtype=self.dtype)

        def post(m, i, o):
            h = _hs(o).clone()
            h[:, pos] = V
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hk = self.layers[self.read].register_forward_hook(post)
        try:
            x = torch.tensor([ids], device=self.dev).expand(len(V), -1)
            h = self.model.model(input_ids=x).last_hidden_state[:, -1]
            return torch.log_softmax(self.model.lm_head(h).float(), -1)
        finally:
            hk.remove()

    def wordy(self):
        """Token ids that are a plain word (letters only), and the words."""
        if not hasattr(self, "_wordy"):
            ids, words = [], []
            for i in range(self.model.config.vocab_size):
                s = self.tok.decode([i]).strip().lower()
                if re.fullmatch(r"[a-z]{2,}", s) or re.fullmatch(r"t[0-9]+", s):   # t123: the tiny test model
                    ids.append(i)
                    words.append(s)
            self._wordy = (torch.as_tensor(ids, device=self.dev), words)
        return self._wordy

    def top_words(self, score, lp, k=3, floor=True):
        """Best k distinct words per row by score (with the probability floor for calibrated scores)."""
        wid, words = self.wordy()
        sc = score[:, wid]
        if floor:
            sc = torch.where(lp[:, wid] >= FLOOR, sc, torch.full_like(sc, -1e9))
        val, ix = torch.topk(sc, min(8 * k, sc.shape[1]), dim=1)
        out = []
        for v, i in zip(val.cpu().numpy(), ix.cpu().numpy()):
            seen = {}
            for a, b in zip(v, i):
                if a < -1e8:
                    break
                seen.setdefault(words[b], round(float(a), 2))
                if len(seen) == k:
                    break
            out.append(list(seen.items()))
        return out

    def read_spot(self, vecs, k=3):
        """What Qwen says each spot is: per question, calibrated answers (what writing the spot adds to the
        empty slot's own favourites) and its plain top answers. [{q: {"cal": [...], "raw": [...]}}]"""
        res = [dict() for _ in range(len(vecs))]
        for q in QUESTIONS:
            lp = self.patched(vecs, q)
            cal = self.top_words(lp - self.plain(q)[None], lp, k)
            raw = self.top_words(lp, lp, k, floor=False)
            for r in range(len(vecs)):
                res[r][q] = {"cal": cal[r], "raw": raw[r]}
        return res

    # ------------------------------------------------------------------ the explorer's mind
    @torch.no_grad()
    def reply(self, user, max_new_tokens=70, temperature=0.7, add=None, seed=None):
        """One chat reply. add: a raw-scale vector added to the residual stream after block 8 at every
        position while Qwen reads and talks (the steering test). Sampling with temperature > 0."""
        text = self.chat_text(user, answer_prefix="")
        ids = torch.tensor([self.enc(text)], device=self.dev)
        hk = None
        if add is not None:
            A = torch.as_tensor(np.asarray(add, np.float32), device=self.dev, dtype=self.dtype)

            def post(m, i, o):
                h = _hs(o) + A
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            hk = self.layers[self.read].register_forward_hook(post)
        try:
            if seed is not None:
                torch.manual_seed(seed)
            kw = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
            pad = getattr(self.tok, "pad_token_id", None)
            if pad is None:
                pad = getattr(self.tok, "eos_token_id", None) or 0
            gen = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      max_new_tokens=max_new_tokens, pad_token_id=pad, **kw)
        finally:
            if hk is not None:
                hk.remove()
        return self.tok.decode(gen[0, ids.shape[1]:].tolist(), skip_special_tokens=True).strip()


def load(model_id=MODEL, revision=REVISION, device="auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    kw = {} if revision in (None, "", "none") else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw).to(device)
    return Lm(model, tok, device)


def tiny(vocab=3000, hidden=64, layers=12, seed=0):
    """A random tiny Qwen3 with a word-hash tokenizer, so every code path runs without the real model."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Tok:
        chat_template = None
        pad_token_id = 0
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            out = []
            for i, piece in enumerate(text.replace("\n", " \n ").split(" ")):
                if piece:
                    out.append(1 + zlib.crc32(((" " if i else "") + piece).encode()) % (vocab - 1))
            return out

        def decode(self, ids, skip_special_tokens=False):
            return "".join(f" t{int(i)}" for i in ids)

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4)
    return Lm(Qwen3ForCausalLM(cfg), Tok(), "cpu")
