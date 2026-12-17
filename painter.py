"""From a spot in Qwen to a picture: the glue between InnerSpace and the FLUX knob.

The explorer stands at a vector in Qwen's state after block 8. FLUX.2 klein reads that same Qwen after layers
9, 18 and 27. Layer 9 is the output of block 8 counted from zero, so the spot can be written straight into a
prompt at the place the image model first looks: "a photograph of <spot>". The later layers think about it
and FLUX paints what they make of it. No words are chosen for it.
"""
import os
import re

import numpy as np
import torch

from img_knob import contrast_1d

HERE = os.path.dirname(os.path.abspath(__file__))
CARRIER = 'a photograph of'


# ------------------------------------------------------------------ the spot as a picture prompt
def _template(tok, content):
    return tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def spot_embeds(lens, lm, raw, sealed=True, carrier=CARRIER):
    """(embeds, first word slot, one past the last): the carrier with `raw` written into its last word."""
    tok = lens.pipe.tokenizer
    empty, es = lens.encode('')[:2]                 # before the hook goes on: it must not be patched
    prompt = f'{carrier} {lm.neutral}'
    mark = 'PROMPTGOESHERE'
    start = _template(tok, mark).index(mark)
    enc = tok(_template(tok, prompt), return_tensors='pt', padding='max_length', truncation=True,
              max_length=lens.max_len, return_offsets_mapping=True)
    words = [i for i, (a, b) in enumerate(enc['offset_mapping'][0].tolist())
             if b > a and b > start and a < start + len(prompt)]
    s, e = words[0], words[-1] + 1
    V = torch.as_tensor(np.asarray(raw, np.float32), device=lens.device, dtype=lens.encoder.dtype)

    def write(mod, inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        h[0, e - 1] = V
        return (h,) + out[1:] if isinstance(out, tuple) else h

    lens.swap.use(lens.encoder)
    hook = lens.layers[lm.read].register_forward_hook(write, prepend=True)
    try:
        out = lens.encoder(input_ids=enc['input_ids'].to(lens.device),
                           attention_mask=enc['attention_mask'].to(lens.device),
                           output_hidden_states=True, use_cache=False)
    finally:
        hook.remove()
    embeds = torch.cat([out.hidden_states[k][0] for k in lens.out_layers], dim=-1).to(lens.encoder.dtype)
    if sealed:
        embeds[e:] = empty[es:es + embeds.shape[0] - e]
    return embeds, s, e


def knob_words(lens, embeds, s, e, beta):
    """The contrast knob on the word slots, each of the three encoder states on its own."""
    x = embeds[s:e].float()
    if beta == 1.0:
        return embeds, x, x
    y = torch.cat([contrast_1d(part, beta) for part in x.chunk(len(lens.out_layers), dim=-1)], dim=-1)
    out = embeds.clone()
    out[s:e] = y.to(out.dtype)
    return out, x, y


# ------------------------------------------------------------------ the galaxy, laid out from this model
def pca_layout(space):
    """Replace the word positions (made with a smaller Qwen) by the first three components of these states."""
    C = space.C.astype(np.float64)
    C = C - C.mean(0)
    _, vec = np.linalg.eigh(C.T @ C)
    P = C @ vec[:, ::-1][:, :3]
    placed = space.P[np.any(space.P != 0, axis=1)]        # harvested words come with no old place
    space.P = (P * (placed.std() / max(P.std(), 1e-9))).astype(np.float32)


# ------------------------------------------------------------------ two guards for showing it to people
class Fence:
    def __init__(self, path=os.path.join(HERE, 'fence.txt')):
        with open(path, encoding='utf-8') as f:
            words = [w.strip().lower() for w in f if w.strip() and not w.startswith('#')]
        self.pattern = re.compile(r'\b(' + '|'.join(map(re.escape, words)) + r')s?\b', re.I) if words else None

    def blocked(self, text):
        return bool(self.pattern and self.pattern.search(str(text)))


class PictureFilter:
    """A small open classifier for sexual pictures. It does not look for violence or anything else."""
    MODEL = 'Falconsai/nsfw_image_detection'

    def __init__(self, classify=None, threshold=0.4):
        if classify is None:
            from transformers import pipeline
            classify = pipeline('image-classification', model=self.MODEL, device=-1)
        self.classify, self.threshold = classify, threshold

    def ok(self, img):
        score = {r['label']: r['score'] for r in self.classify(img)}.get('nsfw', 0.0)
        return score < self.threshold
