"""Semantic contrast knob for FLUX.2 [klein] 4B: the image knob on a newer model.

Same maths, page and sweeps as img_knob.py. Two places to turn it:

    text     the word states inside the Qwen3 text encoder. Layer 0 edits the three states the image model
             actually reads; layer L edits the residual after encoder layer L, and the later layers read that.
    spatial  the image tokens in the diffusion transformer: 5 double-stream blocks, then 20 single-stream.
             Block 0 edits once, at the end of the chosen stage ('all' edits after every block).

Sealed (text): the model reads 512 text slots and every slot after your words has seen them. Sealing puts
the states of an empty prompt there, so only the word slots carry the prompt.

    python3.13 flux_knob.py
    python3.13 -u flux_knob.py --sweep beta --target spatial --stage double
    python3.13 -u flux_knob.py --sweep layer --target text --sealed --beta 0

Needs a recent diffusers (0.43 or newer has Flux2KleinPipeline). Model: Apache 2.0.
"""
import faulthandler
import sys
import threading

import torch

from img_knob import (cli_sweep, contrast_1d, contrast_2d, metrics, pan_shift, parser, rotate_like,
                      serve, spread)

MODEL_ID = 'black-forest-labs/FLUX.2-klein-4B'
MARK = 'PROMPTGOESHERE'


def memory_line():
    """Free RAM and free commit (RAM + page file) on Windows; loading needs roughly 16 GB."""
    if sys.platform != 'win32':
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ('phys', 'free_phys', 'commit', 'free_commit', 'virt', 'free_virt', 'ext')]

    st = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    gb = 1024 ** 3
    return f'free RAM {st.free_phys / gb:.1f} GB of {st.phys / gb:.1f}, free commit (RAM + page file) {st.free_commit / gb:.1f} GB'

PAGE_TEXT = (
    ('SDXL-Turbo', 'FLUX.2 klein 4B'),
    ('Text lens (CLIP cross-attention tokens)', 'Text lens (Qwen3 word states)'),
    ('Spatial lens (UNet 2D attention patches)', 'Spatial lens (transformer image tokens)'),
    ('CLIP layer (text encoders)', 'Qwen3 layer (text encoder)'),
    ('UNet block inside the stage', 'Transformer block inside the stage'),
    ("'encoder output':'stage outputs'", "'states the model reads':'end of stage'"),
    ('UNet stage (spatial)', 'transformer stage (spatial)'),
    ('<option value="down1">down1 (32×32)</option><option value="down2">down2 (16×16)</option>'
     '<option value="mid" selected>mid (16×16)</option><option value="up0">up0 (16×16)</option>'
     '<option value="up1">up1 (32×32)</option><option value="all">all attn</option>',
     '<option value="double" selected>double-stream (5)</option><option value="single">single-stream (20)</option>'
     '<option value="all">all blocks</option>'),
    ('<option value="512" selected>512</option><option value="640">640</option>',
     '<option value="512">512</option><option value="768" selected>768</option><option value="1024">1024</option>'),
    ('text: neutralize pooled CLIP-G + pad tokens', 'text: every slot after the words comes from an empty prompt'),
)


class Swapper:
    """One big model on the GPU at a time. The weights in RAM are never touched: the GPU gets a copy, and
    taking a model off just points it back at the originals. (accelerate's offload copies them back to the
    CPU instead, which crashed with an access violation on Windows with 24 GB RAM.)"""

    def __init__(self, device):
        self.device, self.resident, self.home = device, None, []

    def use(self, module):
        if module is self.resident:
            return
        self.release()
        self.resident = module
        for t in list(module.parameters()) + list(module.buffers()):
            self.home.append((t, t.data))
            t.data = t.data.to(self.device)

    def release(self):
        for t, data in self.home:
            t.data = data
        self.home, self.resident = [], None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class KleinLens:
    name = 'FLUX.2 klein 4B'
    page_text = PAGE_TEXT
    max_len = 512

    def __init__(self, model_id=MODEL_ID, device=None):
        try:
            from diffusers import Flux2KleinPipeline
        except ImportError as e:
            raise RuntimeError('This diffusers has no Flux2KleinPipeline: pip install -U diffusers transformers') from e
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.lock = threading.Lock()
        self.cache = {}
        pipe = None
        last_err = None
        for local_only in (True, False):
            try:
                pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                          local_files_only=local_only)
                break
            except Exception as e:
                last_err = e
        if pipe is None:
            raise RuntimeError(f'Could not load {model_id}: {last_err}') from last_err   # keep where it broke
        pipe.set_progress_bar_config(disable=True)
        # The text encoder is used here, not by the pipeline, which is only ever handed finished embeddings.
        self.encoder = pipe.text_encoder
        pipe.register_modules(text_encoder=None)
        pipe.vae.to(self.device)                    # small, stays on the GPU
        self.swap = Swapper(self.device)            # text encoder and transformer take turns
        self.pipe = pipe
        self.layers = self.encoder.model.layers
        n = len(self.layers)
        self.out_layers = (9, 18, 27) if n >= 27 else (n // 4, n // 2, 3 * n // 4)
        self.clip_layers = self.out_layers[-1]      # nothing above this is read
        double = list(pipe.transformer.transformer_blocks)
        single = list(pipe.transformer.single_transformer_blocks)
        self.blocks = {'double': double, 'single': single, 'all': double + single}
        self.double = len(double)
        print(f'Loaded {model_id}: {n} encoder layers (read after {self.out_layers}), '
              f'{len(double)} double + {len(single)} single transformer blocks')

    # -------------------------------------------------------------- text
    @torch.no_grad()
    def encode(self, prompt, clip_layer=0, edit=None):
        """(embeds [slots, 3*hidden], first word slot, one past the last, (before, after) at the edited layer).

        With clip_layer > 0 the edit happens inside the encoder. Embeds are what the pipeline would build."""
        key = ('enc', prompt)
        if edit is None and key in self.cache:
            embeds, s, e = self.cache[key]
            return embeds.to(self.device), s, e, None
        tok = self.pipe.tokenizer

        def template(content):
            return tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)

        start = template(MARK).index(MARK)
        enc = tok(template(prompt), return_tensors='pt', padding='max_length', truncation=True,
                  max_length=self.max_len, return_offsets_mapping=True)
        offsets = enc['offset_mapping'][0].tolist()
        words = [i for i, (a, b) in enumerate(offsets) if b > a and b > start and a < start + len(prompt)]
        if words:
            s, e = words[0], words[-1] + 1
        else:                                       # empty prompt: where the words would have begun
            s = e = next(i for i, (a, b) in enumerate(offsets) if b > a and a >= start)

        stats, hook = {}, None
        if edit is not None:
            def fn(mod, inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[0, s:e].float()
                y = edit(x)
                h[0, s:e] = y.to(h.dtype)
                stats['xy'] = (x, y)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            # prepend: transformers records hidden states in a hook of its own, which must see the edit
            hook = self.layers[clip_layer - 1].register_forward_hook(fn, prepend=True)
        try:
            self.swap.use(self.encoder)
            out = self.encoder(input_ids=enc['input_ids'].to(self.device),
                               attention_mask=enc['attention_mask'].to(self.device),
                               output_hidden_states=True, use_cache=False)
        finally:
            if hook:
                hook.remove()
        embeds = torch.cat([out.hidden_states[k][0] for k in self.out_layers], dim=-1).to(self.encoder.dtype)
        if edit is None:
            if len(self.cache) > 200:
                self.cache.clear()
            self.cache[key] = (embeds.cpu(), s, e)     # in RAM: hundreds of these would fill the card
        return embeds, s, e, stats.get('xy')

    def condition(self, prompt, beta, notes, sealed, flat, control, pan, alpha, clip_layer, ctrl_seed, turn):
        """The 512 text slots the transformer reads, and what was done to the word slots."""
        prompt = prompt.strip()
        if not prompt:
            raise ValueError('empty prompt')

        def edit_words(x, parts=1):
            out = []
            for k, part in enumerate(x.chunk(parts, dim=-1)):     # each encoder layer is its own space
                y = contrast_1d(part, beta, notes=notes, flat=flat)
                if control and (beta != 1.0 or flat):
                    y = rotate_like(part, y, seed=ctrl_seed + k)
                out.append(y)
            return torch.cat(out, dim=-1)

        turn = turn and (beta != 1.0 or flat)
        if turn and clip_layer > 0:
            layer = min(clip_layer, self.clip_layers)
            embeds, s, e, (x, y) = self.encode(prompt, layer, edit_words)
            embeds = embeds.clone()
        else:
            embeds, s, e, _ = self.encode(prompt)
            embeds = embeds.clone()
            x = embeds[s:e].float()
            y = edit_words(x, parts=len(self.out_layers)) if turn else x
            embeds[s:e] = y.to(embeds.dtype)
        if pan.strip() and alpha != 0.0:
            t_embeds, ts, te, _ = self.encode(pan.strip())
            moved = pan_shift(embeds[s:e].float(), t_embeds[ts:te].float().mean(0), alpha,
                              control=control and beta == 1.0, seed=ctrl_seed)
            embeds[s:e] = moved.to(embeds.dtype)
            if x.shape == moved.shape:
                y = moved
        if sealed:
            empty, es, _, _ = self.encode('')
            embeds[e:] = empty[es:es + embeds.shape[0] - e]
        return embeds, x, y

    def measure(self, x, y):
        """Encoder-output edits act on each of the three states separately, so measure them that way."""
        parts = len(self.out_layers) if x.shape[-1] == self.pipe.transformer.config.joint_attention_dim else 1
        each = [metrics(a, b) for a, b in zip(x.chunk(parts, dim=-1), y.chunk(parts, dim=-1))]
        return {k: each[0][k] if k == 'tokens' else round(sum(m[k] for m in each) / parts, 4 if k == 'cos' else 2)
                for k in each[0]}

    # -------------------------------------------------------------- image
    def modules(self, stage, block):
        blocks = self.blocks[stage]
        if block > 0:
            return [blocks[min(block, len(blocks)) - 1]]
        return blocks if stage == 'all' else blocks[-1:]

    def _run(self, embeds, steps, size, seed):
        self.swap.use(self.pipe.transformer)
        return self.pipe(prompt_embeds=embeds[None], num_inference_steps=steps, guidance_scale=1.0,
                         height=size, width=size, text_encoder_out_layers=self.out_layers,
                         generator=torch.Generator(device=self.device).manual_seed(seed)).images[0]

    def _image_hooks(self, mods, side, change):
        """Call change(step, idx, tokens[H*W, D] float) -> new tokens or None on each module's image tokens."""
        state = dict(step=-1)
        hooks = [self.pipe.transformer.register_forward_pre_hook(
            lambda m, i: state.__setitem__('step', state['step'] + 1))]
        n = side * side
        for idx, mod in enumerate(mods):
            def fn(m, inp, out, idx=idx):
                # double-stream blocks return (text, image); single-stream blocks return text then image in one
                h = out[1] if isinstance(out, tuple) else out
                y = change(state['step'], idx, h[0, -n:].float())
                if y is None:
                    return None
                h = h.clone()
                h[0, -n:] = y.to(h.dtype)
                return (out[0], h) if isinstance(out, tuple) else h
            hooks.append(mod.register_forward_hook(fn))
        return hooks

    def spatial_means(self, prompt, stage, steps, size, seed, block=0):
        key = ('smean', prompt, stage, block, steps, size, seed)
        if key not in self.cache:
            means = {}
            side = size // (self.pipe.vae_scale_factor * 2)

            def grab(step, idx, x):
                means[(step, idx)] = x.mean(0).clone()

            embeds = self.encode(prompt)[0]
            hooks = self._image_hooks(self.modules(stage, block), side, grab)
            try:
                self._run(embeds, steps, size, seed)
            finally:
                for h in hooks:
                    h.remove()
            self.cache[key] = means
        return self.cache[key]

    @torch.no_grad()
    def generate(self, prompt, target='text', beta=1.0, notes=0, stage='double', step_mode='all',
                 sealed=False, flat=False, control=False, pan='', alpha=0.0,
                 steps=4, size=768, seed=42, ctrl_seed=7919, block=0, clip_layer=0, prepared=None):
        text = target in ('text', 'both')
        spatial = target in ('spatial', 'both')
        pan_means = (self.spatial_means(pan.strip(), stage, steps, size, seed, block)
                     if spatial and pan.strip() and alpha != 0.0 else None)
        if prepared is None:
            prepared = self.condition(prompt, beta, notes, sealed and text, flat, control,
                                      pan if text else '', alpha, clip_layer, ctrl_seed, turn=text)
        embeds, x, y = (t.to(self.device) for t in prepared)
        stat = [x, y] if text else [None, None]
        hooks, edited = [], set()
        if spatial:
            side = size // (self.pipe.vae_scale_factor * 2)

            def change(step, idx, x2):
                if not self._step_ok(step, steps, step_mode):
                    return None
                y2 = contrast_2d(x2.reshape(side, side, -1), beta, notes=notes, flat=flat).reshape(side * side, -1)
                if control and (beta != 1.0 or flat):
                    y2 = rotate_like(x2, y2, seed=ctrl_seed + step * 31 + idx)
                if pan_means is not None and (step, idx) in pan_means:
                    y2 = pan_shift(y2, pan_means[(step, idx)], alpha,
                                   control=control and beta == 1.0, seed=ctrl_seed + idx)
                edited.add(idx)
                if stat[0] is None or target == 'spatial':
                    stat[0], stat[1] = x2, y2
                return y2

            hooks = self._image_hooks(self.modules(stage, block), side, change)
        try:
            img = self._run(embeds, steps, size, seed)
        finally:
            for h in hooks:
                h.remove()
        info = (self.measure(*stat) if stat[0] is not None
                else dict(tokens=0, angle=0, angle_knob=0, cos=1, rank=0, rank_knob=0))
        info['blocks'] = len(edited)
        return img, info

    def frames(self, reqs):
        """For animations: every encoder pass first, then every transformer pass (one swap, not one per frame)."""
        ready = []
        for r in reqs:
            full = dict(beta=1.0, notes=0, sealed=False, flat=False, control=False, pan='', alpha=0.0,
                        clip_layer=0, ctrl_seed=7919, target='text')
            full.update(r)
            text = full['target'] in ('text', 'both')
            cond = self.condition(full['prompt'], full['beta'], full['notes'], full['sealed'] and text,
                                  full['flat'], full['control'], full['pan'] if text else '', full['alpha'],
                                  full['clip_layer'], full['ctrl_seed'], turn=text)
            ready.append(tuple(t.cpu() for t in cond))
        last = None
        for r, cond in zip(reqs, ready):
            if last is None or r != last[0]:
                last = (r, self.generate(**r, prepared=cond)[0])
            yield last[1]

    @staticmethod
    def _step_ok(step, total, mode):
        if mode == 'first':
            return step == 0
        if mode == 'early':
            return step < max(1, total // 2)
        if mode == 'late':
            return step >= max(1, total // 2)
        return True

    def layer_sweep(self, req):
        key, n = (('clip_layer', self.clip_layers) if req.get('target', 'text') == 'text'
                  else ('block', len(self.blocks[req.get('stage', 'double')])))
        for k in spread(n):
            img, m = self.generate(**dict(req, **{key: k}))
            yield f'{key} {k}/{n}', img, m

    def base_image(self, prompt, steps, size, seed, sealed=False, target='text'):
        sealed = sealed and target in ('text', 'both')
        key = ('base', prompt, steps, size, seed, sealed)
        if key not in self.cache:
            self.cache[key] = self.generate(prompt, sealed=sealed, steps=steps, size=size, seed=seed)[0]
        return self.cache[key]


def main():
    faulthandler.enable()       # a crash below Python (bad memory access) prints where it happened
    p = parser(__doc__, MODEL_ID, stages=['double', 'single', 'all'], stage='double', size=768, port=8769)
    a = p.parse_args()
    if memory_line():
        print(memory_line(), flush=True)
    lens = KleinLens(a.model, a.device)
    if a.sweep:
        cli_sweep(lens, a)
    else:
        serve(lens, a.port, not a.no_open)


if __name__ == '__main__':
    main()
