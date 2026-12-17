"""Semantic contrast knob for SDXL-Turbo (text cross-attention + UNet spatial patches).

Applies the exact same norm-preserving contrast math as SemanticControlKnob:
    x_i = a_i m + e_i
    y_i = |x_i| * unit(a_i m + beta * e_i)
with matched-angle random rotation control (rotate_like), multi-note/tile splits (notes),
centroid panning (pan), and a leak-free sealed mode for SDXL text conditioning.

Layers: the text lens can edit the word states inside the two CLIP text encoders (clip_layer, 0 = their
output), the spatial lens one transformer block inside the chosen UNet stage (block, 0 = the stage outputs).

Run local web UI:
    python3.13 img_knob.py

Run CLI sweeps (saves a labeled PNG contact sheet + results.json in runs/):
    python3.13 -u img_knob.py --sweep beta --target text --sealed
    python3.13 -u img_knob.py --sweep notes --target text --sealed
    python3.13 -u img_knob.py --sweep beta --target spatial --stage mid
    python3.13 -u img_knob.py --sweep notes --target spatial --stage up0
    python3.13 -u img_knob.py --sweep layer --target spatial --stage all --beta 3
    python3.13 -u img_knob.py --sweep layer --target text --beta 0
"""
import argparse
import base64
import io
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = 'stabilityai/sdxl-turbo'
DEFAULT_PROMPT = 'A red dog chasing a blue cat on a snowy harbour pier at dawn'
SWEEP_BETAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
SWEEP_NOTES = [1, 2, 4, 8, 16, 0]  # 0 = untouched

GRID_2D = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (4, 4), 32: (4, 8), 64: (8, 8)}


# ------------------------------------------------------------------ pure tensor maths
def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def eff_rank(x):
    """Effective rank exp(-sum p log p) of normalized squared singular values."""
    if x.shape[0] < 2:
        return 1.0
    s = torch.linalg.svdvals(x.float())
    p = s ** 2
    tot = p.sum()
    if tot < 1e-12:
        return 1.0
    p = (p / tot).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def contrast_1d(x, beta, notes=0, flat=False):
    """x: (N, D). Split into `notes` contiguous chunks (0 or 1 = whole span) and scale contrast."""
    if x.shape[0] <= 1:
        return x
    if beta == 1.0 and not flat:
        return x
    chunks = [x] if notes <= 1 else list(x.tensor_split(min(notes, x.shape[0])))
    out = []
    for part in chunks:
        if part.shape[0] == 0:
            continue
        m = unit(part.mean(0))
        if beta == 0.0:
            d = m.expand_as(part)
        elif beta == 1.0:
            d = unit(part)
        else:
            a = (part @ m).unsqueeze(-1)
            d = unit(a * m + beta * (part - a * m))
        norms = part.norm(dim=-1, keepdim=True)
        if flat:
            norms = norms.mean().expand_as(norms)
        out.append(norms * d)
    return torch.cat(out, dim=0)


def contrast_2d(feat, beta, notes=0, flat=False):
    """feat: (H, W, C). Split into 2D grid tiles if notes > 1, apply contrast inside each tile."""
    H, W, C = feat.shape
    if beta == 1.0 and not flat:
        return feat
    gh, gw = GRID_2D.get(notes, (1, 1)) if notes > 1 else (1, 1)
    gh, gw = min(gh, H), min(gw, W)
    rows = []
    for r_band in feat.tensor_split(gh, dim=0):
        cols = []
        for tile in r_band.tensor_split(gw, dim=1):
            th, tw, tc = tile.shape
            edited = contrast_1d(tile.reshape(th * tw, tc), beta, notes=1, flat=flat)
            cols.append(edited.reshape(th, tw, tc))
        rows.append(torch.cat(cols, dim=1))
    return torch.cat(rows, dim=0)


def rotate_like(x, y, seed=7919):
    """Matched-angle random control: turn each vector by exact lens angle in a random direction."""
    g = torch.Generator().manual_seed(seed)
    xh = unit(x)
    cos = torch.nn.functional.cosine_similarity(x, y, dim=-1).clamp(-1, 1).unsqueeze(-1)
    u = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
    u = unit(u - (u * xh).sum(-1, keepdim=True) * xh)
    return y.norm(dim=-1, keepdim=True) * (cos * xh + (1 - cos ** 2).clamp_min(0).sqrt() * u)


def pan_shift(x, target_mean, alpha, control=False, seed=7919):
    if alpha == 0.0 or target_mean is None:
        return x
    delta = alpha * (target_mean.to(x.device, x.dtype) - x.mean(0))
    if control:
        g = torch.Generator().manual_seed(seed)
        r = unit(torch.randn(1, x.shape[-1], generator=g).to(x.device, x.dtype))
        delta = delta.norm() * r.squeeze(0)
    return x + delta


def metrics(x, y):
    m = unit(x.mean(0))
    ang = lambda v: float(torch.rad2deg(torch.arccos((unit(v) @ m).clamp(-1, 1))).mean().item())
    cos = float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item())
    return dict(
        tokens=int(x.shape[0]),
        angle=round(ang(x), 1),
        angle_knob=round(ang(y), 1),
        cos=round(cos, 4),
        rank=round(eff_rank(x), 2),
        rank_knob=round(eff_rank(y), 2),
    )


def as_map(h):
    """UNet activations as (H, W, C): stage outputs are (B, C, H, W), inner blocks are (B, H*W, C)."""
    if h.dim() == 4:
        return h[0].float().permute(1, 2, 0)
    side = int(round(h.shape[1] ** 0.5))
    return h[0].float().reshape(side, side, h.shape[2])


def with_map(h, feat):
    out = h.clone()
    out[0] = (feat.permute(2, 0, 1) if h.dim() == 4 else feat.reshape(h.shape[1], h.shape[2])).to(h.dtype)
    return out


def spread(n, k=10):
    """Up to k layer numbers spread evenly over 1..n."""
    k = min(k, n)
    return sorted({round(1 + i * (n - 1) / max(1, k - 1)) for i in range(k)})


# ------------------------------------------------------------------ SDXL-Turbo wrapper
class TurboLens:
    def __init__(self, model_id=MODEL_ID, device=None):
        from diffusers import AutoPipelineForText2Image
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float16 if self.device == 'cuda' else torch.float32
        self.lock = threading.Lock()
        self.cache = {}

        pipe = None
        attempts = [(True, dict(variant='fp16')), (True, dict()), (False, dict(variant='fp16')), (False, dict())]
        if self.dtype != torch.float16:
            attempts = [(True, dict()), (False, dict())]
        last_err = None
        for local_only, extra in attempts:
            try:
                pipe = AutoPipelineForText2Image.from_pretrained(
                    model_id, torch_dtype=self.dtype, local_files_only=local_only, **extra
                )
                print(f'Loaded {model_id} (local_only={local_only}, {extra or "default"}, {self.dtype})')
                break
            except Exception as e:
                last_err = e
        if pipe is None:
            raise RuntimeError(f'Could not load {model_id}: {last_err}')

        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(self.device)
        self.unet = self.pipe.unet
        self.stages = {
            'down1': list(self.unet.down_blocks[1].attentions),
            'down2': list(self.unet.down_blocks[2].attentions),
            'mid': list(self.unet.mid_block.attentions),
            'up0': list(self.unet.up_blocks[0].attentions),
            'up1': list(self.unet.up_blocks[1].attentions),
        }
        self.stages['all'] = sum(self.stages.values(), [])
        self.blocks = {k: [b for t in v for b in t.transformer_blocks] for k, v in self.stages.items()}
        self.encoders = [getattr(e, 'text_model', e).encoder.layers for e in (self.pipe.text_encoder, self.pipe.text_encoder_2)]
        self.clip_layers = len(self.encoders[1]) - 1     # the pipeline reads the next-to-last layer
        self.empty_pe, self.empty_pooled, _ = self.encode('')

    @torch.no_grad()
    def encode(self, prompt):
        key = ('enc', prompt)
        if key in self.cache:
            return self.cache[key]
        ids = self.pipe.tokenizer(prompt, truncation=True, max_length=77, return_tensors='pt').input_ids[0]
        eos = max(2, min(76, int(len(ids) - 1)))
        pe, _, pooled, _ = self.pipe.encode_prompt(
            prompt=prompt, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=False
        )
        res = (pe.detach().clone(), pooled.detach().clone(), eos)
        if len(self.cache) > 200:
            self.cache.clear()
        self.cache[key] = res
        return res

    def modules(self, stage, block):
        if block <= 0:
            return self.stages[stage]
        return [self.blocks[stage][min(block, len(self.blocks[stage])) - 1]]

    @torch.no_grad()
    def encode_through(self, prompt, clip_layer, edit, eos):
        """Encode with the word states edited after CLIP layer `clip_layer`; the later layers then read them."""
        small, big = self.encoders
        deep = max(1, min(clip_layer, len(big) - 1))
        shallow = max(1, round(deep * (len(small) - 1) / (len(big) - 1)))
        stats, hooks = {}, []
        for layers, depth, name in ((small, shallow, 'small'), (big, deep, 'big')):
            def hook(mod, inp, out, name=name):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[0, 1:eos].float()
                y = edit(x)
                h[0, 1:eos] = y.to(h.dtype)
                stats[name] = (x, y)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            # prepend: newer transformers records hidden states in a hook of its own, which must see the edit
            hooks.append(layers[depth - 1].register_forward_hook(hook, prepend=True))
        try:
            pe, _, pooled, _ = self.pipe.encode_prompt(
                prompt=prompt, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=False)
        finally:
            for h in hooks:
                h.remove()
        return pe.detach().clone(), pooled.detach().clone(), stats['big']

    @torch.no_grad()
    def spatial_means(self, prompt, stage, steps, size, seed, block=0):
        """Record per-step, per-module spatial mean vectors for panning in spatial mode."""
        key = ('smean', prompt, stage, block, steps, size, seed)
        if key in self.cache:
            return self.cache[key]
        pe, pooled, _ = self.encode(prompt)
        means = {}
        state = dict(step=-1)
        hooks = []

        def on_unet(mod, inp):
            state['step'] += 1

        hooks.append(self.unet.register_forward_pre_hook(on_unet))
        for idx, mod in enumerate(self.modules(stage, block)):
            def grab(m, inp, out, idx=idx):
                h = out[0] if isinstance(out, tuple) else (out.sample if hasattr(out, 'sample') else out)
                feat = as_map(h)
                means[(state['step'], idx)] = feat.reshape(-1, feat.shape[-1]).mean(0).detach().clone()
            hooks.append(mod.register_forward_hook(grab))
        try:
            self.pipe(
                prompt_embeds=pe, pooled_prompt_embeds=pooled,
                num_inference_steps=steps, guidance_scale=0.0, height=size, width=size,
                generator=torch.Generator(device=self.device).manual_seed(seed),
            )
        finally:
            for h in hooks:
                h.remove()
        self.cache[key] = means
        return means

    def _step_ok(self, step, total, mode):
        if mode == 'first':
            return step == 0
        if mode == 'early':
            return step < max(1, total // 2)
        if mode == 'late':
            return step >= max(1, total // 2)
        return True

    @torch.no_grad()
    def generate(self, prompt, target='text', beta=1.0, notes=0, stage='mid', step_mode='all',
                 sealed=False, flat=False, control=False, pan='', alpha=0.0,
                 steps=4, size=512, seed=42, ctrl_seed=7919, block=0, clip_layer=0):
        pe, pooled, eos = self.encode(prompt)
        pe, pooled = pe.clone(), pooled.clone()
        stat_x, stat_y = None, None
        hooks, edited = [], set()

        # --- Text lens (cross-attention conditioning)
        if target in ('text', 'both'):
            def edit_words(x):
                y = contrast_1d(x, beta, notes=notes, flat=flat)
                return rotate_like(x, y, seed=ctrl_seed) if control and (beta != 1.0 or flat) else y

            if clip_layer > 0 and (beta != 1.0 or flat):
                pe, pooled, (x, y) = self.encode_through(prompt, clip_layer, edit_words, eos)
            else:
                x = pe[0, 1:eos].float()
                y = edit_words(x)
                pe[0, 1:eos] = y.to(pe.dtype)
            if pan.strip() and alpha != 0.0:
                t_pe, _, t_eos = self.encode(pan.strip())
                t_mean = t_pe[0, 1:t_eos].float().mean(0)
                moved = pan_shift(pe[0, 1:eos].float(), t_mean, alpha, control=control and beta == 1.0, seed=ctrl_seed)
                pe[0, 1:eos] = moved.to(pe.dtype)
                if x.shape == moved.shape:          # metrics of a CLIP-layer edit stay those of the edit itself
                    y = moved
            if sealed:
                # Close both SDXL bypasses: padding tokens + pooled CLIP-G ResNet conditioning
                pe[0, eos:77] = self.empty_pe[0, eos:77].to(pe.dtype)
                pooled = self.empty_pooled.clone().to(pooled.dtype)
            stat_x, stat_y = x, y

        # --- Spatial lens (UNet Transformer2DModel feature maps)
        if target in ('spatial', 'both'):
            pan_means = (self.spatial_means(pan.strip(), stage, steps, size, seed, block)
                         if (pan.strip() and alpha != 0.0) else None)
            state = dict(step=-1)
            hooks.append(self.unet.register_forward_pre_hook(lambda m, i: state.__setitem__('step', state['step'] + 1)))
            mods = self.modules(stage, block)
            for idx, mod in enumerate(mods):
                def edit_spatial(m, inp, out, idx=idx):
                    nonlocal stat_x, stat_y
                    if not self._step_ok(state['step'], steps, step_mode):
                        return None
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else (out.sample if hasattr(out, 'sample') else out)
                    feat = as_map(h)
                    H, W, C = feat.shape
                    x2 = feat.reshape(H * W, C)
                    y_feat = contrast_2d(feat, beta, notes=notes, flat=flat)
                    y2 = y_feat.reshape(H * W, C)
                    if control and (beta != 1.0 or flat):
                        y2 = rotate_like(x2, y2, seed=ctrl_seed + state['step'] * 31 + idx)
                    if pan_means is not None and (state['step'], idx) in pan_means:
                        y2 = pan_shift(y2, pan_means[(state['step'], idx)], alpha,
                                       control=control and beta == 1.0, seed=ctrl_seed + idx)
                    edited.add(idx)
                    if stat_x is None or target == 'spatial':
                        stat_x, stat_y = x2, y2
                    h_new = with_map(h, y2.reshape(H, W, C))
                    if is_tup:
                        return (h_new,) + out[1:]
                    if hasattr(out, 'sample'):
                        out.sample = h_new
                        return out
                    return h_new
                hooks.append(mod.register_forward_hook(edit_spatial))

        try:
            img = self.pipe(
                prompt_embeds=pe, pooled_prompt_embeds=pooled,
                num_inference_steps=steps, guidance_scale=0.0, height=size, width=size,
                generator=torch.Generator(device=self.device).manual_seed(seed),
            ).images[0]
        finally:
            for h in hooks:
                h.remove()

        info = metrics(stat_x, stat_y) if stat_x is not None else dict(tokens=0, angle=0, angle_knob=0, cos=1, rank=0, rank_knob=0)
        info['blocks'] = len(edited)
        return img, info

    def layer_sweep(self, req):
        """The current setting applied one layer at a time."""
        if req.get('target', 'text') == 'text':
            key, n = 'clip_layer', self.clip_layers
        else:
            key, n = 'block', len(self.blocks[req.get('stage', 'mid')])
        for k in spread(n):
            img, m = self.generate(**dict(req, **{key: k}))
            yield f'{key} {k}/{n}', img, m

    def base_image(self, prompt, steps, size, seed, sealed=False, target='text'):
        key = ('base', prompt, steps, size, seed, sealed if target in ('text', 'both') else False)
        if key not in self.cache:
            img, _ = self.generate(prompt, target=target, beta=1.0, sealed=sealed, steps=steps, size=size, seed=seed)
            self.cache[key] = img
        return self.cache[key]


def img_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def pixel_diff(a, b):
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    return round(float(np.abs(aa - bb).mean()), 2)


def make_sheet(rows_imgs, labels, cell=320):
    """Build a labeled PNG contact sheet from a list of rows of PIL Images."""
    nrows = len(rows_imgs)
    ncols = max(len(r) for r in rows_imgs)
    pad, hdr = 10, 34
    W = ncols * (cell + pad) + pad
    H = nrows * (cell + hdr + pad) + pad
    sheet = Image.new('RGB', (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for r, (imgs, lbls) in enumerate(zip(rows_imgs, labels)):
        for c, (im, lbl) in enumerate(zip(imgs, lbls)):
            x = pad + c * (cell + pad)
            y = pad + r * (cell + hdr + pad)
            draw.text((x + 4, y + 8), lbl, fill=(235, 232, 226))
            sheet.paste(im.resize((cell, cell), Image.Resampling.LANCZOS), (x, y + hdr))
    return sheet


# ------------------------------------------------------------------ animation
def anim_requests(lens, req, what, start, end, frames):
    """One generate() request per frame, with one setting moving from start to end."""
    frames = max(2, min(int(frames), 600))
    if what == 'beta':
        key = 'beta'
    elif what == 'alpha':
        if not req.get('pan', '').strip():
            raise ValueError('animating the pan needs a "pan toward" prompt')
        key = 'alpha'
    elif what == 'layer':
        if req.get('target', 'text') == 'text':
            key, top = 'clip_layer', lens.clip_layers
        else:
            key, top = 'block', len(lens.blocks[req['stage']])
        start, end = min(max(1, start), top), min(max(1, end), top)
    else:
        raise ValueError(f'cannot animate {what!r}')
    out = []
    for i in range(frames):
        v = start + (end - start) * i / (frames - 1)
        out.append(dict(req, **{key: round(v) if what == 'layer' else round(float(v), 4)}))
    return out


def render_frames(lens, reqs):
    """Yield one image per request. Identical neighbours are rendered once."""
    if hasattr(lens, 'frames'):
        yield from lens.frames(reqs)
        return
    last = None
    for r in reqs:
        if last is None or r != last[0]:
            last = (r, lens.generate(**r)[0])
        yield last[1]


def write_animation(folder, images, fps=12, loop=True):
    """GIF always; MP4 too if imageio with ffmpeg is installed. loop = there and back again."""
    seq = images + images[-2:0:-1] if loop else images
    gif = os.path.join(folder, 'anim.gif')
    seq[0].save(gif, save_all=True, append_images=seq[1:], duration=int(round(1000 / fps)), loop=0)
    paths = [gif]
    try:
        import imageio.v2 as imageio
        mp4 = os.path.join(folder, 'anim.mp4')
        with imageio.get_writer(mp4, fps=fps, codec='libx264', quality=8) as w:
            for im in seq:
                w.append_data(np.asarray(im.convert('RGB')))
        paths.append(mp4)
    except Exception as e:      # no imageio or no ffmpeg: the GIF and the PNG frames are still there
        print(f'No MP4 ({type(e).__name__}: {e}). For MP4: pip install imageio imageio-ffmpeg')
    return paths


class Animation:
    """Renders in a background thread so the page can watch and stop it."""

    def __init__(self, lens, reqs, fps, loop, note):
        self.folder = os.path.join(HERE, 'runs', time.strftime('%Y%m%d-%H%M%S-') + 'anim')
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, 'settings.json'), 'w', encoding='utf-8') as f:
            json.dump(note, f, indent=1)
        self.total, self.images, self.files, self.error = len(reqs), [], [], None
        self.stop, self.running, self.began = False, True, time.time()
        self.thread = threading.Thread(target=self._run, args=(lens, reqs, fps, loop), daemon=True)
        self.thread.start()

    def _run(self, lens, reqs, fps, loop):
        try:
            with lens.lock:
                for img in render_frames(lens, reqs):
                    img.save(os.path.join(self.folder, f'frame_{len(self.images):04d}.png'))
                    self.images.append(img)
                    if self.stop:
                        break
            if len(self.images) > 1:
                self.files = write_animation(self.folder, self.images, fps, loop)
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'
        finally:
            self.running = False

    def status(self, have=-1):
        n = len(self.images)
        out = dict(ok=True, done=n, total=self.total, running=self.running, error=self.error,
                   seconds=round(time.time() - self.began), folder=self.folder)
        if n and n != have:
            out['frame'] = img_to_b64(self.images[n - 1])
        if not self.running and self.files:
            with open(self.files[0], 'rb') as f:
                out['gif'] = 'data:image/gif;base64,' + base64.b64encode(f.read()).decode('ascii')
            out['files'] = [os.path.basename(p) for p in self.files]
        return out


# ------------------------------------------------------------------ embedded web UI
HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SDXL-Turbo · Semantic Contrast Knob</title>
<style>
:root{--bg:#121315;--card:#1a1c1f;--fg:#e7e5e1;--mut:#9a9fa6;--line:#2d3035;--acc:#ff8a5c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
header{padding:12px 18px;border-bottom:1px solid var(--line);display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
header strong{font-size:16px}.mut{color:var(--mut)}
main{display:grid;grid-template-columns:380px minmax(0,1fr);gap:16px;padding:16px}
@media(max-width:960px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:14px}
h3{margin:0 0 10px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut)}
textarea,input[type=text],input[type=number],select{width:100%;background:#111316;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:7px 9px;font:inherit}
textarea{height:76px;resize:vertical}
input[type=range]{width:100%;accent-color:var(--acc)}
label{display:block;margin:8px 0 3px;color:var(--mut);font-size:13px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.row>*{flex:1}.row .tight{flex:0 0 auto}
button{font:inherit;background:#23262b;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 11px;cursor:pointer}
button:hover{border-color:var(--acc)}button.primary{background:var(--acc);border-color:var(--acc);color:#121315;font-weight:600}
.presets{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}.presets button{font-size:12px;padding:3px 8px}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:700px){.imgs{grid-template-columns:1fr}}
.frame{background:#0d0e10;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.frame .cap{padding:7px 10px;font-size:12px;color:var(--mut);border-bottom:1px solid var(--line);display:flex;justify-content:space-between}
.frame img{width:100%;display:block;aspect-ratio:1/1;object-fit:contain}
.stats{display:flex;gap:18px;flex-wrap:wrap;margin-top:10px;font-variant-numeric:tabular-nums}
.stats b{display:block;font-size:16px;color:var(--fg)}.stats span{font-size:12px;color:var(--mut)}
svg{display:block;margin:6px auto;max-width:240px;width:100%}
.strip-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin-top:8px}
.strip-cell{background:#0d0e10;border:1px solid var(--line);border-radius:6px;overflow:hidden;font-size:11px;color:var(--mut)}
.strip-cell img{width:100%;display:block}.strip-cell div{padding:4px 6px}
.busy{opacity:.55}#err{color:#ff6b6b}
</style></head><body>
<header><strong>SDXL-Turbo · Semantic Contrast Knob</strong>
<span class="mut">Same prompt, same noise seed. Dial internal token or spatial contrast, then compare against matched-angle random rotation.</span>
<span id="err"></span></header>
<main>
<section>
 <div class="card"><h3>Prompt & Seed <span style="text-transform:none">(Enter renders, Shift+Enter is a new line)</span></h3>
  <textarea id="prompt">A red dog chasing a blue cat on a snowy harbour pier at dawn</textarea>
  <div class="presets">
   <button onclick="setP('A red dog chasing a blue cat on a snowy harbour pier at dawn')">Dog → Cat</button>
   <button onclick="setP('A blue cat chasing a red dog on a snowy harbour pier at dawn')">Cat → Dog</button>
   <button onclick="setP('At dawn fishing boats leave the harbour while an old woman mends a torn net on the pier beside her grandson')">Fishing Pier</button>
   <button onclick="setP('A medieval knight reading a glowing book inside a quiet forest library')">Knight Library</button>
  </div>
  <div class="row" style="margin-top:8px">
   <div><label>seed</label><input type="number" id="seed" value="42"></div>
   <div><label>steps</label><input type="number" id="steps" value="4" min="1" max="8"></div>
   <div><label>size</label><select id="size"><option value="512" selected>512</option><option value="640">640</option></select></div>
   <div class="tight" style="align-self:end"><button id="randseed">🎲</button></div>
  </div>
 </div>

 <div class="card"><h3>Lens Controls</h3>
  <label>target space</label>
  <select id="target">
   <option value="text" selected>Text lens (CLIP cross-attention tokens)</option>
   <option value="spatial">Spatial lens (UNet 2D attention patches)</option>
   <option value="both">Both (text + spatial)</option>
  </select>

  <label><span id="layer_name">layer</span>: <b id="o_layer"></b></label>
  <input type="range" id="layer" min="0" max="1" value="0">

  <label>contrast β: <b id="o_beta">1.00</b></label>
  <input type="range" id="beta" min="0" max="350" value="100">
  <div class="presets">
   <button onclick="setB(0)">β=0 (1 note)</button>
   <button onclick="setB(25)">0.25</button>
   <button onclick="setB(50)">0.50</button>
   <button onclick="setB(100)">1.00</button>
   <button onclick="setB(150)">1.50</button>
   <button onclick="setB(200)">2.00</button>
   <button onclick="setB(300)">3.00</button>
  </div>
  <svg id="fan" viewBox="0 0 220 110"></svg>

  <div class="row">
   <div><label>notes / 2D tiles</label>
    <select id="notes"><option value="0" selected>whole (1 group)</option><option value="2">2</option><option value="4">4 (2×2)</option><option value="8">8 (2×4)</option><option value="16">16 (4×4)</option><option value="64">64 (8×8 spatial)</option></select></div>
   <div><label>UNet stage (spatial)</label>
    <select id="stage"><option value="down1">down1 (32×32)</option><option value="down2">down2 (16×16)</option><option value="mid" selected>mid (16×16)</option><option value="up0">up0 (16×16)</option><option value="up1">up1 (32×32)</option><option value="all">all attn</option></select></div>
  </div>

  <label>denoise steps edited (spatial)</label>
  <select id="step_mode"><option value="all" selected>all steps</option><option value="first">step 1 only (layout)</option><option value="early">early half</option><option value="late">late half (detail)</option></select>

  <label>pan toward… (optional centroid shift, α=<b id="o_alpha">0.00</b>)</label>
  <input type="text" id="pan" placeholder="e.g. a violent storm at sea, oil painting">
  <input type="range" id="alpha" min="0" max="150" value="0">

  <label><input type="checkbox" id="sealed" checked autocomplete="off"> sealed (text: neutralize pooled CLIP-G + pad tokens)</label>
  <label><input type="checkbox" id="flat"> flat norms (equalize vector lengths rᵢ)</label>
  <label><input type="checkbox" id="control"> random control (same angle per token, random direction)</label>
  <label>random draw number</label><input type="number" id="ctrl_seed" value="7919">

  <div class="row" style="margin-top:12px">
   <button class="primary" id="go">Render</button>
   <button id="reset">Reset</button>
  </div>
  <div class="row" style="margin-top:8px">
   <button id="sweep_beta">Sweep β (Knob vs Random)</button>
   <button id="sweep_notes">Sweep Notes (β=0)</button>
   <button id="sweep_layer">Sweep Layers</button>
  </div>
 </div>
</section>

<section>
 <div class="card">
  <div class="imgs">
   <div class="frame"><div class="cap"><span>Through the knob</span><span id="tag_k"></span></div><img id="img_k"></div>
   <div class="frame"><div class="cap"><span>Baseline (β = 1.00)</span><span id="tag_b"></span></div><img id="img_b"></div>
  </div>
  <div class="stats" id="stats"></div>
 </div>

 <div class="card"><h3>Animate <span style="text-transform:none">(the settings on the left, with one of them moving)</span></h3>
  <div class="row">
   <div><label>what moves</label><select id="a_what"><option value="beta">contrast β</option><option value="layer">layer</option><option value="alpha">pan α</option></select></div>
   <div><label>from</label><input type="number" id="a_from" value="0.6" step="0.05"></div>
   <div><label>to</label><input type="number" id="a_to" value="1.8" step="0.05"></div>
   <div><label>frames</label><input type="number" id="a_frames" value="24" min="2" max="600"></div>
   <div><label>fps</label><input type="number" id="a_fps" value="12" min="1" max="60"></div>
  </div>
  <label><input type="checkbox" id="a_loop" checked> there and back (no extra renders)</label>
  <div class="row"><button class="primary" id="a_go">Animate</button><button id="a_stop" disabled>Stop and save</button></div>
  <div class="mut" id="a_status" style="margin-top:8px"></div>
  <img id="a_view" style="display:none;width:100%;max-width:768px;margin-top:8px;border-radius:8px">
 </div>

 <div class="card" id="sweep_card" hidden>
  <h3 id="sweep_title">Sweep</h3>
  <div id="sweep_out"></div>
 </div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
const BOOT=/*BOOT*/null;
const layerKey=()=>$('target').value==='text'?'clip':'unet';
const chosen={clip:0,unet:0};
function layers(){
 const t=$('target').value, k=layerKey(), n=k==='clip'?BOOT.clip:BOOT.blocks[$('stage').value];
 chosen[k]=Math.min(chosen[k],n);
 $('layer').max=n; $('layer').value=chosen[k];
 $('layer_name').textContent=k==='clip'?'CLIP layer (text encoders)':'UNet block inside the stage';
 $('o_layer').textContent=chosen[k]?`${chosen[k]} of ${n}`:(k==='clip'?'encoder output':'stage outputs');
 $('stage').disabled=$('step_mode').disabled=(t==='text');
 $('sealed').disabled=(t==='spatial');
}
function setP(s){$('prompt').value=s;look()}
function setB(v){$('beta').value=v;fan();look()}
function fan(){
 const b=$('beta').value/100;
 $('o_beta').textContent=b.toFixed(2)+(b===0?' (collapsed)':b===1?' (original)':'');
 $('o_alpha').textContent=($('alpha').value/100).toFixed(2);
 $('fan').innerHTML=[-28,-17,-6,7,18,31].map(d=>{const a=Math.atan(b*Math.tan(d*Math.PI/180));
  return `<line x1="20" y1="55" x2="${20+170*Math.cos(a)}" y2="${55+170*Math.sin(a)*0.55}" stroke="var(--acc)" stroke-width="2" opacity=".75"/>`}).join('')
  +'<line x1="20" y1="55" x2="208" y2="55" stroke="var(--mut)" stroke-dasharray="5 4"/>';
}
const params=()=>({
 prompt:$('prompt').value, target:$('target').value, beta:$('beta').value/100, notes:+$('notes').value,
 block:chosen.unet, clip_layer:chosen.clip, ctrl_seed:+$('ctrl_seed').value,
 stage:$('stage').value, step_mode:$('step_mode').value, sealed:$('sealed').checked, flat:$('flat').checked,
 control:$('control').checked, pan:$('pan').value, alpha:$('alpha').value/100,
 steps:+$('steps').value, size:+$('size').value, seed:+$('seed').value
});
async function post(path,body){
 if(path!=='/status'){document.body.classList.add('busy');$('err').textContent=''}
 try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();if(!j.ok)throw new Error(j.error);return j;}
 catch(e){$('err').textContent=e.message;throw e;}
 finally{document.body.classList.remove('busy');}
}
const st=(v,l)=>`<div><b>${v}</b><span>${l}</span></div>`;
let turn=0;
async function look(){
 fan(); layers();
 const mine=++turn, p=params(), r=await post('/look', p);
 if(mine!==turn)return;
 $('img_k').src=r.knob; $('img_b').src=r.base;
 $('tag_k').textContent=`${p.target} · β=${p.beta.toFixed(2)}${p.control?' · random':''}`;
 $('tag_b').textContent=(p.sealed&&p.target!=='spatial')?'sealed baseline':'untouched';
 const m=r.metrics;
 $('stats').innerHTML=st(m.tokens,'edited slots')+st(`${m.angle}° → ${m.angle_knob}°`,'mean angle to m̂')
  +st(m.cos.toFixed(3),'cosine to orig')+st(`${m.rank} → ${m.rank_knob}`,'effective rank')
  +st(r.img_diff,'mean pixel Δ (0–255)')
  +(p.target==='text'?'':st(m.blocks,'blocks edited'));
}
async function doSweep(kind){
 const r=await post('/sweep', {...params(), kind});
 $('sweep_card').hidden=false;
 $('sweep_title').textContent=r.title;
 $('sweep_out').innerHTML=r.rows.map(row=>
  `<div class="mut" style="margin-top:10px;font-weight:600">${row.name}</div>`
  +`<div class="strip-row">${row.items.map(it=>
   `<div class="strip-cell"><img src="${it.img}"><div><b>${it.label}</b><br>cos ${it.cos} · r_eff ${it.rank}<br>Δpx ${it.diff}</div></div>`
  ).join('')}</div>`).join('');
}
$('beta').oninput=fan; $('alpha').oninput=fan;
['beta','alpha','target','notes','stage','step_mode','sealed','flat','control','steps','size','seed','ctrl_seed'].forEach(i=>$(i).onchange=look);
$('layer').oninput=()=>{chosen[layerKey()]=+$('layer').value;layers()};
$('layer').onchange=look;
['prompt','pan','seed','ctrl_seed'].forEach(i=>$(i).addEventListener('keydown',e=>{
 if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();look()}}));
$('go').onclick=look;
$('randseed').onclick=()=>{$('seed').value=Math.floor(Math.random()*100000);look()};
$('reset').onclick=()=>{$('beta').value=100;$('notes').value=0;$('alpha').value=0;$('control').checked=false;$('flat').checked=false;$('sealed').checked=true;fan();look()};
let have=-1;
function animButtons(on){$('a_go').disabled=on;$('a_stop').disabled=!on;
 ['go','sweep_beta','sweep_notes','sweep_layer'].forEach(i=>$(i).disabled=on)}
async function poll(){
 const r=await post('/status',{have});
 have=r.done;
 if(r.frame){$('a_view').src=r.frame;$('a_view').style.display='block'}
 $('a_status').textContent=`${r.done}/${r.total} frames · ${r.seconds}s`+(r.running?'':` · saved ${(r.files||[]).join(', ')} and PNG frames in ${r.folder}`)+(r.error?` · ${r.error}`:'');
 if(r.running){setTimeout(poll,1000);return}
 if(r.gif)$('a_view').src=r.gif;
 animButtons(false);
}
$('a_go').onclick=async()=>{
 have=-1;animButtons(true);$('a_status').textContent='starting…';
 try{await post('/animate',{params:params(),what:$('a_what').value,from:+$('a_from').value,to:+$('a_to').value,
  frames:+$('a_frames').value,fps:+$('a_fps').value,loop:$('a_loop').checked})}
 catch(e){animButtons(false);$('a_status').textContent='';return}
 poll();
};
$('a_stop').onclick=()=>post('/stop',{});
$('a_what').onchange=()=>{const w=$('a_what').value;
 const n=layerKey()==='clip'?BOOT.clip:BOOT.blocks[$('stage').value];
 [$('a_from').value,$('a_to').value,$('a_frames').value]=w==='beta'?[0.6,1.8,24]:w==='alpha'?[0,1,24]:[1,n,n];
 $('a_from').step=$('a_to').step=w==='layer'?1:0.05};
$('sweep_beta').onclick=()=>doSweep('beta');
$('sweep_notes').onclick=()=>doSweep('notes');
$('sweep_layer').onclick=()=>doSweep('layer');
fan(); look();
</script></body></html>
"""


def serve(lens, port=8768, open_browser=True):
    boot = dict(clip=lens.clip_layers, blocks={k: len(v) for k, v in lens.blocks.items()})
    html = HTML
    for old, new in getattr(lens, 'page_text', ()):     # another model's names on the same page
        html = html.replace(old, new)
    page = html.replace('/*BOOT*/null', json.dumps(boot)).encode('utf-8')
    name = getattr(lens, 'name', 'SDXL-Turbo')

    anim = [None]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, kind):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, page, 'text/html; charset=utf-8')

        def do_POST(self):
            local = self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')
            if not local or self.headers.get('Content-Type') != 'application/json':
                return self._send(403, b'no', 'text/plain')
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            now = anim[0]
            busy = now is not None and now.running
            if self.path in ('/animate', '/status', '/stop') or busy:
                try:
                    if self.path == '/status' and now is not None:
                        out = now.status(req.get('have', -1))
                    elif self.path == '/stop' and now is not None:
                        now.stop = True
                        out = dict(ok=True)
                    elif self.path == '/animate' and not busy:
                        reqs = anim_requests(lens, req['params'], req['what'], req['from'], req['to'], req['frames'])
                        anim[0] = Animation(lens, reqs, max(1, min(float(req['fps']), 60)), bool(req['loop']),
                                            dict(req, model=getattr(lens, 'name', 'SDXL-Turbo')))
                        out = dict(ok=True)
                    else:
                        out = dict(ok=False, error='an animation is running: stop it first' if busy else 'no animation')
                except Exception as e:
                    out = dict(ok=False, error=f'{type(e).__name__}: {e}')
                return self._send(200, json.dumps(out).encode('utf-8'), 'application/json')
            try:
                with lens.lock:
                    if self.path == '/look':
                        base = lens.base_image(req['prompt'], req['steps'], req['size'], req['seed'],
                                               sealed=req['sealed'], target=req['target'])
                        img, m = lens.generate(**req)
                        out = dict(ok=True, knob=img_to_b64(img), base=img_to_b64(base),
                                   metrics=m, img_diff=pixel_diff(img, base))
                    elif self.path == '/sweep' and req.get('kind') == 'layer':
                        req.pop('kind')
                        base = lens.base_image(req['prompt'], req['steps'], req['size'], req['seed'],
                                               sealed=req['sealed'], target=req['target'])
                        items = [dict(label=label, img=img_to_b64(im), cos=f'{m["cos"]:.2f}',
                                      rank=f'{m["rank_knob"]:.1f}', diff=pixel_diff(im, base))
                                 for label, im, m in lens.layer_sweep(req)]
                        out = dict(ok=True, title=f'Layer sweep ({req["target"]}, β={req["beta"]})',
                                   rows=[dict(name='random control' if req['control'] else 'knob', items=items)])
                    elif self.path == '/sweep':
                        kind = req.pop('kind', 'beta')
                        base = lens.base_image(req['prompt'], req['steps'], req['size'], req['seed'],
                                               sealed=req['sealed'], target=req['target'])
                        rows = []
                        if kind == 'beta':
                            for ctrl, name in ((False, 'Knob'), (True, 'Matched-Angle Random Control')):
                                items = []
                                for b in SWEEP_BETAS:
                                    im, m = lens.generate(**dict(req, beta=b, control=ctrl))
                                    items.append(dict(label=f'β={b}', img=img_to_b64(im),
                                                      cos=f'{m["cos"]:.2f}', rank=f'{m["rank_knob"]:.1f}',
                                                      diff=pixel_diff(im, base)))
                                rows.append(dict(name=name, items=items))
                            title = f'β sweep ({req["target"]}, sealed={req["sealed"]}, stage={req["stage"]})'
                        else:
                            items = []
                            for k in SWEEP_NOTES:
                                im, m = lens.generate(**dict(req, beta=1.0 if k == 0 else 0.0, notes=k, control=False))
                                items.append(dict(label='off' if k == 0 else f'{k} notes', img=img_to_b64(im),
                                                  cos=f'{m["cos"]:.2f}', rank=f'{m["rank_knob"]:.1f}',
                                                  diff=pixel_diff(im, base)))
                            rows.append(dict(name='Notes / Spatial Tiles (β = 0)', items=items))
                            title = f'Notes sweep ({req["target"]}, sealed={req["sealed"]}, stage={req["stage"]})'
                        out = dict(ok=True, title=title, rows=rows)
                    else:
                        out = dict(ok=False, error='unknown path')
            except Exception as e:
                out = dict(ok=False, error=f'{type(e).__name__}: {e}')
            self._send(200, json.dumps(out).encode('utf-8'), 'application/json')

    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    url = f'http://127.0.0.1:{port}/'
    print(f'{name} Contrast Knob at', url, '(Ctrl+C to stop)')
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def cli_sweep(lens, a):
    d = os.path.join(HERE, 'runs', time.strftime('%Y%m%d-%H%M%S-') + f'img-{a.sweep}-{a.target}')
    os.makedirs(d, exist_ok=True)
    base = lens.base_image(a.prompt, a.steps, a.size, a.seed, sealed=a.sealed, target=a.target)
    rows_imgs, rows_lbls, log = [], [], []
    if a.sweep == 'layer':
        for ctrl, tag in ((False, 'knob'), (True, 'rand')):
            req = dict(prompt=a.prompt, target=a.target, beta=a.beta, notes=a.notes, stage=a.stage,
                       step_mode=a.step_mode, sealed=a.sealed, flat=a.flat, control=ctrl, steps=a.steps,
                       size=a.size, seed=a.seed, ctrl_seed=a.ctrl_seed)
            imgs, lbls = [], []
            for label, im, m in lens.layer_sweep(req):
                diff = pixel_diff(im, base)
                imgs.append(im)
                lbls.append(f'{tag} {label} d={diff}')
                log.append(dict(control=ctrl, layer=label, img_diff=diff, **m))
                print(' ', lbls[-1], flush=True)
            rows_imgs.append(imgs)
            rows_lbls.append(lbls)
    elif a.sweep == 'beta':
        for ctrl, tag in ((False, 'knob'), (True, 'rand')):
            imgs, lbls = [], []
            for b in SWEEP_BETAS:
                im, m = lens.generate(a.prompt, target=a.target, beta=b, notes=a.notes, stage=a.stage,
                                      step_mode=a.step_mode, sealed=a.sealed, flat=a.flat, control=ctrl,
                                      pan=a.pan, alpha=a.alpha, steps=a.steps, size=a.size, seed=a.seed,
                                      ctrl_seed=a.ctrl_seed, block=a.block, clip_layer=a.clip_layer)
                diff = pixel_diff(im, base)
                imgs.append(im)
                lbls.append(f'{tag} b={b} cos={m["cos"]:.2f} r={m["rank_knob"]:.1f} d={diff}')
                log.append(dict(control=ctrl, beta=b, img_diff=diff, **m))
                print(' ', lbls[-1], flush=True)
            rows_imgs.append(imgs)
            rows_lbls.append(lbls)
    else:
        imgs, lbls = [], []
        for k in SWEEP_NOTES:
            im, m = lens.generate(a.prompt, target=a.target, beta=1.0 if k == 0 else 0.0, notes=k,
                                  stage=a.stage, step_mode=a.step_mode, sealed=a.sealed, flat=a.flat,
                                  control=False, steps=a.steps, size=a.size, seed=a.seed,
                                  block=a.block, clip_layer=a.clip_layer)
            diff = pixel_diff(im, base)
            imgs.append(im)
            lbls.append(f'{"off" if k == 0 else f"{k} notes"} cos={m["cos"]:.2f} r={m["rank_knob"]:.1f} d={diff}')
            log.append(dict(notes=k, img_diff=diff, **m))
            print(' ', lbls[-1], flush=True)
        rows_imgs.append(imgs)
        rows_lbls.append(lbls)
    sheet = make_sheet(rows_imgs, rows_lbls)
    sheet_path = os.path.join(d, 'sheet.png')
    sheet.save(sheet_path)
    with open(os.path.join(d, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(args=vars(a), rows=log), f, indent=1)
    print('Saved:', sheet_path)


def parser(doc, model, stages, stage, size, port):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default=model)
    p.add_argument('--device')
    p.add_argument('--port', type=int, default=port)
    p.add_argument('--no-open', action='store_true')
    p.add_argument('--sweep', choices=['beta', 'notes', 'layer'])
    p.add_argument('--beta', type=float, default=0.0, help='layer sweep: the setting tried at every layer')
    p.add_argument('--block', type=int, default=0, help='spatial: one transformer block in the stage (0 = stage outputs)')
    p.add_argument('--clip-layer', type=int, default=0, help='text: edit after this CLIP layer (0 = encoder output)')
    p.add_argument('--ctrl-seed', type=int, default=7919, help='which random draw the control uses')
    p.add_argument('--prompt', default=DEFAULT_PROMPT)
    p.add_argument('--target', default='text', choices=['text', 'spatial', 'both'])
    p.add_argument('--stage', default=stage, choices=stages)
    p.add_argument('--step-mode', default='all', choices=['all', 'first', 'early', 'late'])
    p.add_argument('--notes', type=int, default=0)
    p.add_argument('--sealed', action=argparse.BooleanOptionalAction, default=True, help='text: on unless --no-sealed')
    p.add_argument('--flat', action='store_true')
    p.add_argument('--pan', default='')
    p.add_argument('--alpha', type=float, default=0.0)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--size', type=int, default=size)
    p.add_argument('--seed', type=int, default=42)
    return p


def main():
    p = parser(__doc__, MODEL_ID, stages=['down1', 'down2', 'mid', 'up0', 'up1', 'all'], stage='mid',
               size=512, port=8768)
    a = p.parse_args()
    lens = TurboLens(a.model, a.device)
    if a.sweep:
        cli_sweep(lens, a)
    else:
        serve(lens, a.port, not a.no_open)


if __name__ == '__main__':
    main()