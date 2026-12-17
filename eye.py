"""The eye: LooseQualia sees its own painting and drifts toward what it sees.

SigLIP was trained to put pictures and their descriptions close together. So the eye compares a painting with
"a photograph of <word>" for every word in the galaxy, takes the few best, and returns the blend of where those
words live in Qwen:        v = sum_i softmax(score_i) * C_i

    score_i = scale * cos(picture, word_i)  -  boredom * 8 * max(0, cos(C_i, where it has been lately))

The second term is the fatigue: words close to the recent past count for less, so the next-best reading wins.
The shuffled eye is the control. It sees the same things but each word sends it to another word's place.
"""
import hashlib
import os

import numpy as np
import torch

from space import unit

MODEL = 'google/siglip-base-patch16-224'


def siglip_functions(model, tokenizer, processor, batch=256):
    """(embed_text, embed_image, scale) from a loaded SigLIP. Unit-length rows."""
    def features(out):                  # transformers 5 returns an object here, 4 a tensor
        t = out if torch.is_tensor(out) else out.pooler_output
        return torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def read(texts, device):
        rows = []
        for i in range(0, len(texts), batch):
            enc = tokenizer(texts[i:i + batch], padding='max_length', truncation=True, return_tensors='pt')
            rows.append(features(model.get_text_features(**{k: v.to(device) for k, v in enc.items()})))
            if (i // batch) % 20 == 19:
                print(f'  the eye has read {i + batch} of {len(texts)} words', flush=True)
        return np.concatenate(rows)

    def embed_text(texts):
        """The one long job. It borrows the graphics card if there is room, then goes back to the CPU."""
        if len(texts) > 1000 and torch.cuda.is_available():
            try:
                model.to('cuda')
                return read(texts, 'cuda')
            except RuntimeError as e:
                print(f'  no room on the graphics card ({type(e).__name__}), reading on the CPU', flush=True)
            finally:
                model.to('cpu')
                torch.cuda.empty_cache()
        return read(texts, 'cpu')

    @torch.no_grad()
    def embed_image(img):
        return features(model.get_image_features(**processor(images=img, return_tensors='pt')))[0]

    return embed_text, embed_image, float(model.logit_scale.detach().exp())


def load_siglip(model_id=MODEL):
    """On the CPU, so the graphics card is left to Qwen and FLUX."""
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(model_id).eval()
    return siglip_functions(model, AutoTokenizer.from_pretrained(model_id),
                            AutoImageProcessor.from_pretrained(model_id))


class Eye:
    def __init__(self, space, embed_text, embed_image, scale, cache_dir=None, seed=7):
        self.sp, self.embed_image, self.scale = space, embed_image, scale
        key = hashlib.md5('|'.join(space.words).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f'eye_{key}.npy') if cache_dir else None
        if path and os.path.exists(path):
            self.T = np.load(path)
        else:
            self.T = embed_text([f'a photograph of {w}' for w in space.words])
            if path:
                np.save(path, self.T)
        self.shuffle = np.random.default_rng(seed).permutation(len(space.words))

    def look(self, img, lately=None, boredom=0.5, shuffled=False, k=8):
        """-> (v, the words it saw, the words whose places v is made of). Best first."""
        lands = self.shuffle if shuffled else np.arange(len(self.sp.words))
        score = self.scale * (self.T @ self.embed_image(img))
        if lately is not None and boredom > 0:
            score = score - boredom * 8.0 * np.maximum(self.sp.U @ unit(lately), 0.0)[lands]
        best = np.argsort(-score)[:k]
        w = np.exp(score[best] - score[best[0]])
        w = w / w.sum()
        v = (w[:, None] * self.sp.C[lands[best]]).sum(0)
        return v, [self.sp.words[i] for i in best], [self.sp.words[i] for i in lands[best]]
