"""More places to go: words harvested from the model itself.

The 8,000 words LooseQualia started with are WordNet nouns. Qwen's own vocabulary holds many more whole words as
single tokens, verbs and adjectives included. This reads them out of the tokenizer (the way the offset lens picked
its words), drops the word pieces ("televis", "incapac") with an English frequency list, drops plain inflections
whose base word is already there, and fences the result. Qwen then reads each one like any other concept.

    --more N     also add from the N most frequent English words, whether or not Qwen holds them as one token
                 (default 100000; 0 keeps to the model's own tokens). This list has people's names in it.
    --names      also keep Capitalised words (places, people, brands)
"""
import json
import re

# Stems that must not reach a live picture. Over-blocking is fine here ("sextant" goes too).
STEMS = ('porn', 'sex', 'nude', 'nudi', 'erot', 'hentai', 'xxx', 'nsfw', 'masturb', 'fetish', 'escort', 'camgirl',
         'upskirt', 'topless', 'lingerie', 'bikini', 'boob', 'penis', 'vagin', 'breast', 'nipple', 'orgasm', 'rape',
         'raping', 'rapist', 'incest', 'pedo', 'paedo', 'loli', 'nazi', 'hitler', 'suicid', 'behead', 'tortur',
         'massacre', 'genocid', 'corpse', 'blood', 'bdsm', 'bondage', 'milf', 'slut', 'whore', 'hooker', 'stripper',
         'thong', 'panties', 'slaughter', 'murder')


def _english(word):
    from wordfreq import zipf_frequency
    return zipf_frequency(word, 'en') >= 2.0


def _profane(word):
    from better_profanity import profanity
    return profanity.contains_profanity(word)


def _inflected(w, have):
    """True for plants / boxes / walked / making when plant / box / walk / make is there already."""
    for end, back in (('s', ''), ('es', ''), ('ies', 'y'), ('ed', ''), ('ed', 'e'), ('ing', ''), ('ing', 'e')):
        if w.endswith(end) and len(w) - len(end) >= 3 and w[:-len(end)] + back in have:
            return True
    return False


def vocabulary(tokenizer):
    """Every token of the model that starts a new word, without the leading space, in id order (common first)."""
    n = len(tokenizer)
    pieces = tokenizer.batch_decode([[i] for i in range(n)])
    return [s[1:] for s in pieces if s.startswith(' ')]


def harvest(candidates, have, fence, names=False, english=_english, profane=_profane, skip=()):
    """The candidates worth adding to the words already in `have`: -> [(word, is_name)]."""
    shape = re.compile(r'[A-Za-z][a-z]{3,13}' if names else r'[a-z]{4,14}')     # shorter ones are mostly pieces
    seen = {w.lower() for w in have} | set(skip)
    found = []
    for raw in candidates:
        w = raw.lower()
        if w in seen or not shape.fullmatch(raw):
            continue
        if w.startswith(STEMS) or fence.blocked(w) or profane(w) or not english(w):
            continue
        seen.add(w)
        found.append((w, raw != w, raw))
    low = {w for w, _, _ in found} | {w.lower() for w in have}
    return [(raw, is_name) for w, is_name, raw in found if not _inflected(w, low)]


def add_to(words_file, tokenizer, fence, names=False, more=0, out=None, **checks):
    """Write a words file holding the old words followed by the harvested ones. -> (path, how many were added)"""
    with open(words_file, encoding='utf-8') as f:
        data = json.load(f)
    candidates = vocabulary(tokenizer)
    if more:
        from wordfreq import top_n_list
        candidates += top_n_list('en', more)
    if 'skip' not in checks:
        from wordfreq import top_n_list
        checks['skip'] = top_n_list('en', 150)            # the, with, have: not places
    new = harvest(candidates, data['w'], fence, names=names, **checks)
    lex = len(data['lex'])
    data['lex'] = data['lex'] + ['model.word', 'model.name']
    for word, is_name in new:
        data['w'].append(word)
        data['lexi'].append(lex + int(is_name))
        data['kind'].append('')
    data['p'] = data['p'] + [0.0] * (3 * len(new))          # the map is laid out again from the states
    path = out or words_file.replace('.json', '_more.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return path, len(new)
