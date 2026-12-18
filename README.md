# LooseQualia 3

(EDIT 18th: Added loose2.py that created some of the results. Use Loose.py for the experience still)

**The latest LooseQualia.** Older versions: [LooseQualia](https://github.com/anttiluode/LooseQualia) and
[LooseQualia2](https://github.com/anttiluode/LooseQualia2).

```
python loose.py
```

Then open http://127.0.0.1:8030.

A frozen Qwen walks through its own concepts, FLUX paints where it stands, and now an eye looks at the
painting and moves it. It paints, sees its own painting, drifts, and paints again.

It is [LooseQualia](https://github.com/anttiluode/LooseQualia) with that loop closed. LooseQualia itself joins
[InnerSpace](https://github.com/anttiluode/InnerSpace) (the explorer and its galaxy) and
[SemanticControlKnob](https://github.com/anttiluode/SemanticControlKnob) (the knob on FLUX.2 klein).

**Status:** the app and the eye run on the real weights on an RTX 3060 (12 GB). Whether turning (below) breaks the
eye's loops has not been measured.

## What is new in LooseQualia 3

* **A much larger space.** Besides the 7,965 WordNet nouns, whole words are harvested from Qwen's own tokenizer and
  from the 100,000 most frequent English words, and Qwen reads each one: **62,946 places**. Plain inflections are
  dropped and the rest is fenced. The frequency list includes **names of real people**, so the painter may draw a
  likeness of one. `--more 0` keeps to the model's own tokens (13,371 places), where word pieces such as "garg" are
  among them. `--names` adds capitalised tokens. `--words wordnet` goes back to the old set.
* **Footprints that fade**, so it does not keep going back to the same subjects. After each leg the MLPs of blocks 0
  to 8 write a little less in the direction of where it walked. The wear fades and is capped, the weights are not
  edited, and closing the program forgets it. The map is read again from the worn model every 5 legs, which takes a
  while with the large word list. `--wear 0.2` (0 turns it off), `--recover 0.05`, `--budget 1.15`. These settings
  have not been measured. See `wear.py`.
* **The eye turns the body.** It used to slide the explorer toward what it saw. Now the body turns part of the way
  toward it through the heading ring and walks, so some of the old heading carries on. The page and `--eye-moves`
  switch between `turn` and `pull` (the old way), so the two can be compared. **pull** sets how much of the turn and
  of the distance it takes. Whether turning breaks the loops has not been tested on the real models.

The first start is slow, likely many minutes: Qwen reads every word, then the eye does. Both print their progress and are saved in
`runs/`. Install the two new packages with `python3.13 -m pip install -r requirements.txt`.

## The eye

Set **eye** to "sees its painting". After each leg, SigLIP compares the last painting with `a photograph of
<word>` for every word in the galaxy, and the explorer's spot p moves toward a blend of the best eight:

    v = sum_i softmax(score_i) * C_i            C_i is where word i lives in Qwen
    score_i = scale * cos(picture, word_i)  -  boredom * 8 * max(0, cos(C_i, s))
    p  <-  p + pull * (v - p)                   then rescaled to a word's length
    s  <-  0.7 * s + 0.3 * p                    a slow trace of where it has been

- **pull**: how far it goes toward what it sees. 0 is not at all, 1 jumps there.
- **boredom**: how much less a word counts when it is close to the recent past. At 0 it may settle into one
  place and stay.
- **shuffled (control)**: it sees the same pictures, but every word sends it to some other word's place. If
  "sees its painting" behaves no differently from this, the seeing is not what is doing it.

The explorer is told that it drifted, so it can think about it. It still chooses its own moves, and Go and
Whisper work as before. Each look is written to `runs/<time>/eye.jsonl` (what it saw, where it went), for
asking where it tends to end up from different starts.

The eye runs on the CPU. The first time you open it, it downloads SigLIP (`google/siglip-base-patch16-224`,
under 1 GB) and reads the 8,000 words, so the first look takes a while.

## The trip file, and leaving it alone

Every run writes `runs/<time>/trip.json`, rewritten after each leg. **Save trip** on the page makes a copy of it as it
is at that moment. Attach one to a chat with an AI and it can be read through afterwards.

Each leg in it holds: the goal and every knob, where it started and ended (nearest words), what the eye saw and where
that sent it, how far the eye moved it and how far the decision did, the explorer's thought, raw reply and action,
what the model says the spot is, any LISTEN, and the picture files. A `summary` at the top counts it all up.

To let it wander with no page:

```
python3.13 loose.py --headless --minutes 60 --goal "think about plants"
```

The eye is on in headless unless you say `--eye off` or `--eye shuffled`. Also `--pull`, `--boredom`, `--mind`,
`--in-betweens`, `--restless`, `--legs N`. Without `--minutes` or `--legs` it goes until Ctrl+C. Pictures are saved
next to the trip, several hundred an hour. On Windows it asks the machine not to sleep while it runs.

## Run it

Python 3.10 or newer, an NVIDIA card (written for 12 GB).

```
git clone https://github.com/anttiluode/LooseQualia3
cd LooseQualia3
python -m pip install -r requirements.txt
python loose.py
```

On Windows, install the CUDA build of torch first if you do not have it (pick the command at
[pytorch.org](https://pytorch.org/get-started/locally/)).

It opens http://127.0.0.1:8030. The first run downloads FLUX.2 klein 4B (about 16 GB, reused if you already
have it) and a small picture filter, then reads 8,000 words through the model once. It also prints one line,
`The mind, asked to say hello: ...`. If that line is gibberish, the explorer's mind is not working.

## How the pieces connect

One model does three jobs. The Qwen3 4B that FLUX.2 klein uses as its text encoder is also the landscape the
explorer walks in and the mind that decides where to go.

- The explorer stands at a vector in the state after block 8 (counting from 0).
- FLUX reads that same Qwen at hidden states 9, 18 and 27. State 9 is the output of block 8.
- So the spot is written directly into the carrier prompt `a photograph of <spot>`, in the last word's place.
  The later layers process it and FLUX paints the result. No word is chosen for it.

The two do not fit in 12 GB together, so they take turns: the explorer makes one decision and walks a leg,
then the card goes to FLUX, which paints the trip.

**What gets painted** is each jump as a straight line from one concept to the next, with **images between** evenly
spaced on it (6 unless you change it). With the eye open a leg has two jumps, the eye's and then the explorer's.
The single steps on the way are not painted. A leg that does not move paints nothing. The same seed and the same start give the same pictures again;
change `--start` or `--seed` for others.

The galaxy positions are a PCA of this model's own word states. The line on it is the jump being painted.

## The controls

| control | what it does |
| --- | --- |
| paint: the spot itself | the vector where the explorer stands |
| paint: the nearest word | `a photograph of <word>`, for comparison |
| paint: what it thinks | the explorer's last sentence as the prompt |
| sealed | the slots after the words are replaced with those of an empty prompt, so only the words carry the meaning |
| images between | pictures between the two ends of a trip, 0 to 60 |
| knob: words | contrast on what FLUX reads. 1 changes nothing, 0 leaves one direction |
| knob: picture | the same contrast inside FLUX's double-stream blocks |
| knob: its mind | the same contrast on the prompt the explorer reads before it decides |
| show after | seconds a picture waits before it appears |
| Freeze, Black, Size, Save film | Esc is Freeze and Black together |

The noise seed is the same for every picture, so changes come from where the explorer is.

## The page

Four columns, so no window sits on another: stats and journal, the galaxy with its goal, Listen and log, the
painting, and the explorer's mind with the controls. **Size** cycles the picture: normal, bigger (knobs put
away), full screen. A window narrower than 1200 px stacks them and scrolls.

**Read its thoughts aloud** uses the browser's own speech voices; pick one under the checkbox. A thought is
spoken after the same delay as a picture. If the explorer thinks faster than the voice talks, older thoughts
are skipped. STOP, Freeze and Black silence it, and fenced words are never read. Some voices (the "Online"
ones in Edge) send the text to the browser maker's server to be spoken.

## When it gets stuck

A small model likes to circle one idea, or to choose LISTEN again and again on one spot. Three things act
against that:

- **restless** (off by default, because it can pull the explorer away from what you asked for): if its nearest concepts are still largely the same as three decisions ago, the
  program picks a far word and sends it there. That move is the program's, not the model's, and the log says so.
- The same spot at the same listen strength is only listened to once.
- If the listening words fall apart (usually strength 2 to 3), they are not fed back into its thinking.

## Showing it live

Open http://127.0.0.1:8030/preview in a second window that the audience cannot see. Pictures appear there as
soon as they are painted, and in the main window after the delay. **STOP** (Esc) blacks out the show and
drops what is waiting.

There are two other guards, and both are limited:

- `fence.txt` is a list of blocked words. It is applied to the word list, the explorer's thoughts and the
  captions. It cannot stop a picture whose words are all harmless.
- A classifier checks each picture for **sexual content only**. It does not look for violence or anything
  else, and it can miss things.

Every picture that passed the classifier is saved in `runs/<time>/`, including ones you stopped from being
shown. "Save film" uses those files, so look through them before sharing a film.

## Options

`--size 768` (bigger is slower), `--seed`, `--goal`, `--start`, `--port`, `--no-browser`,
`--no-filter` (without it the program refuses to start if the filter cannot load).

`--tiny` runs random tiny models, to check the plumbing without any download. `python -m unittest test_loose`
runs the tests the same way.

## Files

`harvest.py` gets more words out of the model.

`trip.py` writes the trip file.

`loose.py` the app: the page and the walk, `wear.py` the fading footprints,
`eye.py` the eye, `painter.py` spot to picture, `static/` the pages, `tiny.py` the test models.
`space.py`, `ring.py`, `explorer.py`, `brain.py`, `qwen.py` and `data/words.json` come unchanged from
InnerSpace (its page is rearranged here). `flux_knob.py` and `img_knob.py` come unchanged from SemanticControlKnob.

MIT licence. FLUX.2 klein 4B and Qwen3 are Apache 2.0.
