# LooseQualia 3

**The latest LooseQualia: the explorer moves more.** The main explorer is now `loose2.py`, where walking wears the
model and the wear fades again. Older versions: [LooseQualia](https://github.com/anttiluode/LooseQualia) and
[LooseQualia2](https://github.com/anttiluode/LooseQualia2).

```
python loose2.py
```

Then open http://127.0.0.1:8031. `python loose.py` starts the same thing.

## What is new

**Footprints that fade.** Wherever the explorer steps, the MLPs of blocks 0 to 8 write a little less in that
direction. Old marks fade, so a place it keeps returning to wears down and later comes back. The map it walks on is
read again from the worn model every 5 legs. The weights themselves are not edited, and closing the program
forgets everything.

| option | default | what it does |
| --- | --- | --- |
| `--wear` | 0.2 | how much one leg wears, shared over its steps |
| `--recover` | 0.05 | share of the whole scar that fades each leg (half gone in about 14 legs) |
| `--budget` | 1.15 | largest size of the scar |
| `--layers` | 0-8 | which blocks wear |
| `--mode off` | | walk without wearing |

Also: the start marker is now "start" (the old name "home" pulled the explorer toward the word home), and the
same BRIDGE twice in a row steps forward instead. The default word list is the model's own words (13,371 places).
Word pieces such as "garg" or "hosp" are among them, and they stay.

## Results, Dec 17 2026

One RTX 3060, the real weights. Every run is in [`runs/`](runs/). Unless said otherwise the walks had no pictures
and no eye. **These runs used the earlier settings** (wear 0.05 per step, recover 0.01, budget 6), not the
defaults above.

### With pictures and the eye, no wear

In the first run (62,946 places, 11 legs) the path was idea, bansal, vinay, naveen, ahuja, naveen, bansal, kunal,
agent. The eye kept naming Indian first names in the paintings, and the explorer mostly did GO to what it was told.
A leg took 60 to 104 seconds. Without painting a leg takes 2 to 12.

### Walking only, 40 legs, one run each

| | no wear | block 8 | random dents | blocks 0-8 |
| --- | --- | --- | --- | --- |
| different places legs ended on | 5 | 7 | 2 | 9 |
| average word movement (share of a word's length) | 0 | 2.5% | 1.0% | 43% |
| fixed questions answered differently, of 5, at the end | 0 | 0 | 1 | 3 |
| surprise on plain sentences (lower is better) | 3.079 | 3.068 | 3.078 | 3.733 |

* Wearing block 8 alone barely touched the model. Its 7 places against 5 and 2 are within what chance does.
* Wearing blocks 0 to 8 took the walk somewhere new: idea, thought, home, hospital, hosp, hadn, shouldn, remote.
  The "random dents" run belongs to the block 8 setting, so it is not a control for this one.
* It still stayed in one place for several legs at a time.

How the blocks 0-8 run went as the scar grew:

| leg | 5 | 10 | 15 | 20 | 30 | 40 |
| --- | --- | --- | --- | --- | --- | --- |
| scar size | 0.86 | 1.17 | 1.19 | 1.33 | 1.57 | 1.69 |
| visited places changed, times more than far ones | 130 | 38 | 38 | 10 | 2.8 | 2.8 |
| surprise (3.079 unworn) | 3.11 | 3.14 | 3.16 | 3.34 | 3.38 | 3.73 |

Up to a scar of about 1.2 the change stayed close to where it had walked and the language held. Past 1.3 it spread
and grammar began to break ("anxiety about the and the unknown" at leg 40). That is why the budget is now 1.15.

A word also moved in meaning. Early on, the spot called "home" was read as house and residence. By leg 34 the
spot the worn map called "home" was read as keyboard and computer, and the explorer went on to "remote".

### A frozen scar, 30 legs, 3 runs each

The scar from the blocks 0-8 run, loaded and worn no further:

| | no scar | scar | rotated scar |
| --- | --- | --- | --- |
| legs ending on a place the scar came from | 72% | 11% | 100% |
| different places per run | 3.3 | 4.3 | 3.0 |
| visited places changed, times more than far ones | | 2.8 | 1.4 |

With the real scar the explorer left idea / suggestion / thought for ideology / mythology / symbolism, or for
thoughtful. Then it stayed there. **A frozen scar moves the rut; it does not remove it.**

The rotated scar was meant to be an equally strong control and was not: it changed the visited places about 20
times less (KL 0.064 against 1.33). So these runs do not show that *which* places were worn is what mattered, only
that a hard enough dent moves the walk. `--rotate` now turns the scar only inside the directions the words use. That
fairer control has not been run.

### On the page

One look at a live run with the current defaults, from a screenshot: 30 decisions, 331 steps, 23 places, scar about
0.7. **restless**, the eye and boredom 1.4 were on too, and restless had just sent it from "leader" to "vandalism".
So the wandering there cannot be credited to the wear alone. The current defaults have no measured run yet.

### What to run next

```
python loose2.py --headless --legs 40 --no-paint
python loose2.py --headless --legs 40 --no-paint --mode off
```

The first shows whether fading footprints keep it moving without breaking its grammar. The second is the same walk
unworn.

`trip.json` in each run folder holds every leg. `--compare runs/<run>/scar.npz --seeds 1,2` repeats the frozen scar
table. The docstring at the top of `loose2.py` describes every option and measure.

## The base it is built on (LooseQualia 3)

* **A larger space.** Besides the 7,965 WordNet nouns, whole words are harvested from Qwen's own tokenizer, and
  Qwen reads each one: **13,371 places**. Plain inflections are dropped and the rest is fenced. `--more 100000` also
  adds the most frequent English words (**62,946 places**); that list includes **names of real people**, so the
  painter may draw a likeness of one. `--names` adds capitalised tokens. `--words wordnet` goes back to the old set.
* **The eye turns the body.** It used to slide the explorer toward what it saw. Now the body turns part of the way
  toward it through the heading ring and walks, so some of the old heading carries on. The page and `--eye-moves`
  switch between `turn` and `pull` (the old way), so the two can be compared. **pull** sets how much of the turn and
  of the distance it takes. Whether turning breaks the loops has not been tested on the real models.

The first start is slow, likely many minutes: Qwen reads every word, then the eye does. Both print their progress and are saved in
`runs/`. Install the two new packages with `python3.13 -m pip install -r requirements.txt`.


A frozen Qwen walks through its own concepts, FLUX paints where it stands, and now an eye looks at the
painting and moves it. It paints, sees its own painting, drifts, and paints again.

It is [LooseQualia](https://github.com/anttiluode/LooseQualia) with that loop closed. LooseQualia itself joins
[InnerSpace](https://github.com/anttiluode/InnerSpace) (the explorer and its galaxy) and
[SemanticControlKnob](https://github.com/anttiluode/SemanticControlKnob) (the knob on FLUX.2 klein).

**Status:** the app, the eye and the wear run on the real weights on an RTX 3060 (12 GB). What has and has not been
measured is in the results above.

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
python3.13 loose2.py --headless --minutes 60 --goal "think about plants"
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
python loose2.py
```

On Windows, install the CUDA build of torch first if you do not have it (pick the command at
[pytorch.org](https://pytorch.org/get-started/locally/)).

It opens http://127.0.0.1:8031. The first run downloads FLUX.2 klein 4B (about 16 GB, reused if you already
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
then the card goes to FLUX, which paints the steps of that leg.

The galaxy positions are a PCA of this model's own word states.

## The controls

| control | what it does |
| --- | --- |
| paint: the spot itself | the vector where the explorer stands |
| paint: the nearest word | `a photograph of <word>`, for comparison |
| paint: what it thinks | the explorer's last sentence as the prompt |
| sealed | the slots after the words are replaced with those of an empty prompt, so only the words carry the meaning |
| in-betweens | extra pictures between two steps |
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

Open http://127.0.0.1:8031/preview in a second window that the audience cannot see. Pictures appear there as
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

`--size 768` (bigger is slower), `--seed`, `--per-leg`, `--goal`, `--start`, `--port`, `--no-browser`,
`--no-filter` (without it the program refuses to start if the filter cannot load).

`--tiny` runs random tiny models, to check the plumbing without any download. `python -m unittest test_loose test_loose2`
runs the tests the same way.

## Files

`harvest.py` gets more words out of the model.

`trip.py` writes the trip file.

`loose2.py` the main explorer (the wear and its measures), `loose.py` the page and walk it is built on,
`eye.py` the eye, `painter.py` spot to picture, `static/` the pages, `tiny.py` the test models.
`space.py`, `ring.py`, `explorer.py`, `brain.py`, `qwen.py` and `data/words.json` come unchanged from
InnerSpace (its page is rearranged here). `flux_knob.py` and `img_knob.py` come unchanged from SemanticControlKnob.

MIT licence. FLUX.2 klein 4B and Qwen3 are Apache 2.0.
