# For whoever goes on from here

Person or agent. [README.md](README.md): what this is, how to use it, how good it is. [TRAINING.md](TRAINING.md): the
data and the commands behind the models. [MODELS.md](MODELS.md): whose work is in it, and the terms.

## Setting up

- `uv sync` with the right extra, then activate `.venv`. A plain `uv run` would put the default PyTorch back in place
  of the one for AMD or for the processor; use the activated environment or `uv run --no-sync`.
- `python -m vox.fetch` is enough to sing. To measure, also `python -m vox.fetch tracker` (0.4 GB).
- Everything that is not code lives in `data/`, or where `$VOX_DATA` points: `models/` (trained here), `raw/`
  (published by others), `sets/` (recordings packed for training). Git leaves it out. `.gitignore` names what goes in,
  not what stays out, so a new kind of file needs a line there.
- `pytest -q tests` and `ruff check .` need no graphics card. Tests that need models or dictionaries skip themselves
  until these are fetched.

## Where things are

| Files | What |
| --- | --- |
| `vox/words.py`, `phones.py` | spelling to sounds; the inventory of sounds, one for all languages |
| `vox/score.py`, `lily.py` | notes, words, tempo, dynamics, breaths; MusicXML and simple LilyPond |
| `vox/sing.py` | the whole chain, and every correction made by rule |
| `vox/timing.py`, `perform.py`, `voice.py`, `vocoder.py`, `nets.py` | the networks |
| `vox/room.py`, `accompany.py` | hall and mixing; instruments through MuseScore |
| `vox/render.py` | command line for one MusicXML line |
| `vox/fetch.py`, `pack.py`, `data.py`, `align.py`, `train_voice.py`, `muon.py` | data and training |
| `vox/diction.py`, `consonants.py`, `measure.py`, `look.py`, `check.py`, `check_perform.py`, `tune.py`, `realness.py`, `judge.py` | measuring |
| `songs/` | the pieces of the listening page; `songs.show` keeps every voice as a dry stem, with its plan beside it (`.npz`) |

## Checking a change

With the same code, device and seed the samples came out the same, bit for bit, so a change that should not be heard can
be proven.

| Question | Command | Published version |
| --- | --- | --- |
| Are the words there? | `python -m vox.diction out/stems/*.wav` | clear sounds: `dona` 100 %, `cara` 90 %, `apres` 81 %, `cruda` 95–98 % |
| Does it move like a singer? | `python -m vox.measure out/stems/dona-solo.wav` | wander 0.47, rate 5.4, extent 0.67, swell 0.84, shimmer 2.8 |
| Is each consonant as in recordings? | `python -m vox.consonants out/stems/cara-*.wav --sets it` | |
| How good is the voice alone? | `python -m vox.check voice1 --n 20 --steps 16 --device cuda` | vowels .61, voiced .48, voiceless .52 |
| And the performer? | `python -m vox.check_perform perf1` | |
| Which settings are best? | `python -m vox.tune voice1 --push 1.6 2.2 3 --steps 8 16` | push 2.2; more than 8 steps measure no better |
| What does it look like? | `python -m vox.look out.png out/stems/dona-solo.wav` | |

The stems of the published version were sung with `--steps 16 --takes 16 --tries 3 --device cuda`. `consonants`,
`check`, `check_perform` and `tune` need the packed recordings, `tune` also `python -m vox.fetch judge` (1.3 GB).

These find faults. None of them tells whether it sounds human, so in the end somebody has to listen. Say which version
was heard, and by whom.

## Traps

- **The inventory is part of the models.** Changing the order or number of `phones.SYMBOLS` or `FEATURES` makes every
  trained model useless.
- **AMD cards.** With PyTorch's ROCm build on a Radeon RX 9060 XT every row of a matrix product from 2^19 on is noise,
  without a warning; `mmconv.ROWS` keeps products shorter. Compare a render from the card with one from the processor
  before trusting new code. Several programs computing at once can hang the driver and the machine; `polite.claim()`
  waits for the others.
- **Kept-out clips.** The model files list the clips they never learnt from (`held`). They are chosen by position, so
  the sets have to be named in the same order (`it de fr es en ru ja ko zh vs`), or the voice is tested on what it
  knows.
- **The recogniser judges itself.** With `--tries` above 1 it chooses the rendering it likes best, and then calls it
  clear.
- **Labels.** `align fix` runs once on a set; `pack relabel` goes back to the source labels first.
- **Long rests** are shortened before singing and put back after (`sing.fold`): the networks have only heard short ones.
- **Breaths.** One in the wrong place spoils a line, and no measurement shows it. Read the phrases before rendering.

## Where to start

Known faults, then ideas. None of the ideas has been tried.

1. **The performer** is the weakest part. It was trained for 27 minutes and is told little: the sounds and the notes,
   but not the beat, the stress of a syllable or the punctuation.
2. **Rules in place of learning.** `mend`, `_edges` and `_steady` in `sing.py` repair what the performer gets wrong:
   holes in vowels, stops that do not close, the first and last consonants of a phrase. Some of it comes from faulty
   labels. Better labels and a new performer could make these rules unnecessary, one after another; `_edges` first.
3. **Classical singing** makes up a small part of the data: 20 of GTSinger's 81 hours, by six singers, and VocalSet,
   which is mostly exercises. More of it, with consent, would help everywhere.
4. **English, Russian and German** are the least clear. Russian has one singer.
5. **Japanese and Korean** labels were refined by GTSinger's authors in October 2026, at a
   [new address](https://huggingface.co/datasets/AaronZ345/GTSinger); these models learnt from those of February 2025.
   Neither language can be read from its spelling yet (`words.py`), nor can Chinese.
6. **The vocoder** could be trained further on classical singing. `vocoder.load(train=True)` gives the generator;
   there is no training code for it here.
7. **New voices** need training. A singer is one vector; learning only that from a few minutes of recordings might do.

Sing with nobody's voice who has not agreed to it.
