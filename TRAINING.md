# How the models were trained

Done in two days on a desktop computer: Radeon RX 9060 XT, Ryzen 9 7900X, 64 GB of memory. The times below are from
there. The voice needs 5.2 GB on the card at batch 20. Packing the Chinese recordings needs about 8 GB of memory, the
whole about 95 GB of disk.

On AMD cards PyTorch uses its fast attention only if `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` is set.
`vox/__init__.py` does that: a step of the voice takes 0.30 s with it and 0.44 s without. `torch.compile` keeps what it
made on the disk and does not note that setting, so a version made without it goes on being used after it is set; hence
the mark `TORCH_COMPILE_CACHE_KEY_TAG` beside it.

On a TPU rented from Google Colab `python -m vox.train_tpu` teaches the voice about ten times as fast, from the same
sets and into the same files: [colab/README.md](colab/README.md).

## The recordings

| Set | From | Clips | Hours | Singers |
| --- | --- | --- | --- | --- |
| `it` | GTSinger, Italian | 1842 | 6.7 | 3 |
| `de` | German | 3407 | 9.1 | 2 |
| `fr` | French | 2547 | 8.6 | 2 |
| `es` | Spanish | 2877 | 7.9 | 2 |
| `en` | English | 4827 | 13.1 | 3 |
| `ru` | Russian | 1690 | 4.3 | 1 |
| `ja` | Japanese | 2000 | 6.4 | 2 |
| `ko` | Korean | 2295 | 8.3 | 3 |
| `zh` | Chinese | 7139 | 16.6 | 2 |
| `vs` | VocalSet: exercises and three songs | 2988 | 7.3 | 20 |
| `m4` | M4Singer: Mandarin pop | 20798 | 29.5 | 20 |

A second of `m4` is drawn less than half as often as one of the others: it is here for the number of its voices, so that
an unknown one is less of a surprise. Two of its singers, `M4-Soprano-1` and `M4-Tenor-4`, are left out; on them it is
measured how well a voice is copied that the model has never met.

## The commands

Training writes to `data/models`.

```sh
python -m vox.fetch
python -m vox.fetch train                    # of the first version: aligner.pt for VocalSet, voice1.pt to start from
python -m vox.fetch gtsinger                 # 42 GB, 43 minutes
python -m vox.fetch vocalset
python -m vox.fetch m4singer                 # 11 GB, 40 minutes
python -m vox.fetch tracker

for x in "Italian it" "German de" "French fr" "Spanish es" "English en" "Russian ru" "Japanese ja" "Korean ko" \
         "Chinese zh" "vocalset vs" "m4singer m4"; do python -m vox.pack $x; done    # minutes each, the last 26; 36 GB
python -m vox.align vocalset vs              # finds the sounds where only the text is known

S="it de fr es en ru ja ko zh"
python -m vox.ear guess $S vs m4             # 10 minutes: where stops let go and singers breathe
python -m vox.ear learn $S vs --steps 5000                     # 27 minutes
python -m vox.ear lay $S vs m4                                 # 45 minutes
python -m vox.ear learn $S vs m4 --more --steps 6000 --lr 6e-4 # 32 minutes
python -m vox.ear lay $S vs m4                                 # 45 minutes
python -m vox.ear write $S vs m4                               # 1 minute
python -m vox.ear learn $S vs m4 --more --steps 4000 --lr 3e-4 # 10 minutes: only for reading other people's recordings

python -m vox.timing time2 $S                                  # 4 minutes
python -m vox.perform perf2 --sets $S m4 --steps 24000         # 59 minutes
python -m vox.train_voice voice2 --start voice1 --hours 9.4 --lr 2.5e-4 --sets $S vs m4 \
    --keep M4-Soprano-1 M4-Tenor-4                             # 105,000 steps
```

These are bash commands. The published models began with labels that an earlier recogniser had repaired (`vox.align`),
and `voice2` with the weights of `voice1`; that it also goes from nothing is shown [below](#from-nothing-and-larger).
Then `python -m vox.check voice2 --n 20 --device cuda` compares held-out clips with the recordings,
`python -m vox.check_perform perf2` the movement of pitch and loudness. In every lesson of the ear a third of the rows
now sounds like an old recording out of which somebody has taken the singer (`vox/wear.py`); when the published labels
were made, that was not so yet. The third lesson, with a simpler picture of such recordings, brought it from 53 to 68 %
of the time right on them, and from 83.0 to 83.4 % on clean ones.

`--resume` goes on with a training that was stopped. It needs both `NAME.pt` and `NAME.train.pt` and the options of
before; only the shape of the voice is read from its file. `--hours` counts from the beginning.

`python -m vox.general` (4 minutes on the processor) reads from the packed sets what singers have in common, the first
half of `vox/habits.json`. The second half describes `perf2` itself. With another performer it has to be measured anew,
and the program for that is not in this repository.

### What today's code teaches beyond that

The code has gone on since, and no model trained like this is published yet:

- `vox.perform` makes a performer that can be told a manner in numbers (`vox/traits.py`) and which syllables carry the
  words, so it will not be a second `perf2`.
- `vox.train_voice` lets part of the rows sound like old recordings ([OLD.md](OLD.md#what-the-training-hears-today)),
  and more if asked. With `--reader 0.1` the voice also has to be read right by a network that knows the sounds in a mel
  picture; `python -m vox.reader $S vs m4` makes that first, in 10 minutes. With `--cards cards` it is told a card of
  numbers in place of a singer's name ([COLOUR.md](COLOUR.md)); `python -m vox.hue $S vs m4` reads the cards, in 5
  minutes.

Teaching a voice to go by cards showed that:

- What it is told has to be exactly what was done to the clip. Half of the clips are painted over with another card
  first. When a paint of at most 15 dB was told as if it had no limit, the voice took a third of every dial back, and
  went on taking it back until the lesson was right.
- It must not see the values of what is laid over its picture anyway, only that something is. Else it answers to them.
- The colour of the whole is a small part of a picture, and is settled in the first steps from noise to sound, where a
  voice seldom learns. A fifth of the rows are therefore drawn from there, and the error in broad strokes counts once
  more (`EARLY`, `BROAD` in `vox/voice.py`).
- The reader may only judge what the voice has to paint. The places that it is given to hear do not count in its lesson,
  so nothing holds its own picture of them, and a verdict on them drove that farther and farther off: after 50,000 steps
  the reader's loss rose from 0.14 to 0.46 within 3,000 more.
- The marks of the exam in the log can only be compared with themselves, from step to step, or between voices that were
  given the same rows.

### A performer that is told a manner

`perf2` knows singers by their names. A performer made with today's code is told how somebody sings, in fourteen numbers
([vox/traits.py](vox/traits.py)), and in half of its lessons nobody says who it is. The first one, `perf3`, is not
published. This makes one like it:

```sh
python -m vox.perform perf3 --sets $S m4 --steps 48000         # 1 hour 40 minutes
python -m vox.check_perform perf3 --told                       # does it sing what it is told?
```

On classical clips that neither had heard, a small network told the raw curves of `perf2` from the singers' own in 89 of
100 pairs, those of `perf3` in 72. What we learnt on the way:

- First mend what it learns from. The labels miss notes and rests, and many songs stand beside 440 Hz. With the labels
  as they are published, that small network had mostly seen the wrong notes, and not a wrong manner. `vox/notes.py`
  reads the notes again from the pitch, in memory; the files stay as they are.
- How wide, how loud and how true a performance is, is settled in the first tenth of the way from noise to curves. With
  3 of 100 rows there the performer hardly listened to what it was told, and more steps did not change it. Now it is 20
  of 100.
- It still sings only a part of what it is told, for the notes, the sounds and the language tell it as well who sings.
  That is no lack of training: told the true numbers of a clip, it expects the right thing. So what somebody asks for
  counts twice (`much` in its `Shape`), and even then a part is missing: of a change in one number it sings two thirds
  in breath, half in the width of the vibrato, a fifth in the length of the slides. The width comes out anyway, since
  `vox/sing.py` steers it. The usual wishes for a clean line (`WISH` in `vox/traits.py`) count once.
- The six classical singers have 20 of the 110 hours and are drawn two to three times as often. From 40,000 to 48,000
  steps the loss on their known clips fell by 7 % and on their unheard ones rose by 1.3 %, while it still fell for
  everybody else. The mean of the last saves is as good as the best one for these six, and nearly as good as the last
  for the others. So `NAME.pt` is the mean of the saves of the last quarter; `NAME.best.pt` is a single one.
- `perf3` itself was made in two runs. For 36,000 steps 3 of 100 rows looked at the beginning of the way and the name
  was hidden in fewer of them (`HIDE` 0.3); then came 12,000 steps as the code has it now. It is the mean of the saves
  at 36, 38, 40, 42 and 48 thousand; the other two were not kept. In one run from nothing this has not been tried.

### What the labels are

The source labels say when a sound begins, 25 ms wrong on average and up to 300 ms at the beginning of a phrase. A voice
that learns from them learns that a [k] may be anything. `vox.ear` listens again:

- A stop is two sounds, the closure `k|` and the release `k`. The edges between unlike sounds are placed to about 1.5
  ms, by where the spectrum changes most.
- Every sound is marked with how plainly it was heard among all that the same singer made of its kind. This is the dial
  for diction (`clear`).
- What the recording does not confirm is left out with its surroundings, but not what the ear merely took for a
  neighbour: both French singers here sing *un* close to an open *a*, and that is how it should be learnt.
- Singing that the labels do not mention, and vowels that singers add, such as the last one of *belle*, are found.
- **Singing is not a rest.** The published models learnt from labels that call held vowels of some high or bright voices
  silence, for two singers of M4Singer in more than half of all their frames ([AGENTS.md](AGENTS.md#known-faults),
  number 8). Now `ear lay` takes hardly anything for a rest where there is a voice less than 12 dB softer than the loud
  parts of its clip. Up to sixty clips each, laid by the published `ear` without this rule and with it: of all frames 62
  and 2 % were sung and called a rest with `M4-Soprano-3`, 49 and 5 % with `KO-Soprano-1`, 15 and 2 % with `JA-Tenor-1`,
  11 and 1 % with `RU-Alto-1`. Where there had been little of it, next to nothing changed: 16 of 186,341 frames of
  `IT-Soprano-1`, `IT-Bass-1` and `EN-Alto-1`, 245 of 53,746 of `DE-Tenor-1`. After `ear write`, count singer by singer
  what is left. It is singing, and should not be learnt from as silence.

### From nothing, and larger

`vox.train_tpu` can make a voice of another size. One of 768 numbers a frame and 6 + 14 blocks, three times as many
weights as `voice2`, began with nothing and took 200,000 steps, 4 hours and 20 minutes on a TPU
([colab/README.md](colab/README.md)). It is not published, and nobody has listened to it yet:

```sh
python -m vox.train_tpu NAME --sets $S vs m4 --steps 200000 --dim 768 --heads 12 --enc 6 --dec 14 --reader 0.1 \
    --cards cards --keep M4-Soprano-1 M4-Tenor-4
```

| held-out clips of singers it knows | `voice2`, 181,000 steps in all | the larger one |
| --- | --- | --- |
| loss on 160, plain and with a gap | 0.225, 0.229 | 0.218, 0.222 |
| `vox.check` on 24 with a gap to fill: far, spectrum, colour | 1.4, 5.2 dB, 2.8 dB | 1.3, 5.2 dB, 2.5 dB |
| the same without a gap | 2.4, 5.7 dB, 2.3 dB | 2.3, 5.9 dB, 2.7 dB |

- Its loss was lower on 157 of the 160. After 32,000 steps it had still been higher on 153 of them, after 95,000 it was
  lower on 130.
- Without a gap, told the singer's card, it comes no nearer to the clips than `voice2`. With other noise to begin with,
  `far` moves by up to 0.3 there and the spectrum by 0.15 dB.
- What `vox.check` says of the consonants in a gap (`shape`) jumps about: 0.76 against 0.51 for `voice2`, and measured
  again, with little changed, 0.44 against 0.83. So it does not tell these two apart.
- It has hardly learnt the clips by heart: on those it learnt from its loss was half a per cent lower than on their
  neighbours. With a voice of the published size there was no difference even after 430,000 steps. So what that lacks
  with these singers is size and time, and not more clips of them.
- With the two singers it has never met it got no better after 130,000 steps. Most of what the log tests is by these
  two; `known` in it is by the others.
- Its network takes 2.8 times as long to sing.

## Your own recordings

A set is made from a list of clips, one dictionary each:

```python
from vox import pack
from vox.paths import SETS

clips = [dict(id="mine/0001", wav="…/0001.wav", singer="ME-Alto-1", song="a name", lang="it", method="bel canto",
              ph=["SP", "k", "a", "r", "o"], t0=[0.0, 0.41, 0.47, 0.90, 0.95],    # sounds, and where each one starts
              word=[-1, 0, 0, 0, 0], pitch=[0, 60, 60, 62, 62],                   # number of the word; MIDI, 0 in rests
              kind=[1, 2, 2, 2, 2], notedur=[0] * 5,                              # 1 rest, 2 sung
              tech=[0, 16, 16, 16, 16], guess=[0] * 5)]                           # bits of pack.TECH; 1: do not trust
if __name__ == "__main__":  # pack starts processes of its own
    pack.pack(clips, SETS / "mine")
```

- One voice, dry, cut in the rests into clips of a few to fifteen seconds. The last sound lasts to the end of its clip.
- Sounds are the symbols of `vox/phones.py`; `SP` is silence, `AP` a breath. `words.transcribe` finds them from
  spelling.
- `method` is "bel canto" for classical singing, any other word for the rest, "" if it is not known.
- Clips with the same `singer` and `song` are brought to one level together.
- If only the text is known, `example.listen` finds the starts. Then `vox.ear lay` and `write` for the new set.
- The singers are numbered over all sets in training, so a named one means training again. To sing like somebody new
  from a few seconds of a recording needs none: `--like`, see the README.

Only with the singer's consent.
