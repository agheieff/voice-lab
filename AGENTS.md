# For whoever goes on from here

Person or agent. [README.md](README.md): what this is, how to use it, how good it is. [TRAINING.md](TRAINING.md): the
data and the commands behind the models. [MODELS.md](MODELS.md): whose work is in it, and the terms.
[IDEAS.md](IDEAS.md): work that nobody is doing yet.

## Setting up

- `uv sync` with the right extra, then activate `.venv`. A plain `uv run` would put the default PyTorch back in place
  of the one for AMD or for the processor; use the activated environment or `uv run --no-sync`.
- `python -m vox.fetch` is enough to sing. To go on from a recording or to measure, also `python -m vox.fetch tracker`
  (0.4 GB).
- Everything that is not code lives in `data/`, or where `$VOX_DATA` points: `models/` (trained here), `raw/`
  (published by others), `sets/` (recordings packed for training). Git leaves it out. `.gitignore` names what goes in,
  not what stays out, so a new kind of file needs a line there.
- `pytest -q tests` and `ruff check .` need no graphics card. Tests that need models or dictionaries skip themselves
  until these are fetched. The film's need its packages, and skip themselves in this environment:
  `uv run --no-project --with pytest --with-requirements film/film.py pytest tests/test_film.py`.

## Where things are

| Files | What |
| --- | --- |
| `vox/words.py`, `phones.py` | spelling to sounds; the inventory of sounds, one for all languages |
| `vox/score.py` | notes, words, tempo, dynamics, breaths, from MusicXML; the clock |
| `vox/tempo.py`, `tempo_score.py`, `phrases.py`, `tempo_hand.py` | when every beat comes: habits, what of a score they look at, and what is said by hand; [TEMPO.md](TEMPO.md) |
| `vox/tempo_learn.py`, `beats.py`, `tempo_read.py`, `rubato_read.py` | the same from recordings: the clock of one, a performer's habits, a singer's against the beat |
| `vox/tempi/` | six performers and their average |
| `vox/rubato.py` | how the voice moves against the beat; `sway`, the plain dial without a file |
| `vox/sing.py` | the whole chain, and every correction made by rule |
| `vox/timing.py`, `perform.py`, `voice.py`, `vocoder.py`, `nets.py` | the networks |
| `vox/render.py` | command line for one MusicXML line |
| `vox/stage.py` | the same for a whole piece: a folder with a score and `piece.json`, whose keys its head explains |
| `vox/room.py`, `accompany.py` | hall and mixing; instruments through MuseScore |
| `vox/example.py`, `mend.py` | a recording: read it as sounds, notes and curves, borrow its voice, change a word in it, clean it, let another voice sing it |
| `vox/adopt.py` | learn a singer from minutes of recordings |
| `vox/ear.py` | hears which sound is sung; makes the labels, and reads recordings |
| `vox/fetch.py`, `pack.py`, `data.py`, `spoil.py`, `train_voice.py`, `muon.py` | data and training; `align.py` is the recogniser before `ear.py`, only needed for VocalSet |
| `vox/critic.py`, `diction.py`, `consonants.py`, `odd.py`, `slips.py`, `measure.py`, `look.py`, `check.py`, `check_perform.py`, `check_tempo.py`, `realness.py`, `judge.py` | measuring |
| `vox/audio.py`, `buzz.py`, `rmvpe.py`, `mmconv.py`, `polite.py`, `paths.py` | sound files and mel pictures; the vocoder's hum taken out; pitch; fast convolutions on AMD cards; one program at a time on the card; where `data/` is |
| `songs/` | folders for `vox.stage`: *Sumer is icumen in* and the pieces of the listening page. It leaves every voice there as a dry stem, with its plan beside it (`.npz`) |
| `film/` | the score rolls to the sound; [film/README.md](film/README.md). Its packages are named in `film.py`, not in `pyproject.toml` |

## Checking a change

With the same code, device and seed the samples came out the same, bit for bit, so a change that should not be heard can
be proven.

| Question | Command | Published version |
| --- | --- | --- |
| Is the voice told from a singer? | `python -m vox.critic voice2 --device cuda`, also with `--gap` | right for 64 of 100 pairs, 58 with `--gap`; 50 is guessing |
| Are the words there? | `python -m vox.diction songs/*/stems/*.wav` | Handel 51, Fauré 48, the bass alone 59, where 50 is the middle recorded sound; at most 2 % weaker than nine in ten |
| Did it slip anywhere? | `python -m vox.slips songs/*/stems/*.wav` | 5 breaks in 19 minutes of vowels; 16 of 1395 vowels more than 60 cents beside their note |
| Does it move like a singer? | `python -m vox.measure songs/dona/stems/Bass-1.wav` | wander 0.30, rate 5.2, extent 0.42, swell 0.61, shimmer 2.1 |
| Do habits of tempo say something about a performer? | `vox.check_tempo`, on pieces that several performers recorded | [TEMPO.md](TEMPO.md) |
| Is each consonant as in recordings? | `python -m vox.consonants songs/cara/stems/*.wav --sets it --singers IT-Soprano-1` | |
| Which single places are unlike them? | `python -m vox.odd songs/cara/stems/*.wav --set it --singer IT-Soprano-1` | beyond 95 of 100 recorded ones: 1 % of the vowels, 12 % of the consonants |
| How near is the voice alone? | `python -m vox.check voice2 --task plain --n 24 --push 1 --diction 0.7 --steps 8 --sets it de fr --device cuda` | far 2.6, 5.8 dB, colour 2.3 dB; recordings through the vocoder 1.2, 2.7, 0.8 |
| How well does it copy an unknown voice, or fill a gap? | the same with `--task example gap` | far 2.6 and 1.4 |
| And the performer? | `python -m vox.check_perform perf2` | |
| What does it look like? | `python -m vox.look out.png songs/dona/stems/Bass-1.wav` | |

The stems of the published version were sung with `--takes 16 --tries 6 --device cuda`. More than 8 steps, a push or more
heat brought the voice no nearer to the recordings, by `vox.critic` as well as by `vox.check`. `critic`, `consonants`,
`odd`, `check` and `check_perform` need the packed recordings, `realness` and `judge` also `python -m vox.fetch judge`
(1.3 GB).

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
  the sets have to be named in the same order (`it de fr es en ru ja ko zh vs m4`), or the voice is tested on what it
  knows.
- **The ear judges itself.** With `--tries` above 1 it chooses the rendering it likes best, has the weak places sung
  again until it likes them (`Singer.again`), and then calls the whole clear. And clear is not the same as right: an
  open French *un* is less clear to it than one from the textbook, an Italian t without breath less than one with it.
- **One place in a minute is what a listener remembers.** An open vowel came out closed, an s hummed like a z, a vowel
  began a tenth of a second late, each in one rendering of several and in no average. Look for the farthest places, not
  for the mean, and compare several renderings of the same place with each other.
- **High notes are less plain, in recordings too.** Between D5 and G5 `IT-Soprano-1` has rank 39 by `vox.diction`,
  between C4 and E♭4 55; `DE-Soprano-1` 10 and 49. So compare the ranks of two versions at the same pitch only.
- **The ear has the singers' accent.** What a [d] is, it learnt from them. That most of them begin a phrase with a
  voiceless one, and *je* like *chez*, is right to it. So compare with the language as well, not only with the
  recordings; `HUMMED`, `DRY` and `_hum` in `sing.py` came from that.
- **A language is two or three singers.** Told that it is to sing Spanish, the voice also takes on their colour. For a
  borrowed voice the language is therefore not said.
- **An accent is also a voice.** `accent` lends another singer's pronunciation and brings much of that singer's voice
  along: nine sopranos with the accent of `EN-Alto-1` came out 0.3 to 0.8 dB apart in mean colour, without it 0.5 to 1.5.
  For a language a singer never sang, a mix of the two as voice, with `fit` 1, was as plain in the one song where it was
  tried: rank 38, with the accent 36, the singer alone 26.
- **Singers come out alike.** With `fit` 1 instead of 0, eight of them stood 1.8 instead of 0.9 dB apart in the mean
  colour of their vowels, and each stayed as near to its own recordings (2.6 and 2.5 dB). The default is 0.
- **Labels.** `ear guess` goes back to the labels a set was packed with; `lay` and `write` only improve what is there.
- **What the voice is told.** Loudness and breath are given to it only inside vowels (`sing.performance`). Told how loud
  a consonant is, it believes the performer, whose consonants are blurred; left alone, it makes real ones.
- **Plans the recordings never contain.** A network answers strangely to what it has never heard: a consonant written
  twice because a new note begins in it, an r of half a second, no moment of stillness between breath and voice, a width
  of vibrato on a short note or one that nobody has, a rare vowel on notes where nobody sang it (`sing.LEAN`). After a
  change in `sing.plan`, count what a plan contains and what the labels of the sets contain. Whether a change matters to
  the network shows in its loss on held-out clips, once with their labels and once with labels as a plan has them.
- **One place does not stand for a song.** The vibrato was tried out on the twelve seconds with the most long notes.
  There the soprano hardly answers, so the rest of *Cara sposa* was sung with the most there is. It showed only against
  the singer's own recordings; against what is usual among singers it looked well.
- **Too clear.** A push above 1 makes consonants plainer and the whole easier to tell from a recording: at 2.2 the critic
  was right for about 70 pairs of 100, without it for 64. Only where a worn record is the example do the words need it.
- **The distance from the written note jumps** where a slurred note begins, the pitch does not. Until s02 the distance
  was smoothed, and every slur was a step within one frame, as on a keyboard. No measure over whole songs showed it;
  `vox.odd` does.
- **Long rests** are shortened before singing and put back after (`sing.fold`): the networks have only heard short ones.
- **A clock is not only called.** `score.build` and the instruments also ask it for `end(quarter)`, where the note before
  a breath stops; whatever stands in for a clock needs both.
- **Beats beside the truth look like rubato.** 20 milliseconds of error, which is good, are a quarter of what one sees
  from beat to beat. Compare performers whose clocks were made the same way.
- **Breaths.** One in the wrong place spoils a line, and no measurement shows it. Read the phrases before rendering.

## Known faults

Most of them we work on ourselves. What others could take up is in [IDEAS.md](IDEAS.md). `vox/reader.py` and the option
`--reader` of `vox.train_voice` are for the next training: they have not been tried, and there are no weights yet.

1. **The performer** was trained for an hour and is told little: the sounds, the notes and how wide the vibrato is to be,
   but not the beat, the stress of a syllable, the punctuation or what the words mean. A small network told its curves
   from the singers' own in 74 of 100 pairs, by the pitch alone in 68; from loudness or breath alone it could not.
2. **Rules in place of learning.** In `sing.py`, `mend`, `edges`, `seams`, `_steady` and `_true` repair what the
   performer gets wrong, holes in vowels and between two of them, swallowed beginnings, wandering and missed notes;
   `_hum`, `_draw`, `DRY`, `FIRST`, `LEAN` and `_sharpen` what the recorded singers do but the language does not want, or
   what the labels get wrong. Native singers would make most of them unnecessary.
3. **Classical singing** makes up a small part of the data: 20 of GTSinger's 81 hours, by six singers, and VocalSet,
   which is mostly exercises.
4. **Russian** is the least clear. It has one singer.
5. **Japanese and Korean** were learnt from the labels of February 2025. GTSinger's authors refined them in October
   2026, at a [new address](https://huggingface.co/datasets/AaronZ345/GTSinger).
6. **Borrowed voices** have less vibrato than the singers. The performer hears five seconds of the example at a time,
   and nothing tells it which of its habits matter most.
7. **A voice among instruments** has to be separated first, with another program. Nothing here has learnt what such a
   separation leaves behind.

Sing with nobody's voice who has not agreed to it.
