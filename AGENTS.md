# For whoever goes on from here

Person or agent. [README.md](README.md): what this is, how to use it, how good it is. [TRAINING.md](TRAINING.md): the
data and the commands behind the models. [MODELS.md](MODELS.md): whose work is in it, and the terms.
[IDEAS.md](IDEAS.md): work that nobody is doing yet.

## Setting up

- `uv sync` with the right extra, then activate `.venv`. A plain `uv run` would put the default PyTorch back in place of
  the one for AMD or for the processor; use the activated environment or `uv run --no-sync`.
- `python -m vox.fetch` is enough to sing. To go on from a recording or to measure, also `python -m vox.fetch tracker`
  (0.4 GB).
- Everything that is not code lives in `data/`, or where `$VOX_DATA` points: `models/` (trained here), `raw/` (published
  by others), `sets/` (recordings packed for training). Git leaves it out. `.gitignore` names what goes in, not what
  stays out, so a new kind of file needs a line there.
- `pytest -q tests` and `ruff check .` need no graphics card. Tests that need models or dictionaries skip themselves
  until these are fetched. The film's need its packages, and skip themselves in this environment:
  `uv run --no-project --with pytest --with-requirements film/film.py pytest tests/test_film.py`.

## Where things are

| Files | What |
| --- | --- |
| `vox/words.py`, `phones.py` | spelling to sounds; the inventory of sounds, one for all languages |
| `vox/score.py` | notes, words, tempo, dynamics, breaths, from MusicXML; the clock |
| `vox/tempo.py`, `tempo_score.py`, `phrases.py`, `tempo_hand.py` | when every beat comes: habits, what of a score they look at, and what is said by hand; [TEMPO.md](TEMPO.md) |
| `vox/declaim.py`, `stress.py` | what the words do to the time of a syllable, the clock of a recitative, and the way a quick aria is declaimed; which syllable carries a word, for the clock and for the performer; [DECLAIM.md](DECLAIM.md) |
| `vox/tempo_learn.py`, `beats.py`, `tempo_read.py`, `rubato_read.py` | the same from recordings: the clock of one, a performer's habits, a singer's against the beat |
| `vox/tempi/` | the habits of six recordings, and an average |
| `vox/rubato.py`, `plan.py` | how the voice moves against the beat; `sway`, the plain dial without a file; what tempo a score suggests |
| `vox/sing.py`, `school.py` | the whole chain, and every correction made by rule; how a schooled voice stands on a note, and how the note grows and gives way |
| `vox/timing.py`, `perform.py`, `voice.py`, `vocoder.py`, `nets.py` | the networks |
| `vox/notes.py`, `traits.py` | what the performer learns from and is told: the notes and rests as they were sung, not as the labels have them; a singer and a manner in fourteen numbers |
| `vox/render.py` | command line for one MusicXML line |
| `vox/stage.py`, `idle.py`, `unison.py` | the same for a whole piece: a folder with a score and `piece.json`, whose keys its head explains; what in it does nothing; several singers on one part, a little apart |
| `vox/hall.py`, `room.py`, `accompany.py` | a hall by its physics; mixing; instruments through MuseScore |
| `vox/example.py`, `mend.py` | a recording: read it as sounds, notes and curves, borrow its voice, change a word in it, clean it, let another voice sing it |
| `vox/take.py`, `shape.py`, `fit.py`, `chain.py` | a performance as a text file ([TAKES.md](TAKES.md)): the file and the wishes in it; words drawn as curves; curves read as words; labels as a chain of notes and back |
| `vox/ornament.py`, `ornament_read.py` | trills and the like as numbers: asked, drawn, read; [ORNAMENTS.md](ORNAMENTS.md) |
| `vox/edit.py` | sings single notes of a kept rendering again |
| `vox/say.py` | one sound for another: which r stands where, and any vowel of IPA, also those that the voice has not learnt |
| `vox/manner.py`, `habits.json`, `general.py` | a singer's habits: read, changed, applied; what singers in general and the performer do, for what a short recording leaves open; how the singers' half of that was read |
| `vox/like.py`, `like_*.py`, `second.py` | what a sample says, section by section, and a piece sung with it; what of it is worth reading; [SECOND.md](SECOND.md) |
| `vox/colour.py`, `colour.json`, `cards.npz`, `timbre.py` | whose voice it is, as a card ([COLOUR.md](COLOUR.md)): the file and its dials; what singers in general do; one card of each of the sixty; how a recording is measured against them |
| `vox/tone.py`, `trained.json`, `tone_read.py` | where a voice is to arrive whoever sings, held against trained singers or in three numbers by height; what these singers do, and what changes when they sing heavier; how that was read from VocalSet and GTSinger |
| `vox/tint.py`, `hue.py` | a card laid over the sound of a voice; a card told to a voice, and how a voice learns to go by it |
| `vox/adopt.py` | learn a singer from minutes of recordings |
| `vox/ear.py` | hears which sound is sung; makes the labels, and reads recordings |
| `vox/fetch.py`, `pack.py`, `data.py`, `train_voice.py`, `muon.py` | data and training; `align.py` is the recogniser before `ear.py`, only needed for VocalSet |
| `vox/tpu.py`, `train_tpu.py`, `feed.py`, `waves.py`, `colab/` | the same training on a rented TPU: the network once more in JAX, the trainer, the processes that prepare batches, the sound of the sets made again from the published recordings; [colab/README.md](colab/README.md). What changes in `voice.py`, `nets.py`, `reader.py` or `muon.py` has to change in `tpu.py`; `tests/test_tpu.py` tells, where `jax[cpu]` is installed |
| `vox/wear.py`, `mislabel.py` | what an old recording is like, in numbers with units: disc, film, tape, telephone, church, a singer taken out of an orchestra; for the training, or to give a new recording that sound; and labels that lie a little; [OLD.md](OLD.md) |
| `vox/apart.py`, `colab/separate.py` | singers of the sets as a real separator takes them out of a real orchestra, for some rows of the training |
| `vox/like_medium.py`, `medium_marks.py` | the way back: from a recording to those numbers |
| `vox/treble.py` | sings what a recording has lost above some frequency, and joins the two |
| `vox/critic.py`, `diction.py`, `consonants.py`, `odd.py`, `slips.py`, `measure.py`, `look.py`, `check.py`, `check_perform.py`, `check_tempo.py`, `check_take.py`, `check_fill.py`, `check_old.py`, `realness.py`, `judge.py` | measuring |
| `vox/audio.py`, `buzz.py`, `rmvpe.py`, `mmconv.py`, `polite.py`, `paths.py` | sound files and mel pictures; the vocoder's hum taken out; pitch; fast convolutions on AMD cards; one program at a time on the card; where `data/` is |
| `songs/` | folders for `vox.stage`: *Sumer is icumen in* and the pieces of the listening page. It leaves every voice there as a dry stem, with its plan beside it (`.npz`) |
| `film/` | the score rolls to the sound; [film/README.md](film/README.md). Its packages are named in `film.py`, not in `pyproject.toml` |

## Checking a change

With the same code, device and seed the samples came out the same, bit for bit, so a change that should not be heard can
be proven. A card draws other noise for the same seed than a processor, and other noise moves the `far` of `vox.check`
by up to 0.3: compare two versions with the same noise, or with several.

| Question | Command | Published version |
| --- | --- | --- |
| Is the voice told from a singer? | `python -m vox.critic voice2 --device cuda`, also with `--gap` | right for 64 of 100 pairs, 58 with `--gap`; 50 is guessing |
| Are the words there? | `python -m vox.diction songs/*/stems/*.wav` | Handel 51, Fauré 48, the bass alone 59, where 50 is the middle recorded sound; at most 2 % weaker than nine in ten |
| Did it slip anywhere? | `python -m vox.slips songs/*/stems/*.wav` | 5 breaks in 19 minutes of vowels; 16 of 1395 vowels more than 60 cents beside their note |
| Does it move like a singer? | `python -m vox.measure songs/dona/stems/Bass-1.wav` | wander 0.30, rate 5.2, extent 0.42, swell 0.61, shimmer 2.1 |
| Do habits of tempo say something about a performer? | `vox.check_tempo`, on pieces that several performers recorded | [TEMPO.md](TEMPO.md) |
| Is each consonant as in recordings? | `python -m vox.consonants songs/cara/stems/*.wav --sets it --singers IT-Soprano-1` | |
| Which single places are unlike them? | `python -m vox.odd songs/cara/stems/*.wav --set it --singer IT-Soprano-1` | beyond 95 of 100 recorded ones: 1 % of the vowels, 12 % of the consonants |
| How near is the voice alone? | `python -m vox.check voice2 --task plain --n 24 --push 1 --diction 0.7 --steps 8 --sets it de fr --device cuda` | far 2.3 to 2.6, 5.7 dB, colour 2.3 dB; recordings through the vocoder 1.2, 2.5, 0.8 |
| How well does it copy an unknown voice, or fill a gap? | the same with `--task example gap` | far 2.4 and 1.4 |
| And the performer? | `python -m vox.check_perform perf2` | |
| Does a performer sing what it is told? | `python -m vox.check_perform NAME --told` | `perf2` cannot be told |
| Does a take do what it says? | `python -m vox.check_take edits`, `loss` | [TAKES.md](TAKES.md#how-near) |
| Does a word that was filled in give itself away? | `python -m vox.check_fill choose DIR`, `sing DIR`, `judge DIR` | right for 57 to 61 of 100 pairs, whoever draws the curves; the voice alone 59 |
| How well does a voice mend an old recording? | `python -m vox.check_old sing voice2 DIR --device cuda`, `judge DIR` | [OLD.md](OLD.md#how-near) |
| What does it look like? | `python -m vox.look out.png songs/dona/stems/Bass-1.wav` | |

The stems of the published version were sung with `--takes 16 --tries 6 --device cuda`. More than 8 steps, a push or
more heat brought the voice no nearer to the recordings, by `vox.critic` as well as by `vox.check`. `critic`,
`consonants`, `odd`, `check` and `check_perform` need the packed recordings, `check_old` also the reader of
[TRAINING.md](TRAINING.md#what-todays-code-teaches-beyond-that), `realness` and `judge` also `python -m vox.fetch judge`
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
  along: nine sopranos with the accent of `EN-Alto-1` came out 0.3 to 0.8 dB apart in mean colour, without it 0.5 to
  1.5. For a language a singer never sang, a mix of the two as voice, with `fit` 1, was as plain in the one song where
  it was tried: rank 38, with the accent 36, the singer alone 26.
- **Singers come out alike.** With `fit` 1 instead of 0, eight of them stood 1.8 instead of 0.9 dB apart in the mean
  colour of their vowels, and each stayed as near to its own recordings (2.6 and 2.5 dB). The default is 0, and 1 for a
  voice that has a recording and no name (`render.lent`), which comes out near nobody in particular without it.
- **Whoever goes further from nobody takes the noise along.** With `fit` 1 the rests after an old disc were 5 to 9 dB
  louder, after a recording in a room 3 to 5. So `Singer.sound` does not press where nobody sings. The hiss of a
  recording is also easily read as breath: 5 dB too much in a room, 14 off a disc. A card leaves out what never stops
  (`Example.quiet`) and does not believe more than 5 dB (`colour.believed`).
- **A card brings what its singer has, and what is missing.** `VS-f2` has less ring than almost all of the sixty
  singers, and by that card every soprano lost theirs. Look at the numbers of a singer (`python -m vox.tone VS-f2`)
  before lending them to a choir.
- **Exercises are not songs.** In the forte exercises of VocalSet women have 4 to 8 dB more of the first overtone than
  the same women in songs, and a voice that was brought there was lighter than they are in songs.
- **The vocoder takes back part of what is changed before it.** Of 6 dB less of the first overtone below C4 it left 4.7.
  What has to arrive is laid over the sound (`tint.sifted`).
- **A name says little.** In the singers' own songs, a program that recognises speakers took `voice2` for the right one
  of 46 in 97 of 100 pieces when it was told the name, and in 93 when it was told nobody's: words and curves betray who
  sang. Told the name in songs that others had sung, it was taken for that singer in 12. So try a copy on somebody
  else's songs.
- **Compare the same vowels only.** An i has 14 dB more ring than an u of the same singer. The mean spectra of two clips
  of one singer, with other words and notes, are 7 dB apart, as far as those of two singers.
- **What is told must be what was painted, to the decibel.** Clips painted over with a card were often 2 dB louder or
  softer than they were told to be. The voice that learnt from them sang its vowels 1.3 dB beside the asked level
  instead of 0.6.
- **An invented voice is a poor judge.** To take off what belongs to a vowel, counting its overtones was exact for the
  made-up voices of the tests, and worse than a smooth curve for recorded singers. Rules may be tested on such voices;
  what is nearer has to be measured on recordings.
- **Labels.** `ear guess` goes back to the labels a set was packed with; `lay` and `write` only improve what is there.
- **Notes and rests in the labels are not always what was sung.** A word on three notes may have one, a song may stand
  almost half a semitone beside concert pitch, and the vowels of `IT-Soprano-1` go on through the rests: an eighth of
  their time is silence. The files keep that; `perform.prepare` mends it in memory (`notes.py`). Whoever measures the
  performer against recordings calls it first, or the singers look as if they missed their notes.
- **Stress hardly shows in the level.** On the same note, as long and at the same place in the phrase, a stressed
  syllable is 0 to 1 dB louder than a weak one ([DECLAIM.md](DECLAIM.md#loudness)). The stressed ones are louder because
  they stand on the higher and the longer notes. So a performer that is told the stress does not learn to declaim.
- **The last steps count.** The curves are made in steps, and detail smaller than the last step is lost, however good
  the network is: of a movement of a fiftieth of the usual size 12 even steps leave 60 %, 12 that grow narrower 98 %
  (`Shape.late`). The training has to look there, too: with half of its rows near the end, the loss on unheard clips was
  4 to 13 % lower there (`Performer.times`).
- **The first steps decide who sings.** How wide, how loud and how true the whole will be is settled in the first tenth
  of the way from noise to curves; later the curves themselves say it, and what a performer is told of a manner has no
  say any more. So the training has to look there as well. And what is told there has to stand against the notes, the
  sounds and the language, which also tell who sings: it counts twice (`Shape.much`), and still only a part is sung. So
  ask for more than you want.
- **Six singers are few.** The performer hears each classical recording two or three times as often as the others, and
  learnt them by heart: on their unheard clips `perf2` had a loss 16 % higher than on known ones, over all singers
  1.4 %. So look at the `classical` loss while it trains. Rows sung a few per cent faster or slower, or more dropout,
  made that gap smaller but the unheard clips no better; the mean of the last saves is what `vox.perform` keeps.
- **What the voice is told.** Loudness and breath are given to it only inside vowels (`sing.performance`). Told how loud
  a consonant is, it believes the performer, whose consonants are blurred; left alone, it makes real ones.
- **Plans the recordings never contain.** A network answers strangely to what it has never heard: a consonant written
  twice because a new note begins in it, an r of half a second, no moment of stillness between breath and voice, a width
  of vibrato on a short note or one that nobody has, a rare vowel on notes where nobody sang it (`sing.LEAN`). After a
  change in `sing.plan`, count what a plan contains and what the labels of the sets contain. Whether a change matters to
  the network shows in its loss on held-out clips, once with their labels and once with labels as a plan has them.
- **A rule made for one syllable** once halved the consonants at the end of quick notes in every song, and no measure
  over whole songs showed it. After a change in `sing.plan` compare the plans before and after, sound by sound.
- **The first word in a dictionary** is the first by the alphabet, as somebody may say it: *good* with a weak vowel,
  *not* without its t. `vox/words.py` looks for the one that is sung. Of 29,000 words that the English singers of the
  set sang, 85 % come out as they sang them; the best choice every time would reach 88.
- **One place does not stand for a song.** The vibrato was tried out on the twelve seconds with the most long notes.
  There the soprano hardly answers, so the rest of *Cara sposa* was sung with the most there is. It showed only against
  the singer's own recordings; against what is usual among singers it looked well.
- **Too clear.** A push above 1 makes consonants plainer and the whole easier to tell from a recording: at 2.2 the
  critic was right for about 70 pairs of 100, without it for 64. Only where a worn record is the example do the words
  need it.
- **The distance from the written note jumps** where a slurred note begins, the pitch does not. Until s02 the distance
  was smoothed, and every slur was a step within one frame, as on a keyboard. No measure over whole songs showed it;
  `vox.odd` does.
- **Half a frame.** The pitch of a frame is that of its middle. The vocoder took it for that of its beginning until the
  end of December, so every vibrato came about 6 ms early, and no measure over whole songs showed it. It showed when
  recordings were laid beside themselves after the vocoder: 8.0 cents apart, and 3.9 since.
- **Long rests** are shortened before singing and put back after (`sing.fold`): the networks have only heard short ones.
- **A clock is not only called.** `score.build` and the instruments also ask it for `end(quarter)`, where the note
  before a breath stops; whatever stands in for a clock needs both.
- **Beats beside the truth look like rubato.** 20 milliseconds of error, which is good, are a quarter of what one sees
  from beat to beat. Compare performers whose clocks were made the same way.
- **Breaths.** One in the wrong place spoils a line, and no measurement shows it. Read the phrases before rendering.

## Known faults

They are those of the published models. Most of them we work on ourselves; what others could take up is in
[IDEAS.md](IDEAS.md). The code can teach more than these models know:
[TRAINING.md](TRAINING.md#what-todays-code-teaches-beyond-that).

1. **The performer** was trained for an hour and is told little: the sounds, the notes and how wide the vibrato is to
   be, but not the beat, the stress of a syllable, the punctuation or what the words mean. On unheard classical clips a
   small network told its raw curves from the singers' own in 89 of 100 pairs, by the pitch alone in 86, by loudness in
   80 and by breath in 79.
2. **Rules in place of learning.** In `sing.py`, `mend`, `edges`, `seams`, `_steady` and `_true` repair what the
   performer gets wrong, holes in vowels and between two of them, swallowed beginnings, wandering and missed notes;
   `_hum`, `_draw`, `DRY`, `FIRST`, `LEAN` and `_sharpen` what the recorded singers do but the language does not want,
   or what the labels get wrong. Native singers would make most of them unnecessary.
3. **Classical singing** makes up a small part of the data: 20 of GTSinger's 81 hours, by six singers, and VocalSet,
   which is mostly exercises.
4. **Russian** is the least clear. It has one singer.
5. **Japanese and Korean** were learnt from the labels of February 2025. GTSinger's authors refined them in October
   2026, at a [new address](https://huggingface.co/datasets/AaronZ345/GTSinger).
6. **Borrowed voices** have less vibrato than the singers. The performer hears five seconds of the example at a time,
   and nothing tells it which of its habits matter most. `vox.manner` measures the habits and puts them on top, by rule.
7. **A voice among instruments** has to be separated first, with another program, and that takes something of the voice.
   `voice2` sings much of that along ([OLD.md](OLD.md)).
8. **Singing that the labels call silence.** `vox.ear` took held vowels of some high or bright voices for rests: 21 % of
   all frames in the Korean set, 12 % of `RU-Alto-1`, 11 % of `JA-Tenor-1`, 4 % of `DE-Soprano-1`, 64 % of
   `M4-Soprano-3`. The voice, the performer, the timing and the published `ear` itself learnt from about four fifths of
   these. It may be a part of 4 and 5; that is a guess. Labels that are made now have little of it left
   ([TRAINING.md](TRAINING.md#what-the-labels-are)); a recording that somebody brings is still read with this fault,
   until the ear has learnt anew.
9. **A loud voice** is missing. To `voice2` loudness is a matter of volume: told 20 dB more, it has between 1 dB less
   and 3 dB more from 2 to 4 kHz against what lies below 1 kHz, where singers have 8 to 10 dB more when they get only 7
   to 9 dB louder ([COLOUR.md](COLOUR.md#heavy-and-light)).
10. **Long quick runs on one vowel** can drift into another vowel. Of sixteen runs of 24 and 48 sixteenths on an a,
    eight by `IT-Bass-1` and eight by `IT-Soprano-1`, eleven had a third in which `vox.ear` heard an a less than half of
    the time: three of the bass and all of the soprano.

Sing with nobody's voice who has not agreed to it.
