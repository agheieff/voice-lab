# Takes and habits

A **take** is one performance as a text file: a note a line, in cents, milliseconds, decibels and hertz. A **habit
file** is how somebody sings: the same numbers, not for one note but for all of them, with how much they vary and what
they depend on. Both can be read from a recording, changed by hand and sung.

What is written by hand counts most, then the habits, then what the networks would do by themselves. Everything may be
left out.

## Change a few notes

```sh
python -m vox.render song.musicxml out.wav --lang la --write-take song.json --keep song.npz
```

`song.json` now has every note as it was sung. Write a second file, `by-hand.json`, with only what is to be different:

```json
{"notes": [
  {"n": 9,  "vibrato": {"from": 0.6, "width": 90, "rate": 5.2}},
  {"n": 12, "slide": {"ms": 250, "at": -230}, "swell": [[0, -8], [0.5, 0], [1, -10]]}
]}
```

```sh
python -m vox.render out2.wav --take by-hand.json --after song.npz        # sings only these places again
python -m vox.render song.musicxml out2.wav --lang la --take by-hand.json # sings all of it, with these wishes
```

With `--after` everything else in `song.npz` stays as it was, sample by sample. How far a wish reaches is printed: a
different vibrato reaches to the ends of its note, another beginning also into the notes beside it. `song.npz` also
knows who sang, and how, so none of the options from the first time is said again; only after `--like` the recording has
to be where it was, or `--like` says where it is now. With `--keep` one can go on step by step: what was changed before
stays, unless the same is asked for again. The file as a whole is always equally loud, so where one note gets much
louder, the others get a little softer.

A complete take can also stand in the place of the score: `python -m vox.render song.json out.wav`. It has its own notes
and times, so `--tempo`, `--transpose` and the like are refused there.

[songs/apres/take.json](songs/apres/take.json) is made for the first two lines of Fauré's song: slides, a straight tone
that turns into a wide vibrato, a phrase with sharp attacks, a late and soft vibrato, and a note that swells and dies
away.

```sh
python -m vox.render songs/apres/score.musicxml out.wav --lang fr --singer FR-Tenor-1 --transpose -12 \
    --take songs/apres/take.json
```

## In a whole piece, by bar and beat

In `piece.json`, see `vox.stage`, a note is named by its place:

```json
"style": {"school": "opera"},
"notes": {"Tenor": [
  ["40", "44", {"school": "early"}],
  ["12:3", {"vibrato": 0, "late": 60}],
  ["13:1", {"long": 1.3, "school": {"arrive": 0.25}}]
]}
```

`["40", "44", ...]` are all notes from bar 40 up to bar 44, without that one; `["12:3", ...]` is the note that begins on
the third beat of bar 12; `["mute", {...}]` are all mute endings, the last syllable of *dire*, and
`["mute", "40", "44", {...}]` those in a stretch. Each may have every key of the [table below](#what-a-note-can-say).
`"*"` stands for all other parts, and a row of `"singers"` may have `notes` of its own, a list without names. The
smaller goes before the larger: note, stretch, `style`. A place where no note begins is an error that names the nearest
ones, and so is a part that the score has not. `vox.stage look` checks all of them without singing, and says what else
in `piece.json` does nothing, such as a breath in the middle of a note.

A row of `"singers"` may also have `"take": "tenor.json"` and `"habits": "anna.json:1.5"`, both files in the folder of
the piece; `{"like": "anna.json", "climb": 2}` instead is 2 dB louder with every semitone, whatever the file says.
`python -m vox.stage sing FOLDER --write-takes` writes down what everybody sang. Who has sung already is not asked again
without `--fresh`, and then no take is written either.

What a note says is what the voice is told; how near it comes in the sound is measured [below](#how-near). What a note
leaves out stays the performer's. Under a new vibrato the old one is taken out, but the slides, the slow course and the
swell of the note stay. A part of a thing alone changes that part: `"release": {"ms": 300}` makes the release that is
there longer or shorter, and does nothing where there is none.

Instead of a value there may be a change to what is there: `"width": "x1.5"`, `"tune": "+20"`, `"level": "-3"`. That
works for everything from `tune` to `air` in the table, for `late` and for the lengths of a breath. The other keys need
a value. And 0 takes a thing away: `"vibrato": 0` is a straight tone, `"slide": 0` no slide, `"breath": 0` no breath.

A take that was written down says `"complete": true`: what a note leaves out there it does not have, so somebody else's
performance is sung as it was, without additions of the performer's, and without habits. Whole notes cannot be deleted
from it. To change a few notes of a score with such a file, delete the line `"complete": true` as well.

A wish that cannot be met is an error and is said before anybody sings: a note that is not there, a pitch that is not
the one in the score, a breath for which there is no room. So is a take laid over a score with another tempo: a written
take has the time of every beat, and fits only the tempo, the `--sway`, the `--timing` and the command (`vox.render` or
`vox.stage`) it was written with. Sung by itself it needs none of them.

## From a recording

```sh
python -m vox.take aria.wav aria.json --lang it --words "cara sposa, amante cara"
python -m vox.render aria.json out.wav --singer IT-Soprano-1              # the same performance, another voice
python -m vox.manner anna.json aria.wav song.wav --lang it                # habits; aria.txt has the words
python -m vox.render song.musicxml out.wav --lang it --like aria.wav --habits anna.json
python -m vox.render song.musicxml out.wav --lang it --singer IT-Bass-1 --habits anna.json:1.5
python -m vox.mend aria.wav out.wav --lang it --words "cara sposa, {amante} cara" --hole 3.10 4.25 \
    --habits own --take fill.json --write-take filled.json
```

`vox.take` finds words and notes with the means of `--like`. It prints which sounds it is not sure of. If a word lies in
the wrong place, say when its vowels begin, in seconds: `--words "cara sposa@3.1,4.2, amante cara"`. Without `--words`
the take has sounds but no words. How far the recording is from 440 Hz is printed too and taken out: the take is in tune
with 440.

In `vox.mend` the first new note is number 1. The notes are those that were heard in the recording, not those of a
score, and a syllable may have several: look at them with `--write-take` before you ask for something. `--habits own`
reads the habits from the notes around the hole.

Only one voice alone, and only somebody who has agreed.

## What a note can say

Times are seconds from the beginning of the sound, or milliseconds where it says ms. A **course** is one number for the
whole vowel, or points, `[[0, -8], [0.5, 0], [1, -10]]`: first the share of the vowel, from 0 where it begins to 1 where
it ends, then the value. A smooth line goes through them. The part in **bold** is what a single number means:
`"vibrato": 90` is `"vibrato": {"width": 90}`.

| Key | Parts | Unit | |
| --- | --- | --- | --- |
| `n` | | | number of the note in the line, from 1; every note of the score is one, also inside a syllable, but tied notes are one together; in a recording every change of pitch |
| `word`, `note`, `beat` | | s | where one is: the word, the pitch (`F#4` or 66), when the beat of the score comes in the sound (the first one after 0.8 s in `vox.render`, 0.9 s in `vox.stage`); not to be changed |
| `late` | | ms | how long after the beat the vowel begins; negative is before. In a take of a recording, which has no beats, only a change: `"+20"` |
| `at`, `end` | | s | instead of `late`: when the vowel begins; when the note is over |
| `long` | | share | how long the note is, as a share of its written length. 0.5: half of it, then silence, also inside a syllable, where the vowel then begins anew. 1.3: it goes on into the rest, or the next note comes so much later and is shorter |
| `sounds` | | ms | consonants with their lengths and the vowel: `k=62+28 a r=55`, a closure of 62 ms, 28 until the vowel; `lː=140 a` a double l, which the syllable before shares. This, `before` and `breath` only for the first note of a syllable |
| `before` | | share | how much of the consonants comes before the beat: 1 as usual, 0 all after it |
| `breath` | **`ms`**, `still`, `db` | ms, ms, dB | length of the breath before the note, the silence after it, its level against the usual vowel |
| `school` | **`like`** and the numbers of `vox/school.py` | | how a schooled voice stands on this note: `"early"`, or `{"width": 0.3, "arrive": 0.2}` to change only that; 0 leaves it to the performer. Not beside `"complete"` and not with `--after` |
| `tune` | | cents | the whole note higher or lower than written |
| `course` | | cents, course | how it wanders inside |
| `slide` | **`ms`**, `at`, `shape`, `from` | ms, ms, –, cents | the way from the note before: how long, when it begins (from the beginning of the vowel, negative is before), its shape: 0 even, 1 leaves late and arrives fast, -1 the other way round; `from`: it begins there, not on the note before |
| `scoop` | **`from`**, `ms`, `shape` | cents, ms, – | the note is reached from there; negative is from below |
| `fall` | **`to`**, `ms`, `shape` | cents, ms, – | the same at the end |
| `vibrato` | **`width`** | cents, course | either side of the note |
| | `rate` | turns a second, course | |
| | `from`, `grow`, `fade` | s | when it begins after the vowel does, how long it takes to its full width, how long it takes to die away |
| | `phase`, `vary` | turns, % | where in its turn it begins; how uneven the turns are |
| `level` | | dB | against the usual vowel of the line |
| `swell` | | dB, course | how it moves inside the note |
| `attack` | **`from`**, `ms` | dB, ms | the vowel begins softer (negative) or louder by so much, and how long that lasts |
| `release` | **`to`**, `ms` | dB, ms | the same at the end |
| `swing` | **`db`**, `lag` | dB, turns | how much the level goes with the vibrato, and how much later than the pitch |
| `air` | | dB, course | breath noise against the voice: -30 clear, -10 breathy |
| `ornament` | a name, or `{"trill": {...}}` | | trill, appoggiatura, mordent and the like, or `"none"`: [ORNAMENTS.md](ORNAMENTS.md) |
| `say` | | | one sound for another: `{"ɛ̃": "æ̃", "ə": ["œ", 0.5], "ʁ": "tongue"}`, see [below](#other-sounds) |
| `lean` | **`to`**, `much` | a vowel, 0 to 1, course | the vowel leans towards another one: `{"to": "o", "much": 0.4}`; the same as `say` for a vowel, but it may change inside the note. The `lean` of a whole `piece.json` is something else: how much longer a singer stays on a note |
| `diction` | | 0 to 1 | how plain the consonants are, instead of `--diction` |

The whole file:

| Key | |
| --- | --- |
| `notes` | the notes |
| `each` | what all notes are asked for, unless they say otherwise |
| `phrases` | `{"from": 5, "to": 9, "level": -6, "swell": [[0, -4], [0.6, 0], [1, -6]], "each": {...}}`: dynamics over several notes, added to those of the notes, and what each of them is asked for |
| `complete` | `true` in a take that was written down: what a note leaves out it does not have |
| `detail` | how closely the curves are read into words before wishes are laid over them: 0.5 is easy to read, 1 as near as possible |
| `lang`, `length`, `usual`, `about` | language, seconds, level of the usual vowel in dB, a remark |
| `tempo` | not looked at, but kept: a place for what another program knows of the tempo |

## Other sounds

`"say": {"ɛ̃": "æ̃"}` sings one sound for another. It stands in `style` of a piece, in the `style` of one singer, in
`notes` for a stretch or a note, in a take, and after `--say` of `vox.render` (`--say "ɛ̃=æ̃,ʁ=tongue"`). On the left is
a sound as the words give it, on the right one of these:

- **A vowel**, `"æ̃"`, or a part of the way to it, `["æ̃", 0.5]`; 2 goes twice as far. Any vowel of IPA can be asked
  for: a letter, a tilde for a nasal one, and one of the marks ◌̝ closer, ◌̞ opener, ◌̟ further front, ◌̠ further back,
  ◌̈ towards the middle, ◌̹ rounder, ◌̜ less round. The vowel of the singer is not replaced: it moves by the difference
  between the two sounds, so the accent stays.
- **A consonant**: `"d": "t"`, or `""` for none. It is timed anew, so with `--after` consonants cannot be changed this
  way.
- **For an r** its kind: `"tongue"`, a tap ɾ where it is light and a roll r where it is strong (`"ɾ/r"` is the same);
  `"french"` ʁ; `"german"`, ʁ before a vowel and ɐ after one. Or each place by itself:
  `{"first": "r", "between": "ɾ", "after": "ɾ", "before": "r", "last": ""}`. `first` begins a word, `between` stands
  between two vowels, `after` between a consonant and a vowel, `before` before a consonant, `last` at the end.

On the French stage an r was made with the tip of the tongue from the 17th to the 19th century, one touch where it is
weak and a roll where it is strong ([Olivier Bettens, 2017][r]); the German stage and Italian have both kinds too. Which
places are weak is our reading: between two vowels, and between a consonant and a vowel.

[r]: https://bruzanemediabase.com/sites/default/files/2023-08/Bettens%20Prononciation.pdf

Measured, and but for the last of them not judged by ear:

- **Vowels that the voice has learnt**, three singers, 20 pairs, five notes: of the way from one of their vowels to
  another of theirs, in the spectrum up to 3 kHz, 1 goes 0.8 in the middle (0.3 to 1.1 for eight in ten), 0.5 goes 0.5
  (0.2 to 0.9). So half of the way is a wish, not a measure.
- **Vowels that it has not learnt**, as æ̃: told to the network, they hardly moved. So the two resonances are moved in
  the picture. That goes evenly with the amount, but it is little.
- **The r of the tongue does not come out of the French voices by themselves.** Which kind stands where, and how long it
  is, is right in the plan. But the ear of this repository, which gives the r of Italian recordings 0.3 to 0.7 in the
  middle, gave 0.00 to 0.03 to all twelve that a tenor and a soprano sang in French. Another singer's voice or another
  language, lent to the r alone, did not help. So in French its touches are made in the sound, one in a tap and two in a
  roll, as long and as deep as in recorded ones (45 ms, 30 dB). Only the owner of this project has listened to it, in
  two passages, with lighter mute endings: `["mute", {"level": "-5", "swell": [[0, 0], [1, -6]], "vibrato": "x0.5"}]`.

## Habits

The file has a line for each habit:

```json
"vibrato width": {"unit": "cents either side", "usual": 66.9, "varies": 1.9, "if": {"longer": 1.3, "later": 1.4, "louder": 1.05}}
```

`usual` is for a note of half a second in the middle of a phrase, at the usual pitch and level. `varies` is how far
notes are from it: a factor for lengths, widths and rates (1.9: often half or twice as wide), cents or dB for the rest.
`if` says what it depends on: `longer` for a note twice as long, `higher` for an octave, `louder` for 10 dB, `later`
from the beginning of the phrase to its end, `arch` in its middle, `first` and `last` in it, `slurred`, `up` and `down`
for a leap of an octave, `open` for an a against an i or u. For lengths, widths and rates these are factors too.

`course` and `swell` have four numbers, one for each of the movements that a line inside a note can make: the end above
the beginning, the middle above both ends, the first half above the second, and wavering.

| Dial | Habits it turns |
| --- | --- |
| `tuning` | tuning |
| `course` | how the pitch wanders inside a note |
| `slides` | scoop, slide, fall, and their lengths |
| `vibrato` | width, rate, when it begins, whether it grows, how uneven it is |
| `level` | how the level goes with height, length and place |
| `swell` | how the level moves inside a note, also with the vibrato |
| `attack` | beginnings and ends |
| `air` | breath noise |
| `consonants` | closures, bursts, hisses, hums, breaths |

`dials` turns each of them, `amount` all of them: 0 is the performer's own way, 1 as measured, 2 twice as far from the
performer's as the singer is. `variety` is how much notes differ from each other: 0 every one does the usual, 1 as much
as the singer's. Which of them differ, and how, `chance` decides: 0 leaves it to the performer, who hears the music, 1
to notes of the same kind that the singer sang, drawn from the list at the end of the file.

A few seconds do not show a singer's habits. What they leave open comes from 22 singers in general (`vox/habits.json`,
made by `python -m vox.general` from the packed recordings), the less the more there is to hear. It is held notes that
show how somebody sings, and a short sample may have none from which a vibrato can be read. The command prints how many
it found.

A performer that can be told a manner ([TRAINING.md](TRAINING.md#a-performer-that-is-told-a-manner)) is told the habits
first, as far as its fourteen numbers go: width, rate and beginning of the vibrato, slides, growing, swell and breath,
turned by the same dials. What is then still missing is put on top, as with any other performer.

## How near

Measured on the processor, with 6 to 8 steps; nobody has listened to compare. "95 in 100" is the value that 95 of 100
vowel frames stay under. Everywhere here it was known beforehand which sound and which note is where. How often
`vox.take` finds the right place for them in a recording was not measured.

**Read and written back.** The first eight bars of *Dona nobis pacem*, 22 seconds, sung by IT-Bass-1 and by
IT-Soprano-1, were read into takes and sung again from the takes alone (`python -m vox.check_take loss --bars 8`, and
the same with `--singer IT-Soprano-1`). Then the sounds were compared, bass / soprano:

| | pitch, cents | 95 in 100 | level, dB | 95 in 100 | spectrum, dB | 95 in 100 |
| --- | --- | --- | --- | --- | --- | --- |
| from the take, `detail` 0.5 | 8.4 / 7.9 | 28 / 31 | 0.5 / 0.4 | 1.4 / 1.3 | 1.8 / 1.8 | 2.9 / 2.8 |
| from the take, `detail` 1 | 5.6 / 4.7 | 19 / 19 | 0.4 / 0.3 | 1.1 / 1.0 | 1.5 / 1.4 | 2.5 / 2.2 |
| the same curves, another seed | 0.7 / 0.7 | 3 / 3 | 0.6 / 0.7 | 1.8 / 1.7 | 1.8 / 1.7 | 2.9 / 2.9 |
| another performance of the same notes | 42 / 33 | 154 / 146 | 2.7 / 1.7 | 9.5 / 7.0 | 3.4 / 2.8 | 6.2 / 6.1 |

The curves of recordings lose 4 to 7 cents (95 in 100: 17 to 38) and 0.3 to 0.4 dB (1.0 to 2.6). A very wide vibrato
loses most: an aria sung again was 14 cents (52) from its recording.

**Asked and heard.** The same eight bars, IT-Bass-1. The 14 longer notes were asked for something twice, then pitch and
level were tracked in the sound (`python -m vox.check_take edits --bars 8 --rounds 2 --steps 6`):

| Asked for | Off by, the middle one | 95 in 100 |
| --- | --- | --- |
| tuning | 2 cents | 8 |
| vibrato, width | 3 cents | 15 |
| vibrato, turns a second | 0.05 | 0.15 |
| vibrato, when it begins | 12 ms | 29 |
| slide, how long | 3 ms | one of eight was 150 ms off |
| swell, at the beginning and end of a note | 0.5 dB | 1.2 and 2.4 |

A slide into a note after a voiceless consonant cannot be heard: there is no voice to slide.

**A singer the performer has never heard.** Ten singers of VocalSet, from whom it has not learnt, recorded the same
three songs. Habits were read from two of them, 28 to 63 seconds. The third was sung by the network, with and without
them, and compared with the singer's own recording of it. "Rather than another": how many of the other singers'
recordings of the song are farther from it than this singer's; 50 is guessing. Width and swell are how many times as
much as in the singer's recording, for the middle singer, and in brackets by what factor they are off on average.

| | rather than another | vibrato, width | turns a second | swell |
| --- | --- | --- | --- | --- |
| the performer alone | 55 % | 0.23 (3.79) | 0.45 off | 0.50 (1.85) |
| `--like`, the longer of the two songs | 67 % | 0.74 (1.39) | 0.38 off | 0.66 (1.56) |
| `--habits` | 79 % | 0.86 (1.19) | 0.15 off | 0.83 (1.47) |
| `--like` and `--habits` | 81 % | 1.04 (1.14) | 0.11 off | 1.00 (1.34) |
| `--like` and `--habits` at 1.5 | 89 % | 1.18 (1.25) | 0.25 off | 1.17 (1.50) |
| the singer's two other songs | 92 % | 1.03 (1.13) | 0.06 off | 0.98 (1.41) |

With habits width and rate follow each singer. The swell is right on average but does not follow each singer, and
neither do the singers' own other songs: how much a held note swells is up to the song.

**A singer the performer knows.** The habits of seven singers it had learnt from, each read from one to two minutes,
were put on songs that other singers had recorded. A small program that tells 18 singers apart by their takes, 40 notes
at a time, named the right one in 37 of 100 cases, with `--manner` in 18, without either in 5 (guessing: 6); of the
singers' own recordings in 73. Read from one line instead of twelve it was 14. So habits bring a new piece about half of
the way from nobody's manner to the singer's. And they do not know the music: that the end of this phrase wants less,
and of that one more, they cannot say.

**A word filled in.** 0.9 seconds were cut out of 440 recordings and sung anew. A small critic told the filled one from
the recording in 59 of 100 pairs when the gap had the recording's own pitch, level and breath noise, in 59 with the
performer's, in 58 to 61 with habits; 50 is guessing, and the numbers are good to about 2 or 3. So in so short a gap
habits neither help nor harm.

With whole songs only the curves were judged that the voice is told, not the sound, and the programs for that are not in
this repository. For the gaps it was the sound, with `vox.check_fill`.
