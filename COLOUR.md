# Colours

A **colour** is whose voice it is, as a text file: some twenty numbers in decibels, and what they do when the note goes
higher or the voice louder. Every number says how a singer differs from singers in general who sing the same vowel on
the same note as loudly, so a file of zeros is nobody in particular. It can be read from a recording, changed by hand,
made up without any recording, and put on any voice.

What is set by hand counts most, then what was measured, then what the voice would do by itself. How near a rendering
comes to its card is measured below; whether it then sounds like that singer nobody has judged.

A colour says how somebody differs from others. Where a voice is to arrive in the end, whoever sings, is said by a
[tone](#a-tone).

## Try it

```sh
python -m vox.render song.musicxml out.wav --lang it --singer IT-Soprano-1 --colour VS-f8       # another singer's
python -m vox.render song.musicxml out.wav --lang it --singer IT-Soprano-1 --colour VS-f8:0.5   # half of it
python -m vox.render song.musicxml out.wav --lang en --singer IT-Bass-1 --colour '{"ring": 6}'  # only by hand
```

The cards of all sixty singers of the training sets come with the code, in `vox/cards.npz`, so each of them can be
named. Like the models this file is under CC BY-NC-SA 4.0, see [MODELS.md](MODELS.md). In a piece
([vox.stage](vox/stage.py)) a row of `"singers"` may have a colour, or `"style"` for everybody:

```json
"colour": "VS-m1"
"colour": "anna.json:1.5"
"colour": {"like": "VS-f8", "amount": 0.8, "ring": 4, "vowels": {"a": {"brightness": -1}}}
"colour": ["VS-f8", null, {"fundamental": 6}]
```

The last one is for a row with three voices. `like` is a singer or a file, `amount` how much of what was measured there:
0 nothing, 1 all of it, more goes further. What is said by hand is meant as it is said, whatever the amount.

Several singers have something in common, a kind of voice, a school, an age. `"like": ["VS-f1", "VS-f3"]` is in the
middle between two or more, `"like": {"VS-f1": 1, "VS-f3": 2}` nearer to the second. With names in the place of
recordings the card is written into a file, to be changed by hand:

```sh
python -m vox.colour soprano.json VS-f1 VS-f3 IT-Soprano-1            # what the three have in common
python -m vox.colour mine.json VS-m1                                  # or one alone
```

## From a recording

```sh
python -m vox.colour anna.json aria.wav song.wav --lang it     # aria.txt beside it has the words, if there are any
python -m vox.render song.musicxml out.wav --lang it --singer IT-Soprano-1 --colour anna.json
python -m vox.render song.musicxml out.wav --lang it --like aria.wav --colour own
python -m vox.mend aria.wav out.wav --lang it --words "cara sposa, {amante} cara" --hole 3.10 4.25 --colour own
```

Seconds are enough to begin with, minutes are better, and several songs better than one long one: from song to song a
singer differs two thirds as much as singers do. Therefore a card that was read from little says less, not something
wrong. A card also has the microphone and the room in it. Reading pitch takes `python -m vox.fetch tracker`, once.

Only one voice alone, and only somebody who has agreed.

## A tone

A card brings along whatever its singer has, and what the singer lacks as well: with the card of a soprano who has no
ring, any voice loses its own. A **tone** says instead what is to be measured in the end, in three numbers:

| Key | Unit | |
| --- | --- | --- |
| `fundamental` | dB | the first overtone over the second |
| `treble` | dB | what lies between 1 and 5 kHz over what lies below 1 kHz |
| `ring` | dB | the singer's formant, 2.4 to 3.6 kHz, over what lies below 2 kHz |

They hold for the louder half of the vowels, as if a, e, i, o and u were sung equally often and always as loudly. So a
text full of i does not pass for a bright voice, and who sings softly is not asked for the ring of full voice.

```json
"colour": {"tone": "opera"}
"colour": {"tone": "early tenor", "ring": 2}
"colour": {"tone": {"F4": {"ring": -14}, "C5": {"ring": -15, "treble": -5}}}
"colour": {"like": "VS-f8", "amount": 0.7, "tone": "aria-tone.json"}
"colour": {"tone": {"like": "choir", "vary": 1}}
```

`opera`, `early` and `choir` are kept in [vox/tones.json](vox/tones.json), for women and for men, at four notes each.
They come from the trained singers of VocalSet, nine women and ten men ([vox/tone_read.py](vox/tone_read.py)): `early`
and `choir` are the middle of them, `opera` has the treble and the ring that only a quarter of them reach. The women's
`fundamental` was read from songs, everything else from exercises in which they sing out; in those the women have 5 to
11 dB more of it. Whether it is a woman or a man, the name of the singer says, or else the height. These numbers are
only a beginning: none of these singers is one of early music, and better ones for a piece are those of a recording that
somebody likes. How heavily or lightly a voice sings cannot be set yet.

Between two notes the one goes over into the other, beyond the last it stays. Numbers without a note are for all notes,
and what is not said is left as it is. What is turned by hand comes on top: the second line has 2 dB more ring than that
school. With `vary` every seed is somebody else, about 1.5 dB from the next.

**In a piece whose style names one of these three schools, the voices have its tone** unless a card is named, which has
numbers of its own, or something else is said of the tone; `"tone": 0` leaves a voice as it is. Several voices in one
row vary.

A tone can be read from a recording, and written down:

```sh
python -m vox.tone aria.wav --lang it --out aria-tone.json
```

The room is in it as well: the small one that `vox.render` puts around a voice, unless it is told `--dry`, moved
`fundamental` by 5.5 dB at one note.

The finished picture is measured and changed, differently at every note, until the numbers are there. It is changed in
the way in which the sixty recorded singers differ who differ in these numbers; plain dials would reach the same numbers
with a treble that nobody has. This costs a fraction of a second. What cannot be had is reported, for instance much ring
with little treble, which is the wider range around it.

## What the numbers mean

| Key | Unit | |
| --- | --- | --- |
| `brightness` | dB an octave | the slope of the spectrum between 200 Hz and 8 kHz; negative is darker |
| `ring` | dB | more at 2.4 to 3.6 kHz, the singer's formant, than the brightness makes of it |
| `fundamental` | dB | more of the first overtone against the second, wherever the note is: soft, flute-like, young; less is firmer |
| `eq` | dB | the rest, at the middles of third-octave bands, 80 Hz to 16 kHz: `{"500": 1.5, "6300": -4}`. The others stay as they are |
| `breath` | dB | breath in the tone |
| `vowels` | | the first four again for single vowels, on top of the others: `{"a": {"ring": 2}}` |
| `if` | | how the first four change, `higher` with an octave more and `louder` with 10 dB more: `{"louder": {"brightness": 0.5}}` |
| `s`, `ʃ` | Hz, dB | in what was measured: the middle of the hiss, and its level against the vowel beside it |
| `heard` | | between which notes and levels the singer was heard, and the middle, where `if` adds nothing. Beyond them the card says what it says at the end |

Under `"by hand"` in a file, or beside `like`, the same keys turn what was measured, and there are some more:

| Key | Unit | |
| --- | --- | --- |
| `formants` | % | all resonances higher: a smaller, younger body; negative is a larger one. The notes stay where they are |
| `low formants` | % | only those below 1 kHz: higher is a more open vowel |
| `high formants` | % | only those above: lower is a darker vowel |
| `s` | % | all hisses higher; 10 % lower is a duller s |
| `hiss` | dB | all of them louder |

Of the sixty singers nine in ten lie between these: brightness −2 and 1.3, ring −14 and 9, fundamental −4 and 2, breath
−5 and 3, and formants 18 % lower, the basses, and 25 % higher, the lightest sopranos.

A file may have nothing but this, and no recording behind it:

```json
{"name": "dark and round",
 "by hand": {"brightness": -0.8, "fundamental": 3, "low formants": -4, "if": {"louder": {"ring": 3}}}}
```

## How near

### A card

The test is a song that somebody else had sung: its sounds and curves stay, and another singer is to sing it. A singer's
own songs would say little, since words and movements betray who sings. Fourteen singers of public sets had to sing six
pieces each, out of 38 songs, most of them in another language than their own: eight whom `voice2` learnt from, and six
strangers, two of M4Singer and four of the [Choral Singing Dataset](https://zenodo.org/records/2649950). The cards were
read from other songs than those they are compared with.

Colour is how far the mean spectrum of the held vowels is from the singer's own recordings. Recognised is how often
three programs from outside, given four seconds, picked the right one of 46 singers: two that tell singers apart
([Torres and others, 2023](https://github.com/SonyCSLParis/ssl-singer-identity)) and one for speakers
([WeSpeaker](https://github.com/wenet-e2e/wespeaker)).

| | colour, dB | recognised, % |
| --- | --- | --- |
| the singer's own recording of another song | 1.7 | 66, 60, 94 |
| the same, once through the vocoder | | 52, 40, 91 |
| the one who had sung these songs | 3.5 | 2, 1, 0 |
| `voice2`, told the singer's name | 3.0 | 13, 10, 12 |
| and with the card, read from 20 seconds | 2.2 | 33, 19, 14 |
| from a minute | 2.0 | 39, 22, 19 |
| from five minutes | 1.5 | 36, 22, 21 |
| a stranger, borrowed with `--like` from 21 seconds | 2.9 | 4, 16, 3 |
| and with the card from the same seconds | 2.4 | 17, 20, 10 |
| from two to five minutes | 1.9 | 17, 23, 10 |

So the colour of the vowels comes about as near as one song of a singer is to the next, and the copy is taken for the
singer more often than without a card, but far less often than the singer's own recordings. How somebody moves did not
count: with curves drawn by the performer in the singer's own manner the three were right as often as with somebody
else's (39, 23, 25 and 39, 25, 22 %). Part of what is missing may be the language.

**Lay a card over a song, not over a few seconds.** From one piece of 4.5 seconds to the next a singer's own colour
differs by 2 to 5 dB. Pieces that are measured alone are all pulled to the singer's average, and nobody sings like that:
[vox.critic](vox/critic.py), which learns to tell the voice's pictures from recordings, was right with 65 of 100 pairs
without a card, with 76 when the card was laid over all pieces of a singer together, and with 89 when over each alone.

### A tone

Measured in the sound of voices that had been sung before (fundamental / treble / ring, dB):

| | before | asked for | after |
| --- | --- | --- | --- |
| soprano, an aria, `opera`, at F♯4 | 0 / −10 / −17 | −4 / −3 / −12 | −3 / −3 / −12 |
| bass, an aria, `opera`, at A3 | −6 / −7 / −17 | −7 / −3 / −7 | −7 / −4 / −8 |
| soprano of a choir, `choir`, at C5 | −2 / −1 / −15 | +5 / −5 / −19 | +5 / −5 / −19 |

Over thirteen notes of six voices 0.5, 0.6 and 0.6 dB were left on average, and nowhere more than 1.4.

Only the owner of this project has listened to a few colours, and to none of these comparisons.

## How it works

What a singer does on held vowels is compared with an average of forty singers for the same vowel, height and level
([vox/colour.json](vox/colour.json), made by `vox.timbre`), in third-octave bands. The first overtone is measured apart
from them, because it goes with the note and not with the mouth.

The published voice, `voice2`, does not know what a card is. It sings as whoever it is told to be; what it paints is
measured as the singer was and gets what it lacks, smoothly in time, before the picture becomes sound
([vox/tint.py](vox/tint.py)). No vowel becomes louder or softer by it.

The code can also train a voice that is told the card itself ([vox/hue.py](vox/hue.py), `--cards` of `vox.train_voice`);
none is published yet. The words and the curves of a recording betray who sings, and a voice might go by them and not by
the card. So while it learns, half of the recordings are painted over with other cards, and from every one the colour
that its card says is taken off. The voice learns to paint what is left, and the colour is laid over it afterwards.

Without a colour not one sample changes, and single notes of a kept rendering that are sung again get the same colour as
the others.
