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
python -m vox.render song.musicxml out.wav --lang it --like aria.wav --colour own:0.5    # half of its own
python -m vox.mend aria.wav out.wav --lang it --words "cara sposa, {amante} cara" --hole 3.10 4.25 --colour own
```

Seconds are enough to begin with, minutes are better, and several songs better than one long one: from song to song a
singer differs two thirds as much as singers do. Therefore a card that was read from little says less, not something
wrong. A card also has the microphone and the room in it. The noise of a recording is easily taken for breath, so what
never stops in it is left out, and more than 5 dB over the usual is not believed; only `vox.mend` takes it as it is,
because what it sings has to fit what is around it. After recordings in a room and off a disc the cards of four singers
still had 2 and 5 dB more breath than after clean ones, instead of 5 and 14. Whoever does sing with more gets it by
hand. Reading pitch takes `python -m vox.fetch tracker`, once.

Only one voice alone, and only somebody who has agreed.

## A tone

A card brings along whatever its singer has, and what the singer lacks as well: with the card of a soprano who has no
ring, any voice loses its own. A **tone** says instead where a voice is to arrive, whoever sings:

```json
"colour": {"tone": "opera"}
"colour": {"tone": "opera", "chest": 1}
"colour": {"tone": "early tenor", "ring": 2}
"colour": {"tone": {"F4": {"ring": -14}, "C5": {"ring": -15, "treble": -5}}}
"colour": {"like": "VS-f8", "amount": 0.7, "tone": "aria-tone.json"}
"colour": {"tone": {"like": "choir", "vary": 1}}
```

What is turned by hand comes on top: the second line is a step heavier than trained singers, the third has 2 dB more
ring than trained tenors.

### As trained singers have it

`opera`, `early` and `choir` hold the voice against singers who have learnt it: eleven women, six tenors and six basses
of VocalSet and GTSinger, in songs; the basses, who sang few, in loud exercises too. Note by note the voice gets what it
lacks against them, who sing the same vowels as high and as loud, from the first overtone up to 16 kHz. All vowels of a
note get the same. So what sets one vowel apart from another stays, and with it the words. What these singers do stands
in [vox/trained.json](vox/trained.json), made by [vox/tone_read.py](vox/tone_read.py). The four of GTSinger were heard
for hours and count two or three times, the others for two or three minutes each.

The goals are known where these singers sang: from A3 to C♯5 for women, from E♭3 to A4 for tenors, from B♭2 to F4 for
basses. Beyond that the last one stands, while singers go on changing. The two tenors who sang higher than A4 have about
8 dB more of the first overtone there than the goal, the basses 5 dB more at F♯4 and G4. So with a tone the top of a
man's range comes out heavier than theirs. Women have at E♭5 still what the goal says; above F5 none was heard.

The three names mean the same so far. As far as the sets say, none of these singers is one of early music, and nothing
in the recordings that may be used here sets the schools apart.

Whether it is a woman, a tenor or a bass, the name of the singer says, or else the height; `"early tenor"` says it
outright. With `vary` every seed is somebody else, about 1.5 dB from the next.

Three men of VocalSet stand elsewhere than one may expect. VS-m9 is a countertenor: he sings as high as women and is
held against them, but no goal was read from him. The readme of VocalSet calls VS-m2 a tenor and VS-m6 a baritone. Here
it is the other way round, because the formants of VS-m2 lie as low as those of the basses, and those of VS-m6 as high
as those of the tenors.

**In a piece whose style names one of these three schools, the voices have its tone** unless a card is named, which has
numbers of its own, or something else is said of the tone; `"tone": 0` leaves a voice as it is. Several voices in one
row vary.

### Heavy and light

`chest` is how heavily a voice sings, with a tone, with a card or alone. 0 leaves it as it is, or where a tone is asked
for as trained singers have it; more goes towards a full chest voice, less towards falsetto. A step is as far as a
trained singer goes from one way of singing to the next. What changes most is the first overtone against the second:

| | G2 | C3 | F3 | B♭3 | E♭4 | A♭4 | C♯5 | F♯5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dB for a step | −2.2 | −2.4 | −3.1 | −3.9 | −4.2 | −4.4 | −4.5 | −4.1 |

What goes with it in singers comes along: in men 1 to 2 dB more from 2 to 2.5 kHz and, from F3 on, about 1 dB more
around 500 Hz; in women 1 to 2 dB more from 800 to 1600 Hz.

In songs each of the trained singers lies within one step of their middle; beyond that the dial only goes on in the same
direction. Half a step or more above it are VS-m3, VS-m4, VS-m10, VS-f6 and, up to A♭4, VS-f1; as far below it are
VS-m2, VS-m5, VS-m7, VS-f4 and VS-f9. IT-Bass-2 is one and a half steps lighter than the basses of VocalSet, and
IT-Bass-1 three. So with one of these two as the singer a heavier bass needs a tone.

One step is small, and in an orchestra it may not be heard at all: the numbers say what changes in the spectrum, not
that it will be heard. A tone as trained singers have it can make a voice sound smaller, not larger. Neither is a
substitute for a loud voice, which this version does not have: `loud` in `piece.json`, like a *forte* in the score,
changes the volume, and the colour does not follow. The women and men of VocalSet have 8 and 10 dB more from 2 to 4 kHz,
against what lies below 1 kHz, when they sing the same exercise 7 and 9 dB louder. Told 20 dB more, four singers of
`voice2` had between 1 dB less and 3 dB more there, one take each; with *ff* in the score and not *pp* they became 14 dB
louder and had 1 to 11 dB less.

### In numbers

A tone can also be said in three numbers, which can be measured in any recording:

| Key | Unit | |
| --- | --- | --- |
| `fundamental` | dB | the first overtone over the second |
| `treble` | dB | what lies between 1 and 5 kHz over what lies below 1 kHz |
| `ring` | dB | the singer's formant, 2.4 to 3.6 kHz, over what lies below 2 kHz |

They hold for the louder half of the vowels, as if a, e, i, o and u were sung equally often and always as loudly. So a
text full of i does not pass for a bright voice, and who sings softly is not asked for the ring of full voice. Between
two notes the one goes over into the other, beyond the last it stays. Numbers without a note are for all notes, and what
is not said is left as it is.

```sh
python -m vox.tone aria.wav --lang it --out aria-tone.json     # what somebody has, written down
python -m vox.tone "opera soprano"                             # and what trained singers have, to begin with
```

The room is heard as well: the small one that `vox.render` puts around a voice, unless it is told `--dry`, moved
`fundamental` by 5.5 dB at one note.

To reach them, a voice is changed as sixty recorded singers differ who differ in these numbers; plain dials would reach
the same with a treble that nobody has. What cannot be had is reported, for instance much ring with little treble, which
is the wider range around it.

## What the numbers mean

| Key | Unit | |
| --- | --- | --- |
| `brightness` | dB an octave | the slope of the spectrum between 200 Hz and 8 kHz; negative is darker |
| `ring` | dB | more at 2.4 to 3.6 kHz, the singer's formant, than the brightness makes of it |
| `fundamental` | dB | more of the first overtone against the second, wherever the note is: soft, flute-like, young; less is firmer. `chest`, below, moves it as singers do |
| `eq` | dB | the rest, at the middles of third-octave bands, 80 Hz to 16 kHz: `{"500": 1.5, "6300": -4}`. The others stay as they are |
| `breath` | dB | breath in the tone |
| `vowels` | | the first four again for single vowels, on top of the others: `{"a": {"ring": 2}}` |
| `if` | | how the first four change, `higher` with an octave more and `louder` with 10 dB more: `{"louder": {"brightness": 0.5}}` |
| `s`, `ʃ` | Hz, dB | in what was measured: the middle of the hiss, and its level against the vowel beside it |
| `heard` | | between which notes and levels the singer was heard, and the middle, where `if` adds nothing. Beyond them the card says what it says at the end |

Under `"by hand"` in a file, or beside `like`, the same keys turn what was measured, and there are some more:

| Key | Unit | |
| --- | --- | --- |
| `chest` | steps | how heavily the voice sings, [see above](#heavy-and-light) |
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
| and with the card, read from 20 seconds | 2.2 | 33, 20, 14 |
| from a minute | 2.0 | 38, 22, 18 |
| from five minutes | 1.5 | 36, 23, 17 |
| a stranger, borrowed with `--like` and `--fit 0` from 21 seconds | 2.9 | 4, 16, 3 |
| and with the card from the same seconds | 2.4 | 17, 21, 9 |
| from two to five minutes | 1.8 | 17, 24, 10 |

So the colour of the vowels comes about as near as one song of a singer is to the next, and the copy is taken for the
singer more often than without a card, but far less often than the singer's own recordings. How somebody moves did not
count: with curves drawn by the performer in the singer's own manner the three were right about as often as with
somebody else's (40, 23, 25 and 37, 24, 23 %). Part of what is missing may be the language.

**Lay a card over a song, not over a few seconds.** From one piece of 4.5 seconds to the next a singer's own colour
differs by 2 to 5 dB. Pieces that are measured alone are all pulled to the singer's average, and nobody sings like that:
[vox.critic](vox/critic.py), which learns to tell a voice from recordings, was right with 75 of 100 pairs of pictures
when the card was laid over all pieces of a singer together, and with 88 when over each alone. In the finished sound a
card over all together gave hardly anything away: it was right with 79 of 100 pairs, and with 77 without a card.

### After a recording

With `--like` and no `--singer` a voice gets `--fit 1` by itself, that is, it goes twice as far from the voice of nobody
in particular, and the card of the recording too if that is 20 seconds long or more. How often is it taken for the right
person then? Eighteen singers from whom `voice2` had learnt nothing, the six strangers from above and twelve of
[OpenSinger](https://github.com/Multi-Singer/Multi-Singer.github.io) (CC BY-NC-SA 2.0), had to sing three pieces of
others each, after 21 seconds of their own, clean or worn by [vox.wear](vox/wear.py). The three programs had to find
them among 68 people: the 46 from above, these twelve, and ten speakers of
[VCTK](https://datashare.ed.ac.uk/handle/10283/3443) (CC BY 4.0),
[EARS](https://github.com/facebookresearch/ears_dataset) (CC BY-NC 4.0) and [AISHELL-3](https://www.openslr.org/93/)
(Apache 2.0). No published model has learnt from these four sets; here they were only measured on. The numbers are the
average of the three programs, in %. In brackets is how plain the consonants and the vowels were, by the ranks of
`vox.diction`; recordings have about 52 and 46.

| the example | `--fit 0 --colour own:0` | the card alone | `--fit 1` alone | both |
| --- | --- | --- | --- | --- |
| clean | 10 (47, 41) | 18 (43, 36) | 16 (40, 33) | 21 (38, 30) |
| a cheap microphone in a room | 6 (44, 41) | 7 (39, 35) | 12 (39, 34) | 10 (34, 32) |
| by telephone | 4 (39, 39) | 4 (34, 31) | 7 (31, 30) | 7 (27, 26) |
| off an old disc | 5 (34, 36) | 6 (29, 29) | 7 (29, 30) | 7 (25, 24) |

In their own recordings the programs knew these eighteen 70 times in 100. With other singers the numbers above may well
be 2 to 4 higher or lower. The card helps after a clean recording only; of the others it says more about the microphone
than about the voice, and `--colour own:0` leaves it out. After a disc nothing helped for certain. With six pieces each,
the eighteen came to 10 without both and 20 with both; the ten speakers, who do not sing in their example, came to 1 and
to 7. Of 1010 words in these pieces [Whisper](https://github.com/openai/whisper) understood 63 of 100 without both and
54 with both.

### A tone

Eleven parts of pieces that `voice2` had sung before there were tones, five for women, three for tenors and three for
basses, were held against the trained singers note by note, the same vowels, as high and as loud, in the finished sound.
So many dB were they beside them:

| | first overtone | 250 Hz to 4 kHz | above |
| --- | --- | --- | --- |
| women, as they were | 2.4 | 3.2 | 6.2 |
| with the tone | 1.0 | 1.3 | 1.3 |
| tenors, as they were | 2.6 | 3.8 | 4.1 |
| with the tone | 1.3 | 1.4 | 1.6 |
| basses, as they were | 4.4 | 5.5 | 6.3 |
| with the tone | 1.1 | 1.7 | 1.7 |
| one trained singer against the middle of all | 3.1 | 2.7 | 3.4 |

The basses had been the farthest: in the upper half of their notes the first overtone was 6 dB too strong. A step of
`chest` then took 4.2 dB of it from the women, 3.8 from the tenors and 3.0 from the basses.

A line of a few seconds says less of a voice than a song does. A tone that was found from four seconds alone put the
first overtone 3 dB beside where the whole song has it, one from half a minute 2 dB.

The words stay. Of 686 words in four arias [Whisper](https://github.com/openai/whisper) understood 66 of 100 before, 66
with the tone and with one step of `chest` on it, and 69 with two. It was a little less sure of them: a word was 2 %
less likely to it. With a card, which goes vowel by vowel, that was 4 %, in other songs; of their 307 words it
understood 69 of 100, and 71 before.

A tone makes another voice of a singer, and so `vox.critic` tells it from that singer's recordings more easily: six
singers in their own songs with 84 of 100 pairs, and with 74 without a tone; without the two Italian basses, whom the
tone moves by 7 dB, the others by 2, with 80 and 69. It does the same with the recordings: those of the four that got
the tone it told from the others with 94. Where both the voice and the recordings had it, it was right with 57. So it is
not the machine that shows.

These comparisons are measurements and do not say how it sounds. The owner of this project has listened to a few
colours.

## How it works

What a singer does on held vowels is compared with an average of forty singers for the same vowel, height and level
([vox/colour.json](vox/colour.json), made by `vox.timbre`), in third-octave bands. The first overtone is measured apart
from them, because it goes with the note and not with the mouth.

The published voice, `voice2`, does not know what a card is. It sings as whoever it is told to be; what it paints is
measured as the singer was, and the sound that is made of it gets what it lacks, smoothly in time
([vox/tint.py](vox/tint.py)). No vowel becomes louder or softer by it, nor an m, n, l or r, of which the first overtone
is nearly all there is, and a v or z by 1 dB at most as a rule; their hiss stays as it is. The picture is left alone,
because the vocoder knows how voices are and takes back part of what is changed there: of 6 dB less of the first
overtone below C4 it left 4.7. Laid over the sound, 99 % of it arrives.

`chest` is read from singers and not worked out from their vocal folds. A pulse of the folds that closes harder, as Fant
described it with one number, Rd, does much the same up to 1.6 kHz. Above 3 kHz it would add 0.5 to 1.1 dB for every dB
that the first overtone loses; what was read from the singers has 0.4 at most.

The code can also train a voice that is told the card itself ([vox/hue.py](vox/hue.py), `--cards` of `vox.train_voice`);
none is published. The words and the curves of a recording betray who sings, and a voice might go by them and not by the
card. So while it learns, half of the recordings are painted over with other cards, and from every one the colour that
its card says is taken off. The voice learns to paint what is left, and the colour is laid over it afterwards.

The largest that was trained so, three times the size of `voice2`, does what a card or a dial says. In the test above,
with an earlier version of this code, it was no better than `voice2` with the card laid over it: as near to the singers
it knew (1.5 dB; 36, 21 and 15 %), further from the strangers (9, 7 and 7 %), and as well understood by a speech
recogniser. It is easier to tell from recordings, in 78 of 100 pairs and not in 75.

Without a colour not one sample changes, and single notes of a kept rendering that are sung again get the same colour as
the others.
