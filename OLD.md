# Old recordings

An old recording has lost what its medium could not hold, and hides whatever is weaker than its noise. `vox.mend` lets a
voice hear what is left and sing it again: the same performance, without the noise, the room and the narrow band.

```sh
python -m vox.mend old.flac new.wav --lang it --clean --words "cara sposa, amante cara"
python -m vox.mend old.flac new.wav --lang it --clean      # if nobody can make out the words
python -m vox.mend old.flac new.wav --lang it --treble     # keeps the recording, sings only the treble it has lost
```

The words help more than anything else. They have to be right, and in the [right place](#where-the-words-are).
`--seed 1`, `2`, `3` give other versions; on a bad recording it is worth trying a few. With `--treble`, where the
recording ends is found out from its sound; if that is wrong, `--lost 4200` says it in hertz, and `--lost disc.flac`
finds it in the recording as it was before somebody took its noise or its orchestra away. With `--clean` only the later
voice named below goes by that.

`voice2`, the published voice, met only a simple picture of such recordings, and in few of its lessons. It goes by the
words rather than by its ears, and sings many of the faults along. Today's code [teaches more of
it](#what-the-training-hears-today). A later voice that learnt this way does [better](#how-near); it is not published
yet.

All this is for one voice alone. Out of an orchestra it has to be taken first, by another program;
[colab/separate.py](colab/separate.py) runs the one we use, on a graphics card: put the recording as `mix-00.flac`,
44.1 kHz and stereo, into a folder of its own with an empty file `last`; `voice-00.flac` is the voice. The
[terms](README.md#terms) hold here, too.

## A medium in numbers

The other way round, a new recording can be given the sound of an old one: of a kind, or of one that you have.

```sh
python -m vox.wear aria.wav disc as-in-1926.wav                # also horn, film, tape, phone, home, hall
python -m vox.like_medium old.flac | tail -n 1 > medium.json   # reads the numbers of this recording
python -m vox.wear aria.wav medium.json as-there.wav
```

`medium.json` can be changed or written by hand: `{"like": "disc", "top": 5200, "noise": {"100": -52, "5000": -58}}`.
What it leaves out is as usual for the kind.

| Key | Unit | | Read, off by |
| --- | --- | --- | --- |
| `low`, `top` | Hz | where the bass and the treble are 3 dB down | 26 %, 16 % |
| `low_steep`, `top_steep` | dB an octave | how fast they go from there | 25 %, 34 % |
| `cut`, `cut_steep` | Hz, dB an octave | above it whoever copied the recording left nothing, not even noise | 1 % |
| `noise` | dB in one hertz, at any frequencies | against loud singing | 1.0 to 1.4 dB |
| `follow` | the same | noise that comes and goes with the sound | 11 dB, little better than a guess |
| `clicks`, `click` | in a second, dB | crackle; the peak of the middle one | a factor of 1.4, 4 dB |
| `swish`, `turn` | dB, turns a minute | noise that swells with every turn of the disc | 0.6 dB |
| `hum`, `mains` | dB, Hz | | 1 dB |
| `bend` | % | overtones that a pure loud tone gets | 37 % |
| `wow`, `drift` | % | how uneven the speed is, with every turn and slowly | not read: singers move the pitch far more, seven minutes of them did not show a wow of 1 % |
| `tone`, `ride` | dB, a share | the colour of horn or microphone; how far soft and loud were brought together | not read |
| `room`, `seconds` | dB, s | a room round the singer | see `vox/like_room.py` |
| `hushed`, `coded`, `band`, `apart` | | what was done later: noise taken down, sparing coding, an orchestra laid under it, and taken away again | not read |

All of them are at the head of `Medium` in [vox/wear.py](vox/wear.py). The errors are the middle ones on 400 recordings
made here, with singers and music that the reader had not met. Crackle of more than a hundred clicks a second is read as
half or a third of what it is.

What `vox.wear` makes was laid beside three acoustic discs, seven sides from after 1925, the sound of a film of 1939 and
four tracks of 1957 to 1960. Between 200 Hz and 4.6 kHz the middle spectrum of loud moments is 2 to 3 dB from the real
one on average, and nowhere more than 11 (horn), 6 (disc), 7 (film) and 5 (tape). For telephone, home and church there
was nothing real to compare with.

## How near

`python -m vox.check_old` wears clips that the voice never learnt from, has it mend them, and compares the result with
the clip as it was. Nineteen clips of nine singers, seven kinds of media; the pitch is known. These are measurements;
whether it sounds like the singer they do not say.

| | up to 1 kHz | to 4 kHz | to 6 kHz | to 9 kHz | colour | consonants read | vowels read |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the recording itself | 0 | 0 | 0 | 0 | 0 | 79 % | 79 % |
| only through the vocoder | 2.3 dB | 2.3 | 1.9 | 1.6 | 0.7 dB | 77 | 78 |
| **worn** | 4.7 | 3.8 | 8.0 | 16.4 | 6.1 | 44 | 63 |
| sung again by `voice2` | 4.4 | 4.5 | 6.3 | 6.2 | 3.3 | 70 | 74 |
| the same without any words | 4.7 | 4.8 | 8.9 | 9.8 | 4.2 | 50 | 66 |
| sung again by the later voice | 3.9 | 4.0 | 5.2 | 5.8 | 2.2 | 81 | 80 |
| the same without any words | 4.0 | 4.3 | 6.3 | 7.0 | 2.6 | 64 | 71 |
| **worn, and out of an orchestra** | 8.0 | 6.5 | 18.3 | 38.0 | 9.6 | 52 | 64 |
| sung again by `voice2` | 7.1 | 6.5 | 9.1 | 11.7 | 2.7 | 52 | 64 |
| the same without any words | 7.4 | 6.5 | 9.7 | 13.2 | 3.1 | 45 | 62 |
| sung again by the later voice | 4.4 | 4.4 | 5.4 | 6.3 | 2.1 | 79 | 80 |
| the same without any words | 4.7 | 4.8 | 6.5 | 8.0 | 2.4 | 55 | 71 |

The decibels say how far the picture of the sound is from the true one, by its four parts; colour is the mean of held
vowels. The last columns are the share of the time in which a small network ([vox/reader.py](vox/reader.py)) reads the
sound that was meant. Out of an orchestra what `voice2` sings is read no better than what it was given. Words laid 80 ms
beside the truth cost it nine points of the consonants in the upper half, the later voice three.

## Where it fails

- **Where the words are.** In a worn recording they are often laid in the wrong place, and where the voice hears little
  it then sings the wrong sound: see [below](#where-the-words-are).
- **Consonants that are gone.** An s or an f above the end of the treble is sung because the words say so, not because
  it was heard.
- **The pitch** is read from the recording. Where it is read wrong it is sung wrong.
- **One voice.** Two singers together, or a choir, are heard as one bad one.
- **It is a likeness.** What was not in the recording any more nobody can bring back. The voice makes it up, as such a
  singer might have sung it.

## Where the words are

The command prints where it has put every sound. If that is wrong, the words can say it themselves, in seconds:

```sh
--words "3.1:cara sposa amante 6.0:cara"            # when a word begins, for some or for all of them
--words "cara@3.2,3.9 sposa@4.4,5.0"                # when every vowel begins
```

A tenth of a second is near enough. Times of the vowels help most, those of all vowels more than those of some: then no
consonant is looked for in the noise, where next to nothing is left of an s or an f, but all are put where singers have
them. On the four solos below, with every vowel in its right place, a recogniser understood 42 % of the words when `ear`
had laid the consonants, and 63 to 75 % this way (the later voice, three seeds); another one 45 %, and 52 to 62.
`voice2` needs the times of all vowels, if of any; the later voice takes any mixture of the two. Times from a recogniser
are worth having, too, but it gives a rest to the word that follows; therefore a word may begin later than it is said
to, never earlier.

On four solos, worn like a disc and taken out of their orchestra again, the command alone laid 28 % of the vowels more
than a quarter of a second beside the truth; told when every line begins, 25 %; told when every word begins, as another
recogniser had found it in the same recordings, 21 %.

## What the training hears today

`voice2` learnt before this. Now, in more than half of the rows in which something is heard, it has been through a
medium drawn at random, nearly half of the time with an orchestra laid under the singer and taken away again. What is to
be painted is always the clean recording. And the labels lie on purpose: the sounds begin about 25 ms beside the truth,
now and then 100; some are wrong or missing; in every eighth row there are no words at all
([vox/mislabel.py](vox/mislabel.py)). So a voice learns to go by its ears for the place of a sound and by the words for
what it cannot hear.

**A singer taken out of an orchestra** is harder to understand than a worn record. A separator keeps so much of every
cell of the spectrum as it takes for the singer's; its errors hang together over a word, a sound or a few overtones, and
of an s or a t all that is weak goes. `vox.wear` imitates that, fitted to 48 mixtures made here: singers of the training
sets over orchestral recordings, worn like a disc or a film and taken apart by BS-RoFormer. Of the consonants a network
can still read 25 % in the real result and 31 % in the imitation on discs, 52 and 53 % on films; of the vowels 56 and
58 %, 71 and 71 %. So on discs the real one does a little more harm, and we have not found out how.

Therefore some rows can hear the real thing. `vox.apart` makes the mixtures from the packed sets and a folder of music
without singers, and packs what comes back; the training then draws from it by itself. No voice has learnt with it yet.

```sh
python -m vox.apart mix mixtures --music orchestra/ --sets it de fr es en ru ja ko zh vs m4 --of it de fr es en ru vs
touch mixtures/last                                           # no more will come
python colab/separate.py mixtures                             # in an environment of its own, on a graphics card
python -m vox.apart pack mixtures
```
