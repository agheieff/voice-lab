# Reading a sample

`python -m vox.like` listens to some seconds of a recording and writes down as numbers how it is performed: hall,
balance, pitch, tempo, breaths, the colour and the habits of the voice. A piece can then be sung with these numbers.
`python -m vox.second` asks whether they are worth reading at all: of two halves of a recording, does the first foretell
the second? All that stands here is measured; only the owner of this project has listened, to two such pieces.

To have a piece sung like somebody takes that person's consent. A file with what was read describes a voice and a
manner: do not pass it on without asking.

## like.json

A sample in, a description out, a piece sung with it:

```sh
python -m vox.fetch tracker                                        # once, 0.4 GB: reads the pitch of recordings
python -m vox.like songs/mine aria.flac 18 55 --voice aria-voice.flac --rest aria-rest.flac --lang en
```

```json
{"from": "aria.flac, seconds 18 to 55", "pitch": {"cents": [-4.0, 2.0]}, "balance": {"voice over players": 7}}
```

Then `"like": "like.json"` in `songs/mine/piece.json`. Each section has values and their errors. They move what is usual
as far as they are sure. A single number without an error is set by hand and is taken as it is. A section that is not
there changes nothing, and what `piece.json` says itself counts more.

| Section | Listens to | Says | In `piece.json` it would be |
|---|---|---|---|
| `room` | all | how long it rings, low and high, how much of it there is, how wide | `hall` |
| `balance` | voice and players apart | dB of the voice above the players, where both sound, heard in the hall | `band_gain` |
| `pitch` | the players, else all | cents beside the nearest semitone; with `--clock` also the semitones | `cents`, `pitch` |
| `time` | the clock | tempo, and how late the voice is | `tempo`, `against` |
| `breath` | the clock, with the words | how long somebody goes on without a breath | `ease` |
| `colour` | the voice alone | a card, see [COLOUR.md](COLOUR.md) | `colour` |
| `manner` | the voice alone | habits, see [TAKES.md](TAKES.md); and how many dB a semitone the voice gets louder with height | `habits` |
| `ornaments` | the voice alone, with the notes of the clock | how long a trill rests on the upper note, how fast it shakes | `ornaments` in `style` |

- `--voice` and `--rest` are the voice alone and the players alone, as long as the recording, from a program that
  separates them; for the voice see [OLD.md](OLD.md), for the players none comes with this. Whoever sings without
  players is their own `--voice`.
- `--words "When@1.0 I@2.1 am laid"` helps to find the notes. Without it the ear writes down what it hears, and misses
  some.
- `--clock` is a [case](#a-case): this piece, with the seconds of the recording. Without it there is no `time`, `breath`
  or `ornaments`. If its `sung` holds the words, `--words` is not needed. The file then also keeps `quarters`, where in
  the score the sample lies: tempo and balance are set so that they are right in these bars.
- Colour, manner and ornaments are one singer's: they go to the rows with one voice. For a second singer read a second
  sample with `--name berta` and write `"like": "berta.json"` in that row.
- If the score has no tempi, write the proportions by hand: `"tempo": {"shape": [["1", 44], ["9", 90, "step"]]}`. The
  sample says how fast. A plain list instead is taken as it is.
- Old music that sounds a semitone lower than printed still needs `"pitch": -1` where there is no clock.
- The colour is that of the voice without its hall and without what the separation took from it, as far as both can be
  measured; the microphone stays in it. The noise that a separation leaves in a voice is easily read as breath, so more
  than 5 dB of that over the usual is not believed. For less of the colour write `"amount": 0.5` in the card, or name
  another in `colour`.

Not read: phrases, dynamics, and the proportions of the tempi.

## How far to believe it

- **Louder with height.** The singers the voices learnt from get 0.4 to 0.7 dB louder with every semitone; in the few
  recordings of the stage that we measured it was 0.5 to 3. Made-up singers of 0 to 2.6 dB are read within 0.15; five
  parts of one recording, 37 seconds each and without its words, gave 1.7, 1.9, 1.9, 2.3 and 2.1. By hand it is
  `"style": {"climb": 1}`, 1 dB a semitone on top of what the singer does.
- **Trills.** Three are needed, each on one written note of 0.4 s or more, and only those that begin on the upper note
  count, since a trill from the main note looks like a wide vibrato. Few samples have them: of fourteen arias of a
  French opera, 90 seconds each, one had three that were sure. Made-up ones are read well: asked for 0.30 of the note
  and 5.8 turns a second, 0.30 and 5.7. Whether the trills of one passage foretell those of the next could not be
  tested.
- **Breaths.** Where the voice stops between two words for longer than their consonants take, and no rest is written,
  somebody has breathed; stops of less than 0.3 s are not found. One half of a recording says hardly anything of the
  other: with what is usual 1.7 places in 47 are wrong in early music, 6.7 of 80 in operetta, 1.4 of 48 in songs, with
  what was read 1.6, 6.8 and 1.1. Half of 255 recordings lie between 12 and 17 seconds; unasked `vox.stage` takes
  [12](DECLAIM.md#breath).
- **Once around.** 24 bars were sung with nothing but such a file, and what came out was read again. Pitch: asked for
  5.9 cents under the semitone, 6.0. Louder with height: asked for 1.7 dB, 1.5 ± 0.2 with the words, 1.2 ± 0.15 without:
  missed notes make the number a fifth too small, and the error does not know that. The room came back within its
  errors, which are large, ± 0.9 s of 1.7.
- **One piece like two recordings**, 37 seconds of one and 52 of another, by the command alone, and then read in the
  same way:

  | | asked | came out |
  |---|---|---|
  | quarters a minute | 90.0 and 38.7 | 90.0 and 38.7 |
  | voice above the players, dB | 8.0 and 5.7 | 7.9 and 5.7 |
  | cents beside the semitone | −5.8 and 1.8 | −5.7 and 1.4 |
  | voice before the beat, ms; the second is free of it | 72 | 52 |
  | vibrato, cents | 35 and 44 | 29 and 39 |
  | vibrato, turns a second | 6.0 and 5.7 | 6.0 and 5.6 |
  | louder with height, dB a semitone | 2.0 and 1.1 | 1.6 and 0.5 |

  The colour came within 1.2 dB of both, the mean over the thirds of an octave; the two halves of one sample are 1.9 and
  1.5 apart. The second sample was a recitative: its tempo says nothing about the song after it, which got faster or
  slower by the same share.

## The second half

Thirty seconds are read. What do they tell about the next thirty, beyond what one would have guessed from the score?
With a folder of [cases](#a-case), none of which is included, this says it:

    python -m vox.second time cases/

| column | how far off, the middle one of all recordings |
|---|---|
| usual | what other pieces (never the same) and the score say, nothing heard |
| read | the first half at its word |
| filled | the first half as far as it is sure, the rest as usual: **what one would use** |
| itself | the second half against itself: it is short, and measured with errors. Nobody gets below this |
| won | how much of the way from `usual` to `itself` is gone by listening |

For `time`, on 394 recordings of 127 pieces, a French opera, an operetta by three casts and the *Winterreise* by nine
singers:

| number | unit | n | usual | read | filled | itself | won |
|---|---|---|---|---|---|---|---|
| tempo | % | 791 | 20.5 | 6.4 | 6.4 | 3.2 | 81 % |
| voice early or late against the players | ms | 56 | 34 | 18 | 20 | 17 | 80 % |
| longer beats under long notes | % | 167 | 7.9 | 8.1 | 7.1 | 6.8 | 71 % |
| how much of its written length a syllable keeps | power | 82 | 0.22 | 0.22 | 0.19 | 0.13 | 38 % |
| how far the voice is from the beat | ms | 56 | 22 | 21 | 18 | 8 | 30 % |
| uneven bars | % | 791 | 3.0 | 3.0 | 2.8 | 1.4 | 15 % |
| last beat of a phrase | % | 750 | 5.6 | 6.9 | 5.9 | 5.4 | nothing |
| how much the words count | times | 82 | 0.60 | 0.76 | 0.62 | 0.59 | nothing |

So a sample tells the tempo and where the voice lies, and `like.json` keeps these two. The others win little: for the
long notes the way from `usual` to `itself` is only one per cent of a beat. The tempo that is "usual" is guessed from
note values, metre and tempo word, and half of the guesses are more than a fifth off.

## Adding a section

Write `vox/like_NAME.py`. It needs a table and one function:

```python
NUMBERS = {"tempo": ("quarters a minute", "ratio"), "late": ("ms", "plain")}   # ratio: misses in %

def read(case, a, b):                  # seconds of the recording
    return {"tempo": (72.4, 1.1)}      # value and standard error; what is not shown is left out
```

The error decides how much is believed (`like.fill`), so it has to be honest: too small, and `filled` gets worse than
`usual`. Three more are possible. `learn(cases)` and `guess(usual, case, a, b)` foretell a number from the score;
without them it is the mean of the others of the same kind. `results(case, numbers, a, b)` says how far off that is what
is made with the numbers: seconds, cents, dB. `vox.second` does the rest, also that nothing is learnt from the piece it
is tried on.

Two more, and the number is used when a piece is sung: `USUAL` and `DIFFER`, what is usual and by how much performances
differ from it; and `says(numbers, file)`, what a `piece.json` would say to sound like it.

## A case

One JSON file for each performance: the score, and when everything comes in the recording. None is included, because it
holds what somebody did in a recording, and no command here makes one: `vox.tempo_learn` reads the clock from a
recording and its score, the rest is for a script of your own.

| key | what |
|---|---|
| `who`, `piece`, `kind`, `lang` | `kind`: early, lied, operetta; what is usual is asked of the same kind |
| `bars` | first quarter, quarters, metre, sign as printed |
| `clock` | rows of quarter and second |
| `sections` | first quarter, last quarter, what it is ("recit", "air" ...); both halves lie in one of them |
| `sung` | syllables: `part`, `q`, `to` (quarters), `midi`, `word`, `w`, `k` (number of the word, of the syllable), `text`, `on`, `off` (seconds of the vowel), `sure` (0 to 1), `ph`; `many`: several sing |
| `melody`, `played` | rows of quarter, length, pitch (, part) |
| `mark`, `tempi`, `holds`, `slower` | tempo word; where a new tempo begins; fermatas; ritards |
| `audio` | the recording, `[path, second at which the clock is 0]`, for sections that have to listen |
| `joint` | true if voice and beat were measured together, so that nothing can be said of the one against the other |
