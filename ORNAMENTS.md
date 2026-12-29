# Ornaments

Trills, appoggiaturas, mordents, turns, small notes and the repeated-note trillo are numbers: set by hand, read from a
recording, and with a usual value where nobody says anything. `vox/ornament.py` draws them, `vox/ornament_read.py` reads
them.

The written note keeps its place and its length. The ornament is drawn over the line the performer sings: where the
voice is, in cents beside the note, how much of its own movement goes on, and how loud it is. Words, breaths and players
stay where they were.

## Where an ornament comes from

1. **The score.** In MusicXML: `trill-mark`, `wavy-line`, `shake`, `mordent`, `inverted-mordent`, `turn` and its kin,
   and small notes. A small note before a trill says on which note it begins, small notes after it that it ends with a
   turn. Accidentals over the sign are heeded; otherwise the next step is that of the key and the bar.
2. **By hand, for one place**, in `piece.json`, by bar and beat, or for a stretch:

   ```json
   "notes": {
     "Dessus": [["9", {"ornament": "trill"}], ["12:2", {"ornament": "none"}]],
     "*": [["40", "44", {"ornament": {"trill": {"hold": 0.6, "end": "turn"}}}]]
   }
   ```

3. **In a take**, the same key on one note: `{"n": 12, "ornament": "port de voix"}`.
4. **In general**, in `style` of the piece or of one row, or `--ornaments` of `vox.render`: `"french"`, `"italian"`,
   `"modern"`, `"none"`, or numbers over one of them:
   `"ornaments": {"like": "french", "trill": {"rate": 6}, "who": "one"}`.

The smaller goes before the larger: note, sign, piece, style. `"none"` as a style leaves out the signs of the score, not
what is asked by hand; `{"like": "french", "trill": 0}` leaves out only its signs for a trill. `"none"` or 0 on a note
takes everything away, `{"trill": 0}` only the trill. Without any word the language decides: French has `french`,
Italian and Latin `italian`, all others `modern`.

A piece whose ornaments are already written out as notes needs nothing here; do not ask for both.

**Names:** `trill` (also `tr`, `t`, `+`, `tremblement`, `cadence`), `short trill`, `mordent` (`pincé`), `turn`
(`tour de gosier`), `inverted turn`, `appoggiatura`, `port de voix`, `coulé`, `trillo`, `none`.

## The numbers

`trill`

| Key | Unit | |
| --- | --- | --- |
| `begin` | `above`, `main` | the first note |
| `hold` | share of the note | how long the first note is held |
| `most` | ms | but never longer |
| `rate` | turns a second | at the beginning of the shake |
| `quicken` | times | the rate at the end against that at the beginning; 1 is even |
| `to` | cents | the upper note; the next step of the key if nothing is said |
| `over`, `under` | cents | how far the shake goes above the upper note and below the main one; two numbers: for a semitone, for a whole tone |
| `grow` | ms | how long it takes to open to its full width; 0: at once |
| `end` | `plain`, `stop`, `turn`, `anticipate` | shakes to the end; rests on the main note; touches the note below; goes to the next note early |
| `last` | ms | how long that end is |
| `down` | cents | the lower note of the turn |
| `weight` | dB | the held first note against the usual |
| `level` | dB | the shake against the usual |
| `swing` | dB | how much the level goes with the turns; negative: the lower note is louder |
| `still` | 0 to 1 | how much of the vibrato is missing on the held note |
| `vary` | % | how uneven the turns are |

The others:

- `appoggiatura`: `side` (`above`, `below`), `to` (cents), `hold` (share of the main note), `most` (ms), `early` (ms
  before the beat), `slide` (ms from it to the main note), `weight` (dB), `still`
- `mordent`: `side`, `to`, `at` (share of the note; after what comes before it if not said), `times`, `ms` (each),
  `weight`
- `turn`: `first`, `to`, `down`, `at`, `ms` (all four notes)
- `run`, small notes one after the other: `notes` (cents beside the main note), `ms` (each), `early`, `weight`
- `trillo`: `hold`, `rate`, `quicken`, `deep` (dB, how far it closes), `dip` (cents), `last`, `vary`

Together with a trill, a turn or a mordent on the same note is the end of it, whatever `end` says, and an appoggiatura
from above its held first note; what is said of the trill itself counts more. A trillo takes the place of the trill.

If a note is too short for all this, what is held gives way first, so that about one and a half turns are left. Under a
quarter of a second there is only a touch of the upper note. It always stops where it comes by the main note, so the
rate is a few hundredths off.

## A choir

| Key | |
| --- | --- |
| `who` | `all`, `some` (half, rounded up), `one`, or a number: how many of a part have the ornament |
| `others` | `lean`: the rest hold the upper note and come down with them; `plain`: they sing the note |
| `alike` | 1: the same numbers for all; 0: far apart in rate, held note and width |

## The usual values, and where they are from

| | french | italian | modern |
| --- | --- | --- | --- |
| begins | above | above | main |
| held | 0.45 of the note | 0.3, at most 0.6 s | not |
| rate | 6.8 | 6.2 | 5.6 |
| quickens | no | no | no |
| goes over, under (cents), semitone / whole tone | 28, 70 / -50, 73 | 28, 70 / 0, 0 | 28, 70 / 3, 3 |
| opens in | at once | at once | 0.4 s |
| ends | rests on the main note, 0.14 s | the same, 0.08 s | the same |
| choir | half of a part, the others lean | all | all |

- **french: measured** on the soloists in a recording of Lully's *Atys*: 501 notes of 0.35 s and more that have a sign
  in the score, two thirds of the numbers of the opera. A sign was a trill on 43 % of them, a held upper note without a
  shake on 19 %, a mordent on 6 %; on a third nothing was found, mostly the short ones. 77 % of the trills began above.
  The held note takes the same share of short and long notes. Middle half of the singers: held 0.35 to 0.56, rate 6.1 to
  7.6. The level is from eleven trills with the players taken out: a weak number.
- **french choir: measured** on 23 notes with a sign in the choirs of the same recording, players taken out: about half
  of a part shakes (eight chances in ten: between 26 and 65 %). `alike` is **not** measured, but a guess.
- **modern: measured** on nineteen singers of VocalSet (CC BY 4.0) who sing trills as an exercise. Such an exercise has
  no end and no appoggiatura; those are ordinary values and not measured.
- **italian: NOT measured.** No recording was at hand. The shape follows P. F. Tosi, *Opinioni*, 1723 (in English by
  Galliard, 1742): prepared from the note above, always so at final cadences; even, clear, "moderately quick"; between
  two notes a tone or a semitone apart. The numbers are ordinary ones.
- **A semitone** is the same in all three, from *Atys*: exactly 100 cents would be no wider than a vibrato. For italian
  and modern this is an assumption.
- **trillo:** twenty singers of VocalSet, middle values; between 4.4 and 6.6 a second.

## Reading

    python -m vox.ornament_read RECORDING --lang fr --words "ah ! que mon sort est doux" --key -1

`ornament_read.note` takes a pitch line over one known note and gives the same numbers, with facts: how many turns, the
upper and the lower edge, and `sure`, 0 to 1. A wide vibrato and a trill from the main note look alike; a held upper
note settles it. Do not trust what is under 0.7, nor a sign of a trill with fewer than two turns.

- **Drawn trills with known numbers, 400 at random, a little noise:** 23 missed. Middle error: held note 4 ms, rate 0.11
  a second, width 3 and 4 cents, level 0.2 dB; the end is right in 99 %. How long one opens (`grow`) is read only to
  about 0.1 s, often too short.
- **Trills nobody used for the values above**, 129 from every third number of *Atys*: the sung line is 102 cents from
  the plain note, 51 from the usual french trill, 34 from the trill drawn with the numbers read (middle values).
- The pitch follower itself makes quick wide trills too narrow: 5 to 14 % at 7 to 9 turns a second.

`python -m vox.like` with `--clock` reads how somebody trills from a sample, for the whole piece:
[SECOND.md](SECOND.md).

What is not here: which note of a plain score *ought* to have an ornament. That is for whoever edits the piece.
