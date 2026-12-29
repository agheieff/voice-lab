# Tempo and rubato

When every beat comes, as a manner of playing that can be chosen, read from recordings, and changed by hand. Two kinds
of rubato are kept apart: the time itself gives and takes, for everybody (`vox/tempo.py`), and the soloist is early or
late against it (`vox/rubato.py`).

```
a recording's own beats ("clock")  ─┐
habits of a performer or by hand  ──┼─►  one clock  ──►  voice and instruments
lines by hand ("by hand")         ──┘
```

By hand beats the recording, the recording beats the habit. All of it is one JSON file:

```sh
python -m vox.render song.musicxml out.wav --lang it --timing vox/tempi/operetta-1926.json
python -m vox.render song.musicxml out.wav --lang it --timing my.json:0.5          # half as much of it
```

For a whole piece it stands in `piece.json`, as `"timing": "operetta-1926.json"`, and voices and instruments follow the
same clock (`vox/stage.py`).

```python
from vox import score, sing, tempo

notes, info = score.musicxml("song.musicxml", "Soprano")             # the name of a part
manner = tempo.asked("vox/tempi/operetta-1926.json")                 # or a dictionary with the same names
when, notes = tempo.played(tempo.scored(notes, info, [(0, 72)]), notes, manner, seed=3)
song = score.build(notes, "it", when)                              # when(quarter) gives the second, for every instrument
style = sing.Style(voice={"IT-Bass-1": 1}, **({"rubato": 0.6} | tempo.soloist(manner)))
```

## The file

Every part may be missing. A name that does not exist is an error. `songs/cara/by-hand.json` is a plan for an aria.

```json
{
 "about": "whose it is, and where it comes from",
 "habits": {"phrase": {"start": 5, "end": 9, "crest": 0.6}, "hold": {"seconds": 1.5, "before": 0.55}},
 "amount": {"all": 1, "phrase": 1.5, "wander": 0},
 "plan": {
  "phrases": [[1, 4], [5, "8:3"]],
  "clock": [["9:1", 21.4], ["10:1", 23.9]],
  "by hand": [
   {"from": 20, "to": 24, "tempo": 0.8},
   {"from": 1, "to": 8, "bpm": 66},
   {"from": 30, "to": "end", "down to": 0.6, "shape": 3},
   {"at": "12:3", "times": 1.4},
   {"before": 9, "breath": 0.3},
   {"at": 16, "seconds": 41.5},
   {"note": "15:2", "early": 60}
  ]
 }
}
```

`amount` is one number for everything, or one for each habit: 0 is without it, 1 as written, 2 twice as much. A place is
a bar, `"12"`, or bar and beat, `"12:3"`, beats counted as the time signature says. Lines by hand are carried out one
after the other: from bar 20 to the end of bar 24 at 0.8 of the tempo; quarters a minute instead of the score's; a
ritard to the end, down to 0.6; the third beat of bar 12 held 1.4 times as long; silence before bar 9; bar 16 at second
41.5; the soloist's note at 15:2 early by 60 milliseconds, while the players stay. In `vox.stage` that is every singer
who has a note there; one part alone comes early with `"notes": {"Tenor": [["15:2", {"late": -60}]]}` in `piece.json`.
`phrases` replaces what was guessed from slurs, rests and long notes; so do `sections` and `halves`. `clock` is what a
recording had, bar by bar or beat by beat.

## The habits

% is a hundredth of the tempo. The last four columns are four recordings of *The Mikado*, read from 21 to 26 numbers
each: `operetta-1926.json`, `operetta-1939.json`, `operetta-1957a.json` and `operetta-1957b.json`.

| Habit | What it says | 1926 | 1939 | 1957a | 1957b |
| --- | --- | --- | --- | --- | --- |
| `whole`: start, end, crest | the piece begins and ends so much under its fastest place, and where that lies | 1.7, 3.9, 0.8 | -2.9, 3, 0.3 | -4.4, 8.6, 0.8 | -2.7, -0.1, 0.8 |
| `section`: the same | several phrases together | 0.7, 0.3, 0.8 | 0.3, 0.5, 0.3 | 0.2, 0.4, 0.8 | 0.2, 0.9, 0.8 |
| `phrase`: the same | a phrase | 0.9, 1.7, 0.7 | 1.4, 2.3, 0.7 | 0.7, 0.5, 0.2 | 1.3, -0.2, 0.2 |
| `half`: the same | half a phrase | 2.3, -0.2, 0.2 | 1.4, 0.7, 0.4 | 1.9, -0.1, 0.2 | 2.1, 0.2, 0.3 |
| `ritard`: to | the last ritard goes down to this share of the tempo (1: none found beyond what the score writes) | 1 | 1 | 1 | 0.95 |
| `ritard`: beats | over so many beats | 7 | 7 | 7 | 3 |
| `ritard`: shape | 1 slows evenly, 3 mostly at the end | 3.7 | 3.7 | 3.7 | 1 |
| `ritard`: marked | a ritard written in the score goes down to this share | 0.7 | 0.9 | 0.65 | 0.65 |
| `hold`: seconds | a fermata adds so many seconds, whatever the note under it | 1.55 | 0.75 | 1.85 | 1.43 |
| `hold`: before | the beat before it goes down to this share of the tempo | 0.46 | 0.54 | 0.52 | 0.57 |
| `breath`: seconds, back | silence between phrases, seconds; the share that the next two beats give back | 0 | 0 | 0 | 0 |
| `weight`: long | slower on long notes, % | 3.3 | 3.8 | 4.7 | 2.9 |
| `weight`: high | for each octave above the middle of the phrase, % | 1.1 | 0.8 | 1.1 | 0.7 |
| `weight`: leap | before a leap up, % | -1.9 | -0.5 | -0.2 | -1 |
| `weight`: busy | on beats full of quick notes, % | -2.9 | -3.6 | -3.2 | -3.6 |
| `lilt`: "2" | beats of a bar in two: longer or shorter, % | +0.1, -0.1 | +0.4, -0.4 | 0, 0 | +0.1, -0.1 |
| `lilt`: "3" | in three | -0.7, -0.6, +1.3 | -0.6, -0.8, +1.4 | -0.1, -1.2, +1.4 | +0.1, -1.4, +1.4 |
| `lilt`: "4" | in four | +1.2, +0.2, -1, -0.4 | +2.1, -0.5, -0.8, -0.8 | +0.1, +0.1, -1, +0.8 | +0.6, +0.2, -1.3, +0.6 |
| `inside`: dotted, pairs, triple | the first note of a beat longer than written, 3 to 1, 1 to 1 or 2 to 1, % of the beat | 0 | 0 | 0 | 0 |
| `wander`: size | what follows no rule: slow wandering, % | 6.9 | 9 | 7.8 | 7.6 |
| `wander`: beats | remembered for so many beats | 3 | 3 | 4 | 3 |
| `wander`: loose | single beats beside their place, ms | 12 | 7 | 17 | 17 |
| `pace`: faster | the whole tempo, % faster than the others | 5.4 | 5.3 | -0.3 | -6.8 |
| `pace`: contrast | above 1: fast pieces faster, slow ones slower | 0.97 | 0.96 | 0.96 | 1.03 |

`whole`, `section`, `phrase` and `half` (half a phrase) are arches: the group sets out `start` % slower than its fastest
place, which lies at `crest` (0 its beginning, 1 its end), and ends `end` % slower. Negative is faster. What is chance
in `wander` depends on `seed` alone: the same seed gives the same performance.

`voice` in the same file is how the soloist lies against the beat, in milliseconds; the names are explained in
`rubato.VOICE`. Only `operetta-1926.json` has it, from two solos of a soprano. `usual.json` is the average of the four;
`winterreise-1933.json` and `winterreise-1955.json` are two recordings of Schubert's *Winterreise*.

`pace` compares a performer's whole tempo with that of others in the same pieces. It is off unless `amount` asks for it,
`{"pace": 1}`, because the score or `--tempo` says how fast a piece goes.

## Reading a performer

```python
from vox import tempo_learn, tempo_read

played = [tempo_learn.heard("a.musicxml", "a.wav"), ...]           # a piece, and rows of quarter, second, how sure
manner = tempo_read.read(played, about="who, when")                # "measured" says how much it explains
```

`python -m vox.tempo_learn` does it in one line, see the [README](README.md#tempo).

`vox/rubato_read.py` does the same for a soloist, from the seconds at which the vowels begin. A clock from elsewhere
(tapped, or a published list of beats) does as well: rows of quarter and second. One piece is not enough to tell a habit
from the piece; with less than about ten, give `toward=` the habits of others, and what is not heard stays near them.

## How good it is

All of this is measured; nobody has judged it by ear. The recordings: 26 numbers of *The Mikado* under three conductors,
21 under a fourth; the 24 songs of *Winterreise* by nine singers; and, for comparison only, about 44 mazurkas by Chopin
from each of 17 pianists, by the beats of [MazurkaBL](https://github.com/katkost/MazurkaBL); their habits are not
included here.

**How much of the tempo do the habits explain?** From beat to beat little, from bar to bar more. The rest is particular
to the place or chance, and `wander` stands in for it.

| | operetta 1926 | 1939 | 1957a | 1957b | *Winterreise* 1933 | 1955 |
| --- | --- | --- | --- | --- | --- | --- |
| beats | 14 % | 10 % | 7 % | 6 % | 12 % | 20 % |
| bars | 30 % | 12 % | 26 % | 21 % | 17 % | 26 % |

A quarter to a third of what one sees from beat to beat is error of the clocks. And performers do much the same: the
curves of two of them for one piece are alike at .61 to .63 by beats, .69 to .74 by bars. Most of it lies in the music,
not in the person.

**In pieces they were not read from**, share explained, by a performer's own habits, by the average of the others, by
another performer's. A steady beat explains 0, the plain dial `--sway 0.3` less than nothing (−1 to −4 %), at 1 much
less (−17 to −60 %).

| | performers | own | average | another | own better than average | than another |
| --- | --- | --- | --- | --- | --- | --- |
| operetta, beats | 4 | 4.0 % | 3.6 % | 4.0 % | 3 of 4 | 2 of 4 |
| operetta, bars | 4 | 15.7 % | 14.4 % | 14.2 % | 2 of 4 | 3 of 4 |
| *Winterreise*, beats | 9 | 14.7 % | 14.8 % | 14.2 % | 4 of 9 | 4 of 9 |
| *Winterreise*, bars | 9 | 20.8 % | 20.8 % | 20.1 % | 5 of 9 | 7 of 9 |
| mazurkas, beats | 17 | 12.4 % | 11.9 % | 11.2 % | 14 of 17 | 17 of 17 |
| mazurkas, bars | 17 | 9.5 % | 9.0 % | 8.5 % | 13 of 17 | 16 of 17 |

So what the habits know is mostly what everybody does. The personal part is real, but small, and four conductors are too
few to show it.

**Whose clock is it?** The habits that fit a new clock best are the right ones in 34 % of the operetta numbers by their
bars and 29 % by their beats (chance 25), 42 % by the bars of three numbers together; in *Winterreise* 14 and 12 %
(chance 11), 28 % by the beats of six songs; in the mazurkas 10 and 15 % (chance 6), 34 % by the beats of six. How fast
somebody takes the whole piece says more than all the rest: that alone finds the right conductor in 41 % (chance 25).

**Is a new clock as lively as a played one?** Nearly. Within one tempo and without fermatas, with 20 milliseconds of
error added to the made ones, as the read ones have; from the lowest to the highest of the four conductors:

| | played | made |
| --- | --- | --- |
| spread of the tempo | 11–13 % | 9–10 % |
| likeness of two beats in a row | .22–.38 | .12–.29 |
| change from beat to beat that one in twenty exceeds | 21–26 % | 23–25 % |

**A song nobody was read from.** The habits of 1926 from 24 other numbers, tried on bars 9 to 18 of *The sun, whose
rays*: the curve they make is like the one on the record at .75, and like those of the three others at .69 to .72; the
plain dial's is not (−.08 to .07). Among themselves the four are alike at .73 to .91.

**Soloists.** Four singers of 1926, from the seconds of their vowels against the orchestra's clock: they are early, by
37 to 65 milliseconds in the middle. Their own habits explain 24 to 51 % of it, but in songs left out only 16 and 44 %
for two of them and less than nothing for the others. There are 58 to 216 notes of each. Take `voice` in
`operetta-1926.json` for a description of two songs, not for a singer's nature.

**The clock read from a recording** (`beats`): against the piano of *Après un rêve* as MuseSounds plays it, on a clock
that is known, half of the places are within 9 milliseconds, 95 % within 21, the worst 41 beside. With orchestra and
voices there is no such truth; there about 20 is likely.

## What does not work

- **Arches over phrases** are small in these recordings, 1 to 4 %, and fit no better than arches laid beside the true
  phrases. The phrases are guessed; where you know them, write them into the plan.
- **A breath between phrases** came out as nothing in all six, `inside` for the conductors too.
- **If the score has a part that the recording has not**, the beginning can go wrong by a second: leave the part out
  with `--without`. Repeats have to be written out.
- `wander` is chance with the size and slowness of a performer's freedom, not that performer's decisions.
- The network that places the consonants, and the one that shapes loudness, know nothing of all this.
