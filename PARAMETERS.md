# What a recording is made of

The far aim: hear a small piece of a recording, and make the rest from the score so that it could be the same evening,
with singers who have agreed to it ([terms](README.md#terms)). Nobody can do that yet. But it says what is needed:
everything one hears must be a parameter, with a number that can be set by hand and read from a sample. The networks
only carry out what the parameters say. This page lists what there is.

- **By hand**, in `piece.json` ([`vox/stage.py`](vox/stage.py)), for the piece (`style`), a part, a stretch or one note
  (`notes`, by bar and beat). The smaller goes before the larger, and nothing has to be said.
- **From a sample**, with the command that the table names; `python -m vox.like` does several at once (`vox/like_*.py`):
  [SECOND.md](SECOND.md). What is said by hand counts more.
- **What neither says** is what is usual: of that singer, or of singers in general.

In the tables: **yes** works, **part** some of it, **no** missing.

## Time

| What | By hand | Set | Read |
| --- | --- | --- | --- |
| Tempo of every passage, sudden or gradual changes | `tempo` | yes | yes, `vox.tempo_learn` |
| Rise and fall with the phrases, inside a bar | `phrases`, `sway`, `timing` | yes | yes, `vox.tempo_learn` |
| Waits, holds, general rests | `waits`, `lean` | yes | part |
| Rhythm of single notes: longer, shorter, detached, early, late | `long`, `late` in `notes` or a take; `lean` | yes | part |
| Unequal quavers, overdotting | | no | no |
| Freedom of the voice against the beat | `rubato`, `against` | yes | yes, in Python: `vox/rubato_read.py` |
| Time of the words: long and short syllables, recitative | `words`, `stress`, `recit` | yes | no |
| Weight of the words: how much louder what carries a word | `accents`, in dB; for one note `level`, `attack` | yes | no |
| Consonants before the beat, their length | `before`, `sounds` in a take | yes | part |
| How far apart the singers of a part begin | `loose`, in milliseconds | yes | no |
| How far apart players and singers are, broken chords | | no | no |

## Pitch

| What | By hand | Set | Read |
| --- | --- | --- | --- |
| Pitch of a' | `pitch`, whole semitones; `cents`, what is left | yes | yes, `vox/like_pitch.py` |
| Temperament, pure thirds of a choir, sharp leading notes | | no | no |
| How near to the note, how still on it | `school`: steady, arrive, leave, for the piece, a stretch or a note; `tune` | yes | yes |
| Vibrato: width, rate, when it begins, how it grows, on which notes | `school`, `vibrato` in `notes` or a take | yes | yes, `vox.manner` |
| Slides between notes, scoops, falls | `slide`, `scoop`, `fall` in a take; habits | yes | yes |
| Trills: which note first and how long, rate, whether it quickens, width, how it ends | `ornament` in `notes` or a take, `ornaments` in `style`; [ORNAMENTS.md](ORNAMENTS.md) | yes | yes, `vox.ornament_read`; for a whole sample `vox/like_ornaments.py` |
| Appoggiaturas, mordents, turns, *port de voix*, *coulé*, trillo | the same, and the signs and small notes of the score | yes | part |

## Loudness and touch

| What | By hand | Set | Read |
| --- | --- | --- | --- |
| Dynamics, of one part against another too, swells, accents of bar and word | `loud`, `level`, `swell`, `phrases` in a take | yes | part: of single notes, `vox.take` |
| How a held note grows and gives way, and how much of that lies above its level | `school`: swell, over, crest, wane; `swell` in `notes` or a take | yes | yes, `vox.manner` |
| Runs bound or note by note | `detach`, dB between two notes of a run | yes | no |
| How a note begins and ends, how much of its length sounds | `attack`, `release`, `end` | part | yes |
| How much louder with height | `climb`, dB a semitone on top of the singer's own; in habits `climb`, all of it | yes | yes, `vox/like_manner.py` |
| What loudness and height do to the timbre | `if` in a colour, `louder` and `higher` | yes | yes, `vox.colour` |

## Voices

| What | By hand | Set | Read |
| --- | --- | --- | --- |
| Whose voice: vowels, treble, ring, fundamental, breath, s | `voice`; `colour`: a singer, several, a card, or its numbers one by one; [COLOUR.md](COLOUR.md) | yes | yes, `vox.colour` |
| Whose way of singing: vibrato, slides, swells, breath, how near the notes, how loud, how high, in fourteen numbers | `manner`: a singer, or the numbers one by one, `{"like": "IT-Bass-1", "vibrato width": 60}`; what is left out the performer decides | part: the published `perf2` takes only a singer's name; one that takes numbers has to be trained, and goes a part of the way ([TRAINING.md](TRAINING.md#a-performer-that-is-told-a-manner)) | yes, `vox.traits` |
| Where the timbre is to arrive, by kind of voice and height | `tone` in a colour: `opera`, `early`, `choir`, so far the same trained singers, or three numbers at some notes; a `school` in the `style` of a piece brings its own, a `school` for a stretch or a single note does not | yes | yes, `vox.tone` |
| How heavily the voice sings, from falsetto towards a full chest voice | `chest` in a colour, in steps | yes | part: `fundamental` of `vox.tone` |
| Size of the body | `body`; `formants` in a colour, below and above 1 kHz apart | yes | part |
| Chest, mix, head, falsetto, breathy, pressed | `tech` | yes | no |
| Accent, variant of a language | `accent`; `say`: one sound for another or towards it, any vowel of IPA, for the piece, a part, a stretch or a note | part | part |
| Kind of r, by its place in the word | `say`: `"tongue"`, `"french"`, `"german"`, or each place by itself | yes; in French the touches of the tongue are [made in the sound](TAKES.md#other-sounds) | no |
| Mute endings | `"mute"` in `notes` | yes | part |
| How plain the consonants are | `diction` | yes | part |
| How much longer they are before a syllable that carries its word | `firm` | yes | no |
| The words of a quick aria declaimed | `way`: `"declaimed"`, or its dials one by one: `closed`, long consonants at the end of a syllable; `stay`, last syllables that keep their voice; `detach`, `accents`; [DECLAIM.md](DECLAIM.md#declaimed) | yes | no |
| Breaths: where, how loud, how long | `breaths`, `ease`; `breath` in a take | yes | part: how often, `vox/like_breath.py` |
| Who of a choir trills, and how alike | `who`, `others`, `alike` in `ornaments` | yes | no |
| A choir: how many, how alike, how far from one another in pitch and time | `voices`; `spread`, metres; `apart`, cents; `loose`, milliseconds; without a word 18 and 30 | yes | no |

## Instruments

In a row of `band` `as` says which sampled instrument plays a part, `gain` and `pan` how loud and where; `band_gain` is
for all of them. More cannot be set here: not the strings, the bow, the temperament, nor how a player vibrates.

## Room, microphones, medium

| What | By hand | Set | Read |
| --- | --- | --- | --- |
| Size, materials, people, reverberation in every octave | `hall`: a name, or any field of `vox/hall.py` | yes | `vox/like_room.py`: seconds within 20 %, strength within 3 dB |
| First reflections, how much they scatter, what the room adds | `scatter`, `early`, `late`, `delay`, `wet` | yes | no |
| Place of every singer and player, how far, which way they face | `at`, `spread`, `turned`, `far` | yes | no |
| Microphones: which pair, where; one more close to every singer | `pair`, `ears`, `spot` | yes | no |
| How far the voice stands above the players | `band_gain`, as heard in the hall, in certain bars or the whole piece; unasked 6.5 dB, the middle of four baroque recordings, which have 5 to 12 | yes | yes, `vox/like_balance.py` |
| Compression, equaliser | `ride` | part | no |
| Disc, tape, film, telephone: where bass and treble end, noise, crackle, hum, swish at the speed of the disc, distortion | `python -m vox.wear`: a kind, or any field of its `Medium` | yes | `vox/like_medium.py`: noise within 1.4 dB, end of the treble 16 %, overtones 37 %, clicks a factor of 1.4 up to a hundred a second, hum 1 dB, swish 0.6 dB; [OLD.md](OLD.md) |
| Unsteady speed | `wow`, `drift` | yes | no: a singer's own pitch hides it |
| Resonances of horn and microphone, levels ridden by hand | `tone`, `ride` | yes | no: singers differ more than media do |

## Rules

- A parameter has a unit that can be measured in a sound, and a default that is what is usual.
- Whoever adds one adds both directions, by hand and from a sample, and the test that the one finds what the other set.
- What is chosen is not learnt: style is a file, not a training.
