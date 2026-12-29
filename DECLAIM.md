# The words and the time

A singer does not give every quaver its worth. `vox/declaim.py` says how much longer or shorter each syllable is because
of its word, and `vox/stress.py` which syllable carries the word. The lengths change only where a piece asks for it: the
numbers below show that this brings them nearer to those of singers, and not that a song is better for it.

## How to use it

In `piece.json`:

    "recit": 1.0                         all of it is a recitative; or [["1", "9", 1.0]]; or {part: ...}
    "stress": {"belinda": 2}             the second syllable carries this word; 0 for a word that leans on others
    "style": {"words": 1.0}              how much the words have to say in measured music; without it, nothing
    "style": {"accents": 3.0}            a syllable that carries its word is 3 dB louder than a weak one, see below
    "style": {"way": "declaimed"}        the words declaimed; what it is for and what not, see below
    "style": {"approach": false}         the notes of a recitative begin as the performer likes, see below
    "tempo": [["6:3", 44, "step"], ...]  in a recitative: the pace of every phrase, by hand

In measured music the players keep the clock. The voice moves against them and is back after about a second (`meet` in
`rubato.VOICE`). In a recitative the clock comes from the voice, and the players follow it. The whole recitative lasts
as long as its tempo says; how that time is shared out is up to the words.

## Where the numbers come from

- **English:** three recordings of *The Mikado*, two of 1957 (a and b) and one of 1926. 40 solos with 1,642, 1,683 and
  1,465 syllables between two good neighbours. In a the voices were separated from the band. The sounds of every
  syllable were laid onto the recording with the pitch of the score as a guide; syllables on a wrong pitch were left
  out.
- **German:** the *Winterreise* by nine singers, 27,771 syllables, from the notes of the [Schubert Winterreise
  Dataset](MODELS.md#whose-work-is-in-this). Its times are those of voice and piano together, so it says nothing about
  consonants.
- **French:** a recording of Lully's *Atys* without its choirs and duets, 2,961 syllables of recitative and 2,897 of
  airs that the reading is sure of (0.8 and more). The reading looks for lengths near the written ones, so what singers
  do is probably more than what stands here.
- **Italian, Spanish, Latin and Russian:** nothing measured. They get what the others have in common.

The recordings are not in this repository. "Length" is from the beginning of one vowel to the beginning of the next. The
numbers in brackets are standard errors.

## Measured music

| reason | English | German | French |
|---|---|---|---|
| every consonant more before the next vowel | +12 % (1) | not to be seen there | +8 % (1) |
| the weak syllable before a strong one | +10 % (3) | +7 % (1) | +3 % (3) |
| before a comma | +8 % (3) | +8 % (1) | +10 % (3) |
| last weak syllable of a word | +8 % (3) | -3 % (1) | +3 % (4) |
| the syllable that carries the word | +6 % (2) | -3 % (1) | 0 % (2) |
| the word the phrase aims at | +3 % (4) | -1 % (1) | +10 % (3) |
| small words | +1 % (3) | -4 % (1) | 0 % (2) |
| a mute e | +1 % (3) | -4 % (1) | -8 % (3) |
| how much of its written length a note keeps, as a power | 0.77 (0.04) | 0.90 (0.01) | 0.95 (0.03) |

A full stop inside a phrase: +16 % (5) in French; elsewhere it gets the number of the comma. What does not show: strong
syllables coming earlier than their beat (5 ms, error 7), or being much longer. What makes the rhythm of speech in
singing is mostly consonants, and long and short notes that are less unequal than written.

**It foretells little.** Of what singers do to the written lengths it explains, in pieces it has not seen, 15, 7 and 7 %
in the three English recordings, 5 % in German, 2 % in French airs. The plain dial `rubato` is worse than singing as
written, at 0.5 by 5 to 8 %, at 1 by 14 to 22. And a third is the most a rule can reach: where two casts sing the same
syllable, what they do to its length agrees only a little (correlation 0.25 to 0.35). The rest is each singer's own
will, and errors of the reading. `whim` stands for it: 10 % of a syllable, by chance. With it, voice and beat are
typically 40 ms apart, where the three casts have 37, 51 and 63.

## Recitative

| reason | French, 2,961 syllables, 38 scenes | English, three casts, 273 syllables, 4 scenes |
|---|---|---|
| every consonant more before the next vowel | +15 % (2) | +9 % (6) |
| the syllable that carries the word | +10 % (3) | -13 % (4) |
| the word the phrase aims at, more than that | +22 % (5) | -4 % (15) |
| the weak syllable before a strong one | +12 % (2) | -11 % (11) |
| last weak syllable of a word | +13 % (5) | +21 % (7) |
| a mute e, a neutral vowel | -17 % (5) | -15 % (8) |
| small words | -2 % (2) | -2 % (9) |
| before a comma; before a full stop with a rest | +36 % (4) | +7 % (13) |
| a full stop where no rest is written | +42 % (8) | +61 % (29) |
| how much of its written length a note keeps | 0.78 (0.02) | 0.66 (0.10) |
| the same for a whole phrase in long or short notes | 0.95 (0.06) | 0.94 (0.13) |

- **In French the words count.** On scenes the rule has not seen, the written lengths explain 52.5 % of the lengths
  sung, and with the words it is 57.6 %. That is a tenth of what singers do to the written lengths. The rest is free.
- **In English this is not proven**, and the French numbers do not help there: laid over the three casts, they explain
  no more than the softened written values alone. So English has only what its own few scenes show, and they are comic
  and quick. A real answer needs an English recitative of Purcell's or Handel's kind.
- What other languages have here is a guess: half of the French.
- **The pace changes from phrase to phrase by about a quarter** (standard deviation inside one singer's scene: 0.26 to
  0.29). This is the largest freedom of all, and it hardly depends on anything that a score shows. It follows the
  meaning, so it is best given by hand, with a `tempo` for every phrase.

**How a note is begun** in recitative, on the pitch of the vowels, middle values: how far off the first 40 ms are, and
how soon the pitch stays within 40 cents of its middle.

| | French | English, 1957 |
|---|---|---|
| strong syllable | 42 cents, 35 ms | 67 cents, 128 ms |
| weak syllable | 33 cents, 23 ms | 59 cents, 93 ms |

A weak syllable goes nearly straight to its note; what bends is the strong one. The performer mostly does the same by
itself, but for a few big swoops: in one recitative 12 % of its weak syllables began more than 200 cents off, where
singers have 6; with this rule it is 1 %. In a recitative weak syllables get no scoop and a short way (70 ms) from the
note before, and in English a strong one on the same note comes from 60 cents below. A take counts for more than this
rule.

## Consonants

The consonants before a strong syllable are longer than the same ones before a weak one: by 26 % (5) and 35 % (5) in the
two recordings of 1957, by 6 % (3) in the French opera; the disc of 1926 is too dull to tell. In the sets the voices
learnt from, 33,268 consonants of twelve singers, each against the same sound in the same place with as much time from
vowel to vowel: English 18 % (1.2), Italian 11 % (1.2), German 11 % (2.4), Spanish 11 % (1.4), French 7 % (2.1). They
are no louder: against the vowel every kind of sound is within 1 dB.

The network that times the consonants does not know the words. In our pieces they are right before a weak syllable,
within 9 %, except in English, 15 % short. Before a strong one it makes them too short: by 24 % in English, 21 % in
Italian, 18 % in Latin, 15 % in German, 4 % in French. `firm` of `sing.Style` mends that: 1, the default, as singers
have it, 0 as the network has it. Left over with 1 are 6 % in Italian, 5 % in English, 3 % or less in the others. A
strong syllable's consonants get 11 to 30 ms more in the middle, one in ten more than 17 to 51, taken from the vowel or
the breath before them; no syllable's vowel begins at another moment.

A quick note has to leave some time to its vowel. The consonants before the next vowel may take 85 % of a note that
lasts up to 0.2 s, 70 % at 0.35 s and 55 % from 0.7 s on. In recordings in six languages one note in four gives that
much or more to three consonants. A syllable that has only this one note keeps 70 ms of vowel, or 45 % of a very short
note, except where five or more consonants meet on a note under 0.2 s (selbst Pracht, and spring).

A double consonant is one long sound, also where both halves are written into one syllable, as in guer-rie or dell': no
recording has two short ones there.

How strong a consonant is depends on the note: against its vowel the s of the French soprano has -1 dB below C4, -7 up
to E4 and -13 above it. So compare at the same pitch only.

Between two words with vowels that meet ("now a", "me on") singers go on: in 58 such places of 1957 the level dips by
2 dB (in a run on one vowel by 0.2, over an l, m, n or r by 4). Without a comma the voice stopped in 1 of 49 places,
with one in 3 of 9.

## Declaimed

In a quick aria nearly every note has a syllable of its own. `"way": "declaimed"` sings it as one singer declaimed such
an aria, who accented by length more than by level: what matters is that closed and open syllables differ. The sizes
were read from one performance and rounded; so they are a beginning, not a norm. Each of the four is also a dial of
`style`; what is said by hand counts more, and 0 is none of it. `stay` ends at 1; `closed` may go beyond, but the vowel
keeps its 0.07 s and no sound falls by more than 14 dB.

**It does not suit everything.** It is meant for recitative and for places that are to be shouted or spoken. In a
measured aria with quick runs it pulls notes off the beat and can sound worse than without: `detach` lets the level fall
just where a new note of a run begins, and it is back only 30 to 40 ms later. Try both.

| Dial | What | Without | With |
| --- | --- | --- | --- |
| `closed`: 1 | Consonants that close a syllable (ven-det-ta, al-ma) take up to two thirds of the time from vowel to vowel, 0.17 s at most, and the vowel before them is short, but not under 0.07 s for their sake | a double t 0.08 s, the vowel before it 0.17 | 0.16 and 0.09 |
| | A double r written into one syllable (guer-rie) that is still shorter than 85 ms, the time of two strokes of the tongue, gets so much, as far as the next vowel can wait for it, 30 ms at most | 0.05 s | 0.12 |
| | A long r that is double or closes a syllable gets another stroke before and after the one the voice makes, where there is room; a single one before a vowel (amore, cara) keeps its one | 1 stroke | a double r 2, one before another consonant 1 |
| | An l or n before a consonant of the next syllable (al-ma, ven-de) steps back behind its vowel, by 5 and 3 dB, a double one (al lembo, dell'orto, an-no) by twice that | 4 and 5 dB under it, double ones 3 and 5 | 9 and 9, double ones 15 and 13 |
| `detach`: 5 | dB by which the level falls just where a new note of a run begins, for 40 ms | 1.3 dB in all | 5 |
| `stay`: 1 | A last syllable up to a second long keeps its voice until 60 ms before it ends | 0.38 of 0.5 s | 0.45 |
| `accents`: 2.5 | dB between a syllable that carries its word and the weak ones beside it; so much is asked, in the sound it is less | 0.1 dB | 1.7 |

The last two columns are medians over a line of plain words, 34 s long, 120 quarters a minute with a syllable on every
eighth, sung by the published models as `IT-Soprano-1` and `IT-Bass-1`, three seeds each: lengths from the plan, the
rest from the sound.

`accents` is more than was read from that performance, because words need it: an outside recogniser, asked phrase by
phrase, wrote down 48 % of the words of one quick Italian aria without the way, 41 % with it and `accents` 1, 49 % with
it and 2.5, each the mean of three seeds (46 to 50, 40 to 43, 46 to 54), with an earlier version of this code and a
performer that is not published. So the way makes the words no clearer for a machine, only no less clear; what it
changes is how they are said. These are measurements and do not say how it sounds. Compare with several seeds: one alone
had said 56 against 41 %.

What a consonant does, the plan says (`closes`), not its length: a single l or n that begins a syllable (la luna, nuovo)
is mostly as long as a double one, and stays as it is; so does one before a rest, and one that is made longer by hand.
And one at the end of a word goes over to the next vowel (per amor, non è, not at, el alma, also glo-ria): singers of
the sets give it 86 ms in Italian, 114 in English and 117 in Spanish, the same sounds inside a word 68, 104 and 118, and
221, 184 and 166 with another consonant after them. So it is not lengthened there. In German the three are 162, 130 and
227 ms, a third of the way from the second to the third, and there it is lengthened; Latin is taken for Italian.

What the singer also did and we do not: after a heavy cluster the vowels came some 40 ms after the beat, the
others 20 ms.

## Breath

Singers do not go on without a breath. 285 stretches between two stops in the solos of 1957: 3 s in the middle, nine in
ten under 6.2, the longest 14.7. In a recording of a lament of about 1689 there is a stop of 0.25 to 0.6 s after every 4
to 13 s. So more than 13 s on one breath gets breaths of its own, whatever has been marked; what was marked stays. A run
on one vowel without a word to breathe after stays whole. `"breaths": false` means really none. `vox.stage look` says
which stretch is the longest and where breaths were added.

A part for which nobody has written breaths chooses them itself, after a stop or a word, about 12 seconds apart;
`"ease"` in `piece.json` says another number. The 12 come from 325 recordings, by where singers breathed although no
rest is written: of about 90 places in a recording 3 are then wrong in early music and in songs, of 78 in operetta 7.
With 7 seconds it would be 6, 8 and 8.

Long notes fade no more than singers' do. In the last third of vowels over a second the level falls before a consonant
or a vowel by 0.8 dB in the sets, 0.5 (0.4) in 1957 and 0.7 (0.2) here, before a breath by 1.5, 4.4 (1.1) and 1.3 (1.0).

## Loudness

Small: in the solos of 1957 the syllable that carries a word has +0.7 dB (0.3), the last weak one -0.7 (0.3), one before
a comma -0.6 (0.3). Height (+0.7 dB a semitone) and length (+1.7 dB for a note 2.7 times as long) do nearly all of it.

The singers the voices learnt from hardly accent by level either. With pitch, length and place in the phrase taken out,
a syllable that carries its word is louder than a weak one by 0.3 to 0.6 dB in Italian, 0.9 to 1.0 in German, 0.2 to 0.5
in English, 0 to 0.1 in Spanish and -0.4 to -0.2 in French (two or three singers each, 7,000 to 28,000 notes a singer).
They make it 1.2 to 1.6 times as long. So a voice left to itself does not accent. `accents` is a number in dB, 0 unless
a piece asks. In one quick aria, declaimed, it was 1 to 2, and weak last syllables were as loud as their neighbours,
only shorter.

## What is still missing

A recitative and a lament of about 1689, each sung in English by one singer, were read by hand, syllable by syllable,
and the recitative was compared with a rendering of ours that is not published (30 syllables, middle values):

| | singer | ours, without | ours, with `recit` |
| --- | --- | --- | --- |
| lengths inside phrases, agreement with the singer (r) | | 0.17 | 0.69 |
| last syllable of a phrase sounds, s | 1.14 | 0.66 | 0.78 |
| and has faded at its end by, dB | 8 | 3 | 4 |
| consonants before a strong vowel that can be hummed (m n l r w v, voiced th), s | 0.19 | 0.12 | 0.12 |
| a vowel is in full voice after, s | 0.20 | 0.01 | 0.05 |
| level of the syllables, agreement with the singer (r) | | 0.48 | 0.48 |

So the words go the right way, and what is missing lies around them: the last syllable rings into the rest and dies away
there; every word has a level of its own; a vowel grows into the next one; in an air over a ground bass the singer runs
ahead between the words that matter, by up to 1.4 s, and meets the bass there. A [take](TAKES.md) can say all of this: a
performance written down by hand and sung again kept its times to 4 ms and the level of its syllables to 0.8 dB. No rule
does it yet. One singer each: these are sizes to begin with, not habits.
