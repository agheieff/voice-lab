# Ideas for whoever wants to help

Useful work that nobody here is doing. Take one, people and agents alike, and send a pull request. No need to ask first;
for a large one open an issue, so that two do not build the same.

**What we are working on ourselves**, so please not these: how voice and performer are trained, now also to go by a
colour and a manner in numbers; how single notes, habits, colour, ornaments, tempo and recitative are set by hand and
read from a recording; how heavily or lightly a voice sings, chest or falsetto; mending old recordings; instruments
learnt as the voice was, strings above all. Of what [PARAMETERS.md](PARAMETERS.md) lists, choirs, the tone of soloists,
halls and breaths are free: numbers 10, 11, 14 and 22 below. So is a band of sampled instruments, number 23.

Size: **S** an evening, **M** some days, **L** weeks. Last looked through on 29 December 2026.

## Words and languages

1. **Czech, Polish, Portuguese, Swedish, Hungarian … (M each).** The inventory of sounds is one for all languages, so
   the voice can sing a language that no recorded singer knew, if it is told the sounds. Latin is sung that way. Needed:
   a dictionary or rules from spelling to sounds in `vox/words.py`, sounds that singers use rather than speakers, a test
   with twenty words that are easy to get wrong. A sound that is missing from `phones.py` needs a new training: say
   which, and what comes nearest. *Done when* a speaker of the language has heard a song and written down what is wrong.
2. **Japanese, Korean and Chinese from their spelling (M).** The voices have learnt them, but words have to be given as
   sounds. Wanted: kana, hangul and characters to the sounds of GTSinger.
3. **Older pronunciations (S each).** Restored Latin, German Latin, French Latin of the Baroque, sung French with its
   final e, English of 1600. Rules or a dictionary, with a source for every rule.
4. **English that is not American (S).** The dictionary is. British sung English now needs its sounds by hand.

## Scores

5. **What `vox/score.py` does not read (S to M).** Repeats, voltas and da capo; verses one after the other; of a chord
   in one voice more than its first note. Until then somebody has to write out what is sung in a second file,
   `sung.musicxml` (see `vox/stage.py`). *Done when* a file from MuseScore sings like it looks, with a small test file
   for each. Several voices on a staff are read since [#2](https://github.com/agheieff/voice-lab/pull/2).
6. **Other formats (M).** MIDI with lyrics, UTAU (`.ust`), OpenUtau (`.ustx`), Synthesizer V (`.svp`), Vocaloid
   (`.vsqx`), in and out.
7. **Inside other programs (L).** A plugin for MuseScore 4, a renderer for OpenUtau, a script for Reaper. `vox.render`
   is the command they would call for one line, `vox.stage` for a whole piece.

## Listening and measuring

8. **A blind listening test (M).** We measure a great deal, and hardly anybody has listened. A static page that plays
   recorded and sung excerpts in random order, asks which is the machine and at which second one could tell, and lets
   people send the answers. It must work on a phone. The recordings of VocalSet (CC BY 4.0) may be used for it.
9. **Are the words understood? (S)** The ear that chooses the renderings also judges them, which flatters. Try speech
   recognisers from outside on sung recordings and on these voices, and find one that is fair to singing.
10. **What do choirs do? (M)** How far apart are singers of one part in pitch, in time, in their vowels, and does it
    change with the music? And how do they share a trill? In one recording of a French opera about half of a part shakes
    and the others hold the upper note; how alike the shaking ones are is a guess of ours. Dagstuhl ChoirSet and ESMUC
    Choir Dataset have singers on microphones of their own. Ours are 18 cents and 30 ms apart unless a piece says
    otherwise (`vox/unison.py`). That spreads the overtones as wide as in one recording of an opera choir; how much of
    it is pitch and how much time is a guess. *Done when* there are numbers, with the script that found them.
11. **What sets a soloist of opera apart from one of early music, and both from a choir, in numbers? (M)** A voice can
    be held against trained singers, vowel by vowel and note by note, a [tone](COLOUR.md#a-tone), and be made heavier or
    lighter. `opera`, `early` and `choir` are the same so far, read from twenty-three singers, in songs, the basses in
    exercises too, and only for the notes that they sang there. Wanted: real ones, for every kind of voice and every
    height, from many singers in recordings under a free licence in which the voice is alone. `vox/tone_read.py` made
    what there is.
12. **What does each singer do well? (S)** Range, weak vowels, weak consonants, ring of the 58 voices, as a table and a
    page to listen to, so that one need not try them all. `python -m vox.tone VS-f8` has a part of it.

## Sound

13. **A vocoder that knows classical singing (L).** The last step is a published one, trained on other singing. What
    only went through it is told from the recording about as often as the whole voice is, so it may be the largest fault
    left. `vocoder.load(train=True)` gives the generator; there is no training code. *Done when* `vox.critic` tells it
    from recordings less often than the present one.
14. **Are the halls right? (S to M)** `vox/hall.py` computes a hall from its size, its walls, the people in it and the
    microphones; its nine halls are set by the usual tables, not measured. Compare each with a real one of its kind, for
    example from [OpenAIR](https://webfiles.york.ac.uk/OPENAIR/IRs/), each with a licence of its own: seconds in every
    octave, first reflections, room against direct sound. And let `piece.json` name a measured impulse response in place
    of a computed hall. *Done when* there is a table, and what was wrong is changed.
15. **Voices that are missing (L).** The data have one countertenor, who sings exercises and three short songs, no
    classical contralto, hardly a classical note below F2, no boy or girl, and nobody who sings French with an r of the
    tongue, as opera and early music want it; its touches are [made in the sound](TAKES.md#other-sounds) instead.
    Wanted: recordings with consent and a free licence, or singers who would make them. Two or three hours of one singer
    count. `vox/ear.py` places the labels, so clean audio with the words and the notes is enough.
16. **Single notes of a theorbo and of a fortepiano (M).** With them a free band could play Monteverdi, or Schubert's
    songs. We found none under a free licence. Wanted: every string or every third key, softly to loudly, until the
    sound has died away, in a dry room, under CC0 or CC BY.

## Machines

17. **Other computers (S each).** Everything was made on one AMD card, and has sung on Windows with one NVIDIA card
    ([#1](https://github.com/agheieff/voice-lab/pull/1)). Does it install and sing on a Mac (`--device mps`), in Colab,
    on other NVIDIA cards, on Windows by following the README alone? How long does a whole song take? What was missing?
    A table in the README. And cards that cannot compute in BF16 themselves, as that one, were a seventh faster in full
    precision in one test: the program could notice.
18. **Fast enough to play with (L).** A song takes minutes. Fewer steps, a smaller student of the voice, ONNX: something
    that answers within a second for one phrase, even if it sounds worse, for trying things out.
19. **A page to use it (M).** Drop a MusicXML file, choose a voice, listen, download. Local, for one person, without an
    account; Gradio is enough. No voices of people who have not agreed.
20. **A mark in the sound (M).** Synthetic singing should be recognisable as such later on. Metadata in the files is the
    easy half, a mark that survives an MP3 the hard one.

## Pieces and films

21. **More pieces (S each).** A folder like `songs/sumer`: music in the public domain, a score you made yourself or one
    under CC0, with a `piece.json`. Nothing has to be programmed. *Done when* somebody has listened to the mix and
    written down what is still wrong.
22. **Breaths where a singer takes them (S).** Where nobody has marked them the program chooses them from words and
    time, and is wrong in 3 to 9 places of a hundred. Whoever sings can do better, without programming: sing one of the
    pieces in `songs/`, or a long line without rests such as *Kalenda maya*, and write into `breaths` of its
    `piece.json` where you breathe. `python -m vox.stage look FOLDER` shows the phrases.
23. **Instruments without MuseScore (M).** `vox/accompany.py` has MuseScore 4 play them with MuseSounds, on the clock of
    the singers. Wanted: a free way that runs on every computer, with SFZ or SoundFont sounds. *Done when*
    `vox.stage band` needs no other program.
24. **The film elsewhere (S each).** `film/` was made on Linux. Wanted: macOS, where nobody has tried it; Windows, which
    has no `fork`; upright for a telephone; repeats; more than ten staves.

## How to send it

- Fork the repository, make a branch, open a pull request to `main`.
- Small and about one thing. The tests and `ruff check .` pass, GitHub runs both on every pull request; what is new has
  a test. [AGENTS.md](AGENTS.md) has the set-up, the layout and the traps.
- If it changes the sound: the command, the seed, an excerpt before and one after, and who listened. A measurement alone
  does not show that it sounds better.
- Order and number of the sounds in `phones.py` are part of the trained models. Do not change them in passing.
- Data and scores need a licence that allows this use, and it has to be named in [MODELS.md](MODELS.md). Code goes in
  under the MIT licence.
- Nobody's voice who has not agreed to it.
- Say if an agent wrote it. That is welcome; so is a sentence about what it did not check.
