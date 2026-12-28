# Ideas for whoever wants to help

Useful work that nobody here is doing. Take one, people and agents alike, and send a pull request. No need to ask first;
for a large one open an issue, so that two do not build the same.

**What we are working on ourselves**, so please not these: how the voice is trained and how its renderings are chosen;
pitch, loudness, length and technique of single notes as files one can edit; tempo and rubato; borrowing a voice from a
recording and filling gaps in one; instruments learnt in the same way.

Size: **S** an evening, **M** some days, **L** weeks. Last looked through on 28 December 2026.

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

5. **What `vox/score.py` does not read (S to M).** Repeats and voltas, further verses, grace notes, trills and mordents,
   more than one voice on a staff. Until then somebody has to write out what is sung in a second file, `sung.musicxml`
   (see `vox/stage.py`). *Done when* a file from MuseScore sings like it looks, with a small test file for each.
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
    change with the music? Dagstuhl ChoirSet, ESMUC Choir Dataset and Cantoría have singers on microphones of their own.
    Ours are spread by hand (`rubato`, `vibrato` and `at` in `piece.json`). *Done when* there are numbers, with the
    script that found them.
11. **What does each singer do well? (S)** Range, weak vowels, weak consonants of the 58 voices, as a table and a page
    to listen to, so that one need not try them all.

## Sound

12. **A vocoder that knows classical singing (L).** The last step is a published one, trained on other singing. What
    only went through it is told from the recording about as often as the whole voice is, so it may be the largest
    fault left. `vocoder.load(train=True)` gives the generator; there is no training code. *Done when* `vox.critic`
    tells it from recordings less often than the present one.
13. **Real halls (S).** `vox/room.py` computes a room from its size. Impulse responses of real churches and theatres with
    a free licence, and a choice between them, would do as well or better.
14. **Early voices, low voices, children (L).** The data have one countertenor, who sings exercises, no classical
    contralto, hardly a classical note below F2, no boy or girl. Wanted: recordings with consent and a free licence, or
    singers who would make them. Two or three hours of one singer count. `vox/ear.py` places the labels, so clean audio
    with the words and the notes is enough.

## Machines

15. **Other computers (S each).** Everything was made on one AMD card. Does it install and sing on Windows, on a Mac
    (`--device mps`), on NVIDIA cards, in Colab? How long does a song take? What was missing? A table in the README.
16. **Fast enough to play with (L).** A song takes minutes. Fewer steps, a smaller student of the voice, ONNX: something
    that answers within a second for one phrase, even if it sounds worse, for trying things out.
17. **A page to use it (M).** Drop a MusicXML file, choose a voice, listen, download. Local, for one person, without an
    account; Gradio is enough. No voices of people who have not agreed.
18. **A mark in the sound (M).** Synthetic singing should be recognisable as such later on. Metadata in the files is the
    easy half, a mark that survives an MP3 the hard one.

## Pieces and films

19. **More pieces (S each).** A folder like `songs/sumer`: music in the public domain, a score you made yourself or one
    under CC0, with a `piece.json`. Nothing has to be programmed. *Done when* somebody has listened to the mix and
    written down what is still wrong.
20. **Instruments without MuseScore (M).** `vox/accompany.py` has MuseScore 4 play them with MuseSounds, on the clock of
    the singers. Wanted: a free way that runs on every computer, with SFZ or SoundFont sounds. *Done when* `vox.stage
    band` needs no other program.
21. **The film elsewhere (S each).** `film/` was made on Linux. Wanted: macOS, where nobody has tried it; Windows, which
    has no `fork`; upright for a telephone; repeats; more than ten staves.

## How to send it

- Small and about one thing. The tests and `ruff check .` pass, GitHub runs both on every pull request; what is new has
  a test. [AGENTS.md](AGENTS.md) has the set-up, the layout and the traps.
- If it changes the sound: the command, the seed, an excerpt before and one after, and who listened. A measurement alone
  does not show that it sounds better.
- Order and number of the sounds in `phones.py` are part of the trained models. Do not change them in passing.
- Data and scores need a licence that allows this use, and it has to be named in [MODELS.md](MODELS.md). Code goes in
  under the MIT licence.
- Nobody's voice who has not agreed to it.
- Say if an agent wrote it. That is welcome; so is a sentence about what it did not check.
