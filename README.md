# Voice lab

A singing voice learnt from recorded singers. It takes a score with words and sings it: Italian, Latin, French,
German, Spanish, English and Russian from ordinary spelling, Japanese, Korean and Chinese from sounds written out.

**[Listen](https://agheieff.github.io/voice-lab/)**: Fauré, a five-part madrigal by Monteverdi, Handel, a round in
seven languages, one phrase in ten voices.

No recording is played back. Three networks decide when each sound comes, how pitch and loudness move, and what the
voice sounds like; a fourth, published by [OpenVPI](https://github.com/openvpi/vocoders), turns that into a waveform.
Voice, language, way of singing and technique are chosen separately, and how freely the voice treats the beat. It can
also go on from a recording: sing new music in the voice heard there, or a new word in the middle of it. The trained
models, the training code and the measuring tools are all here.

By **Claude Opus 5.6**, working in **Claude Code**, for [@agheieff](https://github.com/agheieff). The code has tests,
but no person has reviewed it.

## Sing something

You need [uv](https://docs.astral.sh/uv/), which brings Python along.

```sh
git clone https://github.com/agheieff/voice-lab
cd voice-lab
uv sync --extra cpu            # with a graphics card: see below
source .venv/bin/activate
python -m vox.fetch            # models, vocoder and dictionaries, 0.5 GB
python -m vox.render songs/apres/score.musicxml out.wav --lang fr --singer FR-Tenor-1 --transpose -10
```

With a graphics card on Linux, install with `uv sync` (NVIDIA, 3 GB) or `uv sync --extra rocm` (AMD, 6 GB) instead, and
add `--device cuda` to the last command, for AMD too. This song, 2¾ minutes long, then takes about 40 seconds on a
Radeon RX 9060 XT. Without a card every minute of music takes about half an hour of processor time, spread over the
cores: this song took 45 minutes with four threads of a Ryzen 9 7900X that was busy with other work. `--takes 2` is
quicker and leaves more slips.

On Windows, skip the activation line and use `uv run --no-sync python` in place of `python`. The `cpu` extra selects
CPU builds. For NVIDIA, install CUDA builds of PyTorch and torchaudio in the project environment. If the following
prints `True`, add `--device cuda` when singing.

```powershell
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"
```

For the instruments, `MUSESCORE` can be the full path to the MuseScore 4 executable, including spaces.

| System | PyTorch | Score | Time to sing | Peak allocated by PyTorch |
| --- | --- | --- | --- | --- |
| Windows 11, GTX 1660 SUPER (6 GiB) | 2.10.0+cu128 | 6 s, one voice | 6.64 s | 850 MiB |

This was a short check with other work on the card, using an existing Python 3.12 environment. EN-Alto-1 sang eight
quarter notes on “la” at 80 bpm with s02, one take, one try, eight steps and seed 42. The time is the median of three
calls to `Singer.sing` after one warm-up, with CUDA synchronized before and after each call. It includes the lead and tail
(8 s of sound in all) and excludes loading the models, the room and writing the file. macOS remains untested.

## Your own music

Export a MusicXML file, plain or compressed, that has the words as lyrics (MuseScore: File, Export):

```sh
python -m vox.render song.musicxml out.wav --lang de --part Soprano --singer DE-Soprano-1
```

| Option | |
| --- | --- |
| `--list` | the singers, and the range each one is at home in; outside it the words blur |
| `--lang` | `it la fr de es en ru`; for `ja ko zh` write the sounds as lyrics, in brackets: `[k a]` |
| `--part` | name or id of the part. If omitted, the first part with words on the selected line and verse |
| `--xml-voice`, `--staff` | the MusicXML voice id (default `1`) and, if needed, the staff number |
| `--verse` | the number of the lyric to sing (default `1`) |
| `--singer` | one singer or a mix: `DE-Tenor-1:1 IT-Bass-2:2`. For a language a singer never sang, mix in one who did |
| `--fit` | 0 to 1: how far the voice goes towards this singer; 1 sets singers twice as far apart |
| `--accent` | whose pronunciation; it brings much of that singer's voice along |
| `--manner` | whose way of singing |
| `--pop`, `--tech 4` | plain instead of classical; breathy |
| `--rubato`, `--sway` | how freely the voice moves against the beat, and how much the beat itself gives and takes with the phrases: 0 is a machine, 1 as free as singers get |
| `--timing` | the tempo of a performer, of a recording, or your own plan, see [Tempo](#tempo); replaces `--sway` |
| `--diction` | 0 the weakest consonants of the recorded singers, 1 their plainest |
| `--push` | above 1, up to about 2.2, exaggerates every sound: plainer words, less like a singer |
| `--vibrato`, `--body` | in semitones: vibrato either side of the note, 0 for a straight tone, the singer's own if left out; size of the singer (negative is larger) |
| `--transpose`, `--tempo` | semitones; quarter notes a minute |
| `--like`, `--clean` | a recording whose voice and manner to borrow instead of a singer's, see below |
| `--takes`, `--tries` | how many performances and renderings to choose the best from; with several renderings, places that did not come off are sung again |
| `--seed` | another performance |

Rests and breath marks are breaths. Where they are too far apart, more are added, after punctuation if possible.
Repeats are not unrolled.

If soprano and alto share a staff called `SA`, and the alto is written as MusicXML voice 2, sing the alto alone with

```sh
python -m vox.render song.musicxml alto.wav --lang en --part SA --xml-voice 2 --singer EN-Alto-1
```

Each line needs its own lyrics. If two staves in one part use the same voice id, add e.g. `--staff 2`.
Notes written as a chord in one voice still give only its first pitch.

Sounds in brackets work in every language, for whole words: `[k o r]`. Their symbols are in `vox/phones.py`. MuseScore
puts a space inside a lyric with Ctrl+Space, on a Mac Opt+Space.

In Python, started in the folder of this repository:

```python
from vox import score, sing
from vox.audio import SR, save

line = [dict(q=0, dur=2, midi=50, lyric="Do", join=True), dict(q=2, dur=1, midi=53, lyric="na"),
        dict(q=3, dur=2, midi=57, lyric="no", join=True), dict(q=5, dur=1, midi=55, lyric="bis"),
        dict(q=6, dur=1, midi=53, lyric="pa", join=True), dict(q=7, dur=1, midi=52), dict(q=8, dur=1, midi=50),
        dict(q=9, dur=3, midi=49, lyric="cem")]
song = score.build(line, "la", score.Clock([(0, 72)]))

singer = sing.Singer()                                  # device="cuda" for a graphics card
sound, plan = singer.sing(song, sing.Style(voice={"IT-Bass-1": 1}, vibrato=0.5, rubato=0.6, seed=3))
save("out.wav", sound, SR)
```

`plan` says for every frame what was meant: sound, word, note, pitch, loudness, breath noise.

## Tempo

`--timing` takes a file that says how the time moves. Six come with it: four conductors of *The Mikado* and two
singers of Schubert's *Winterreise* with their pianists, read from their recordings.

```sh
python -m vox.render song.musicxml out.wav --lang it --timing vox/tempi/norris-1926.json         # :0.5 for half as much
python -m vox.tempo_learn my.json song.musicxml=recording.wav                   # the beats of a recording, for the same piece
python -m vox.tempo_learn anna.json a.musicxml=a.wav b.musicxml=b.wav           # somebody's habits, for other pieces
```

Such a file is short and made to be changed by hand:

```json
{
 "habits": {"phrase": {"start": 5, "end": 9, "crest": 0.6}, "hold": {"seconds": 1.5, "before": 0.55}},
 "amount": {"phrase": 1.5, "wander": 0},
 "plan": {"by hand": [{"from": 20, "to": 24, "tempo": 0.8}, {"at": "12:3", "times": 1.4}, {"note": "15:2", "early": 60}]}
}
```

A phrase sets out 5 % under its fastest place, which comes after 0.6 of it, and ends 9 % under it; a fermata adds 1.5
seconds. Then, by hand: bars 20 to 24 at 0.8 of the tempo, the third beat of bar 12 1.4 times as long, one note of the
singer 60 milliseconds early. What is said by hand counts more than a recording, and a recording more than a habit. The
same clock drives the instruments. All habits, all lines by hand, the numbers of the six and how far they can be
trusted: [TEMPO.md](TEMPO.md).

## From a recording

A few seconds up to a minute of somebody singing alone are enough to borrow the voice and the manner, vibrato
included. One more model reads the pitch of a recording:

```sh
python -m vox.fetch tracker                                                      # once, 0.4 GB
python -m vox.render song.musicxml out.wav --lang it --like recording.wav        # --clean: as in a dry studio
```

WAV, FLAC, OGG and MP3 are read as they are, a phone's `.m4a` if [ffmpeg](https://ffmpeg.org) is installed.

`vox.mend` changes a recording and leaves the rest of it as it is, sample by sample. The words in braces are sung
in the hole, 3.10 to 4.25 seconds here, on the melody that is there now or on another one (`--notes 71:1 69,67:0.5`).
The recording's room goes on through it, and its hiss:

```sh
python -m vox.mend recording.wav out.wav --lang it --words "cara sposa, {amante} cara" --hole 3.10 4.25
python -m vox.mend recording.wav out.wav --lang it --clean                       # without its noise, room and narrow band
python -m vox.mend recording.wav out.wav --lang it --singer IT-Soprano-1         # the same performance, another voice
```

The last one is also the shortest way to a phrasing you have in mind: sing it yourself, however badly.

Where an old record is so worn that its words are lost, say when their vowels begin, to a tenth of a second, and use
`--clean` or `--singer`: `--words "glory@3.2,3.9 to@4.4"`. Time, pitch and swell are the record's then, the consonants
new.

From half an hour of recordings the voice can learn a singer. This takes a graphics card for about ten minutes, and the
training sets if it is to forget nothing else (see [TRAINING.md](TRAINING.md)):

```sh
python -m vox.adopt anna aria.wav song.wav --lang it --device cuda      # aria.txt has the words, if there is one
python -m vox.render song.musicxml out.wav --lang it --voice voice2-anna --perf perf2-anna --singer anna
```

All of this is for one voice alone, without instruments, and only for singers who have agreed.

## A whole piece: several voices, instruments, a film

A folder with a score and a `piece.json` becomes a recording. One is there to begin with, *Sumer is icumen in*, a round
of the thirteenth century for six voices:

```sh
python -m vox.stage look songs/sumer                                 # what the singers will read
python -m vox.stage sing songs/sumer --device cuda                   # every voice dry in stems/, then all in mix.wav
uv run --script film/film.py whole songs/sumer sumer.mp4             # the score rolls to it
```

Without a card add `--takes 1 --tries 1`, which leaves more slips: the six voices then took 29 minutes with four threads
of a Ryzen 9 7900X that was busy with other work.

`piece.json` says who sings what, in which manner and from where, the tempo, breaths, loudness, instruments and hall.
All it can hold is listed at the head of [`vox/stage.py`](vox/stage.py). A change of places or levels needs only
`vox.stage mix`. `vox.stage band` has MuseScore 4 play the instruments, which needs its MuseSounds; without
`band.wav` the voices sing alone. The [film](film/README.md) needs ffmpeg but no graphics card, and is also made of a
single line from `vox.render`.

For two lines on one staff, give each its own row in `piece.json`. The `xml_voice` picks the notes and `voices`
lists the singers who sing them. Add `staff` to a row if needed.

```json
{
  "lang": "en",
  "singers": [
    {"part": "SA", "xml_voice": 1, "voices": ["IT-Soprano-1"]},
    {"part": "SA", "xml_voice": 2, "voices": ["EN-Alto-1"]}
  ]
}
```

Run `vox.stage look` before writing `piece.json` to see the lines with lyrics. Here the stems are `SA-1.wav` and
`SA-v2-1.wav`. Use `--only SA-v2` to sing just the alto line or `--only SA` for both. The same line names select
whole lines of pronunciation in `sounds.json`. Specifying staff 1 and voice 2 gives the line name `SA-s1-v2`.

The pieces of the listening page are in `songs/` in the same form. This sings them again:

```sh
python -m vox.stage band songs/apres songs/cara                      # piano and strings, if MuseScore is there
python -m vox.stage sing songs/{apres,cruda,cara,jacques,dona} --takes 16 --tries 6 --device cuda
python -m songs.tour out --tries 6 --device cuda                     # one phrase in ten voices
```

## How it works

```
score + words ──► plan ──► performance ──► mel picture ──► sound ──► room
     score.py     tempo.py    perform.py      voice.py     vocoder.py   room.py
     words.py     rubato.py
                  timing.py
```

| Stage | What it decides | How |
| --- | --- | --- |
| plan | when each sound starts: the vowel sits on the beat, or as far from it as the rubato takes it; consonants borrow from the vowel before | network, 1.9 million parameters; gives a distribution |
| performance | pitch around the written notes, loudness and breath noise, every 11.6 ms | flow matching, 26 million; every seed is another take |
| voice | the spectrum of a given singer making a given sound at that pitch and level | flow matching, 62 million |
| sound | the waveform | PC-NSF-HiFiGAN by OpenVPI, with the pitch given to it |

Vibrato, scoops, closures and breaths are learnt, not written as rules. A few rules choose and correct (`sing.py`): of
several takes of a phrase the cleanest is kept, slow drift inside a held note is limited, a d or g hums where the
language wants it although the recorded singers leave that out, no vowel is swallowed beside a consonant, and breaths
are as loud as in the recordings. With `--tries`, a consonant that is hard to hear, a vowel unlike the same one in the
other renderings, or one that breaks off for a moment, is sung again into what is there.

## How close it is

These are measurements. How human it sounds, only ears can tell, and so far only the owner of this project has listened
to this version, knowing that it is synthetic: almost perfect, apart from single sounds in the Handel; the Fauré one
could take for a recording, of a singer whose technique and diction are not perfect.

**Is it told from a singer?** A network sees 294 pairs of a recording and what the voice makes of the same sounds, pitch
and loudness, and is then asked about 146 other pairs (`vox.critic`). It picks the recording out of 64 in 100, where
guessing gives 50. For a word or two sung anew in the middle of a recording it is 58, for the first version of this
voice 88, all give or take 4.

**Are the words there?** `vox.diction` ranks every sound of a song among the same sound of the recorded singers. 50 is
as plain as the middle one of them. The ranks flatter a little: the same ear chose the clearest of six renderings and
had weak consonants sung again.

| | all sounds | vowels | consonants |
| --- | --- | --- | --- |
| Handel, soprano | 51 | 42 | 56 |
| Fauré, tenor | 48 | 40 | 53 |
| madrigal, five voices | 52 to 57 | 39 to 46 | 59 to 64 |
| Latin phrase, bass | 59 | 44 | 67 |
| round in Chinese, English, Spanish | 67, 60, 55 | 57, 53, 58 | 73, 63, 53 |
| round in French, Italian, German, Russian | 53, 53, 53, 43 | 39, 46, 51, 34 | 63, 57, 54, 47 |

Two sounds in a hundred at most are weaker than nine in ten of the recorded ones.

**Does it move like a singer?** Inside held notes, in pieces of ten seconds, the middle one and the middle half, against
the same singers in their own recordings:

| | Handel | its soprano | Fauré | its tenor | Latin | its bass |
| --- | --- | --- | --- | --- | --- | --- |
| pitch, semitones | 0.37 (0.32–0.41) | 0.30 (0.23–0.36) | 0.29 (0.22–0.34) | 0.13 (0.08–0.24) | 0.31 (0.23–0.35) | 0.24 (0.16–0.29) |
| vibrato, semitones either side | 0.50 (0.41–0.57) | 0.38 (0.24–0.45) | 0.40 (0.30–0.47) | 0.17 (0.07–0.34) | 0.38 (0.29–0.48) | 0.28 (0.20–0.36) |
| vibrato, turns a second | 5.3 | 5.5 | 4.9 | 4.8 | 5.3 | 5.2 |
| loudness, dB | 1.0 (0.8–1.2) | 1.1 (0.9–1.5) | 0.8 (0.6–1.0) | 0.9 (0.7–1.2) | 0.6 (0.5–0.7) | 1.0 (0.7–1.2) |
| colour from one frame to the next, dB | 3.2 (2.7–3.5) | 2.5 (1.9–2.9) | 2.5 (1.9–2.9) | 1.6 (1.2–2.2) | 2.1 (1.7–2.3) | 1.9 (1.5–2.1) |

## Where it is weak

- **Expression** comes from the notes, the marks in the score and habit. The voice does not know what the words mean.
- **Russian**, of which there is one singer, and any words outside a singer's range.
- **Borrowed voices** are similar voices, not the same person's. Four choir singers who are in none of the training sets
  were copied from sixteen seconds each. A program from outside that tells singers apart
  ([Torres and others, 2023](https://github.com/SonyCSLParis/ssl-singer-identity)) finds two songs of one singer 0.98
  alike, two singers with the same kind of voice 0.88, any two 0.72; the copies are 0.84 to 0.92 like their singers. In
  the phrase of seven seconds that both sang, the copies' vibrato is narrower every time: 0.09 to 0.19 semitones either
  side, the singers' 0.18 to 0.28. Learning two of them from half an hour each brought the vowels nearer in colour, 5 to
  6 dB from the singers' own instead of 6 and 8, but by that program hardly the voice: 0.91 instead of 0.90 on average.
- **Recordings** have to be of one voice alone. Out of an orchestra it must first be separated with another program.
- **The last step** is a published vocoder, used as it is. Recordings that only went through it are told from the
  originals at least as often as the whole voice is.

## Improve it

[IDEAS.md](IDEAS.md) lists work that would be useful and that nobody is doing. Pull requests are welcome, from people
and from agents. [AGENTS.md](AGENTS.md) says how to check a change and where the traps are, [TRAINING.md](TRAINING.md)
has the data and the commands behind the models.

## Terms

The code is under the [MIT licence](LICENSE). The models and the sound samples are
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like most of the recordings behind them: name the
sources, no commercial use, the same terms for what you make from them. The scores have terms of their own.
[MODELS.md](MODELS.md) lists all of it.

Do not use this to imitate a person who has not agreed to it, and say that the singing is synthetic when you publish it.
