# Voice lab

A singing voice learnt from recorded singers. It takes a score with words and sings it: Italian, Latin, French,
German, Spanish, English and Russian from ordinary spelling, Japanese, Korean and Chinese from sounds written out.

**[Listen](https://agheieff.github.io/voice-lab/)**: Fauré, a five-part madrigal by Monteverdi, Handel, a round in
seven languages, one phrase in ten voices.

No recording is played back. Three networks decide when each sound comes, how pitch and loudness move, and what the
voice sounds like; a fourth, published by [OpenVPI](https://github.com/openvpi/vocoders), turns that into a waveform.
Timbre, pronunciation and way of singing are chosen separately. The trained models, the training code and the
measuring tools are all here.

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
python -m vox.render songs/apres-un-reve.musicxml out.wav --lang fr --singer FR-Tenor-1 --transpose -10
```

With a graphics card on Linux, install with `uv sync` (NVIDIA, 3 GB) or `uv sync --extra rocm` (AMD, 6 GB) instead, and
add `--device cuda` to the last command, for AMD too. This song, 2¾ minutes long, then takes about 1¼ minutes on a
Radeon RX 9060 XT. A processor with twelve fast cores needs about four times the length of the music, and with
`--steps 8 --takes 2` about twice. By the measurements 8 steps are as good as 48; fewer takes leave more slips.

Made and tested on Linux, on that card and on a processor. NVIDIA cards, macOS and Windows should work but have not
been tried.

## Your own music

Export a MusicXML file, plain or compressed, that has the words as lyrics (MuseScore: File, Export):

```sh
python -m vox.render song.musicxml out.wav --lang de --part Soprano --singer DE-Soprano-1
```

| Option | |
| --- | --- |
| `--list` | the singers, and the range each one is at home in; outside it the words blur |
| `--lang` | `it la fr de es en ru`; for `ja ko zh` write the sounds as lyrics, in brackets: `[k a]` |
| `--part` | its name; without it, the first part that has words |
| `--singer` | one singer or a mix: `DE-Tenor-1:1 IT-Bass-2:2` |
| `--accent` | whose pronunciation, for a language the singer never sang |
| `--manner` | whose way of singing |
| `--pop`, `--tech 0` | plain instead of classical; no vibrato |
| `--vibrato`, `--body` | in semitones: vibrato either side of the note, size of the singer (negative is larger) |
| `--transpose`, `--tempo` | semitones; quarter notes a minute |
| `--takes`, `--tries` | how many performances and renderings to choose the best from |
| `--seed` | another performance |

Rests and breath marks are breaths. Where they are too far apart, more are added, after punctuation if possible. Only
the first voice of a part is read, and repeats are not unrolled.

Sounds in brackets work in every language, for whole words: `[k o r]`. Their symbols are in `vox/phones.py`. MuseScore
puts a space inside a lyric with Ctrl+Space, on a Mac Opt+Space.

In Python:

```python
from vox import score, sing
from vox.audio import SR, save

line = [dict(q=0, dur=2, midi=50, lyric="Do", join=True), dict(q=2, dur=1, midi=53, lyric="na"),
        dict(q=3, dur=2, midi=57, lyric="no", join=True), dict(q=5, dur=1, midi=55, lyric="bis"),
        dict(q=6, dur=1, midi=53, lyric="pa", join=True), dict(q=7, dur=1, midi=52), dict(q=8, dur=1, midi=50),
        dict(q=9, dur=3, midi=49, lyric="cem")]
song = score.build(line, "la", score.Clock([(0, 72)]))

singer = sing.Singer("voice1", "perf1", "time1")        # device="cuda" for a graphics card
sound, plan = singer.sing(song, sing.Style(voice={"IT-Bass-1": 1}, vibrato=0.5, seed=3))
save("out.wav", sound, SR)
```

`plan` says for every frame what was meant: sound, word, note, pitch, loudness, breath noise.

The pieces of the listening page are in `songs/`. This makes them again:

```sh
python -m songs.show out apres cruda cara jacques dona --steps 16 --takes 16 --tries 3 --device cuda
python -m songs.tour out --steps 16 --device cuda
```

Piano and strings are not included; without them the voice sings alone. MuseScore 4 plays them if it has the MuseSounds
instruments: `python -m songs.apres out`, `python -m songs.cara out`, before `songs.show`.

## How it works

```
score + words ──► plan ──► performance ──► mel picture ──► sound ──► room
     score.py     sing.py     perform.py      voice.py     vocoder.py   room.py
     words.py     timing.py
```

| Stage | What it decides | How |
| --- | --- | --- |
| plan | when each sound starts: the vowel sits on the beat, consonants borrow from the vowel before | network, 1.9 million parameters; gives a distribution |
| performance | pitch around the written notes, loudness and breath noise, every 11.6 ms | flow matching, 26 million; every seed is another take |
| voice | the spectrum of a given singer making a given sound at that pitch and level | flow matching, 62 million |
| sound | the waveform | PC-NSF-HiFiGAN by OpenVPI, with the pitch given to it |

Vibrato, scoops, closures and breaths are learnt, not written as rules. A few rules choose and correct (`sing.py`): of
several takes of a phrase the cleanest is kept, slow drift inside a held note is limited, and what the networks still
get wrong at the edges of phrases is set to fixed curves, most of them measured on three of the singers.

## How close it is

Movement inside held notes: eight performances of the test phrase, their middle and extremes, against the middle 80 % of
18 classical singers of VocalSet. The voice moves like the calmer ones.

| | this voice | singers |
| --- | --- | --- |
| pitch, semitones | 0.43 (0.35–0.50) | 0.39–0.67 |
| vibrato, semitones either side | 0.62 (0.49–0.70) | 0.53–0.95 |
| vibrato, turns a second | 5.3 (5.2–5.4) | 5.0–6.0 |
| loudness, dB | 0.79 (0.68–0.87) | 0.69–1.19 |
| colour from one frame to the next, dB | 2.5 (2.1–2.7) | 2.6–4.7 |

The voice was given the sounds, timing, pitch and loudness of twenty recordings kept out of its training, and made the
rest itself. A recogniser trained on the same singers gives the right sound about the same probability there as in the
recordings sent through the same vocoder: vowels .61 against .60, voiced consonants .48 and .45, voiceless .52 and .47.

In a whole song all of it comes from the networks, and the words get harder. Share of the sounds that are clear to this
recogniser (it gives them at least 0.7 of what the same sound gets in recordings on average), in the pieces of the
listening page and in recordings kept out of the training:

| | zh | it | es | fr | de | en | ru |
| --- | --- | --- | --- | --- | --- | --- | --- |
| round | 98 % | 96 % | 94 % | 88 % | 78 % | 76 % | 73 % |
| recordings | 96 % | 93 % | 83 % | 73 % | 75 % | 83 % | 54 % |

Handel 90 %, Fauré 81 %, the madrigal's voices 95 to 98 %. These flatter the voice, because the same recogniser chose
the clearest of three renderings. They say nothing about how human it sounds; that takes ears.

## Where it is weak

- **The edges of phrases.** In Italian and Latin the first p after a breath is recognised half of the time (in
  recordings 96 %), the last n before one 56 % (96), the last r 75 % (100). Inside a phrase they are as in recordings.
- **Words** in English, Russian and German, on a soprano's high open e, and anywhere outside a singer's range.
- **Expression** comes from the marks in the score and from habit. The voice does not know what the words mean.
- **The last step** is a published vocoder, used as it is.
- **New singers** cannot be added without training.

## Improve it

[AGENTS.md](AGENTS.md) is for whoever goes on from here, person or agent: how to check a change, the traps, and where to
start. [TRAINING.md](TRAINING.md) has the data and the commands behind the models.

## Terms

The code is under the [MIT licence](LICENSE). The models and the sound samples are
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like most of the recordings behind them: name the
sources, no commercial use, the same terms for what you make from them. The scores have terms of their own.
[MODELS.md](MODELS.md) lists all of it.

Do not use this to imitate a person who has not agreed to it, and say that the singing is synthetic when you publish it.
