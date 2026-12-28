# A film with the score

![Six staves of Sumer is icumen in; the notes that sound are red](sumer.png)

`film.py` lets a score roll to its sound. What sounds is red, what has been sung is pale. The widths of the score follow
the clock of the singers, so that a note is always at about the same place when it sounds: in this piece within its own
width.

```sh
uv run --script film/film.py whole songs/sumer sumer.mp4      # title and piece, 1920 x 1080, 60 pictures a second
uv run --script film/film.py verify sumer.mp4                 # does every note light up when it sounds?
```

[uv](https://docs.astral.sh/uv/) fetches the packages, apart from those of the voice: Verovio engraves, Skia draws. Also
needed is ffmpeg, and on a Linux without a desktop two libraries (`apt install ffmpeg libegl1 libgl1`). A graphics card
is not: 84 seconds took 21 with four processes on a Ryzen 9 7900X. Made and tested on Linux. macOS has not been tried,
and Windows has no `fork`, which the film needs.

## What it takes

**A folder**, as `vox.stage` leaves it: `score.musicxml`, `mix.wav`, `mix.clock.json` and `piece.json`, of which it
shows `title`, `by`, `from`, `voice`, `language` and `about`.

**Or a score and a sound**, for example from `vox.render`, which puts `out.clock.json` beside `out.wav`:

```sh
python -m vox.render song.musicxml out.wav --lang de
uv run --script film/film.py whole song.musicxml song.mp4 --sound out.wav
```

The clock says when everything comes. With one written by hand or by another program any recording will do:

```json
{"clock": [[0, 0.8], [1, 1.63], [2, 2.45], [2, 2.9]], "sung": {"Voice": [[0, 0.79, 1.6], [1, 1.66, 2.4]]}}
```

`clock` has quarter notes from the beginning of the score, and the second of each; the same quarter twice is a pause.
`sung` is only for parts that do not go with it: the quarter of every note, when it begins, when it ends.

## Everything else

```sh
uv run --script film/film.py strip PIECE sheet.png            # the whole line of music, to proof-read; needs no sound
uv run --script film/film.py still PIECE 45 picture.png       # one picture, at this second
uv run --script film/film.py excerpt PIECE 20 40 part.mp4     # these seconds
uv run --script film/film.py whole ORDER.json film.mp4        # several pieces, with a list, chapters and sources
```

`--height 2160 --fps 30` and the like set size and speed; `--help` says what ORDER.json holds. In all parts of the score
the bars have to be equally long. Repeats are not unrolled. More than ten staves become too small to read. The letters
are Edwin's; for those it lacks, such as Chinese, fontconfig looks for a font of the computer.
