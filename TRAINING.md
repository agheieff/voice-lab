# How the models were trained

Done in two days on a desktop computer: Radeon RX 9060 XT, Ryzen 9 7900X, 64 GB of memory. The times below are from
there. The voice needs 5.2 GB on the card at batch 20. Packing the Chinese recordings needs about 8 GB of memory, the
whole about 95 GB of disk.

On AMD cards PyTorch uses its fast attention only if `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` is set. `vox/__init__.py`
does that: a step of the voice takes 0.30 s with it and 0.44 s without. `torch.compile` keeps what it made on the disk
and does not note that setting, so a version made without it goes on being used after it is set; hence the mark
`TORCH_COMPILE_CACHE_KEY_TAG` beside it.

## The recordings

| Set | From | Clips | Hours | Singers |
| --- | --- | --- | --- | --- |
| `it` | GTSinger, Italian | 1842 | 6.7 | 3 |
| `de` | German | 3407 | 9.1 | 2 |
| `fr` | French | 2547 | 8.6 | 2 |
| `es` | Spanish | 2877 | 7.9 | 2 |
| `en` | English | 4827 | 13.1 | 3 |
| `ru` | Russian | 1690 | 4.3 | 1 |
| `ja` | Japanese | 2000 | 6.4 | 2 |
| `ko` | Korean | 2295 | 8.3 | 3 |
| `zh` | Chinese | 7139 | 16.6 | 2 |
| `vs` | VocalSet: exercises and three songs | 2988 | 7.3 | 20 |
| `m4` | M4Singer: Mandarin pop | 20798 | 29.5 | 20 |

A second of `m4` is drawn less than half as often as one of the others: it is here for the number of its voices, so
that an unknown one is less of a surprise. Two of its singers, `M4-Soprano-1` and `M4-Tenor-4`, are left out; on them
it is measured how well a voice is copied that the model has never met.

## The commands

Training writes to `data/models`.

```sh
python -m vox.fetch
python -m vox.fetch train                    # of the first version: aligner.pt for VocalSet, voice1.pt to start from
python -m vox.fetch gtsinger                 # 42 GB, 43 minutes
python -m vox.fetch vocalset
python -m vox.fetch m4singer                 # 11 GB, 40 minutes
python -m vox.fetch tracker

for x in "Italian it" "German de" "French fr" "Spanish es" "English en" "Russian ru" "Japanese ja" "Korean ko" \
         "Chinese zh" "vocalset vs" "m4singer m4"; do python -m vox.pack $x; done    # minutes each, the last 26; 36 GB
python -m vox.align vocalset vs              # finds the sounds where only the text is known

S="it de fr es en ru ja ko zh"
python -m vox.ear guess $S vs m4             # 10 minutes: where stops let go and singers breathe
python -m vox.ear learn $S vs --steps 5000                     # 27 minutes
python -m vox.ear lay $S vs m4                                 # 45 minutes
python -m vox.ear learn $S vs m4 --more --steps 6000 --lr 6e-4 # 32 minutes
python -m vox.ear lay $S vs m4                                 # 45 minutes
python -m vox.ear write $S vs m4                               # 1 minute
python -m vox.ear learn $S vs m4 --more --steps 4000 --lr 3e-4 # 10 minutes: only for reading other people's recordings

python -m vox.timing time2 $S                                  # 4 minutes
python -m vox.perform perf2 --sets $S m4 --steps 24000         # 59 minutes
python -m vox.train_voice voice2 --start voice1 --hours 9.4 --lr 2.5e-4 --sets $S vs m4 \
    --keep M4-Soprano-1 M4-Tenor-4                             # 105,000 steps
```

These are bash commands. The published models began with labels that an earlier recogniser had repaired (`vox.align`),
and `voice2` with the weights of `voice1`; from the packed labels and from nothing it should go as well, but that has
not been tried. Then `python -m vox.check voice2 --n 20 --device cuda` compares held-out clips with the recordings,
`python -m vox.check_perform perf2` the movement of pitch and loudness. In every lesson of the
ear a third of the rows now sounds like an old disc from which somebody has taken the noise and the orchestra
(`spoil.age`); when the published labels were made, that was not so yet. The third lesson brought it from 53 to 68 % of
the time right on such recordings, and from 83.0 to 83.4 % on clean ones.

`--resume` goes on with a training that was stopped; `--hours` counts from its beginning.

### What the labels are

The source labels say when a sound begins, 25 ms wrong on average and up to 300 ms at the beginning of a phrase. A voice
that learns from them learns that a [k] may be anything. `vox.ear` listens again:

- A stop is two sounds, the closure `k|` and the release `k`. The edges between unlike sounds are placed to about
  1.5 ms, by where the spectrum changes most.
- Every sound is marked with how plainly it was heard among all that the same singer made of its kind. This is the
  dial for diction (`clear`).
- What the recording does not confirm is left out with its surroundings, but not what the ear merely took for a
  neighbour: both French singers here sing *un* close to an open *a*, and that is how it should be learnt.
- Singing that the labels do not mention, and vowels that singers add, such as the last one of *belle*, are found.

## Your own recordings

A set is made from a list of clips, one dictionary each:

```python
from vox import pack
from vox.paths import SETS

clips = [dict(id="mine/0001", wav="…/0001.wav", singer="ME-Alto-1", song="a name", lang="it", method="bel canto",
              ph=["SP", "k", "a", "r", "o"], t0=[0.0, 0.41, 0.47, 0.90, 0.95],    # sounds, and where each one starts
              word=[-1, 0, 0, 0, 0], pitch=[0, 60, 60, 62, 62],                   # number of the word; MIDI, 0 in rests
              kind=[1, 2, 2, 2, 2], notedur=[0] * 5,                              # 1 rest, 2 sung
              tech=[0, 16, 16, 16, 16], guess=[0] * 5)]                           # bits of pack.TECH; 1: do not trust
if __name__ == "__main__":  # pack starts processes of its own
    pack.pack(clips, SETS / "mine")
```

- One voice, dry, cut in the rests into clips of a few to fifteen seconds. The last sound lasts to the end of its clip.
- Sounds are the symbols of `vox/phones.py`; `SP` is silence, `AP` a breath. `words.transcribe` finds them from
  spelling.
- `method` is "bel canto" for classical singing, any other word for the rest, "" if it is not known.
- Clips with the same `singer` and `song` are brought to one level together.
- If only the text is known, `example.listen` finds the starts. Then `vox.ear lay` and `write` for the new set.
- The singers are numbered over all sets in training, so a named one means training again. To sing like somebody new
  from a few seconds of a recording needs none: `--like`, see the README.

Only with the singer's consent.
