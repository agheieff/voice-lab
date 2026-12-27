# How the models were trained

Done in one day on a desktop computer: Radeon RX 9060 XT, Ryzen 9 7900X, 64 GB of memory. The times below are from
there. The voice needs 4.4 GB on the card at batch 24. Packing the Chinese recordings needs about 8 GB of memory, the
whole about 80 GB of disk.

On AMD cards set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, or PyTorch does without its fast attention;
`MIOPEN_LOG_LEVEL=1` silences a flood of harmless messages. Singing works without either.

## The recordings

| Set | From | Clips | Hours | Singers |
| --- | --- | --- | --- | --- |
| `it` | GTSinger, Italian | 1842 | 6.7 | 3 |
| `de` | German | 3407 | 9.1 | 2 |
| `fr` | French | 2547 | 8.6 | 2 |
| `es` | Spanish | 2877 | 7.9 | 2 |
| `en` | English | 4827 | 13.1 | 3 |
| `ru` | Russian | 1690 | 4.3 | 1 |
| `ja` | Japanese | 2000 | 6.5 | 2 |
| `ko` | Korean | 2295 | 8.3 | 3 |
| `zh` | Chinese | 7139 | 16.6 | 2 |
| `vs` | VocalSet: exercises and three songs | 2988 | 7.3 | 20 |

## The commands

Training writes to `data/models`. The names `voice2`, `perf2`, `time2` keep the published models; the aligner is always
`aligner.pt`, so keep a copy of that one, and delete `diction.json`, which belongs to it.

```sh
python -m vox.fetch gtsinger                 # 42 GB, 43 minutes
python -m vox.fetch vocalset
python -m vox.fetch tracker

for x in "Italian it" "German de" "French fr" "Spanish es" "English en" "Russian ru" "Japanese ja" "Korean ko" \
         "Chinese zh" "vocalset vs"; do python -m vox.pack $x; done      # minutes each; 27 GB

S="it de fr es en ru ja ko zh"
python -m vox.align train $S                 # 10 minutes: what each sound looks like
python -m vox.align more $S                  # 4 minutes
python -m vox.align fix it de fr             # repairs placeholder and contradicted labels
python -m vox.align more $S                  # 4 minutes, on better labels
python -m vox.pack relabel it de fr          # the source labels again, for an aligner that is better now
python -m vox.align fix $S
python -m vox.align vocalset vs              # finds the sounds where only the text is known

python -m vox.timing time2 $S                            # 53 minutes on the processor
python -m vox.perform perf2 --sets $S --steps 16000      # 27 minutes
python -m vox.train_voice voice2 --hours 5 --sets $S vs  # 5 hours, 75,855 steps
```

These are bash commands. Then `python -m vox.check voice2 --n 20 --steps 16 --device cuda` compares held-out clips with
the recordings, `python -m vox.check_perform perf2` the movement of pitch and loudness.

To go on with the published voice instead of beginning anew:

```sh
python -m vox.fetch resume                   # 0.8 GB
python -m vox.train_voice voice1 --resume --hours 8 --sets $S vs
```

`--hours` counts from the beginning, so 8 means three more. The learning rate follows a cosine over the whole time and
goes up again when the time is extended. This overwrites `voice1.pt`.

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
- If only the text is known, `align.vocalset` shows how the starts can be found.
- The singers are numbered over all sets in training, so a new one means training again. A singer is only one vector
  (`ctx.singer` in `voice.py` and `perform.py`); learning that vector alone, with the rest held fixed, has not been
  tried.

Only with the singer's consent.
