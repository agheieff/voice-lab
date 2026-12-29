# Learning on a rented TPU

`vox.train_voice` teaches the voice on a graphics card, `vox.train_tpu` on a TPU: about ten times as fast as on a Radeon
RX 9060 XT, and the files are the same, so either goes on where the other stopped. What the voice learns from is made by
the same code in both. The network, its loss and its optimiser stand a second time in `vox/tpu.py`, in JAX;
`tests/test_tpu.py` holds them against the ones in PyTorch. Taught the same lessons from the same weights for 10,000
steps, both came to the same: in the mean over the log 0.2238 on the card and 0.2230 on the TPU for the way to the
picture, 0.2971 and 0.2967 for the first guess, 0.0950 and 0.0964 for the reader's verdict; in 78 minutes and in 9.

You need the [Colab client](https://pypi.org/project/google-colab-cli/) (`uv tool install google-colab-cli`) with a paid
account, and here the packed sets without their sound (`data/sets/*/*.bin` and `clips.json`, by `vox.pack`),
`data/models/voice2.pt` from `python -m vox.fetch`, and `reader.pt`, which is not among the files to download:
`python -m vox.reader it de fr es en ru ja ko zh vs m4` makes it on a graphics card in 10 minutes. For `--cards cards`
also `cards.npz`, by `python -m vox.hue` with the same sets.

```sh
colab/tpu.sh up tpu V6E1                # a machine; it then fetches the recordings and makes the sound of the sets
colab/tpu.sh log tpu setup              # "ready" after an hour and a half
colab/tpu.sh train tpu mine --sets it de fr es en ru ja ko zh vs m4 --steps 100000 --start voice2 --reader 0.1 --lr 2e-4
colab/tpu.sh home tpu mine &            # its files into data/models, every quarter of an hour
colab/tpu.sh log tpu mine
colab/tpu.sh stop tpu mine              # it writes its file and ends
colab/tpu.sh train tpu mine --resume --sets ...   # goes on after an end, with the same options
colab/tpu.sh down tpu                   # it costs until then, whether it works or not
```

- **The sound need not travel.** From the labels and the published recordings `python -m vox.waves` makes it again, byte
  for byte, and compares it with what `vox.pack` had made here. What takes so long is that Hugging Face gives one
  address 3000 files in five minutes. With a fast line `colab/tpu.sh waves tpu` sends it instead: 37 GB.
- **Colab can take the machine away at any time.** So files are written every ten minutes and fetched every fifteen.
  Shells need a paid account with units left. While a training runs that a shell started, `watch.py` runs beside it as a
  cell and prints load and memory; without a running cell Colab takes the machine for idle. Machine and cell cost until
  `down`.
- **Going on.** `--resume` needs both `mine.pt` and `mine.train.pt` and the options of before; only the shape of the
  voice is read from its file. `START="mine mine.train" colab/tpu.sh up tpu V6E1` takes the two along to a new machine,
  and `python -m vox.train_voice mine --resume --sets ...` goes on with them here.
- **The feed.** 42 processes prepare batches, one every 39 ms, about as fast as the TPU takes them with the small voice;
  half as many processes are as good, for a second thread on a core adds nothing here. The training prints how long a
  step waited for them.
- Keys, connections and logs are in `~/.local/state/voice-lab`, or where `$VOX_COLAB` points.

Milliseconds a step on a v6e-1, with a batch that lies there ready, and what it needs of the 32 GB of memory:

| rows | 62 M, reader | 62 M | 197 M, reader | 197 M |
|---|---|---|---|---|
| 20 | 38 (5 GB) | 27 (4 GB) | 76 (10 GB) | 65 (8 GB) |
| 32 | 64 (8 GB) | 44 (6 GB) | 116 (14 GB) | 96 (12 GB) |
| 64 | 133 (15 GB) | 89 (11 GB) | 232 (28 GB) | 188 (24 GB) |

62 M is the voice as it is, 512 wide with 4 + 10 blocks; 197 M is `--dim 768 --heads 12 --enc 6 --dec 14`. In a real
training with 20 rows and the reader, feed included, the first takes 41 to 48 ms and the second 76, so 200,000 steps 4
hours and 20 minutes; the graphics card named above takes 460 for the first.

## Singers taken out of an orchestra

`python -m vox.apart mix DIR ...` makes mixtures here, and `separate.py` takes the singers out of them there: it needs a
graphics card and `pip install audio-separator`, and no other file of this repository. It takes `mix-NN.flac` as they
arrive and writes `voice-NN.flac`; the file `DIR/last` tells it that no more will come. Then, here again,
`python -m vox.apart pack DIR`. A Radeon RX 9060 XT does four hours of sound in one.
