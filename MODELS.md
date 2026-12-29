# Models, sources and terms

## The models

They are files of the release [s02](https://github.com/agheieff/voice-lab/releases/tag/s02), 0.4 GB;
`python -m vox.fetch` gets them and compares their checksums. All were trained here, on 27 and 28 December 2026,
`voice2` beginning with the first voice of 26 December, the others from nothing.

| File | What it is | Parameters | Learnt from |
| --- | --- | --- | --- |
| `voice2.pt` | what a singer's sound looks like: mel pictures by flow matching | 62.1 M | GTSinger, VocalSet and M4Singer, 118 hours, 58 of the 60 singers |
| `perf2.pt` | how singers move: pitch, loudness and breath noise by flow matching | 25.6 M | GTSinger and M4Singer, 110 hours, 40 singers |
| `time2.pt` | how long consonants, closures and breaths take | 1.9 M | GTSinger |
| `ear.pt` | hears which sound is sung; it placed the labels, reads the examples of `--like` and `vox.mend`, and chooses the clearest rendering | 10.8 M | all of them |
| `plain.json` | how plainly the ear hears every sound in the recordings | | |
| `voice2.train.pt` | the state from which the training of `voice2` can go on, 0.8 GB; not needed to sing, `python -m vox.fetch resume` gets it | | |

The first models, `voice1.pt` and its companions, stay in the release
[s01](https://github.com/agheieff/voice-lab/releases/tag/s01), for the code of that version. Two of them still serve
training: `aligner.pt` to find the sounds of VocalSet, `voice1.pt` as the beginning of `voice2`.
`python -m vox.fetch train` gets those.

A model file holds the weights, the names of the singers as the data sets give them (such as `IT-Bass-1`), and the list
of the clips kept out of the training. `VS-f1` to `VS-f9` and `VS-m1` to `VS-m11` sang mostly exercises for VocalSet and
have no manner of singing in `perf2`; `--manner` borrows another singer's.

Smaller files lie beside the code, in `vox/`. None holds a recording or a single note of anybody:

| File | What it is | Computed from |
| --- | --- | --- |
| `cards.npz` | the colour of each of the 60 singers, an average ([COLOUR.md](COLOUR.md)) | GTSinger, VocalSet, M4Singer, by `python -m vox.hue it de fr es en ru ja ko zh vs m4`, copied from `data/models` |
| `colour.json` | how vowels, breath and hisses are in general | the 40 singers of GTSinger and VocalSet, by `general` of `vox/timbre.py` |
| `trained.json` | what trained women, tenors and basses do with every vowel, by height and loudness, and what changes when they sing heavier ([COLOUR.md](COLOUR.md#a-tone)) | 19 singers of VocalSet and four of GTSinger, by `python -m vox.tone_read` |
| `habits.json` | how notes are sung in general, and by `perf2` | 22 singers of GTSinger and M4Singer, by `vox/general.py` |
| `inventory.json`, `singers.json` | the sounds of every language; the range of 38 singers and how wide their vibrato gets | GTSinger and M4Singer |
| `like_room.npz` | five small networks that read a hall out of a recording | singers of GTSinger and VocalSet, voices made here, and players put together from single notes (sources below), all set into halls by `vox/hall.py` |
| `like_medium.npz` | five that read a disc, a tape, a telephone | singers of GTSinger and VocalSet, two in three with one of 27 orchestral recordings of Musopen under them, all put through media by `vox/wear.py` |
| `tempi/*.json` | how the tempo moves in six recordings, a few dozen numbers for each | the recordings, which are not included |

What `vox.manner`, `vox.colour`, `vox.take` or `vox.like` read from somebody's recording describes that person. Ask
before you pass it on.

[README.md](README.md) says how good they are and where they fail.

## Whose work is in this

| Material | What for | Terms |
| --- | --- | --- |
| [GTSinger](https://github.com/AaronZ345/GTSinger), Yu Zhang and others, 2024, as of February 2025 | training, all models | CC BY-NC-SA 4.0 |
| [VocalSet](https://zenodo.org/records/1442513), Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo, 2018 | training, `voice2` and `ear` | CC BY 4.0 |
| [M4Singer](https://github.com/M4Singer/M4Singer), Lichao Zhang and others, 2022 | training, `voice2`, `perf2` and `ear`; `vox.fetch` gets it from [a copy](https://huggingface.co/datasets/cyjin-yl/m4singerForDiffSingerSVS) | CC BY-NC-SA 4.0 |
| [PC-NSF-HiFiGAN 2025.02](https://openvpi.github.io/vocoders/), OpenVPI Team | the last step, from mel picture to sound | weights CC BY-NC-SA 4.0 |
| [SingingVocoders](https://github.com/openvpi/SingingVocoders), OpenVPI Team | `vox/vocoder.py` is a port of it | [MIT](licenses/SingingVocoders.txt) |
| [RMVPE](https://github.com/Dream-High/RMVPE), Haojie Wei and others, 2023 | the pitch of recordings, also for training and measuring; `vox/rmvpe.py` is a rewriting of it | [Apache 2.0](licenses/RMVPE.txt) |
| [Weights for it](https://github.com/yxlllc/RMVPE/releases/tag/230917), yxlllc | the same | none stated |
| [BS-RoFormer, epoch 317](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models), weights by viperx | takes singers out of an orchestra; `colab/separate.py` fetches it and runs it with [audio-separator](https://github.com/karaokenerds/python-audio-separator) (MIT). What it left of 48 mixtures with singers of GTSinger and VocalSet is imitated by numbers in `vox/wear.py` | none stated |
| [MFA dictionaries](https://github.com/MontrealCorpusTools/mfa-models), Montreal Corpus Tools | French, German, English, Spanish and Russian words | CC BY 4.0 |
| [SingMOS-Pro](https://github.com/South-Twilight/SingMOS), Yuxun Tang and others, 2025 | `vox.judge`; not needed to sing | MIT |
| [Choral Singing Dataset](https://zenodo.org/records/2649950), version 5, Helena Cuesta, Emilia Gómez, Agustín Martorell and Felipe Loáiciga, 2019 | four strangers for the table of [COLOUR.md](COLOUR.md#how-near); no model learnt from it, none of it is included | CC BY-NC 4.0 |
| [OpenSinger](https://github.com/Multi-Singer/Multi-Singer.github.io), Rongjie Huang and others, 2021 | twelve strangers for the table [after a recording](COLOUR.md#after-a-recording); no published model learnt from it, none of it is included | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) |
| [VCTK 0.92](https://datashare.ed.ac.uk/handle/10283/3443), Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, 2019, [EARS](https://github.com/facebookresearch/ears_dataset), Julius Richter and others, 2024, and [AISHELL-3](https://www.openslr.org/93/), Yao Shi and others, 2020 | ten speakers for the same section; no published model learnt from them, none of them is included | CC BY 4.0; CC BY-NC 4.0; Apache 2.0 |
| [Schubert Winterreise Dataset 2.1](https://zenodo.org/records/10839767), Christof Weiß and others, 2024 | when the beats come, for the two `vox/tempi/winterreise-*.json`, and the notes of nine singers, for the German numbers of [DECLAIM.md](DECLAIM.md); none of it is included | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| [MazurkaBL](https://github.com/katkost/MazurkaBL), Katerina Kosta, Oscar F. Bandtlow and Elaine Chew, 2018 | when the beats come in mazurkas by 17 pianists, only for the comparison in [TEMPO.md](TEMPO.md#how-good-it-is); none of it is included | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| [ssl-singer-identity](https://github.com/SonyCSLParis/ssl-singer-identity), Bernardo Torres and others, 2023, and [WeSpeaker](https://github.com/wenet-e2e/wespeaker), Hongji Wang and others, 2023 | say who sings, for the table of [COLOUR.md](COLOUR.md#how-near); none of it is included | MIT; Apache 2.0 |
| [Orchestral recordings](https://archive.org/details/musopen-lossless-dvd-flac), Musopen, 2012 | under the singers from whom `like_medium.npz` was learnt; none of it is included | [Public Domain Mark 1.0](https://creativecommons.org/publicdomain/mark/1.0/) |
| [Single notes](https://doi.org/10.14279/depositonce-5861.2) of historical instruments, TU Berlin and RWTH Aachen, Stefan Weinzierl, Michael Vorländer and others, 2017 | the players from whom `like_room.npz` was learnt; none of it is included | CC BY-NC-SA 4.0 |
| Also [VCSL](https://github.com/sgossner/VCSL), Versilian Studios: harpsichord | the same | CC0 |
| [Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html), Lawrence Fritts: guitar | the same | free for any use, says the site |
| [The bitKlavier Grand](https://bitklavier.com/the-bitklavier-grand/), Dan Trueman, Andrés Villalta and others, Princeton University, 2021 | the same | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [*Après un rêve*](https://musescore.com/user/27638568/scores/6810863), OpenScore Lieder Corpus, transcribed by ashmoggs | `songs/apres/score.musicxml`, unchanged | CC0 |
| [*Cara sposa*](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1308), typeset by Björn Sothmann for Mutopia | `songs/cara/score.musicxml`: the first part of the aria, converted; the double basses have a line of their own, and the bowing is ours | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| *Cruda Amarilli* (1605), `madrigal.5.1` of the [music21](https://github.com/cuthbertLab/music21) corpus, after the edition Ut Orpheus ODH 19A | only the pitches and lengths, in `songs/cruda/score.musicxml`; the words are laid under them anew, and notes held over a bar are tied again | the file states none; the corpus warns of possible limits on commercial use |
| *Sumer is icumen in*, London, British Library, Harley 978, f. 11v | `songs/sumer/score.musicxml`, transcribed here | CC0 |
| [Edwin](https://github.com/MuseScoreFonts/Edwin) 0.54, MuseScore BVBA, after C059 by URW++ | the letters of the film, in `film/fonts/`, unchanged | [SIL OFL 1.1](licenses/Edwin.txt) |

Recordings, vocoder, dictionaries and weights by others are not in this repository; `vox.fetch` gets them from their
publishers. Piano and strings on the [listening page](https://agheieff.github.io/voice-lab/) were played by MuseSounds
in MuseScore 4. The film's score is engraved by [Verovio](https://www.verovio.org) (LGPL 3.0) with its font Bravura (SIL
OFL 1.1); neither is included, uv fetches them. `vox/muon.py` follows the optimiser
[Muon](https://github.com/KellerJordan/Muon) by Keller Jordan and others.

## Terms

- **Code: MIT**, see [LICENSE](LICENSE). `vox/rmvpe.py` follows code under the Apache 2.0 licence, `vox/vocoder.py` code
  under the MIT licence of its own authors. Both texts are in [licenses](licenses), with that of the font in
  `film/fonts/`.
- **Models and sound samples, and what was computed from the sets beside the code** (`cards.npz`, `colour.json`,
  `trained.json`, `habits.json`, `inventory.json`, `singers.json`, `like_room.npz`, `like_medium.npz`): **[CC BY-NC-SA
  4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).** Name this repository, GTSinger, M4Singer, VocalSet and
  OpenVPI; no commercial use; pass on what you make from them under the same terms. For a commercial version, train on
  other recordings and use another vocoder.
- **`tempi/*.json`** are our own measurements and go with the code, under MIT. The two `winterreise-*.json` were read
  from the beats of the Schubert Winterreise Dataset (CC BY 3.0): name it, too.
- **Scores:** as in the table, for the files. The music and the words themselves are in the public domain, and the
  singing uses nothing else of them.

## Whose voices these are

The singers of GTSinger agreed to have their performances made open for academic research. GTSinger adds:

> Any organization or individual is prohibited from using any technology mentioned in this paper to generate someone's
> singing without his/her consent, including but not limited to government leaders, political figures, and celebrities.

So do not use these models, or train new ones, to imitate a person who has not agreed. Do not let it look as if one of
the recorded singers, or anybody else, had sung what the computer made: when you publish it, say that it is synthetic.

## To cite

```bibtex
@inproceedings{zhang2024gtsinger,
  title     = {GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks},
  author    = {Zhang, Yu and Pan, Changhao and Guo, Wenxiang and Li, Ruiqi and Zhu, Zhiyuan and Wang, Jialei and Xu, Wenhao
               and Lu, Jingyu and Hong, Zhiqing and Wang, Chuxin and Zhang, LiChao and He, Jinzheng and Jiang, Ziyue
               and Chen, Yuxin and Yang, Chen and Zhou, Jiecheng and Cheng, Xinyu and Zhao, Zhou},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}

@inproceedings{zhang2022m4singer,
  title     = {M4Singer: A Multi-Style, Multi-Singer and Musical Score Provided Mandarin Singing Corpus},
  author    = {Zhang, Lichao and Li, Ruiqi and Wang, Shoutong and Deng, Liqun and Liu, Jinglin and Ren, Yi and
               He, Jinzheng and Huang, Rongjie and Zhu, Jieming and Chen, Xiao and Zhao, Zhou},
  booktitle = {Thirty-sixth Conference on Neural Information Processing Systems, Datasets and Benchmarks Track},
  year      = {2022}
}

@inproceedings{wilkins2018vocalset,
  title     = {VocalSet: A Singing Voice Dataset},
  author    = {Wilkins, Julia and Seetharaman, Prem and Wahl, Alison and Pardo, Bryan},
  booktitle = {Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR)},
  year      = {2018}
}
```
