"""Turn a set of labelled clips into one long timeline of frames.

A set is a folder: wave.i16 (44.1 kHz) plus one array per frame-level fact, and clips.json. Clips
lie end to end, so any window of the timeline is a training example.

    python -m vox.pack Italian it
    python -m vox.pack vocalset vs
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import soxr
import torch

from . import phones, polite
from .audio import FPS, HOP, SR, frames, load, loudness
from .paths import RAW, SETS
from .rmvpe import RATE, Tracker, fill

TARGET = -15.0  # level of a song's loud passages, dB
TECH = ("mix", "falsetto", "breathy", "pharyngeal", "vibrato", "glissando")
FRAME = dict(f0="f4", voiced="u1", loud="f2", noise="f2", ph="u1", ph_prev="u1", ph_next="u1",
             since="u2", until="u2", note="u1", note_prev="u1", note_next="u1", n_since="u2",
             n_until="u2", tech="u1", ok="u1")


def _correct(lang: str, word: str, ph: list[str], dur: list[float]) -> tuple[list[str], list[int]]:
    """Mend transcriptions that follow the spelling and not the sound.

    Returns the phones and, for each, the index of the source phone it starts at. An empty symbol
    marks a word that cannot be trusted.
    """
    at = list(range(len(ph)))
    ph = list(ph)
    if lang == "de" and word.startswith("h") and ph[0] == "ç":
        ph[0] = "h"
    if lang == "de" and "ä" in word and "ö" not in word:
        ph = ["ɛ" if p == "œ" else p for p in ph]
    if lang == "fr" and word == "dans" and ph[1:] == ["a", "n"]:
        return [ph[0], phones._nfc("ɑ̃")], at[:2]
    if lang != "it":
        return ph, at
    i = 0
    while i < len(ph):
        nxt = ph[i + 1] if i + 1 < len(ph) else ""
        if ph[i] == "s" and nxt == "tʃ" and re.search("sc[eièé]", word):
            ph[i] = "ʃ"
            del ph[i + 1], at[i + 1]
        elif ph[i] == "n" and nxt in ("k", "ɡ"):
            ph[i] = "ŋ"
        elif ph[i] in "iu" and i and ph[i - 1] not in VOWELISH and nxt in ("a", "e", "i", "o", "u"
                ) and nxt != ph[i] and dur[at[i]] < 0.13:
            ph[i] = "j" if ph[i] == "i" else "w"
        i += 1
    if "z" in word:  # the spelling says ts or dz where the labels say s
        fric = [i for i, p in enumerate(ph) if p in ("s", "z", "ts")]
        letters = re.findall("zz?|ss?(?!c[eièé])", word)
        if len(fric) == len(letters):
            for i, c in zip(fric, letters):
                ph[i] = "ts" if c[0] == "z" else ph[i]
    if "ʃ" in ph and not re.search("sc[eièé]|sh|ch", word):
        ph[ph.index("ʃ")] = ""
    return ph, at


VOWELISH = {"a", "e", "i", "o", "u", "ɛ", "ɔ", "SP", "AP", "j", "w"}


def gtsinger(language: str) -> list[dict]:
    """Clip records from the processed metadata: times in seconds, phones in shared IPA."""
    out = []
    for x in json.loads((RAW / f"gtsinger/processed/{language}/metadata.json").read_text("utf-8")):
        wav = RAW / "gtsinger/wav" / (x["wav_fn"].removesuffix(".wav") + ".wav")
        if not wav.exists():
            continue
        parts = x["wav_fn"].split("/")
        ends = np.cumsum(x["ph_durs"])
        starts = ends - np.array(x["ph_durs"])
        words = defaultdict(list)
        for i, w in enumerate(x["ph2words"]):
            words[w].append(i)
        placeholder = np.zeros(len(ends), bool)  # words whose phones were split evenly, not aligned
        for idx in words.values():
            d = [x["ph_durs"][i] for i in idx]
            even = np.ptp(d[:-1]) < 0.0015 if len(d) > 2 else len(d) == 2 and abs(d[0] - d[1]) < .0015
            placeholder[idx] = even
        tech = [sum(int(x[f"{t}_tech"][i]) << b for b, t in enumerate(TECH))
                for i in range(len(ends))]
        ph = [phones.from_gtsinger(p) for p in x["ph"]]
        lang = next((p.rsplit("_", 1)[-1] for p in x["ph"] if "_" in p), CODE[language])
        keep, sound = [], []
        for w, idx in words.items():
            text = x["txt"][w].lower() if len(x["txt"]) == len(words) else ""
            q, at = _correct(lang, text, [ph[i] for i in idx], [x["ph_durs"][i] for i in idx])
            keep += [idx[a] for a in at]
            sound += q
            if "" in q:
                placeholder[idx] = True
        bad = [not q for q in sound]
        sound = [q or ph[i] for q, i in zip(sound, keep)]
        ends = np.append(starts[keep][1:], ends[-1])

        def pick(v: list) -> list:
            return [v[i] for i in keep]

        out.append(dict(
            id=x["item_name"], wav=str(wav), singer=x["singer"], song="/".join(parts[1:4]),
            group=parts[4], lang=lang, method=x["singing_method"], ph=sound,
            t0=starts[keep].round(4).tolist(), t1=ends.round(4).tolist(), word=pick(x["ph2words"]),
            pitch=pick(x["ep_pitches"]), kind=pick(x["ep_types"]), notedur=pick(x["ep_notedurs"]),
            tech=pick(tech), guess=placeholder[keep].astype(int).tolist(), txt=x["txt"],
            bad=[int(b) for b in bad]))
    return out


CODE = dict(Italian="it", German="de", French="fr", Spanish="es", English="en", Russian="ru",
            Japanese="ja", Korean="ko", Chinese="zh")


def write_labels(name: str, clips: list[dict]) -> None:
    """Rewrite the label arrays and clips.json of a packed set."""
    out = {k: [] for k in FRAME if k not in ("f0", "voiced", "loud", "noise")}
    for c in clips:
        lab = label_frames(c, c["n"])
        for k, v in out.items():
            v.append(lab[k].astype(FRAME[k]))
    for k, v in out.items():
        np.concatenate(v).tofile(SETS / name / f"{k}.bin")
    (SETS / name / "clips.json").write_text(json.dumps(clips, ensure_ascii=False), "utf-8")


def relabel(name: str) -> None:
    """Read the source labels again without touching the sound."""
    language = next(k for k, v in CODE.items() if v == name)
    new = {c["id"]: c for c in gtsinger(language)}
    clips = [new[o["id"]] | {k: o[k] for k in ("at", "n", "gain", "p95")}
             for o in json.loads((SETS / name / "clips.json").read_text("utf-8"))]
    write_labels(name, clips)
    print(name, len(clips), "relabelled")


# VocalSet: what the singers were asked to sing. Exercises are one vowel each.
_SKIP = {"vocal_fry", "vocal_fr", "lip_trill", "inhaled", "spoken", "trillo"}
_TEXT = {
    "dona": ("la", "d̪ona nobis patʃem patʃem d̪ona nobis patʃem"),
    "caro": ("it", "karo mio bɛn kred̪imi almen sɛntsa d̪i t̪e lanɡuiʃe il kɔr"),
    "row": ("en", "ɹoʊ ɹoʊ ɹoʊ jɔɹ boʊtʰ dʒɛntʰli daʊn ðə stʰɹim mɛɹəli mɛɹəli mɛɹəli mɛɹəli "
                  "laɪf ɪz bʌtʰ ə dɹim"),
}


def vocalset() -> list[dict]:
    """Clip records with the text but no timing yet; align.py finds that."""
    out = []
    for wav in sorted((RAW / "vocalset/FULL").glob("*/*/*/*.wav")):
        who, part, how, name = wav.parts[-4:]
        if how in _SKIP:
            continue
        singer = f"VS-{who.replace('female', 'f').replace('male', 'm')}"
        bits = {"breathy": 4, "vibrato": 16, "vibrado": 16}.get(how, 0)
        base = dict(id=f"vs/{who}/{part}/{how}/{name}", wav=str(wav), singer=singer, song="all",
                    group=how, method="", tech_all=bits)
        if part == "excerpts":
            key = next((k for k in _TEXT if k in name.lower()), None)
            if key is None:
                continue
            lang, text = _TEXT[key]
            words = [phones.split(w) for w in text.split()]
            ph = [q for w in words for q in w]
            word = [i for i, w in enumerate(words) for _ in w]
        else:
            lang, ph, word = "", [wav.stem.rsplit("_", 1)[-1].lower()[:1]], [0]
            if ph[0] not in "aeiou":
                continue
        out.append(base | dict(lang=lang, ph=ph, word=word, pitch=[0] * len(ph), kind=[2] * len(ph),
                               notedur=[0] * len(ph), t0=[i / FPS for i in range(len(ph))],
                               tech=[bits] * len(ph), guess=[1] * len(ph)))
    return out


def _decode(path: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """44.1 and 16 kHz sound as int16 at full scale, the scale, and the level of loud passages."""
    torch.set_num_threads(1)
    x = load(path)
    x = x[: frames(len(x)) * HOP]
    lv = loudness(torch.from_numpy(x)[None])[0].numpy()
    peak = max(1e-4, float(np.abs(x).max()) * 1.05)
    y = soxr.resample(x, SR, RATE, quality="HQ")
    return ((x / peak * 32767).round().astype("<i2"),
            (y / peak * 32767).clip(-32767, 32767).round().astype("<i2"),
            peak, float(np.percentile(lv, 95)))


def aperiodic(x: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
    """Level in dB of what does not repeat from one pitch period to the next, per frame."""
    n = x.shape[0]
    t = torch.arange(n, device=x.device, dtype=torch.float32)
    f = torch.nn.functional.interpolate(f0[None, None], size=n, mode="linear")[0, 0]
    period = SR / f

    def at(p: torch.Tensor) -> torch.Tensor:  # 4-point cubic read
        p = p.clamp(1, n - 3)
        i = p.long()
        u = p - i
        a, b, c, d = x[i - 1], x[i], x[i + 1], x[i + 2]
        return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))

    r = 0.5 * x - 0.25 * at(t - period) - 0.25 * at(t + period)
    return loudness(r[None])[0] + 4.26  # white noise passes this comb 4.26 dB down


def runs(ids: np.ndarray, starts: np.ndarray, n: int, blank: int) -> dict[str, np.ndarray]:
    """Spread a sequence of labelled spans over frames, with neighbours and distances."""
    edges = np.append(starts, n)
    at = np.repeat(np.arange(len(ids)), np.diff(edges))
    pad = np.concatenate([[blank], ids, [blank]])
    i = np.arange(n)
    return dict(cur=ids[at], prev=pad[at], next=pad[at + 2], since=i - edges[at],
                until=edges[at + 1] - i)


def label_frames(c: dict, n: int) -> dict[str, np.ndarray]:
    ids = np.array([phones.ID[p] for p in c["ph"]])
    s = np.clip(np.round(np.array(c["t0"]) * FPS).astype(int), 0, n)
    s = np.maximum.accumulate(np.maximum(s, np.arange(len(s))))
    if s[-1] >= n:
        raise ValueError(f"{c['id']}: labels run past the sound")
    s[0] = 0
    p = runs(ids, s, n, 0)
    # consecutive phones of one word on one pitch with one note length belong to one note
    key = list(zip(c["pitch"], c["notedur"], c["kind"], c["word"]))
    first = [i for i in range(len(key)) if i == 0 or key[i] != key[i - 1]]
    q = runs(np.array([c["pitch"][i] for i in first]), s[first], n, 0)
    at = np.repeat(np.arange(len(ids)), np.diff(np.append(s, n)))
    ok = 1 - np.maximum(c["guess"], c.get("bad", 0))[at]
    ok[:1] = ok[-1:] = 0
    cap = 65535
    return dict(ph=p["cur"], ph_prev=p["prev"], ph_next=p["next"], since=p["since"].clip(0, cap),
                until=p["until"].clip(0, cap), note=q["cur"], note_prev=q["prev"],
                note_next=q["next"], n_since=q["since"].clip(0, cap),
                n_until=q["until"].clip(0, cap), tech=np.array(c["tech"])[at], ok=ok)


def pack(clips: list[dict], out: Path, workers: int = 10) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        sound = list(ex.map(_decode, [c["wav"] for c in clips], chunksize=8))
    polite.claim()
    tr = Tracker()
    levels = defaultdict(list)
    for c, (_, _, _, p95) in zip(clips, sound):
        levels[c["singer"], c["song"]].append(p95)
        c["p95"] = p95
    gain = {k: TARGET - float(np.percentile(v, 80)) for k, v in levels.items()}
    files = {k: open(out / f"{k}.bin", "wb") for k in FRAME}
    kept, at = [], 0
    with open(out / "wave.i16", "wb") as w:
        stream = zip(clips, sound)
        while batch := list(islice(stream, 48)):
            pitch = tr.many([d[1] / 32767 * d[2] for _, d in batch],
                            [len(d[0]) // HOP for _, d in batch])
            for (c, (x, _, peak, _)), f0 in zip(batch, pitch):
                g = min(10 ** (gain[c["singer"], c["song"]] / 20), 1.03 / peak)
                n = len(f0)
                try:
                    lab = label_frames(c, n)
                except ValueError as e:
                    print("skip", e)
                    continue
                x = (x * (peak * g / 32767)).astype(np.float32)
                f = fill(f0)
                xt = torch.from_numpy(x).cuda()
                lv = loudness(xt[None])[0]
                ns = torch.minimum(aperiodic(xt, torch.from_numpy(f).cuda()), lv)
                (x * 32767).round().astype("<i2").tofile(w)
                lab |= dict(f0=f, voiced=f0 > 0, loud=lv.cpu().numpy(), noise=ns.cpu().numpy())
                for k, t in FRAME.items():
                    lab[k].astype(t).tofile(files[k])
                c |= dict(at=at, n=n, gain=round(20 * np.log10(g), 2))
                kept.append(c)
                at += n
            print(len(kept), "/", len(clips), round(at / FPS / 3600, 2), "h", flush=True)
    for f in files.values():
        f.close()
    (out / "clips.json").write_text(json.dumps(kept, ensure_ascii=False), "utf-8")
    print(out.name, len(kept), "clips", round(at / FPS / 3600, 2), "h")


if __name__ == "__main__":
    if sys.argv[1] == "relabel":
        for name in sys.argv[2:]:
            relabel(name)
    else:
        pack(vocalset() if sys.argv[1] == "vocalset" else gtsinger(sys.argv[1]),
             SETS / sys.argv[2])
