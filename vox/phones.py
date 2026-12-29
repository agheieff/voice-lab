"""One IPA inventory for every language, with articulatory features.

A sound keeps one symbol wherever it occurs, so an [r] learnt from Italian and Spanish singers is
available to a German one. Each symbol also has a feature vector (place, manner, height, ...); the
model sees both, so a rare or unseen symbol falls back on what it is made of.

A stop or an affricate is two sounds in time: the mouth is shut, k|, and lets go, k. Scores write k; states()
gives both halves, and the labels of the recordings have them too.
"""

from __future__ import annotations

import unicodedata

SIL, BREATH = "SP", "AP"

PLACES = (
    "bilabial labiodental dental alveolar postalveolar retroflex palatal velar uvular glottal"
).split()
MANNERS = "stop affricate fricative nasal lateral trill tap approximant".split()
MODS = "voiced aspirated palatalized labialized tense unreleased syllabic velarized devoiced".split()
VOWEL = "height back round nasalized rhotic reduced height2 back2 round2 glide".split()
FEATURES = ["silence", "breath", "consonant", "vowel", *PLACES, *MANNERS, *MODS, *VOWEL, "shut"]
_IDX = {f: i for i, f in enumerate(FEATURES)}

# symbol: (place, manner, modifiers)
_CONS: dict[str, tuple[str, str, str]] = {
    "p": ("bilabial", "stop", ""), "b": ("bilabial", "stop", "voiced"),
    "pʰ": ("bilabial", "stop", "aspirated"), "p͈": ("bilabial", "stop", "tense"),
    "p̚": ("bilabial", "stop", "unreleased"), "pʲ": ("bilabial", "stop", "palatalized"),
    "bʲ": ("bilabial", "stop", "voiced palatalized"), "pʷ": ("bilabial", "stop", "labialized"),
    "t̪": ("dental", "stop", ""), "d̪": ("dental", "stop", "voiced"),
    "t": ("alveolar", "stop", ""), "d": ("alveolar", "stop", "voiced"),
    "tʰ": ("alveolar", "stop", "aspirated"), "t͈": ("alveolar", "stop", "tense"),
    "t̚": ("alveolar", "stop", "unreleased"), "tʲ": ("alveolar", "stop", "palatalized"),
    "dʲ": ("alveolar", "stop", "voiced palatalized"), "tʷ": ("alveolar", "stop", "labialized"),
    "c": ("palatal", "stop", ""), "cʰ": ("palatal", "stop", "aspirated"),
    "ɟ": ("palatal", "stop", "voiced"), "k": ("velar", "stop", ""),
    "ɡ": ("velar", "stop", "voiced"), "kʰ": ("velar", "stop", "aspirated"),
    "k͈": ("velar", "stop", "tense"), "k̚": ("velar", "stop", "unreleased"),
    "kʷ": ("velar", "stop", "labialized"), "ʔ": ("glottal", "stop", ""),
    "pf": ("labiodental", "affricate", ""), "ts": ("alveolar", "affricate", ""),
    "tsʰ": ("alveolar", "affricate", "aspirated"), "dz": ("alveolar", "affricate", "voiced"),
    "tʃ": ("postalveolar", "affricate", ""), "dʒ": ("postalveolar", "affricate", "voiced"),
    "ʈʂ": ("retroflex", "affricate", ""), "ʈʂʰ": ("retroflex", "affricate", "aspirated"),
    "tɕ": ("palatal", "affricate", ""), "tɕʰ": ("palatal", "affricate", "aspirated"),
    "tɕ͈": ("palatal", "affricate", "tense"), "tɕʷ": ("palatal", "affricate", "labialized"),
    "dʑ": ("palatal", "affricate", "voiced"), "ɟʝ": ("palatal", "affricate", "voiced"),
    "ɸ": ("bilabial", "fricative", ""), "β": ("bilabial", "fricative", "voiced"),
    "f": ("labiodental", "fricative", ""), "v": ("labiodental", "fricative", "voiced"),
    "fʲ": ("labiodental", "fricative", "palatalized"),
    "vʲ": ("labiodental", "fricative", "voiced palatalized"),
    "θ": ("dental", "fricative", ""), "ð": ("dental", "fricative", "voiced"),
    "s": ("alveolar", "fricative", ""), "z": ("alveolar", "fricative", "voiced"),
    "sʰ": ("alveolar", "fricative", "aspirated"), "s͈": ("alveolar", "fricative", "tense"),
    "sʲ": ("alveolar", "fricative", "palatalized"), "sʷ": ("alveolar", "fricative", "labialized"),
    "zʲ": ("alveolar", "fricative", "voiced palatalized"),
    "ʃ": ("postalveolar", "fricative", ""), "ʒ": ("postalveolar", "fricative", "voiced"),
    "ʂ": ("retroflex", "fricative", ""), "ʐ": ("retroflex", "fricative", "voiced"),
    "ɕ": ("palatal", "fricative", ""), "ɕʰ": ("palatal", "fricative", "aspirated"),
    "ɕ͈": ("palatal", "fricative", "tense"), "ʑ": ("palatal", "fricative", "voiced"),
    "ç": ("palatal", "fricative", ""), "ʝ": ("palatal", "fricative", "voiced"),
    "x": ("velar", "fricative", ""), "ɣ": ("velar", "fricative", "voiced"),
    "ʁ": ("uvular", "fricative", "voiced"), "h": ("glottal", "fricative", ""),
    "ɦ": ("glottal", "fricative", "voiced"),
    "m": ("bilabial", "nasal", "voiced"), "mʲ": ("bilabial", "nasal", "voiced palatalized"),
    "m̩": ("bilabial", "nasal", "voiced syllabic"), "n": ("alveolar", "nasal", "voiced"),
    "n̩": ("alveolar", "nasal", "voiced syllabic"), "ɲ": ("palatal", "nasal", "voiced"),
    "ŋ": ("velar", "nasal", "voiced"), "ɴ": ("uvular", "nasal", "voiced"),
    "l": ("alveolar", "lateral", "voiced"), "ɫ": ("alveolar", "lateral", "voiced velarized"),
    "ɭ": ("retroflex", "lateral", "voiced"), "ʎ": ("palatal", "lateral", "voiced"),
    "r": ("alveolar", "trill", "voiced"), "rʲ": ("alveolar", "trill", "voiced palatalized"),
    "ɾ": ("alveolar", "tap", "voiced"), "ɾʲ": ("alveolar", "tap", "voiced palatalized"),
    "ɹ": ("alveolar", "approximant", "voiced"), "ɻ": ("retroflex", "approximant", "voiced"),
    "j": ("palatal", "approximant", "voiced"), "ɥ": ("palatal", "approximant", "voiced labialized"),
    "w": ("velar", "approximant", "voiced labialized"), "ɰ": ("velar", "approximant", "voiced"),
}
# symbol: height (0 close, 1 open), backness (0 front, 1 back), rounding, extras
_VOW: dict[str, tuple[float, float, float, str]] = {
    "i": (0, 0, 0, ""), "y": (0, 0, 1, ""), "ɨ": (0, .5, 0, ""), "ʉ": (0, .5, 1, ""),
    "ɯ": (0, 1, 0, ""), "u": (0, 1, 1, ""), "ɪ": (.17, .15, 0, ""), "ʏ": (.17, .15, 1, ""),
    "ʊ": (.17, .85, 1, ""), "e": (.33, 0, 0, ""), "ø": (.33, 0, 1, ""), "ɤ": (.33, 1, 0, ""),
    "o": (.33, 1, 1, ""), "ɵ": (.33, .5, 1, ""), "ə": (.5, .5, 0, "reduced"),
    "ɛ": (.67, 0, 0, ""), "œ": (.67, 0, 1, ""), "ʌ": (.67, .9, 0, ""), "ɔ": (.67, 1, 1, ""),
    "ɝ": (.5, .5, 0, "rhotic"), "æ": (.85, 0, 0, ""), "ɐ": (.85, .5, 0, "reduced"),
    "a": (1, .3, 0, ""), "ɑ": (1, 1, 0, ""), "ɑ̃": (1, 1, 0, "nasalized"),
    "ɔ̃": (.67, 1, 1, "nasalized"), "ɛ̃": (.67, 0, 0, "nasalized"), "œ̃": (.85, .4, 1, "nasalized"),
    "i̥": (0, 0, 0, "devoiced"), "ɨ̥": (0, .5, 0, "devoiced"), "ɯ̥": (0, 1, 0, "devoiced"),
}
# one labelled sound that moves between two vowels
_DIPH = {"aɪ": "a ɪ", "aʊ": "a ʊ", "ɔɪ": "ɔ ɪ", "eɪ": "e ɪ", "oʊ": "o ʊ"}
# Mandarin finals are labelled whole in the source; each stays one symbol
_FINALS = {
    "ai": "a i", "ei": "e i", "ao": "ɑ u", "ou": "o u", "an": "a n", "en": "ə n", "ang": "ɑ ŋ",
    "eng": "ə ŋ", "ong": "u ŋ", "er": "ɝ ɝ", "ia": "i a", "ie": "i ɛ", "iao": "i ɑ u",
    "iou": "i o u", "ian": "i ɛ n", "in": "i n", "iang": "i ɑ ŋ", "ing": "i ŋ", "iong": "y ŋ",
    "ua": "u a", "uo": "u o", "uai": "u a i", "uei": "u e i", "uan": "u a n", "uen": "u ə n",
    "uang": "u ɑ ŋ", "ve": "y ɛ", "van": "y ɛ n", "vn": "y n",
}


def _vector(symbol: str) -> list[float]:
    v = [0.0] * len(FEATURES)
    if symbol[-1] == "|":
        v = _vector(symbol[:-1])
        v[_IDX["affricate"]], v[_IDX["stop"]], v[_IDX["shut"]] = 0, 1, 1
    elif symbol == SIL:
        v[_IDX["silence"]] = 1
    elif symbol == BREATH:
        v[_IDX["breath"]] = 1
    elif symbol in _CONS:
        place, manner, mods = _CONS[symbol]
        for f in ("consonant", place, manner, *mods.split()):
            v[_IDX[f]] = 1
    elif symbol in _VOW:
        h, b, r, extra = _VOW[symbol]
        v[_IDX["vowel"]] = v[_IDX["voiced"]] = 1
        for f, x in zip(("height", "back", "round"), (h, b, r)):
            v[_IDX[f]] = v[_IDX[f + "2"]] = x
        for f in extra.split():
            v[_IDX[f]] = 1
        if "devoiced" in extra:
            v[_IDX["voiced"]] = 0
    else:
        parts = [_vector(p) for p in (_DIPH.get(symbol) or _FINALS[symbol[3:]]).split()]
        v = [sum(c) / len(parts) for c in zip(*parts)]
        for f in ("height", "back", "round"):
            v[_IDX[f]], v[_IDX[f + "2"]] = parts[0][_IDX[f]], parts[-1][_IDX[f]]
        v[_IDX["glide"]] = 1
    return v


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


_CONS, _VOW = ({_nfc(k): v for k, v in d.items()} for d in (_CONS, _VOW))
SHUT = {s: s + "|" for s, (_, manner, mods) in _CONS.items()
        if manner in ("stop", "affricate") and "unreleased" not in mods and s != "ʔ"}
SYMBOLS = [SIL, BREATH, *_CONS, *_VOW, *_DIPH, *(f"zh:{f}" for f in _FINALS), *SHUT.values()]
ID = {s: i for i, s in enumerate(SYMBOLS)}
VECTORS = [_vector(s) for s in SYMBOLS]
VOWELS = {s for s in SYMBOLS if s in _VOW or s in _DIPH or s.startswith("zh:")}
SYLLABIC = VOWELS | {"n̩", "m̩"}


def states(ph: list[str]) -> list[str]:
    """Stops and affricates in their two halves."""
    return [q for p in ph for q in ((SHUT[p], p) if p in SHUT else (p,))]


def has(p: str) -> set[str]:
    """What a sound is made of."""
    return {f for f, x in zip(FEATURES, VECTORS[ID[p]]) if x == 1}


def spoken(ph: list[str]) -> list[str]:
    """The other way: without the closures."""
    return [p for p in ph if p[-1] != "|"]


_ARPA = dict(
    HH="h", W="w", R="ɹ", DH="ð", N="n", TH="θ", D="d", M="m", T="tʰ", S="s", Z="z", V="v", F="f",
    L="l", P="pʰ", NG="ŋ", Y="j", B="b", SH="ʃ", JH="dʒ", K="kʰ", G="ɡ", CH="tʃ", ZH="ʒ",
    EH="ɛ", AO="ɔ", IH="ɪ", IY="i", AH="ʌ", ER="ɝ", UH="ʊ", AY="aɪ", AA="ɑ", EY="eɪ", AE="æ",
    AW="aʊ", UW="u", OW="oʊ", OY="ɔɪ",
)
_PINYIN = dict(
    b="p", p="pʰ", m="m", f="f", d="t", t="tʰ", n="n", l="l", g="k", k="kʰ", h="x", j="tɕ",
    q="tɕʰ", x="ɕ", zh="ʈʂ", ch="ʈʂʰ", sh="ʂ", r="ɻ", z="ts", c="tsʰ", s="s", a="a", o="o",
    e="ɤ", i="i", u="u", v="y",
)
_LOCAL: dict[str, dict[str, str]] = {
    "it": {"t": "t̪", "d": "d̪", "g": "ɡ"},
    "fr": {"t": "t̪", "d": "d̪"},
    "de": {"aj": "aɪ", "aw": "aʊ", "ɔʏ": "ɔɪ"},
    "ru": {"n̪": "n", "s̪": "s", "z̪": "z", "t̪s̪": "ts", "tsʲ": "ts"},
    "ko": {"ɸʷ": "ɸ", "k͈ʷ": "k͈", "c͈": "k͈", "t͈ʲ": "t͈", "ɐ": "a"},
    "ja": {"ɰ̃": "ɴ", "t": "t̪", "d": "d̪"},
    "es": {},
}


def split(word: str) -> list[str]:
    """An IPA string into symbols, longest match first. Stress and length marks are dropped."""
    s = _nfc(word).translate({ord(c): None for c in "ˈˌː.͡ "})
    out, i = [], 0
    while i < len(s):
        for n in (3, 2, 1):
            if s[i:i + n] in ID and s[i:i + n] not in (SIL, BREATH):
                out.append(s[i:i + n])
                i += n
                break
        else:
            raise KeyError(f"{word!r}: no symbol for {s[i:]!r}")
    return out


def from_gtsinger(token: str) -> str:
    """Map a labelled GTSinger token such as 't͡ʃ_it' or 'AH0_en' to the shared inventory."""
    if token in ("<SP>", "<AP>"):
        return SIL if token == "<SP>" else BREATH
    s, lang = token.rsplit("_", 1)
    s = _nfc(s)
    if lang == "en":
        base = s.rstrip("012")
        return "ə" if s == "AH0" else _ARPA[base]
    if lang == "zh":
        return _PINYIN.get(s) or f"zh:{s}"
    s = s.replace("ː", "").replace("͡", "")
    out = _LOCAL[lang].get(s, s)
    if out not in ID:
        raise KeyError(f"{token!r} -> {out!r} is not in the inventory")
    return out
