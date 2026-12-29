"""From spelling to sounds, in the conventions the singers' labels use.

Latin and Italian follow rules; French, German, English, Spanish and Russian come from the
pronunciation dictionaries the training labels were made with. A score may always give the sounds
of a syllable itself, and that wins.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from . import phones
from .paths import RAW, need

FRONT = "eiéèíìyæœ"
DICTS = dict(fr="french_mfa", de="german_mfa", en="english_us_arpa", es="spanish_spain_mfa",
             ru="russian_mfa")
# Italian i that carries the stress before another vowel
FULL_I = set("io mio mia mie dio dia dii sia sii via pria zio zia rio ria fia addio desio oblio "
             "follia melodia armonia compagnia gelosia poesia allegria magia ognidì".split())
# Italian open vowels that the spelling does not show
OPEN_E = set("bella bello belle belli ben bene cielo ciel terra festa petto sento senti sempre "
             "vento gente lento presto tempo tempi dolente aperto eterno inferno guerra "
             "pensiero altiero leggero rispetto diletto affetto letto è".split())
OPEN_O = set("core cor cuor cuore morte morto notte occhi gioia poco vostro nostro porto "
             "foco loco gioco moro moto cosa forte sorte troppo povero oro tesoro mostro "
             "però no".split())


def _apply(word: str, rules: list[tuple[str, str]]) -> list[str]:
    """Longest-first rewriting: each rule is a pattern anchored at the current letter."""
    out, i = [], 0
    while i < len(word):
        for pat, ipa in rules:
            m = re.compile(pat).match(word, i)
            if m and m.end() > i:
                out += ipa.split()
                i = m.end()
                break
        else:
            raise KeyError(f"cannot read {word!r} at {word[i:]!r}")
    return out


# a double consonant is sung long: one half closes a syllable, the other opens the next
DOUBLES = [(f"{a}{a}", f"{b} {b}") for a, b in dict(b="b", c="k", d="d̪", f="f", g="ɡ", l="l", m="m",
                                                    n="n", p="p", r="r", s="s", t="t̪", v="v").items()]
LATIN = [
    ("^mihi", "m i k i"), ("^nihil", "n i k i l"), ("^ex(?=[aeiou])", "ɛ ɡ z"), ("^ex(?=h)", "ɛ ɡ z"),
    ("ae|æ|oe|œ", "ɛ"), ("a[uv](?![aeiou])", "a u"), ("ngu(?=[aeiou])", "ŋ ɡ w"),
    ("qu", "k w"), ("cch", "k k"), ("cc(?=[eiyæœ]|ae|oe)", "tʃ tʃ"), ("sc(?=[eiyæœ]|ae|oe)", "ʃ"),
    ("xc(?=[eiyæœ]|ae|oe)", "k ʃ"), ("ch", "k"), ("c(?=[eiyæœ]|ae|oe)", "tʃ"), ("n(?=[cgqk])", "ŋ"),
    ("gn", "ɲ"), ("gg(?=[eiy])", "dʒ"), ("g(?=[eiyæœ]|ae|oe)", "dʒ"), ("ph", "f"), ("th", "t̪"),
    ("(?<![stx])ti(?=[aeiou])", "ts i"), ("(?<=[aeiou])(?<!qu)[ij](?=[aeiou])", "j"),
    ("^[ij](?=[aeou])", "j"), ("h", ""), ("x", "k s"), ("zz?", "dz"),
    *DOUBLES,
    ("b", "b"), ("[ck]", "k"), ("d", "d̪"), ("f", "f"), ("g", "ɡ"), ("l", "l"),
    ("m", "m"), ("n", "n"), ("p", "p"), ("r", "r"), ("s", "s"), ("t", "t̪"), ("v", "v"),
    ("a", "a"), ("e", "ɛ"), ("[iyj]", "i"), ("o", "ɔ"), ("u", "u"),
]
ITALIAN = [
    ("gli(?=[aeou])", "ʎ"), ("gli$", "ʎ i"), ("gl(?=i)", "ʎ"), ("gn", "ɲ"),
    ("sci(?=[aouò])", "ʃ"), ("sc(?=[ei])", "ʃ"), ("sch", "s k"),
    ("cci(?=[aouò])", "tʃ tʃ"), ("ci(?=[aouòe])", "tʃ"), ("cc(?=[eièé])", "tʃ tʃ"),
    ("c(?=[eièé])", "tʃ"), ("cch", "k k"), ("ch", "k"), ("ggi(?=[aouòe])", "dʒ dʒ"),
    ("gi(?=[aouòe])", "dʒ"), ("gg(?=[eiè])", "dʒ dʒ"), ("g(?=[eièé])", "dʒ"), ("gh", "ɡ"),
    ("cqu", "k k w"), ("[qg]u(?=[aeioèòé])", "@ w"), ("n(?=[cgq](?![ei]))", "ŋ"),
    ("(?<=[bcdfglmnprstvzh])i(?=[aeouèòù])", "j"), ("^i(?=[aeo])", "j"),
    ("(?<=[bcdfglmnprstvz])u(?=[oòe])", "w"), ("^u(?=[o])", "w"),
    ("h", ""), ("zz", "ts ts"), ("z", "ts"), *DOUBLES, ("(?<=[aeiouèòéù])s(?=[aeiouèòéùbdglmnrv])", "z"),
    ("s(?=[bdglmnrv])", "z"),
    ("s", "s"), ("b", "b"), ("[ckq]", "k"), ("d", "d̪"), ("f", "f"), ("g", "ɡ"), ("l", "l"),
    ("m", "m"), ("n", "n"), ("p", "p"), ("r", "r"), ("t", "t̪"), ("[vw]", "v"), ("[jy]", "j"), ("x", "k s"),
    ("[aà]", "a"), ("è", "ɛ"), ("[eé]", "e"), ("[iìí]", "i"), ("ò", "ɔ"), ("[oó]", "o"), ("[uùú]", "u"),
]


# for what the dictionary does not know (loar, mantendrá), in its own conventions
_V, _FRONT = "aeiouáéíóúü", "eiéí"
SPANISH = [
    ("ch", "tʃ"), ("^y$", "i"), (f"^(ll|y)(?=[{_V}])|(?<=[nl])y(?=[{_V}])", "ɟʝ"), (f"ll|y(?=[{_V}])", "ʝ"),
    (f"(?<=[aeoáéó])[iy](?![{_V}])", "j"), (f"(?<=[aeoáéó])u(?![{_V}])", "w"), ("uy$", "u j"),
    ("rr|^r|(?<=[nls])r", "r"), ("r", "ɾ"), (f"qu(?=[{_FRONT}])", "c"),
    (f"^gu(?=[{_FRONT}])|(?<=n)gu(?=[{_FRONT}])", "ɟ"), (f"gu(?=[{_FRONT}])", "ɣ"),
    ("^g[uü](?=[aoáóeiéí])|(?<=n)g[uü](?=[aoáóeiéí])", "ɡ w"), ("g[uü](?=[aoáóeiéí])", "ɣ w"),
    (f"[gj](?=[{_FRONT}])", "ç"), ("j", "x"), ("^x", "s"), ("x", "ɣ s"), (f"c(?=[{_FRONT}])|z", "s"),
    (f"n(?=[ckqgj](?![{_FRONT}]))", "ŋ"), ("n(?=[bvpm])", "m"), ("[ckq]", "k"), ("^hu(?=[aeoiáé])", "w"), ("h", ""),
    ("ñ", "ɲ"), ("^[bv]|(?<=[nm])[bv]", "b"), ("[bv]", "β"), ("^d|(?<=[nl])d", "d̪"), ("d", "ð"),
    ("^g|(?<=n)g", "ɡ"), ("g", "ɣ"), ("s(?=[mbvdg])", "z"), ("(?<=[bcdfghjklmnñpqrstvxyz])i(?=[aeouáéóú])", "j"),
    ("(?<=[bcdfghjklmnñpqrstvxyz])u(?=[aeoiáéóí])", "w"), ("f", "f"), ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"),
    ("s", "s"), ("t", "t̪"), ("[aá]", "a"), ("[eé]", "e"), ("[ií]", "i"), ("[oó]", "o"), ("[uúü]", "u"), ("w", "w"),
]


def _clean(word: str) -> str:
    w = unicodedata.normalize("NFC", word.lower().replace("’", "'"))
    return re.sub(r"[^\w']", "", w).strip("_")


def latin(word: str, hard_c: bool = False) -> list[str]:
    w = _clean(word).translate(str.maketrans("āēīōūăĕĭŏŭáéíóúǽ", "aeiouaeiouaeiouæ"))
    if hard_c:  # "restored" c, always a stop
        w = re.sub("c(?!h)", "k", w)
    return _apply(w, LATIN)


def italian(word: str) -> list[str]:
    w = _clean(word)
    out: list[str] = []
    for part in w.replace("'", "' ").split():
        bare = part.strip("'")
        p = _apply(bare, ITALIAN)
        if bare in FULL_I:
            p = ["i" if s == "j" else s for s in p]
        p = [("k" if "q" in bare else "ɡ") if s == "@" else s for s in p]
        stem = bare.rstrip("aeiou")
        for words, close, wide in ((OPEN_E, "e", "ɛ"), (OPEN_O, "o", "ɔ")):
            if close in p and any(bare == o or len(stem) > 2 and stem == o.rstrip("aeiou")
                                  for o in words):
                p[p.index(close)] = wide
        for a, b in (("j", "ɛ"), ("w", "ɔ")):  # cielo, cuore
            for i in range(len(p) - 1):
                if p[i] == a and p[i + 1] == {"ɛ": "e", "ɔ": "o"}[b]:
                    p[i + 1] = b
        out += p
    return out


def _slurred(word: str, sounds: list[str]) -> bool:
    """Whether an English variant belongs to speech: its order is that of the alphabet, and it begins with [ɡ ɪ] for
    good, [t ə] for to and [h w ʌ n] for one. What is sung has a full vowel, except in a and the."""
    return (sounds[:2] == ["HH", "W"] and not word.startswith("wh")
            or word not in ("a", "an", "the") and not any(s.endswith("1") for s in sounds))


@lru_cache(None)
def _lexicon(lang: str) -> dict[str, list[list[str]]]:
    d: dict[str, list[list[str]]] = {}
    slurred: dict[str, list[list[str]]] = {}
    for line in need(RAW / f"lexicon/{DICTS[lang]}.dict").read_text("utf-8").splitlines():
        cols = line.split("\t")
        word, sounds = cols[0], cols[-1].split()
        speech = lang == "en" and _slurred(word.lower(), sounds)
        if lang == "es":  # vowels before n are marked as nasal there, not in the singers' labels
            sounds = ["m" if x == "ɱ" else unicodedata.normalize("NFD", x).replace("\u0303", "") for x in sounds]
        if lang == "de":
            sounds = [y for x in sounds for y in (["ə", "l"] if x == "l̩" else [x])]
        try:
            found = [phones.from_gtsinger(f"{s}_{lang}") for s in sounds]
        except KeyError:
            continue  # a sound no singer here has sung
        (slurred if speech else d).setdefault(word.lower(), []).append(found)
    return slurred | d


def lookup(word: str, lang: str, n: int | None = None) -> list[str]:
    """The dictionary's pronunciation with n vowels, if n is given and there is one."""
    w, lex = _clean(word), _lexicon(lang)
    found = lex.get(w) or lex.get(w.strip("'")) or []
    if not found and "'" in w and lang in ("fr", "en"):
        a, b = w.split("'", 1)
        if lang == "fr" and lex.get(b):
            return [*_apply(a, FRENCH_CLITICS), *lookup(b, lang, n)]
    if not found and lang == "de":  # a compound of two known words
        for i in range(3, len(w) - 2):
            if lex.get(w[:i]) and lex.get(w[i:]):
                found = [[*a, *b] for a in lex[w[:i]] for b in lex[w[i:]]]
    if not found and lang == "fr":  # another form of the word with an ending that sounds the same
        for ends in FRENCH_ENDINGS:
            for e in ends:
                stem = w.removesuffix(e)
                if w.endswith(e) and stem and not found:
                    found = next((lex[stem + x] for x in ends if lex.get(stem + x)), [])
    if lang == "de" and w.startswith("h"):
        found = [["h", *f[1:]] if f[0] == "ç" else f for f in found]
    if not found:
        raise KeyError(f"{word!r} is not in the {lang} dictionary; give its sounds in the score")
    if lang == "fr":
        found = [brun(w, f) for f in _sung(w, found)]
    if lang == "es":  # the dictionary also swallows the ends of words, as much of Spain does: paz, pah, pa
        found = sorted([f for f in found if "h" not in f] or found, key=len, reverse=True)
        found = [["s" if x == "θ" else x for x in f] for f in found]  # c and z as in American Spanish
    if n is None and lang == "en":
        n = count(found[0])  # and then the fullest: not and don't end in t
    if n is None:
        return list(found[0])
    best = min(found, key=lambda p: (abs(count(p) - n), len(p) != max(map(len, found))))
    best = list(best)
    if lang == "fr" and count(best) < n and re.search("e(s|nt)?$", w) and best[-1] != "ɑ̃":
        cut = len(best) - 1 if w.endswith("es") and best[-1] == "z" else len(best)
        best.insert(cut, "ə")  # the mute e is sung
    if lang == "fr":
        for i in range(len(best) - 2, 0, -1):  # ra-di-eux, lu-eur: a glide with a note of its own
            if count(best) < n and best[i] in GLIDES and best[i + 1] in phones.SYLLABIC:
                best[i] = GLIDES[best[i]]
        for i in range(len(best) - 1, 1, -1):  # m'ap-pe-lais: an e that speech leaves out
            if count(best) < n and not {best[i - 1], best[i]} & phones.SYLLABIC:
                best.insert(i, "ə")
    return best


def _sung(word: str, found: list[list[str]]) -> list[list[str]]:
    """The French variants without those that belong to speech or to the next word.

    The dictionary mixes nuit, nuit-t and nwi, dans and dan, plus, plus-z and pu.
    """
    if word in FRENCH_SUNG:
        return [FRENCH_SUNG[word].split()]
    nasal = {"ɑ̃": "aɑ", "ɛ̃": "ɛi", "ɔ̃": "ɔo"}
    like = [["a" if x == "ɑ" else x for x in f] for f in found]
    keep = [f for f, a in zip(found, like)
            if not (a[-1] in ("z", "t̪", "s", "n", "ʁ", "p") and a[:-1] in like)
            and not (a[-1] == "n" and any(b[:-1] == a[:-2] and a[-2] in nasal.get(b[-1], "") for b in found))]
    keep = keep or found
    clear = [f for f in keep if "ui" not in word or "ɥ" in f]
    return clear or keep


def brun(word: str, ph: list[str]) -> list[str]:
    """un, brun and parfum have a vowel of their own, which dictionaries and labels write as that of vin."""
    vin, un = phones._nfc("ɛ̃"), phones._nfc("œ̃")
    spelt = re.findall(r"(?:[aeo]?[iy]|u|(?<=[iy])e)[nm](?![aeiouyhnmàâéèêëîïôöùûœ])", _clean(word))
    at = [i for i, p in enumerate(ph) if p == vin]
    if len(at) != len(spelt):
        return ph
    return [un if i in at and spelt[at.index(i)][0] == "u" else p for i, p in enumerate(ph)]


FRENCH_SUNG = {"hélas": "e l ɑ s", "fils": "f i s", "ils": "i l", "il": "i l"}
FRENCH_LINKS = {"z": r"[sxz]$", "n": r"^(un|mon|ton|son|en|on|bien|rien|aucun)$",
                "t̪": r"^(tout|petit|grand|quand|est|sont|ont|vont|font|fait|quant|vingt|cent)$|(ait|aient|ent|ont)$"}
FRENCH_APART = re.compile(r"^(et|hélas|fils|moment|vent|dent|argent|.*ments?)$")
FRENCH_H = re.compile(r"^(haut|hau|héros|hors|hont|hain|harp|hasard|huit|hé|hi[bd]|onz|oui)")


def link(word: str, following: str, lang: str) -> list[str]:
    """What a French word lends to the vowel after it: dans(z) un, est(t) un, mon(n) âme."""
    a, b = _clean(word), _clean(following)
    if lang != "fr" or not re.match("[aeiouyhàâéèêëîïôöùûœæ]", b) or FRENCH_H.match(b) or FRENCH_APART.match(a):
        return []
    return next(([sound] for sound, rule in FRENCH_LINKS.items() if re.search(rule, a)), [])


GLIDES = {"j": "i", "ɥ": "y", "w": "u"}
FRENCH_ENDINGS = (("aient", "ais", "ait"), ("ées", "ée", "és", "er", "ez", "é"), ("es", "ent", "e"), ("s", "x", ""))
FRENCH_CLITICS = [("qu", "k"), ("[cs]", "s"), ("j", "ʒ"), ("l", "l"), ("d", "d̪"), ("n", "n"),
                  ("m", "m"), ("t", "t̪")]


def count(ph: list[str]) -> int:
    return sum(p in phones.SYLLABIC for p in ph)


def transcribe(word: str, lang: str, syllables: int | None = None, **style) -> list[str]:
    if lang == "la":
        return latin(word, **style)
    if lang == "it":
        return italian(word)
    if lang not in DICTS:
        raise KeyError(f"{word!r}: {lang} cannot be read from its spelling; write the sounds in brackets, [k a]")
    try:
        return lookup(word, lang, syllables)
    except KeyError:
        if lang == "es":
            return _apply(_clean(word), SPANISH)
        raise


def text(under: list[str], lang: str, **style) -> list[str]:
    """The sounds of what is written under the syllables of one word.

    Two words may meet on one note (t'appelle, ô; ritorna a) or be tied by a hyphen (rends-moi).
    """
    first, *more = [w for w in re.split(r"[\s~‿_]+", "".join(under)) if _clean(w)]
    tail = [transcribe(w, lang, None, **style) for w in more]
    try:
        head = transcribe(first, lang, max(1, len(under) - sum(map(count, tail))), **style)
    except KeyError:
        for k in range(1, len(under)):
            try:
                return [*text(under[:k], lang, **style), *text(under[k:], lang, **style)]
            except KeyError:
                continue
        raise
    return [*head, *(p for t in tail for p in t)]


def share(ph: list[str], n: int) -> list[list[str]]:
    """Deal a word's sounds out to n sung syllables, each with one long vowel or a vowel pair.

    Consonants between two vowels go with the later one; a cluster is split so that what can
    begin a syllable does. Where there are more vowels than syllables, neighbours share a note.
    """
    at = [i for i, p in enumerate(ph) if p in phones.SYLLABIC]
    if not at:
        raise ValueError(f"no vowel in {ph}")
    while len(at) > n:  # join the closest pair of vowels
        gaps = [b - a for a, b in zip(at, at[1:])]
        i = min(range(len(gaps)), key=lambda k: (gaps[k], -k))
        del at[i + 1]
    if len(at) < n:
        raise ValueError(f"{ph} has {len(at)} vowels for {n} syllables")
    cuts = [0]
    for a, b in zip(at, at[1:]):
        k = b
        while k - 1 > a and ph[k - 1] not in phones.SYLLABIC and (k == b or _onset(ph[k - 1], ph[k])):
            k -= 1
        cuts.append(k)
    return [ph[a:b] for a, b in zip(cuts, [*cuts[1:], len(ph)])]


def _onset(a: str, b: str) -> bool:
    """May a and b begin a syllable together?"""
    liquid = {"r", "ɾ", "ʁ", "ɹ", "l", "j", "w", "ɥ"}
    stop = {"p", "b", "t̪", "d̪", "t", "d", "k", "ɡ", "f", "v", "kʰ", "pʰ", "tʰ", "θ", "ʃ", "s"}
    return a in stop and b in liquid and a not in ("s", "ʃ") or a == "s" and b in liquid - {"r"}
