"""Which syllable carries a word, and which words carry a sentence.

    of("welcome", "en", 2)            [1.0, 0.0]: 1 main, 0.5 second, 0 weak, -1 mute (the e of French "belle", a schwa)
    of("the", "en", 1)                [0.0]: a small word leans on another

English from the pronouncing dictionary; Spanish, Italian, German, French and Latin from the spelling; Russian from its
full vowels. An accent written in a Latin or Italian word wins, and a table of one's own ({"belinda": 2, "none": 0})
over everything.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from . import phones, words
from .paths import RAW
from .score import LEAN

SMALL = LEAN | {words._clean(w) for w in """
    thy thine thee thou thou'rt ye o'er
    for that it as but so if me us them will can do not no this there here what when who how all just up out than then
    into am been has have had were would could should may might must shall
    its él ella yo tú me te lo le les nos os sus tus es ha he fue muy más ya ni o u si como cuando donde porque pero sin
    sobre hasta desde esta este esto eso esa
    и в на с к не я ты он мы вы что как а но по за из у о от до же бы ли то мой моя моё мне меня тебя тебе его её их нам
    нас вам вас она оно они где там так лишь без под над при для
    sei son sono è ho hai ha hanno se quando come più poi già pur ne lui lei noi voi loro questo questa quel quella
    ich bin bist ist sind war mir mich dir dich uns euch ihm ihn ihnen sich da nur noch schon wenn dass ob als denn doch
    aber mal
    elle nous on y ai as a avons avez ont est sont suis es c'est cette cet ces lui même mais donc car puis
    est sunt sum es me te se nos vos qui quae quod atque aut nam quia quoniam de per super
    """.split()}

IT_ACCENT = "àèéìòóùáíú"
IT_THIRD = re.compile(  # the last but two: amabile, tenera, anima
    r"(issim[oaie]|abil[ei]|ibil[ei]|evol[ei]|udin[ei]|[aeiou]gin[ei]|(?<!m)(?<!t)ic[oai]|iche|[^aeiou]id[oaei]|"
    r"[^aeiou]ol[oaei]|gin[ei]|rdin[ei]|nim[aoei]|ltim[aoei]|crim[ae]|grim[ae]|spir[ae]n|ett?er[ae]|ener[aoei]|[aei]ssero|"
    r"[^ui]ano$|[^ui]ono$|[aei]vano|(piang|rid|viv|cred|perd|rend|prend|legg|sorg|spegn|stend|chied|chiud|corr|mett|"
    r"romp|scend|splend|strugg|vinc|acc?end|nasc|cresc|conosc)ere)$")
IT_NOT = set("""mano piano lontano sovrano umano sano vano invano sono dono suono buono perdono trono abbandono tono
    amico nemico antico fatica nido grido infido fido sfido parola sola solo volo stuolo figliolo consola gola vola fico
    dico dica amica nemica mendico pudico guida vita invito""".split())
DE_LAST = set("""allein zurück wohin woher dahin daher vorbei hinaus herein heraus hinein hinauf herauf hinab herab
    hinweg vielleicht warum wieso sogar zugleich zuvor hervor empor umher genug bereits jedoch obwohl sobald solang
    davon damit dafür darum wozu dazu womit wovon worin zuletzt zuerst""".split())
DE_FOREIGN = re.compile(r"(ion|ik|ur|ei|tät|ent|ant|ist|al|ell|enz|ekt|ier|ie)$")
DE_NATIVE = re.compile(r"(sam|heit|abend|freund|jugend|tugend)$|^(wild|ein|vor|auf|an|ab)")
DE_BEFORE = re.compile(r"(be|ge|er|ver|zer|ent|emp)(?=..)(?!.?$)")
DE_NO_PREFIX = set("""gestern erde erste ersten beten geben gegen gerne gehen ernte ernst beide beiden besser beste
    besten berge bergen bett gelbe gelten erben geist geister ente ende enden engel eben jeder""".split())
LA_LONG = re.compile(  # a long vowel in the last syllable but one, which the spelling does not show
    r"([aei]r[ei]|[aeiu]t(us|um|a|ae|am|i|is|os|as)|[aeo]r(um|em|es|is|e|i|us|a|am)|[aei]bat|[aei]bant|[aei]mus|"
    r"[aei]tis|i[nv](us|um|a|ae|am|i|is|os|as|e)|os(us|um|a|ae|am|i|is)|al(is|em|es|e|i)|[ou]n(us|a|am|em|es|is|i|e))$")
LA_SHORT = re.compile(
    r"(issim(us|um|a|ae|am|i|is|os|as|e)|[gmd]in(is|e|i|em|es|um|a)|it(us|um|a|i|is)|or(e|a|is)|er(a|e|is|i|um|us|am|at))$")
LA_KNOWN = dict(miserere=2, dominus=3, domine=3, gloria=3, spiritus=3, anima=3, homines=3, hominibus=3, filius=3)
FULL, MAYBE = set("a o e i u æ ɵ ʉ ɛ".split()), {"ɨ", "i", "u", "ɛ", "e"}  # Russian vowels, and those also unstressed


def _nuclei(w: str, strong: str, weak: str) -> list[str]:
    """The letters of every vowel of a written word; two strong ones side by side are two."""
    out, i = [], 0
    while i < len(w):
        j = i + 1
        if w[i] in strong + weak:
            while j < len(w) and w[j] in strong + weak and not (w[j - 1] in strong and w[j] in strong):
                j += 1
            out.append(w[i:j])
        i = j
    return out


def _spanish(w: str, n: int) -> int:
    g = _nuclei(re.sub("(?<=[qg])u(?=[eiéí])", "", w), "aeoáéíóú", "iuüy")
    marked = [k for k, s in enumerate(g) if re.search("[áéíóú]", s)]
    return n - 1 - (len(g) - 1 - marked[0] if marked else int(len(g) > 1 and bool(re.search("[aeiouns]$", w))))


def _italian(w: str, n: int) -> int:
    w = [p for p in w.split("'") if p][-1]
    if re.search(f"[{IT_ACCENT}]$", w):
        return n - 1
    bare = re.sub("(?<=[qg])u(?=[aeioàèéìò])|(?<=[cg])i(?=[aou])|(?<=gl)i(?=[aeou])", "", w)
    g = _nuclei(bare, "aeo" + IT_ACCENT, "iu")
    if marked := [k for k, s in enumerate(g) if re.search(f"[{IT_ACCENT}]", s)]:
        return n - len(g) + marked[0]
    if len(g) < 2 or not re.search("[aeiou]$", w):
        return n - 1
    return n - (3 if len(g) > 2 and w not in IT_NOT and IT_THIRD.search(w) else 2)


def _german(w: str, n: int) -> int:
    if w in DE_LAST or DE_FOREIGN.search(w) and not DE_NATIVE.search(w) and len(w) > 4:
        return n - 1
    if n > 2 and re.search("ier(en|t|te|st|ten)$", w):
        return n - (1 if w.endswith("iert") else 2)
    return int(bool(DE_BEFORE.match(w)) and w not in DE_NO_PREFIX)


def _latin(w: str, n: int) -> int:
    g = list(re.finditer("ae|oe|au|(?<!q)u|[aeioyáéíóúǽāēīōū]", w))
    if marked := [k for k, m in enumerate(g) if re.search("[áéíóúǽ]", m[0])]:
        return n - len(g) + marked[0]
    if n < 3 or len(g) < 3:
        return max(0, n - 2)
    if w in LA_KNOWN:
        return n - LA_KNOWN[w]
    vowel, after = g[-2][0], w[g[-2].end():g[-1].start()]
    heavy = len(vowel) > 1 or vowel in "āēīōū" or len(re.sub("[bcdfgpt][lr]|[cpt]h|qu", "x", after)) > 1 or "x" in after
    long = bool(LA_LONG.search(w)) and not LA_SHORT.search(w)
    return n - (2 if heavy or after and long else 3)


@lru_cache(None)
def _english() -> dict[str, list[list[int]]]:
    d: dict[str, list[list[int]]] = {}
    f = RAW / "lexicon/english_us_arpa.dict"
    for line in f.read_text("utf-8").splitlines() if f.exists() else []:
        c = line.split("\t")
        d.setdefault(c[0].lower(), []).append([int(x[-1]) for x in c[-1].split() if x[-1].isdigit()])
    return d


def _where(w: str, lang: str, vowels: list[str]) -> list[float] | None:
    n = len(vowels)
    if lang == "en":
        got = _english().get(w) or _english().get(w.strip("'")) or _english().get(re.sub("'s?$", "", w)) or []
        k = next((x for x in got if len(x) == n), None)
        return [{0: 0.0, 1: 1.0, 2: 0.5}[x] for x in k] if k else None
    if lang == "ru":
        full = [i for i, v in enumerate(vowels) if v in FULL]
        sure = [i for i in full if vowels[i] not in MAYBE]
        if len(full) != 1 and len(sure) != 1:
            return None
        k = (sure or full)[0]
    elif lang == "fr":
        k = n - 2 if vowels[-1] == "ə" else n - 1
    elif lang in RULES:
        k = RULES[lang](w, n)
    else:
        return None
    k = min(max(k, 0), n - 1)
    return [float(i == k) for i in range(n)]


RULES = dict(es=_spanish, it=_italian, de=_german, la=_latin)


def of(word: str, lang: str, vowels: list[str], own: dict[str, int] | None = None) -> list[float] | None:
    """For every sung vowel of a word how much it carries; None where nobody knows. vowels: their symbols."""
    n = len(vowels)
    if "~" in word and lang not in ("ja", "zh", "ko"):  # tempeste~il: two words that share a vowel
        a, b = word.split("~", 1)
        more = max(0, len(re.findall(r"[aeiouyàèéìòóùáíúæœ]+", b.lower().replace("~", " "))) - 1)
        x, y = of(a, lang, vowels[:n - more], own), of(b, lang, vowels[n - more - 1:], own)
        return [*x[:-1], max(x[-1], y[0]), *y[1:]] if n > more and x and y else x or y
    w = words._clean(word)
    if not n or not w:
        return None
    own = {words._clean(k): v for k, v in (own or {}).items()}
    if w in own:
        out = [float(k + 1 == own[w]) for k in range(n)]
    elif n == 1:
        out = [float(w not in SMALL)]
    else:
        out = _where(w, lang, vowels)
    if out and lang in ("fr", "de", "en"):  # the vowel that only fills
        out = [-1.0 if v == "ə" and not x and n > 1 else x for v, x in zip(vowels, out)]
    return out


def syllables(song, own: dict[str, int] | None = None) -> list[float]:
    """The same for every syllable of a vox.score.Song; where nobody knows, the first of its word carries it. A vowel
    that goes on after a breath weighs what its syllable does."""
    out: list[float] = []
    by: dict[int, list] = {}
    for y in song.syllables:
        by.setdefault(y.word, []).append(y)
    for k, part in by.items():
        core = [next((p for p in y.ph if p in phones.SYLLABIC), "") for y in part if not y.again]
        s = of(song.words[k], song.lang, core, own) or [1.0] + [0.0] * (len(core) - 1)
        out += [s[i] for i in np.cumsum([not y.again for y in part]) - 1]
    return out
