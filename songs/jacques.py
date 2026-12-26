"""Frère Jacques as a round, every voice in a language of its own. Traditional words and tune."""

from __future__ import annotations

from vox.phones import ID, _nfc
from vox.score import Clock, Song, build

# four phrases of 4, 3, 6 and 3 syllables; an underscore stands between the syllables of a word
TEXT = {
    "fr": ("Frère Jacques", "f ʁ ɛ, ʁ ə| ʒ a, k ə", "d̪ ɔ ʁ, m e| v u", "s ɔ, n e| l e| m a, t̪ i, n ə",
           "d̪ ɛ̃| d̪ ɑ̃| d̪ ɔ̃"),
    "it": ("Fra Martino", "f r a| m a r, t̪ i, n o; k a m, p a, n a, r o", "d̪ ɔ r, m i| t̪ u",
           "s w ɔ, n a| l e| k a m, p a, n e", "d̪ i n| d̪ ɔ n| d̪ a n"),
    "de": ("Bruder Jakob", "b ʁ u, d ɐ| j a, k ɔ p", "ʃ l e f s t| d u| n ɔ x",
           "h ø ɐ s t| d u| n ɪ ç t| d i| ɡ l ɔ, k ə n", "d ɪ ŋ| d a ŋ| d ɔ ŋ"),
    "en": ("Are you sleeping", "ɑ ɹ| j u| s l i, pʰ ɪ ŋ", "b ɹ ʌ, ð ɝ| dʒ ɑ n",
           "m ɔ ɹ, n ɪ ŋ| b ɛ l z| ɑ ɹ| ɹ ɪ, ŋ ɪ ŋ", "d ɪ ŋ| d æ ŋ| d ɔ ŋ"),
    "es": ("Martinillo", "m a ɾ, t̪ i, n i, ʝ o", "d̪ o n, d̪ e s, t̪ a", "t̪ o, k a| l a| k a m, p a, n a",
           "d̪ i n| d̪ o n| d̪ a n"),
    "ru": ("Братец Яков", "b r a, t̪ ɪ ts| j a, k ə f", "s pʲ i ʂ| ʎ ɪ| t̪ ɨ",
           "s ɫ ɨ, ʂ ɨ ʂ| z v o n| n ɐ| b a ʂ, ɲ e", "dʲ i n| d̪ a n| d̪ o n"),
    "zh": ("两只老虎", "l zh:iang| ʈʂ i| l zh:ao| x u", "pʰ zh:ao| t ɤ| kʰ zh:uai",
           "i| ʈʂ i| m zh:ei| zh:iou| zh:ian| tɕ zh:ing; i| ʈʂ i| m zh:ei| zh:iou| zh:uei| p a",
           "ʈʂ zh:en| tɕʰ i| k zh:uai"),
}
TUNE = [[(0, 1, 0), (1, 1, 2), (2, 1, 4), (3, 1, 0)],
        [(0, 1, 4), (1, 1, 5), (2, 2, 7)],
        [(0, .75, 7), (.75, .25, 9), (1, .75, 7), (1.75, .25, 5), (2, 1, 4), (3, 1, 0)],
        [(0, 1, 0), (1, 1, -5), (2, 2, 0)]]


def notes(lang: str, key: int, times: int = 2, start: float = 0.0) -> list[dict]:
    out = []
    for r in range(times):
        for k, line in enumerate(TEXT[lang][1:]):
            both = [x.strip() for x in _nfc(line).split(";")]
            for bar in range(2):
                words = [[s.split() for s in w.split(",")] for w in both[bar % len(both)].split("|")]
                syl = [(p, i + 1 < len(w)) for w in words for i, p in enumerate(w)]
                assert len(syl) == len(TUNE[k]), (lang, k, syl)
                for (ph, join), (q, d, step) in zip(syl, TUNE[k]):
                    out.append(dict(q=start + 32 * r + 8 * k + 4 * bar + q, dur=d, midi=key + step, ph=ph,
                                    join=join, breath=bar == 1 and q >= 2 and not join and (q, d, step) == TUNE[k][-1]))
    return out


def song(lang: str, key: int, start: float = 0.0, times: int = 2, bpm: float = 100, lead: float = 0.0) -> Song:
    return build(notes(lang, key, times, start), lang, Clock([(0, bpm)], lead))


if __name__ == "__main__":
    for lang in TEXT:
        s = song(lang, 60)
        bad = {p for y in s.syllables for p in y.ph if p not in ID}
        print(lang, len(s.syllables), "syllables; unknown sounds", bad,
              " ".join("".join(y.ph) for y in s.syllables[:16]))
