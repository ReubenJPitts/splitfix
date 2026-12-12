"""Normalise a raw name into the character string the model sees.

    name:   "Peter Smith"
    text:   "petersmith"
    labels: "000010000"     (len(text) - 1; labels[i] == "1" means a word
                             break between text[i] and text[i+1])

This is the single source of truth for normalisation: the training data
(training_scripts/process_paranames.py) is built with this same `transform`,
so inference and training can never drift apart.

Choices, based on a character inventory of the 8.9M PER names in paranames:

Word breaks (removed, and mark a boundary; runs of them count once):
  - Any whitespace, including no-break space and zero-width space.
  - Dashes of every kind (Unicode category Pd: - ‐ – — ...). "Siegmund-Schultze"
    is two words for our purposes.
  - . , ; / & _  -- they only ever separate tokens: initials ("J.R.R."),
    "Surname, Given", titles ("Earl of Mar / ...").

Kept as letters (not a break, not removed):
  - Modifier letters (category Lm): ʻ ʿ ʾ ʹ ʼ ʺ. These ARE letters: the Hawaiian
    and Uzbek okina, Arabic ayin/hamza in transliteration, the Cyrillic soft
    sign in romanised Russian ("Vivʹen"). Removing them would merge letters,
    and breaking on them would split single words.
  - Apostrophe-like punctuation (' ’ ‘ ` ´) is normalised to ASCII ' and kept.
    It is ambiguous: in "O'Neal" or "d'Amiens" it's word-internal punctuation,
    in "Mas‘ud" or "`Abdullah" it stands in for ayin. It's never a clean
    boundary either way, so keeping it loses nothing and lets the model learn.

Removed silently (no break):
  - Invisible format characters (category Cf): LRM/RLM, soft hyphen, ZWJ,
    bidi embeddings. They are rendering artefacts, not content.
  - Combining grapheme joiner (U+034F) and the Catalan middle dot (·), which
    sits inside a word ("Al·lah"); dropping it joins the word, as it should.

Neutralised:
  - Case: str.casefold() (also handles ß -> ss, Turkish İ).
  - Diacritics, for Latin and Greek letters only: a letter is decomposed and
    its combining marks dropped (é -> e, ŭ -> u, ά -> α), plus loose combining
    marks following such a letter (the ︠ ︡ ͡ ties of Library-of-Congress
    romanisation). Latin letters with a stroke, which Unicode doesn't
    decompose, are folded too: ł ø đ ħ ŧ ı -> l o d h t i.
    Distinct letters are NOT folded: æ œ þ ð ŋ ə stay as they are.
  - Other scripts are left completely alone. Cyrillic й/ё, Arabic harakat,
    Hebrew niqqud and Indic/Thai vowel signs are combining marks too, but
    there they are part of the spelling (й is not и; an Indic vowel sign is
    a vowel). No transliteration: script is preserved.

Everything else is removed silently too (no break): digits ("14th Earl of
Mar"), quotes and brackets around nicknames ('George "Mojo" Buford', "[Mark]")
and junk ("K-the-I???", "C%1o G%1n&1", "Hassan||"). That's well under 1% of
names and mostly noise.

`transform` never rejects a name: every input gives a (text, labels) pair.
Names that end up shorter than 2 characters (including empty ones) have no
positions between characters, so their labels are "" and there is nothing for
the model to do.
"""

import unicodedata as ud

BREAK_CHARS = set(".,;/&_​")  # ​ = zero-width space
DROP_CHARS = set("͏·")  # combining grapheme joiner, middle dot
APOSTROPHES = str.maketrans({c: "'" for c in "’‘`´"})  # ’ ‘ ` ´
STROKES = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ħ": "h", "ŧ": "t", "ı": "i"})

_fold_cache: dict[str, str | None] = {}


def fold(ch: str) -> str | None:
    """The folded letter(s) for a Latin/Greek char (é -> e, ł -> l), or None for other scripts."""
    if ch not in _fold_cache:
        if ud.name(ch, "").startswith(("LATIN", "GREEK")):
            base = "".join(c for c in ud.normalize("NFD", ch) if ud.category(c) != "Mn")
            _fold_cache[ch] = base.translate(STROKES)
        else:
            _fold_cache[ch] = None
    return _fold_cache[ch]


def transform(name: str) -> tuple[str, str]:
    """Normalise a raw name to (text, labels); len(labels) == max(len(text) - 1, 0).

    >>> transform("José-María Gómez")
    ('josemariagomez', '0001000010000')
    """
    s = ud.normalize("NFC", name.translate(APOSTROPHES).casefold())
    out: list[str] = []
    labels: list[str] = []
    pending_break = False
    prev_folded = False  # was the previous kept char Latin/Greek?

    for ch in s:
        cat = ud.category(ch)
        if ch.isspace() or cat in ("Zs", "Pd") or ch in BREAK_CHARS:
            pending_break = True
            continue
        if cat == "Cf" or ch in DROP_CHARS:
            continue
        if cat in ("Mn", "Mc"):
            if out and not prev_folded:
                out.append(ch)  # mark belongs to a non-Latin/Greek letter: keep
                labels.append("0")
            continue  # loose diacritic on Latin/Greek (or leading): drop
        if ch.isalpha() or cat == "Lm" or ch == "'":
            folded = fold(ch)
            prev_folded = folded is not None
            for c in folded if folded is not None else ch:
                if out:
                    labels.append("1" if pending_break else "0")
                    pending_break = False
                out.append(c)
        # anything else (digit, bracket, quote, symbol): drop silently

    return "".join(out), "".join(labels)
