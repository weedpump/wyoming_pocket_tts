"""German text normalization for Pocket TTS.

Pocket TTS feeds the raw text straight into its tokenizer, so digits, dates,
symbols and unit abbreviations are either dropped or read as a meaningless
string of numbers. ``22,3 °C`` is not spoken as
"zweiundzwanzig Komma drei Grad Celsius" and ``15:30 Uhr`` does not become
"fünfzehn Uhr dreißig". This module rewrites the parts of a German sentence a
listener would say out loud into words before the model sees the text.

Only German models are normalized: :func:`normalize_text_for_language` returns
the input unchanged for every other language, so English, French, Portuguese,
Italian and Spanish setups behave exactly as before.

Design notes
------------
* Each rule handles one construct, and the rules run from the most specific to
  the most generic one: dates, times, ranges, currency, percentages,
  temperatures, thousands separators, version numbers and ordinals are all
  resolved before the generic number rule, so ``01.01.2027`` never reaches it as
  a pile of digits and ``Version 1.4.11`` is not mistaken for a date.
* Replacements only ever produce words, which no later rule matches again.
  Normalizing an already normalized text is therefore a no-op (idempotent).
* Text without any digit is returned untouched, and matches are replaced in
  place: whitespace, commas, sentence punctuation and the wording around them
  are preserved exactly, so no artificial pauses are introduced.
* Ordinals and dates are inflected from the preceding determiner or
  preposition: ``Der 22. Dezember`` -> "Der zweiundzwanzigste Dezember",
  ``Am 22. Dezember`` -> "Am zweiundzwanzigsten Dezember",
  ``Im 2. Stock`` -> "Im zweiten Stock".
* No POS tagger is available here, so "is this number an ordinal?" is decided by
  three signals: a determiner or contracted preposition directly in front of it,
  a following noun from a short lexicon (``_ORDINAL_NOUNS``), or a month name.
  A following word from ``_SENTENCE_STARTERS`` blocks the ordinal reading, which
  keeps sentence boundaries such as "Es kostet 5. Danach ..." intact.
"""

from __future__ import annotations

import re

from num2words import num2words

__all__ = [
    "GERMAN_LANGUAGES",
    "is_german_language",
    "normalize_german_text",
    "normalize_text_for_language",
]

#: Language values (as normalized by ``handler.normalize_language``) that use a
#: German Pocket TTS model and therefore get German text normalization.
GERMAN_LANGUAGES = frozenset({"de", "de_24l", "german", "german_24l"})


def is_german_language(language: "str | None") -> bool:
    """Return True when ``language`` selects a German Pocket TTS model."""
    if not language:
        return False
    normalized = language.strip().lower().replace("-", "_")
    if normalized in GERMAN_LANGUAGES:
        return True
    # "de-DE", "de_AT" and similar region tags still select the German model.
    return normalized.split("_")[0] in {"de", "german"}


def normalize_text_for_language(text: str, language: "str | None") -> str:
    """Normalize ``text`` for the language model selected by ``language``.

    German models get :func:`normalize_german_text`; every other language is
    returned unchanged.
    """
    if not text or not is_german_language(language):
        return text
    return normalize_german_text(text)


# --------------------------------------------------------------------------- #
# Number words
# --------------------------------------------------------------------------- #


def _cardinal(value: int) -> str:
    """Return the German cardinal number word for ``value``."""
    return num2words(value, lang="de")


def _noun_cardinal(value: int) -> str:
    """Return the German cardinal used in front of a noun ("ein Euro")."""
    return "ein" if value == 1 else _cardinal(value)


def _digit_by_digit(digits: str) -> str:
    """Spell digits one by one ("077" -> "null sieben sieben")."""
    return " ".join(_cardinal(int(digit)) for digit in digits)


def _spoken_number(literal: str) -> str:
    """Spell a German numeric literal, including sign and separators.

    ``-5`` -> "minus fünf", ``1.234`` -> "eintausendzweihundertvierunddreißig",
    ``22,3`` -> "zweiundzwanzig Komma drei". Digits after the decimal comma are
    spoken one by one, and leading zeros are read as a code rather than as a
    number.
    """
    sign = ""
    if literal[:1] in {"-", "\u2212"}:
        sign = "minus "
        literal = literal[1:]

    integer, _, fraction = literal.partition(",")
    integer = integer.replace(".", "")
    if len(integer) > 1 and integer.startswith("0"):
        spoken = _digit_by_digit(integer)
    else:
        spoken = _cardinal(int(integer))
    if fraction:
        spoken = f"{spoken} Komma {_digit_by_digit(fraction)}"
    return sign + spoken


# --------------------------------------------------------------------------- #
# Ordinals
# --------------------------------------------------------------------------- #

# Ending of the ordinal adjective, chosen from the determiner or preposition in
# front of it. With a determiner German adjectives take the weak ending, which
# is "-e" in the nominative and "-en" in the dative/accusative; contracted
# prepositions ("am", "im", "vom") always put the ordinal in the dative.
_DETERMINER_ENDINGS: dict[str, str] = {
    "der": "e",
    "die": "e",
    "das": "e",
    "den": "en",
    "dem": "en",
    "des": "en",
    "dieser": "e",
    "diese": "e",
    "dieses": "e",
    "diesen": "en",
    "diesem": "en",
    "jeder": "e",
    "jede": "e",
    "jedes": "e",
    "jeden": "en",
    "jedem": "en",
    "am": "en",
    "im": "en",
    "ins": "en",
    "ans": "en",
    "vom": "en",
    "zum": "en",
    "zur": "en",
    "beim": "en",
    "bis": "en",
    "ab": "en",
    "seit": "en",
    "nach": "en",
    "von": "en",
    "mit": "en",
    "aus": "en",
    "bei": "en",
    "zu": "en",
}

# Words that make a bare "3." an ordinal on their own: determiners ("der 3.
# Platz") and contractions ("am 3. Mai", "im 3. Stock"). Plain prepositions only
# decide the inflection of a date or ordinal that is already recognised, because
# they are followed by plain counts just as often ("mit 4 Leuten").
_ORDINAL_TRIGGERS = frozenset(
    {
        "der",
        "die",
        "das",
        "den",
        "dem",
        "des",
        "dieser",
        "diese",
        "dieses",
        "diesen",
        "diesem",
        "jeder",
        "jede",
        "jedes",
        "jeden",
        "jedem",
        "am",
        "im",
        "ins",
        "ans",
        "vom",
        "zum",
        "zur",
        "beim",
    }
)

# Prepositions that turn a following "der" into the dative feminine article, so
# "in der 3. Etage" is spoken as "dritten" rather than "dritte".
_DATIVE_PREPOSITIONS = frozenset(
    {
        "an",
        "auf",
        "aus",
        "bei",
        "gegenüber",
        "hinter",
        "in",
        "mit",
        "nach",
        "neben",
        "seit",
        "trotz",
        "über",
        "unter",
        "von",
        "vor",
        "wegen",
        "während",
        "zu",
        "zwischen",
    }
)

# Words that start a new sentence far more often than they follow an ordinal.
# They keep "Es kostet 5. Danach ..." from becoming "fünften Danach".
_SENTENCE_STARTERS = frozenset(
    {
        "aber",
        "alle",
        "alles",
        "also",
        "auch",
        "beide",
        "beim",
        "bevor",
        "bis",
        "da",
        "dabei",
        "damit",
        "danach",
        "dann",
        "daran",
        "darum",
        "das",
        "dass",
        "dein",
        "dem",
        "den",
        "denn",
        "der",
        "deshalb",
        "dich",
        "die",
        "dies",
        "diese",
        "dieser",
        "doch",
        "dort",
        "du",
        "durch",
        "ein",
        "eine",
        "einem",
        "einen",
        "einer",
        "eines",
        "er",
        "es",
        "euch",
        "für",
        "gegen",
        "heute",
        "hier",
        "ich",
        "ihr",
        "ihre",
        "im",
        "immer",
        "in",
        "ja",
        "jede",
        "jeden",
        "jeder",
        "jedes",
        "kein",
        "keine",
        "man",
        "mein",
        "meine",
        "mich",
        "mir",
        "mit",
        "morgen",
        "nach",
        "nein",
        "nicht",
        "nichts",
        "noch",
        "nun",
        "ob",
        "oder",
        "ohne",
        "seit",
        "sich",
        "sie",
        "sind",
        "so",
        "über",
        "um",
        "und",
        "uns",
        "unser",
        "unsere",
        "unter",
        "viel",
        "vom",
        "von",
        "vor",
        "war",
        "warum",
        "was",
        "weil",
        "wenn",
        "wer",
        "wie",
        "wieder",
        "wir",
        "wo",
        "zu",
        "zum",
        "zur",
    }
)

# Nouns that make a bare "3." an ordinal even without a determiner. They keep
# sentence-final numbers ("Es kostet 5. Danach ...") from being read as
# ordinals, because the following word is not in this list.
_ORDINAL_NOUNS = frozenset(
    {
        "advent",
        "akt",
        "band",
        "bezirk",
        "etage",
        "geburtstag",
        "halbjahr",
        "halbzeit",
        "jahrgang",
        "kapitel",
        "klasse",
        "lesung",
        "liga",
        "mal",
        "person",
        "platz",
        "quartal",
        "runde",
        "seite",
        "stock",
        "teil",
        "versuch",
        "weltkrieg",
        "wohnung",
    }
)

_WORD_BEFORE_RE = re.compile(r"([A-Za-zÄÖÜäöüß]+)[ \t]*$")
_TWO_WORDS_BEFORE_RE = re.compile(r"([A-Za-zÄÖÜäöüß]+)[ \t]+([A-Za-zÄÖÜäöüß]+)[ \t]*$")


def _preceding_word(text_before: str) -> str:
    """Return the word directly before a match, lowercased ("" if none)."""
    match = _WORD_BEFORE_RE.search(text_before)
    return match.group(1).lower() if match else ""


def _ordinal_ending(text_before: str) -> str:
    """Return the adjective ending for an ordinal at this position."""
    pair = _TWO_WORDS_BEFORE_RE.search(text_before)
    if (
        pair
        and pair.group(2).lower() == "der"
        and pair.group(1).lower() in _DATIVE_PREPOSITIONS
    ):
        # "in der 3. Etage" -> dative feminine, "dritten".
        return "en"
    return _DETERMINER_ENDINGS.get(_preceding_word(text_before), "er")


def _ordinal(number: int, ending: str) -> str:
    """Return the German ordinal for ``number`` with an adjective ``ending``.

    ``num2words`` returns the weak nominative form ("erste", "dritte"), so only
    the trailing "e" has to be swapped for the ending the sentence needs.
    """
    base = num2words(number, lang="de", to="ordinal")
    return base[:-1] + ending if base.endswith("e") else base


# --------------------------------------------------------------------------- #
# Dates and times
# --------------------------------------------------------------------------- #

_MONTH_NAMES = (
    "Januar",
    "Februar",
    "März",
    "April",
    "Mai",
    "Juni",
    "Juli",
    "August",
    "September",
    "Oktober",
    "November",
    "Dezember",
)

# Month spellings and abbreviations (including "Jänner" and "Maerz") mapped to
# the canonical month name used in the spoken output.
_MONTH_FORMS: dict[str, str] = {
    "januar": "Januar",
    "jänner": "Januar",
    "jan": "Januar",
    "jän": "Januar",
    "februar": "Februar",
    "feb": "Februar",
    "märz": "März",
    "maerz": "März",
    "mär": "März",
    "mrz": "März",
    "april": "April",
    "apr": "April",
    "mai": "Mai",
    "juni": "Juni",
    "jun": "Juni",
    "juli": "Juli",
    "jul": "Juli",
    "august": "August",
    "aug": "August",
    "september": "September",
    "sept": "September",
    "sep": "September",
    "oktober": "Oktober",
    "okt": "Oktober",
    "november": "November",
    "nov": "November",
    "dezember": "Dezember",
    "dez": "Dezember",
}

# Spelled-out month names; a trailing period after them is sentence punctuation
# and must survive, unlike the period of an abbreviation ("22. Dez.").
_FULL_MONTH_WORDS = frozenset(name.lower() for name in _MONTH_NAMES) | {
    "jänner",
    "maerz",
}

_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

# ISO dates ("2027-01-01") are read as dates; otherwise the range rule would
# turn them into "2027 bis 01-01".
_ISO_DATE_RE = re.compile(
    r"(?<![\d-])(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})(?![\d-])"
)
_FULL_DATE_RE = re.compile(
    r"(?<![\d.])(?P<day>\d{1,2})\.(?P<month>\d{1,2})\.(?P<year>\d{4})" r"(?!\d)(?!\.\d)"
)
# Zero-padded day and month with a two-digit year ("01.01.27"). Unpadded
# three-part numbers are read as version numbers instead, see
# ``_VERSION_RE``.
_SHORT_DATE_RE = re.compile(
    r"(?<![\d.])(?P<day>\d{2})\.(?P<month>\d{2})\.(?P<year>\d{2})" r"(?!\d)(?!\.\d)"
)
# "vom 1. bis 3. Januar" and "1.-3. Januar": one month with two day ordinals that
# share the inflection of the first day.
_DAY_RANGE_MONTH_RE = re.compile(
    r"(?<![\d.])(?P<day1>\d{1,2})\.[ \t]*(?:bis|[-–])[ \t]*"
    r"(?P<day2>\d{1,2})\.[ \t]*(?P<month>[A-Za-zÄÖÜäöüß]+)(?P<dot>\.)?"
)
_DAY_MONTH_RE = re.compile(r"(?<![\d.])(?P<day>\d{1,2})\.(?P<month>\d{1,2})\.(?!\d)")
_DAY_MONTH_NAME_RE = re.compile(
    r"(?<![\d.])(?P<day>\d{1,2})\.[ \t]*(?P<month>[A-Za-zÄÖÜäöüß]+)(?P<dot>\.)?"
)

_TIME_RE = re.compile(
    r"(?<![\d.:])(?P<hour>\d{1,2}):(?P<minute>\d{2})(?![\d:])(?:[ \t]*Uhr\b)?"
)
# "15:30-16:00 Uhr" must become a spoken range, not two glued times.
_TIME_RANGE_RE = re.compile(
    r"(?<![\d.:])(?P<hour1>\d{1,2}):(?P<minute1>\d{2})[ \t]*[-–][ \t]*"
    r"(?P<hour2>\d{1,2}):(?P<minute2>\d{2})(?:[ \t]*Uhr\b)?"
)
# "15.30 Uhr" only: without "Uhr" a dotted pair stays a version number, so
# "1.4" is never mangled into a time.
_DOTTED_TIME_RE = re.compile(
    r"(?<![\d.])(?P<hour>\d{1,2})\.(?P<minute>\d{2})[ \t]*Uhr\b"
)


def _is_leap_year(year: int) -> bool:
    """Return True for a Gregorian leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _is_valid_date(day: int, month: int, year: "int | None" = None) -> bool:
    """Return True when ``day``/``month``/``year`` form a real calendar date."""
    if not 1 <= month <= 12 or day < 1:
        return False
    days = _MONTH_DAYS[month - 1]
    if month == 2 and year is not None and _is_leap_year(year):
        days = 29
    return day <= days


def _date_words(text_before: str, day: int, month: int, year: "str | None") -> str:
    """Spell a date: inflected day ordinal, month name and optional year."""
    words = f"{_ordinal(day, _ordinal_ending(text_before))} {_MONTH_NAMES[month - 1]}"
    if year is not None:
        words = f"{words} {_cardinal(int(year))}"
    return words


def _replace_full_date(match: "re.Match[str]") -> str:
    day, month, year = (
        int(match.group("day")),
        int(match.group("month")),
        int(match.group("year")),
    )
    if not _is_valid_date(day, month, year):
        return match.group(0)
    return _date_words(match.string[: match.start()], day, month, match.group("year"))


def _replace_iso_date(match: "re.Match[str]") -> str:
    day, month, year = (
        int(match.group("day")),
        int(match.group("month")),
        int(match.group("year")),
    )
    if _is_valid_date(day, month, year):
        return _date_words(
            match.string[: match.start()], day, month, match.group("year")
        )
    # Not a real date: speak the three parts so the digits still disappear and
    # the range rule cannot glue them together ("2027-13-01").
    return " ".join(
        _spoken_number(part)
        for part in (match.group("year"), match.group("month"), match.group("day"))
    )


def _replace_short_date(match: "re.Match[str]") -> str:
    day, month = int(match.group("day")), int(match.group("month"))
    year = 2000 + int(match.group("year"))
    if not _is_valid_date(day, month, year):
        return match.group(0)
    return _date_words(match.string[: match.start()], day, month, match.group("year"))


def _replace_day_range_month(match: "re.Match[str]") -> str:
    word = match.group("month")
    canonical = _MONTH_FORMS.get(word.lower())
    if canonical is None:
        return match.group(0)
    month = _MONTH_NAMES.index(canonical) + 1
    first, last = int(match.group("day1")), int(match.group("day2"))
    if not _is_valid_date(first, month) or not _is_valid_date(last, month):
        return match.group(0)
    ending = _ordinal_ending(match.string[: match.start()])
    words = f"{_ordinal(first, ending)} bis {_ordinal(last, ending)} {canonical}"
    trailing_dot = match.group("dot")
    if trailing_dot and word.lower() in _FULL_MONTH_WORDS:
        return f"{words}."
    return words


_SENTENCE_START_RE = re.compile(r"[ \t]+(?P<word>[A-Za-zÄÖÜäöüß][\w-]*)")


def _ends_sentence(text: str, position: int) -> bool:
    """Return True when the text after ``position`` starts a new sentence.

    Used for notations whose final period is ambiguous: in "am 22.12." the dot
    belongs to the date, in "am 22.12. Danach ..." it closes the sentence and has
    to survive as punctuation.
    """
    rest = text[position:]
    if not rest.strip():
        return True
    following = _SENTENCE_START_RE.match(rest)
    return bool(following and following.group("word").lower() in _SENTENCE_STARTERS)


def _replace_day_month(match: "re.Match[str]") -> str:
    day, month = int(match.group("day")), int(match.group("month"))
    if not _is_valid_date(day, month):
        return match.group(0)
    words = _date_words(match.string[: match.start()], day, month, None)
    if _ends_sentence(match.string, match.end()):
        # The dot was the sentence period, not part of the date notation.
        return f"{words}."
    return words


def _replace_day_month_name(match: "re.Match[str]") -> str:
    word = match.group("month")
    canonical = _MONTH_FORMS.get(word.lower())
    if canonical is None:
        return match.group(0)
    day = int(match.group("day"))
    month = _MONTH_NAMES.index(canonical) + 1
    if not _is_valid_date(day, month):
        return match.group(0)
    words = _date_words(match.string[: match.start()], day, month, None)
    trailing_dot = match.group("dot")
    if trailing_dot and word.lower() in _FULL_MONTH_WORDS:
        # Sentence punctuation, not part of an abbreviation.
        return f"{words}."
    return words


def _normalize_dates(text: str) -> str:
    """Speak German dates ("01.01.2027", "22.12.", "22. Dezember", "22. Dez.")."""
    text = _ISO_DATE_RE.sub(_replace_iso_date, text)
    text = _FULL_DATE_RE.sub(_replace_full_date, text)
    text = _SHORT_DATE_RE.sub(_replace_short_date, text)
    text = _DAY_RANGE_MONTH_RE.sub(_replace_day_range_month, text)
    text = _DAY_MONTH_RE.sub(_replace_day_month, text)
    return _DAY_MONTH_NAME_RE.sub(_replace_day_month_name, text)


def _time_words(hour: str, minute: str) -> "str | None":
    """Spell a clock time, or None when the values are not a valid time."""
    hours, minutes = int(hour), int(minute)
    if hours > 23 or minutes > 59:
        return None
    words = f"{_cardinal(hours)} Uhr"
    if minutes:
        words = f"{words} {_cardinal(minutes)}"
    return words


def _replace_time(match: "re.Match[str]") -> str:
    words = _time_words(match.group("hour"), match.group("minute"))
    return words if words is not None else match.group(0)


def _replace_time_range(match: "re.Match[str]") -> str:
    start = _time_words(match.group("hour1"), match.group("minute1"))
    end = _time_words(match.group("hour2"), match.group("minute2"))
    if start is None or end is None:
        return match.group(0)
    return f"{start} bis {end}"


def _normalize_times(text: str) -> str:
    """Speak clock times and drop the now redundant "Uhr" ("15:30 Uhr")."""
    text = _TIME_RANGE_RE.sub(_replace_time_range, text)
    text = _DOTTED_TIME_RE.sub(_replace_time, text)
    return _TIME_RE.sub(_replace_time, text)


# --------------------------------------------------------------------------- #
# Thousands separators and version numbers
# --------------------------------------------------------------------------- #

_THOUSANDS_RE = re.compile(
    r"(?<![\d.,])(?P<number>\d{1,3}(?:\.\d{3})+)(?:,(?P<fraction>\d+))?(?![\d,])"
)
_VERSION_RE = re.compile(r"(?<![\d.,])(?P<version>\d+(?:\.\d+){1,})(?!\d)(?!\.\d)")


def _replace_thousands(match: "re.Match[str]") -> str:
    literal = match.group("number")
    if match.group("fraction"):
        literal = f"{literal},{match.group('fraction')}"
    return _spoken_number(literal)


def _replace_version(match: "re.Match[str]") -> str:
    parts = match.group("version").split(".")
    return " Punkt ".join(_spoken_number(part) for part in parts)


def _normalize_thousands(text: str) -> str:
    """Speak German thousands separators ("1.234.567,89")."""
    return _THOUSANDS_RE.sub(_replace_thousands, text)


def _normalize_versions(text: str) -> str:
    """Read version-like numbers component by component ("1.4.11")."""
    return _VERSION_RE.sub(_replace_version, text)


# --------------------------------------------------------------------------- #
# Ordinals
# --------------------------------------------------------------------------- #

_ORDINAL_RE = re.compile(
    r"(?<![\d.,])(?P<number>\d{1,4})\.[ \t]*(?P<word>[A-Za-zÄÖÜäöüß][\w-]*)"
)


def _replace_ordinal(match: "re.Match[str]") -> str:
    word = match.group("word")
    number = int(match.group("number"))
    preceding = _preceding_word(match.string[: match.start()])
    is_ordinal = (
        preceding in _ORDINAL_TRIGGERS
        or word.lower() in _ORDINAL_NOUNS
        or word.lower() in _FULL_MONTH_WORDS
    )
    if not is_ordinal or word.lower() in _SENTENCE_STARTERS:
        return match.group(0)
    if word.lower() in _FULL_MONTH_WORDS and not 1 <= number <= 31:
        # "2027. Dezember" is a broken date, not an ordinal.
        return match.group(0)
    ending = _ordinal_ending(match.string[: match.start()])
    return f"{_ordinal(number, ending)} {word}"


def _normalize_ordinals(text: str) -> str:
    """Speak German ordinals ("der 3. Platz", "im 2. Stock", "1. Advent")."""
    return _ORDINAL_RE.sub(_replace_ordinal, text)


# --------------------------------------------------------------------------- #
# Percentages, temperatures and currencies
# --------------------------------------------------------------------------- #

_NUMBER_LITERAL = r"-?\d+(?:\.\d{3})*(?:,\d+)?"
# German money shorthand also writes "5,- €" for a whole amount.
_MONEY_LITERAL = r"-?\d+(?:\.\d{3})*(?:,\d+|,-)?"

_PERCENT_RE = re.compile(
    rf"(?<![\w.,])(?P<number>{_NUMBER_LITERAL})[ \t]*%",
)
_TEMPERATURE_RE = re.compile(
    rf"(?<![\w.,])(?P<number>{_NUMBER_LITERAL})[ \t]*(?:°|Grad)"
    r"[ \t]*(?P<unit>[CF])?(?![A-Za-zÄÖÜäöüß])"
)
_CURRENCY_RE = re.compile(
    rf"(?<![\w.,])(?P<number>{_MONEY_LITERAL})[ \t]*"
    r"(?P<symbol>€|EUR\b|Euro\b|Cent\b)"
)
_CURRENCY_PREFIX_RE = re.compile(rf"€[ \t]*(?P<number>{_MONEY_LITERAL})")

_TEMPERATURE_UNITS = {"C": "Grad Celsius", "F": "Grad Fahrenheit", None: "Grad"}


def _replace_percent(match: "re.Match[str]") -> str:
    return f"{_spoken_number(match.group('number'))} Prozent"


def _replace_temperature(match: "re.Match[str]") -> str:
    unit = _TEMPERATURE_UNITS[match.group("unit")]
    return f"{_spoken_number(match.group('number'))} {unit}"


def _euro_words(literal: str) -> str:
    """Spell an amount of euro, splitting it into euro and cent."""
    sign = ""
    if literal[:1] in {"-", "\u2212"}:
        sign = "minus "
        literal = literal[1:]

    euros_literal, _, cents_literal = literal.partition(",")
    euros = int(euros_literal.replace(".", ""))
    if cents_literal == "-":
        # "5,- €": a whole amount written with a dash instead of cents.
        cents_literal = ""
    if len(cents_literal) > 2:
        # Not a money amount; keep every digit instead of silently rounding.
        return f"{sign}{_spoken_number(literal)} Euro"
    cents = int(cents_literal.ljust(2, "0")) if cents_literal else 0

    if euros == 0 and cents:
        return f"{sign}{_noun_cardinal(cents)} Cent"
    words = f"{_noun_cardinal(euros)} Euro"
    if cents:
        words = f"{words} {_noun_cardinal(cents)} Cent"
    return sign + words


def _replace_currency(match: "re.Match[str]") -> str:
    literal = match.group("number")
    if match.group("symbol").lower() == "cent":
        amount = literal.removesuffix(",-")
        if "," in amount:
            return f"{_spoken_number(amount)} Cent"
        return f"{_noun_cardinal(int(amount.replace('.', '')))} Cent"
    return _euro_words(literal)


def _replace_currency_prefix(match: "re.Match[str]") -> str:
    return _euro_words(match.group("number"))


def _normalize_percentages(text: str) -> str:
    """Speak percentages ("45 %", "3,5%")."""
    return _PERCENT_RE.sub(_replace_percent, text)


def _normalize_temperatures(text: str) -> str:
    """Speak temperatures ("22,3 °C", "-5 °C", "70 °F")."""
    return _TEMPERATURE_RE.sub(_replace_temperature, text)


def _normalize_currencies(text: str) -> str:
    """Speak euro and cent amounts ("3,50 €", "€ 3,50", "3,50 Euro")."""
    text = _CURRENCY_RE.sub(_replace_currency, text)
    return _CURRENCY_PREFIX_RE.sub(_replace_currency_prefix, text)


# --------------------------------------------------------------------------- #
# Measurements and ranges
# --------------------------------------------------------------------------- #

# Unit symbol -> (singular phrase, plural phrase). The singular already carries
# its article, because German unit genders differ ("eine Stunde", "ein Meter").
_UNITS: dict[str, tuple[str, str]] = {
    "km/h": ("ein Kilometer pro Stunde", "Kilometer pro Stunde"),
    "km²": ("ein Quadratkilometer", "Quadratkilometer"),
    "m²": ("ein Quadratmeter", "Quadratmeter"),
    "km": ("ein Kilometer", "Kilometer"),
    "cm": ("ein Zentimeter", "Zentimeter"),
    "mm": ("ein Millimeter", "Millimeter"),
    "m": ("ein Meter", "Meter"),
    "kg": ("ein Kilogramm", "Kilogramm"),
    "mg": ("ein Milligramm", "Milligramm"),
    "g": ("ein Gramm", "Gramm"),
    "t": ("eine Tonne", "Tonnen"),
    "ml": ("ein Milliliter", "Milliliter"),
    "l": ("ein Liter", "Liter"),
    "ms": ("eine Millisekunde", "Millisekunden"),
    "min": ("eine Minute", "Minuten"),
    "h": ("eine Stunde", "Stunden"),
    "s": ("eine Sekunde", "Sekunden"),
    "kWh": ("eine Kilowattstunde", "Kilowattstunden"),
    "kW": ("ein Kilowatt", "Kilowatt"),
    "W": ("ein Watt", "Watt"),
    "V": ("ein Volt", "Volt"),
    "GB": ("ein Gigabyte", "Gigabyte"),
    "MB": ("ein Megabyte", "Megabyte"),
    "TB": ("ein Terabyte", "Terabyte"),
    "GHz": ("ein Gigahertz", "Gigahertz"),
    "MHz": ("ein Megahertz", "Megahertz"),
    "kHz": ("ein Kilohertz", "Kilohertz"),
    "Hz": ("ein Hertz", "Hertz"),
}

_UNIT_PATTERN = "|".join(
    re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True)
)

_RANGE_RE = re.compile(
    rf"(?<![\w.,])(?P<start>{_NUMBER_LITERAL})[ \t]*[-–][ \t]*"
    rf"(?P<end>{_NUMBER_LITERAL})(?:[ \t]*(?P<unit>{_UNIT_PATTERN}))?"
    r"(?![A-Za-zÄÖÜäöüß0-9])"
)
_MEASUREMENT_RE = re.compile(
    rf"(?<![\w.,])(?P<number>{_NUMBER_LITERAL})[ \t]*(?P<unit>{_UNIT_PATTERN})"
    r"(?![A-Za-zÄÖÜäöüß0-9])"
)


def _measurement_words(literal: str, unit: str) -> str:
    """Spell a number with its unit, picking singular or plural."""
    singular, plural = _UNITS[unit]
    value = literal.replace(".", "").replace(",", ".")
    if float(value) == 1.0:
        return singular
    return f"{_spoken_number(literal)} {plural}"


def _replace_range(match: "re.Match[str]") -> str:
    words = (
        f"{_spoken_number(match.group('start'))} bis "
        f"{_spoken_number(match.group('end'))}"
    )
    unit = match.group("unit")
    if unit:
        singular, plural = _UNITS[unit]
        end_value = match.group("end").replace(".", "").replace(",", ".")
        words = f"{words} {singular if float(end_value) == 1.0 else plural}"
    return words


def _replace_measurement(match: "re.Match[str]") -> str:
    return _measurement_words(match.group("number"), match.group("unit"))


def _normalize_ranges(text: str) -> str:
    """Speak numeric ranges ("9-17 Uhr", "2020-2025", "3-5 km")."""
    return _RANGE_RE.sub(_replace_range, text)


def _normalize_measurements(text: str) -> str:
    """Speak measurements ("5 km", "1,5 kg", "30 min")."""
    return _MEASUREMENT_RE.sub(_replace_measurement, text)


# --------------------------------------------------------------------------- #
# Generic numbers
# --------------------------------------------------------------------------- #

_NUMBER_RE = re.compile(rf"(?<![\w.,])(?P<number>{_NUMBER_LITERAL})(?![\w,])")

# Symbols that survive a range ("20-25 °C") or an unexpected layout. Their
# spoken form is inserted with a separating space where one is missing.
_LOOSE_SYMBOLS = (
    ("°C", "Grad Celsius"),
    ("°F", "Grad Fahrenheit"),
    ("°", "Grad"),
    ("%", "Prozent"),
    ("€", "Euro"),
)


def _replace_number(match: "re.Match[str]") -> str:
    return _spoken_number(match.group("number"))


def _normalize_numbers(text: str) -> str:
    """Speak every remaining number, including negative ones and decimals."""
    return _NUMBER_RE.sub(_replace_number, text)


def _normalize_loose_symbols(text: str) -> str:
    """Speak unit symbols that no number rule consumed any more."""
    for symbol, words in _LOOSE_SYMBOLS:
        text = re.sub(
            rf"(?<=[A-Za-zÄÖÜäöüß0-9])[ \t]*{re.escape(symbol)}",
            f" {words}",
            text,
        )
        text = text.replace(symbol, words)
    return text


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def normalize_german_text(text: str) -> str:
    """Rewrite the speakable parts of a German text into words.

    Returns ``text`` unchanged when it contains no digit, so ordinary prose is
    never touched.
    """
    if not text or not any(character.isdigit() for character in text):
        return text

    for rule in (
        _normalize_dates,
        _normalize_times,
        _normalize_ranges,
        _normalize_currencies,
        _normalize_percentages,
        _normalize_temperatures,
        _normalize_thousands,
        _normalize_versions,
        _normalize_ordinals,
        _normalize_measurements,
        _normalize_numbers,
        _normalize_loose_symbols,
    ):
        text = rule(text)
    return text
