"""Tests for German text normalization."""

import pytest
from wyoming_pocket_tts.text_normalization import (
    is_german_language,
    normalize_german_text,
    normalize_text_for_language,
)

# The exact cases this feature was requested with.
REQUIRED_EXAMPLES = [
    ("22,3 °C", "zweiundzwanzig Komma drei Grad Celsius"),
    ("-5 °C", "minus fünf Grad Celsius"),
    ("45 %", "fünfundvierzig Prozent"),
    ("15:30 Uhr", "fünfzehn Uhr dreißig"),
    ("Der 22. Dezember", "Der zweiundzwanzigste Dezember"),
    ("Am 22. Dezember", "Am zweiundzwanzigsten Dezember"),
    ("Am 01.01.2027", "Am ersten Januar zweitausendsiebenundzwanzig"),
    ("Der 1. Advent", "Der erste Advent"),
    ("Im 2. Stock", "Im zweiten Stock"),
    ("3,50 €", "drei Euro fünfzig Cent"),
]


@pytest.mark.parametrize(("text", "expected"), REQUIRED_EXAMPLES)
def test_required_examples(text, expected):
    assert normalize_german_text(text) == expected


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", "null"),
        ("7", "sieben"),
        ("22", "zweiundzwanzig"),
        ("45", "fünfundvierzig"),
        ("100", "einhundert"),
        ("2027", "zweitausendsiebenundzwanzig"),
        ("-5", "minus fünf"),
        ("minus 5", "minus fünf"),
        ("-0,5", "minus null Komma fünf"),
        ("3,5", "drei Komma fünf"),
        ("22,3", "zweiundzwanzig Komma drei"),
        ("0,50", "null Komma fünf null"),
        # Leading zeros are a code, not a number: read digit by digit.
        ("007", "null null sieben"),
        ("0123", "null eins zwei drei"),
    ],
)
def test_plain_numbers(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.000", "eintausend"),
        ("1.234", "eintausendzweihundertvierunddreißig"),
        ("1.000.000", "eine Million"),
        ("1.234,56", "eintausendzweihundertvierunddreißig Komma fünf sechs"),
    ],
)
def test_thousands_separators(text, expected):
    assert normalize_german_text(text) == expected


# --------------------------------------------------------------------------- #
# Percentages, temperatures, currencies
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("45 %", "fünfundvierzig Prozent"),
        ("45%", "fünfundvierzig Prozent"),
        ("3,5 %", "drei Komma fünf Prozent"),
        ("-3,5 %", "minus drei Komma fünf Prozent"),
        ("100 Prozent", "einhundert Prozent"),
    ],
)
def test_percentages(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("22,3 °C", "zweiundzwanzig Komma drei Grad Celsius"),
        ("22,3°C", "zweiundzwanzig Komma drei Grad Celsius"),
        ("-5 °C", "minus fünf Grad Celsius"),
        ("70 °F", "siebzig Grad Fahrenheit"),
        ("20°", "zwanzig Grad"),
        ("5 Grad", "fünf Grad"),
        ("5 Grad Celsius", "fünf Grad Celsius"),
    ],
)
def test_temperatures(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3,50 €", "drei Euro fünfzig Cent"),
        ("3,50€", "drei Euro fünfzig Cent"),
        ("€ 3,50", "drei Euro fünfzig Cent"),
        ("1 €", "ein Euro"),
        ("1,00 €", "ein Euro"),
        ("5 Euro", "fünf Euro"),
        ("3,50 Euro", "drei Euro fünfzig Cent"),
        ("5,00 EUR", "fünf Euro"),
        # German shorthand for a whole amount.
        ("5,- €", "fünf Euro"),
        ("5,- Euro", "fünf Euro"),
        ("€ 5,-", "fünf Euro"),
        # No euro part: only the cents are spoken.
        ("0,50 €", "fünfzig Cent"),
        ("1 Cent", "ein Cent"),
        ("50 Cent", "fünfzig Cent"),
        # More than two decimals is not a money amount; keep every digit.
        ("3,555 €", "drei Komma fünf fünf fünf Euro"),
    ],
)
def test_currencies(text, expected):
    assert normalize_german_text(text) == expected


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5 km", "fünf Kilometer"),
        ("1 km", "ein Kilometer"),
        ("1,5 kg", "eins Komma fünf Kilogramm"),
        ("500 g", "fünfhundert Gramm"),
        ("2 l", "zwei Liter"),
        ("0,5 l", "null Komma fünf Liter"),
        ("30 min", "dreißig Minuten"),
        ("1 min", "eine Minute"),
        ("2 h", "zwei Stunden"),
        ("1 h", "eine Stunde"),
        ("90 GB", "neunzig Gigabyte"),
        ("30 km/h", "dreißig Kilometer pro Stunde"),
        ("5 m²", "fünf Quadratmeter"),
    ],
)
def test_measurements(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2020-2025", "zweitausendzwanzig bis zweitausendfünfundzwanzig"),
        ("2020–2025", "zweitausendzwanzig bis zweitausendfünfundzwanzig"),
        ("3-5 Leute", "drei bis fünf Leute"),
        ("3-5 km", "drei bis fünf Kilometer"),
        ("20-25 °C", "zwanzig bis fünfundzwanzig Grad Celsius"),
    ],
)
def test_ranges(text, expected):
    assert normalize_german_text(text) == expected


# --------------------------------------------------------------------------- #
# Times
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15:30 Uhr", "fünfzehn Uhr dreißig"),
        ("15:30", "fünfzehn Uhr dreißig"),
        ("15.30 Uhr", "fünfzehn Uhr dreißig"),
        ("15:00 Uhr", "fünfzehn Uhr"),
        ("9:05 Uhr", "neun Uhr fünf"),
        ("8:00", "acht Uhr"),
        ("15:30-16:00 Uhr", "fünfzehn Uhr dreißig bis sechzehn Uhr"),
        ("0:30 Uhr", "null Uhr dreißig"),
    ],
)
def test_times(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize("text", ["24:00 Uhr", "15:60 Uhr"])
def test_invalid_times_are_not_spoken_as_times(text):
    # Nothing that looks like a clock time may be produced.
    result = normalize_german_text(text)
    assert "Uhr" in result
    assert ":" in result


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Am 01.01.2027",
            "Am ersten Januar zweitausendsiebenundzwanzig",
        ),
        (
            "Am 22.12.2027 ist Feierabend",
            "Am zweiundzwanzigsten Dezember zweitausendsiebenundzwanzig "
            "ist Feierabend",
        ),
        (
            "Der 1.1.2027 ist ein Freitag",
            "Der erste Januar zweitausendsiebenundzwanzig ist ein Freitag",
        ),
        (
            "Vom 01.01.2027",
            "Vom ersten Januar zweitausendsiebenundzwanzig",
        ),
        (
            "01.01.2027",
            "erster Januar zweitausendsiebenundzwanzig",
        ),
        # Two-digit years are spoken as the number they are.
        ("Am 01.01.27", "Am ersten Januar siebenundzwanzig"),
        # A trailing dot closes the sentence.
        ("Am 22.12.", "Am zweiundzwanzigsten Dezember."),
        ("Der 22. Dezember", "Der zweiundzwanzigste Dezember"),
        ("Am 22. Dezember", "Am zweiundzwanzigsten Dezember"),
        ("Am 22. Dez.", "Am zweiundzwanzigsten Dezember"),
        ("Im Dezember 2027", "Im Dezember zweitausendsiebenundzwanzig"),
        ("Am 29.02.2028", "Am neunundzwanzigsten Februar zweitausendachtundzwanzig"),
        # ISO dates are a date, not a range.
        (
            "am 2027-01-01 um 9:00 Uhr",
            "am ersten Januar " "zweitausendsiebenundzwanzig um neun Uhr",
        ),
        # Day ranges sharing one month.
        ("vom 1. bis 3. Januar", "vom ersten bis dritten Januar"),
        ("1.-3. Januar", "erster bis dritter Januar"),
        (
            "vom 24.–26. Dezember",
            "vom vierundzwanzigsten bis " "sechsundzwanzigsten Dezember",
        ),
        # Prepositions that call for the dative.
        ("bis 3. Januar", "bis dritten Januar"),
        ("seit 3. Januar", "seit dritten Januar"),
    ],
)
def test_dates(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Am 32.13.2027",
        "Am 31.02.2027",
        "Am 00.01.2027",
        "Am 29.02.2027",  # 2027 is not a leap year
        "2027-13-01",
        "2027-02-30",
    ],
)
def test_invalid_dates_are_not_spoken_as_dates(text):
    result = normalize_german_text(text)
    for month in ("Januar", "Februar", "März", "April"):
        assert month not in result
    # No digits and no leftover range wording either.
    assert not any(character.isdigit() for character in result)
    assert " bis " not in result


def test_sentence_period_after_date_is_kept():
    assert normalize_german_text("Am 22.12.2027.") == (
        "Am zweiundzwanzigsten Dezember zweitausendsiebenundzwanzig."
    )
    assert normalize_german_text("Der 22. Dezember. Danach ist alles gut.") == (
        "Der zweiundzwanzigste Dezember. Danach ist alles gut."
    )


def test_sentence_period_after_numeric_day_month_is_kept():
    """In "am 22.12." the dot is ambiguous: keep it when it closes a sentence."""
    assert normalize_german_text("Am 22.12.") == "Am zweiundzwanzigsten Dezember."
    assert normalize_german_text(
        "Der 2. Advent ist am 10.12. Die Wohnung ist im 4. Stock."
    ) == (
        "Der zweite Advent ist am zehnten Dezember. "
        "Die Wohnung ist im vierten Stock."
    )
    # Mid-sentence the dot belongs to the date notation and disappears.
    assert normalize_german_text("Am 22.12. ist Feierabend.") == (
        "Am zweiundzwanzigsten Dezember ist Feierabend."
    )


# --------------------------------------------------------------------------- #
# Ordinals
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Der 1. Advent", "Der erste Advent"),
        ("Der 2. Advent", "Der zweite Advent"),
        ("Der 3. Advent", "Der dritte Advent"),
        ("Im 2. Stock", "Im zweiten Stock"),
        ("Im 1. Stock", "Im ersten Stock"),
        ("In der 3. Etage", "In der dritten Etage"),
        ("Der 3. Platz", "Der dritte Platz"),
        ("Die 2. Liga", "Die zweite Liga"),
        ("Das war das 1. Mal", "Das war das erste Mal"),
        (
            "Der 2. Weltkrieg endete 1945",
            "Der zweite Weltkrieg endete " "eintausendneunhundertfünfundvierzig",
        ),
        # No determiner, but a noun that is almost always ordinal.
        ("1. Advent", "erster Advent"),
        ("3. Platz", "dritter Platz"),
        # Multi-digit ordinals.
        ("Der 100. Geburtstag", "Der hundertste Geburtstag"),
        ("Der 1000. Tag", "Der tausendste Tag"),
        # A missing space after the dot is repaired.
        ("im 2.Stock", "im zweiten Stock"),
    ],
)
def test_ordinals(text, expected):
    assert normalize_german_text(text) == expected


def test_ordinal_inflection_follows_the_article():
    assert normalize_german_text("Der 22. Tag") == "Der zweiundzwanzigste Tag"
    assert normalize_german_text("Am 22. Tag") == "Am zweiundzwanzigsten Tag"
    assert normalize_german_text("Dem 22. Tag") == "Dem zweiundzwanzigsten Tag"


def test_sentence_final_number_is_not_an_ordinal():
    """A period plus a new sentence must not turn a number into an ordinal."""
    assert normalize_german_text("Es kostet 5. Danach geht es weiter.") == (
        "Es kostet fünf. Danach geht es weiter."
    )
    assert normalize_german_text("Wir treffen uns um 8. Bis dann!") == (
        "Wir treffen uns um acht. Bis dann!"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A plain preposition is followed by counts just as often as by ordinals,
        # so it must not turn "4" into "vierten".
        ("mit 4 Leuten", "mit vier Leuten"),
        ("von 3 Tagen", "von drei Tagen"),
        ("aus 4 Gründen", "aus vier Gründen"),
        # Determiners and contractions still mark an ordinal.
        ("Der 3. Platz", "Der dritte Platz"),
        ("Am 3. Mai", "Am dritten Mai"),
        ("Im 3. Stock", "Im dritten Stock"),
    ],
)
def test_only_determiners_trigger_a_bare_ordinal(text, expected):
    assert normalize_german_text(text) == expected


# --------------------------------------------------------------------------- #
# Version numbers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Version 1.4.11", "Version eins Punkt vier Punkt elf"),
        ("Version 1.4.11.", "Version eins Punkt vier Punkt elf."),
        ("v1.4.11", "veins Punkt vier Punkt elf"),
        ("1.4", "eins Punkt vier"),
        (
            "1.4.11 und 0.5.14",
            "eins Punkt vier Punkt elf und null Punkt fünf " "Punkt vierzehn",
        ),
        ("Python 3.13", "Python drei Punkt dreizehn"),
        # English-style decimal: no comma, so it is read as two components.
        ("3.5", "drei Punkt fünf"),
    ],
)
def test_version_numbers(text, expected):
    assert normalize_german_text(text) == expected


def test_ambiguous_dotted_numbers_are_resolved_predictably():
    """Document how look-alike constructs are told apart."""
    # Padded day.month is a date ...
    assert normalize_german_text("22.12.") == "zweiundzwanzigster Dezember."
    assert normalize_german_text("22.12.27") == (
        "zweiundzwanzigster Dezember siebenundzwanzig"
    )
    # ... while groups of three digits are thousands, not dates or versions.
    assert normalize_german_text("10.000") == "zehntausend"
    # ... and unpadded components are a version number.
    assert normalize_german_text("1.4") == "eins Punkt vier"


def test_version_number_is_not_read_as_a_date():
    result = normalize_german_text("Version 1.4.11")
    assert "Januar" not in result
    assert "April" not in result


# --------------------------------------------------------------------------- #
# Ambiguous input, abbreviations and untouched text
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("z. B. 5 Grad", "z. B. fünf Grad"),
        ("u. a. 5 Personen", "u. a. fünf Personen"),
        ("ca. 3 km", "ca. drei Kilometer"),
        ("Nr. 5 ist kaputt", "Nr. fünf ist kaputt"),
        ("Dr. Meier kommt um 8 Uhr", "Dr. Meier kommt um acht Uhr"),
        ("bzw. 2 Stück", "bzw. zwei Stück"),
        # Hyphenated words are not negative numbers.
        ("E-Mail und Corona-19", "E-Mail und Corona-neunzehn"),
        ("Die 3-D-Drucker", "Die drei-D-Drucker"),
    ],
)
def test_abbreviations_and_hyphenated_words(text, expected):
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Keine Zahlen hier.",
        "Nur Wörter, Kommas und Punkte. Sogar ein Ausrufezeichen!",
    ],
)
def test_text_without_digits_is_returned_unchanged(text):
    assert normalize_german_text(text) is text


def test_punctuation_and_wording_around_numbers_survive():
    assert normalize_german_text(
        "Achtung: in 5 Minuten, also um 15:30 Uhr, geht es los!"
    ) == ("Achtung: in fünf Minuten, also um fünfzehn Uhr dreißig, geht es los!")


def test_no_artificial_pauses_are_introduced():
    """Normalization may replace digits, but must not add punctuation."""
    text = "Es sind 22,3 °C, 45 % und 3,50 €, oder?"
    result = normalize_german_text(text)
    for pause in (".", ";", ":"):
        assert result.count(pause) == text.count(pause)
    assert result == (
        "Es sind zweiundzwanzig Komma drei Grad Celsius, "
        "fünfundvierzig Prozent und drei Euro fünfzig Cent, oder?"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Am 01.01.2027 um 15:30 Uhr waren es 22,3 °C, also 45 %.",
        "Der 1. Advent kostet 3,50 € und dauert 1,5 h.",
        "Version 1.4.11 ist 1.000 Zeilen lang, also 2-3 Tage Arbeit.",
    ],
)
def test_normalization_is_idempotent(text):
    once = normalize_german_text(text)
    assert normalize_german_text(once) == once


@pytest.mark.parametrize(
    "text",
    [
        "22,3 °C",
        "Am 01.01.2027 um 15:30 Uhr",
        "45 % von 3,50 €",
    ],
)
def test_no_digits_survive_for_convertible_input(text):
    assert not any(character.isdigit() for character in normalize_german_text(text))


# --------------------------------------------------------------------------- #
# Language gating
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "language",
    ["de", "de_24l", "german", "german_24l", "DE", "German", "de-DE"],
)
def test_german_languages_are_normalized(language):
    assert is_german_language(language)
    assert normalize_text_for_language("22,3 °C", language) == (
        "zweiundzwanzig Komma drei Grad Celsius"
    )


@pytest.mark.parametrize(
    "language",
    [
        "en",
        "english",
        "fr",
        "french",
        "fr_24l",
        "pt",
        "italian",
        "es_24l",
        "spanish",
        "",
        None,
    ],
)
def test_non_german_languages_pass_through(language):
    text = "Es sind 22,3 °C, also 45 %."

    assert not is_german_language(language)
    assert normalize_text_for_language(text, language) is text


def test_non_german_language_keeps_english_text():
    text = "It is 22.3 °C, 45 % and $3.50 at 15:30."
    assert normalize_text_for_language(text, "english") == text


def test_empty_text_is_returned_unchanged():
    assert normalize_text_for_language("", "german") == ""
