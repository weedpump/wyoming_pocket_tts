"""Regression tests for German text normalization inside the Wyoming handler.

The normalization hook sits directly before generation, so these tests drive a
real ``Synthesize`` event through ``PocketTTSEventHandler.handle_event`` and
assert what the model is asked to speak. They also prove that streaming, voice
selection and the empty-text path are untouched by the added step.
"""

import asyncio
from types import SimpleNamespace

import torch
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.tts import Synthesize, SynthesizeVoice
from wyoming_pocket_tts.handler import PocketTTSEventHandler, get_wyoming_info


class RecordingModel:
    """Model stub that records the text it was asked to synthesize."""

    sample_rate = 24000

    def __init__(self, chunks=2, samples=4):
        self.chunks = chunks
        self.samples = samples
        self.texts = []
        self.stream_calls = 0

    def generate_audio_stream(self, voice_state, text, **kwargs):
        self.stream_calls += 1
        self.texts.append(text)
        for _ in range(self.chunks):
            yield torch.full((self.samples,), 0.5, dtype=torch.float32)


class RecordingHandler(PocketTTSEventHandler):
    """Handler whose write_event records events instead of using a socket."""

    def __init__(self, model, language="german", voice="juergen"):
        self.wyoming_info = get_wyoming_info([voice], language)
        self.cli_args = SimpleNamespace(
            voice=voice,
            language=language,
            voices_dir="/nonexistent",
        )
        self.model = model
        self.voice_states = {voice: object()}
        self.written = []

    async def write_event(self, event):
        self.written.append(event)


def _synthesize(handler, text, voice=None):
    event = Synthesize(text=text, voice=voice).event()
    return asyncio.run(handler.handle_event(event))


# --------------------------------------------------------------------------- #
# Normalization reaches the model
# --------------------------------------------------------------------------- #


def test_german_text_is_normalized_before_generation():
    model = RecordingModel()
    handler = RecordingHandler(model)

    assert _synthesize(handler, "Die Temperatur steigt auf 22,3 °C.") is True

    assert model.texts == [
        "Die Temperatur steigt auf zweiundzwanzig Komma drei Grad Celsius."
    ]


def test_all_requested_examples_reach_the_model_as_words():
    model = RecordingModel()
    handler = RecordingHandler(model)

    for text in (
        "22,3 °C",
        "-5 °C",
        "45 %",
        "15:30 Uhr",
        "Der 22. Dezember",
        "Am 22. Dezember",
        "Am 01.01.2027",
        "Der 1. Advent",
        "Im 2. Stock",
        "3,50 €",
    ):
        assert _synthesize(handler, text) is True

    assert model.texts == [
        "zweiundzwanzig Komma drei Grad Celsius",
        "minus fünf Grad Celsius",
        "fünfundvierzig Prozent",
        "fünfzehn Uhr dreißig",
        "Der zweiundzwanzigste Dezember",
        "Am zweiundzwanzigsten Dezember",
        "Am ersten Januar zweitausendsiebenundzwanzig",
        "Der erste Advent",
        "Im zweiten Stock",
        "drei Euro fünfzig Cent",
    ]


def test_short_and_24_layer_german_codes_are_normalized():
    for language in ("de", "de_24l", "german_24l"):
        model = RecordingModel()
        handler = RecordingHandler(model, language=language, voice="juergen")

        _synthesize(handler, "Es sind 45 %.")

        assert model.texts == ["Es sind fünfundvierzig Prozent."]


# --------------------------------------------------------------------------- #
# Regression: numbers never reach the model as digits in German
# --------------------------------------------------------------------------- #


def test_no_digits_reach_the_model_for_german_text():
    model = RecordingModel()
    handler = RecordingHandler(model)

    text = (
        "Am 01.01.2027 um 15:30 Uhr waren es -5 °C, 45 % Regen und 3,50 € "
        "Eintritt, also 1.000 Besucher."
    )

    _synthesize(handler, text)

    assert len(model.texts) == 1
    assert not any(character.isdigit() for character in model.texts[0])
    assert "Grad Celsius" in model.texts[0]
    assert "Prozent" in model.texts[0]
    assert "Euro" in model.texts[0]


# --------------------------------------------------------------------------- #
# Untouched paths
# --------------------------------------------------------------------------- #


def test_english_text_is_not_modified():
    model = RecordingModel()
    handler = RecordingHandler(model, language="english", voice="alba")

    text = "It is 22.3 °C outside, 45 % humidity, at 15:30."
    _synthesize(handler, text)

    assert model.texts == [text]


def test_other_languages_are_not_modified():
    for language, voice in (("french", "estelle"), ("spanish", "lola")):
        model = RecordingModel()
        handler = RecordingHandler(model, language=language, voice=voice)

        _synthesize(handler, "45 % et 3,50 €")

        assert model.texts == ["45 % et 3,50 €"]


def test_german_text_without_digits_is_not_modified():
    model = RecordingModel()
    handler = RecordingHandler(model)

    text = "Guten Morgen, wie geht es dir?"
    _synthesize(handler, text)

    assert model.texts == [text]


def test_text_is_stripped_before_normalization():
    model = RecordingModel()
    handler = RecordingHandler(model)

    _synthesize(handler, "   45 %   ")

    assert model.texts == ["fünfundvierzig Prozent"]


def test_empty_text_still_sends_a_clean_empty_response():
    model = RecordingModel()
    handler = RecordingHandler(model)

    assert _synthesize(handler, "   ") is True

    assert model.stream_calls == 0
    assert AudioStart.is_type(handler.written[0].type)
    assert AudioStop.is_type(handler.written[-1].type)


# --------------------------------------------------------------------------- #
# Streaming behaviour is unchanged
# --------------------------------------------------------------------------- #


def test_streaming_framing_is_unchanged_for_normalized_text():
    model = RecordingModel(chunks=3, samples=4)
    handler = RecordingHandler(model)

    assert _synthesize(handler, "Es sind 22,3 °C") is True

    assert AudioStart.is_type(handler.written[0].type)
    assert AudioStop.is_type(handler.written[-1].type)
    chunk_events = [
        event for event in handler.written if AudioChunk.is_type(event.type)
    ]
    assert len(chunk_events) == 3
    for event in chunk_events:
        assert len(AudioChunk.from_event(event).audio) == 4 * 2


def test_voice_selection_is_unchanged_by_normalization():
    model = RecordingModel()
    handler = RecordingHandler(model)
    handler.voice_states["custom_german"] = object()

    _synthesize(handler, "45 %", voice=SynthesizeVoice(name="custom_german"))

    assert model.texts == ["fünfundvierzig Prozent"]
    assert model.stream_calls == 1
